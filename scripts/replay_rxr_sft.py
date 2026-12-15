#!/usr/bin/env python3
"""Render R2R or English RxR expert routes with matching camera and action geometry."""

import argparse
import gzip
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from qwen_vl.contracts import ACTIONS
from qwen_vl.data.sft_actions import HABITAT_TO_CLASS, REPLAY_DATASETS, replay_actions, replay_geometry
from qwen_vl.eval.habitat_r2r import atomic_json, select_episodes, sha256


def read_replay(output, contract):
    record = json.loads((output / "replay.json").read_text())
    if any(record.get(key) != value for key, value in contract.items()):
        raise ValueError(f"Replay contract changed for {output}")
    return record


def render_episode(env, episode, gt, actions, output, contract):
    reference = np.asarray(gt["locations"])
    if reference.shape != (actions.count(1) + 1, 3):
        raise ValueError("GT requires the initial position and one location per forward action")
    with tempfile.TemporaryDirectory(prefix=f".{episode.episode_id}-", dir=output.parent) as directory:
        trajectory = Path(directory) / "frames"
        trajectory.mkdir()
        env.current_episode = episode
        observation = env.reset()
        positions = [env.sim.get_agent_state().position.copy()]
        for step, action in enumerate(actions):
            label = ACTIONS[HABITAT_TO_CLASS[action]]
            rgb = observation["rgb"]
            if rgb.shape != (contract["height"], contract["width"], 3):
                raise ValueError(f"Unexpected RGB shape at step {step}: {rgb.shape}")
            Image.fromarray(rgb).save(
                trajectory / f"step_{step:04d}_{label}.png", compress_level=1)
            observation = env.step(action)
            if action == 1:
                positions.append(env.sim.get_agent_state().position.copy())
            if env.episode_over != (step == len(actions) - 1):
                raise ValueError(f"Habitat ended at an unexpected step {step}")
        errors = np.linalg.norm(np.asarray(positions) - reference, axis=1)
        metrics = env.get_metrics()
        record = dict(contract, episode_id=str(episode.episode_id), frames=len(actions),
                      reference_position_rmse_m=float(np.sqrt(np.square(errors).mean())),
                      reference_position_max_error_m=float(errors.max()),
                      distance_to_goal_m=float(metrics["distance_to_goal"]),
                      success=bool(metrics["success"]))
        atomic_json(trajectory / "replay.json", record)
        try:
            trajectory.rename(output)
        except OSError:
            if not output.is_dir():
                raise
            return read_replay(output, contract)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--dataset", choices=REPLAY_DATASETS, default="rxr")
    parser.add_argument("--episode-list", type=Path, help="JSON array of official train episode IDs")
    parser.add_argument("--max-episodes", type=int, default=0, help="0 replays all selected episodes")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0, help="Zero-based shard ID")
    parser.add_argument("--output-root", type=Path,
                        help="Alternative episode output directory for replay benchmarks")
    parser.add_argument("--report", type=Path, help="Write per-episode replay results as JSON")
    args = parser.parse_args()
    if args.max_episodes < 0 or not 0 <= args.shard_id < args.num_shards:
        parser.error("Require nonnegative --max-episodes and 0 <= --shard-id < --num-shards")
    args.data_root = args.data_root.resolve()
    mesa = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    if not mesa.is_file():
        parser.error(f"Mesa EGL vendor file not found at {mesa}")
    os.environ.update(__EGL_VENDOR_LIBRARY_FILENAMES=str(mesa), LIBGL_ALWAYS_SOFTWARE="1")
    os.environ.setdefault("LP_NUM_THREADS", "4")

    import habitat
    from habitat.config.default import get_config
    from habitat.datasets import make_dataset
    from habitat_extensions import measures, task  # noqa: F401

    stem, config_name, replay_dir, _, _ = REPLAY_DATASETS[args.dataset]
    split_dir = args.data_root / "datasets" / args.dataset / "train"
    dataset_path = split_dir / f"{stem}.json.gz"
    gt_path = split_dir / f"{stem}_gt.json.gz"
    config_path = ROOT / "configs/eval" / config_name
    config = get_config(str(config_path))
    with habitat.config.read_write(config):
        config.habitat.dataset.split = "train"
        config.habitat.dataset.data_path = str(dataset_path)
        config.habitat.dataset.scenes_dir = str(args.data_root / "scene_datasets")
        config.habitat.simulator.habitat_sim_v0.gpu_device_id = -1
        if "ndtw" in config.habitat.task.measurements:
            del config.habitat.task.measurements.ndtw
    agent = config.habitat.simulator.agents.main_agent
    camera = agent.sim_sensors.rgb_sensor
    sim = config.habitat.simulator
    geometry = dict(width=camera.width, height=camera.height, hfov=camera.hfov,
                    camera_height=camera.position[1], forward_step_m=sim.forward_step_size,
                    turn_angle_degrees=sim.turn_angle, agent_height=agent.height,
                    agent_radius=agent.radius)
    expected = replay_geometry(args.dataset)
    if any(expected[key] != value for key, value in geometry.items()):
        raise ValueError("Replay camera or action geometry differs from the serving contract")
    contract = dict(expected, gt_sha256=sha256(gt_path), annotation_sha256=sha256(dataset_path),
                    habitat_config_sha256=sha256(config_path))
    with gzip.open(gt_path, "rt") as file:
        gt = json.load(file)
    dataset = make_dataset(config.habitat.dataset.type, config=config.habitat.dataset)
    wanted = json.loads(args.episode_list.read_text()) if args.episode_list else None
    selected = select_episodes(dataset.episodes, wanted, args.max_episodes)
    start = len(selected) * args.shard_id // args.num_shards
    end = len(selected) * (args.shard_id + 1) // args.num_shards
    dataset.episodes = selected[start:end]
    output = args.output_root or args.data_root / replay_dir
    output.mkdir(parents=True, exist_ok=True)
    records, failed, rendered = [], [], 0
    started = time.monotonic()
    pending = []
    for episode in dataset.episodes:
        directory = output / str(episode.episode_id)
        if directory.exists():
            records.append(read_replay(directory, contract))
        else:
            try:
                actions = replay_actions(args.dataset, gt[str(episode.episode_id)]["actions"])
                pending.append((episode, actions))
            except (KeyError, ValueError) as exc:
                failed.append(dict(episode_id=str(episode.episode_id), error=str(exc)))
    if pending:
        dataset.episodes = [episode for episode, _ in pending]
        with habitat.config.read_write(config):
            config.habitat.environment.max_episode_steps = max(500, max(len(a) for _, a in pending) + 1)
        with habitat.Env(config=config, dataset=dataset) as env:
            for episode, actions in pending:
                eid = str(episode.episode_id)
                try:
                    record = render_episode(env, episode, gt[eid], actions, output / eid, contract)
                except (ValueError, RuntimeError, OSError, KeyError) as exc:
                    failed.append(dict(episode_id=eid, error=str(exc)))
                    print(json.dumps(failed[-1]), flush=True)
                else:
                    rendered += record["frames"]
                    records.append(record)
                    print(json.dumps(record), flush=True)
    warnings = [r["episode_id"] for r in records
                if not r["success"] or r["reference_position_max_error_m"] > 0.25]
    if warnings:
        print(f"Replay geometry or goal warnings for {len(warnings)} episodes: {warnings}", file=sys.stderr)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.report, dict(episodes=records, failures=failed, warnings=warnings,
                                     rendered_frames=rendered, seconds=time.monotonic() - started,
                                     shard_id=args.shard_id, num_shards=args.num_shards))
    if failed:
        raise SystemExit(f"Replay failed for {len(failed)} episodes. See stdout for IDs.")


if __name__ == "__main__":
    main()
