"""Physical Habitat rewind and scoring from a shared prefix plus its suffix."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
import random

import numpy as np

from qwen_vl.data.sft_actions import REPLAY_DATASETS


@contextmanager
def environment(root, dataset, ids):
    import habitat
    from habitat.config import read_write
    from habitat.config.default_structured_configs import CollisionsMeasurementConfig
    from habitat.datasets import make_dataset
    from habitat_extensions import measures, task  # noqa: F401

    stem, filename, *_ = REPLAY_DATASETS[dataset]
    config = habitat.get_config(str(root / "configs/eval" / filename))
    with read_write(config):
        options = config.habitat
        options.seed = 42
        options.dataset.split = "train"
        options.dataset.scenes_dir = str((root / "data/scene_datasets").resolve())
        options.dataset.data_path = str(root / "data/datasets" / dataset / "train" / f"{stem}.json.gz")
        options.simulator.habitat_sim_v0.gpu_device_id = -1
        options.environment.iterator_options.shuffle = False
        options.task.measurements.collisions = CollisionsMeasurementConfig()
        options.task.measurements.oracle_success = measures.OracleSuccessMeasurementConfig()
        if dataset == "rxr":
            options.task.measurements.ndtw.gt_path = str(
                root / "data/datasets/rxr/train/train_guide_gt.json.gz")
    selected = set(ids)
    data = make_dataset(options.dataset.type, config=options.dataset)
    episodes = {str(ep.episode_id): ep for ep in data.episodes if str(ep.episode_id) in selected}
    if episodes.keys() != selected:
        raise ValueError("Training cohort does not match Habitat dataset")
    data.episodes = list(episodes.values())
    with habitat.Env(config=config, dataset=data) as env:
        # The runner explicitly assigns every episode, including full prefix replays.
        env._episode_iterator = None
        yield env, episodes


def distance(env):
    state = env.sim.get_agent_state()
    episode = env.current_episode
    return float(env.sim.geodesic_distance(state.position, [goal.position for goal in episode.goals], episode))


def frame_digest(rgb):
    return hashlib.sha256(rgb.tobytes()).hexdigest()


def sample_pose(env, *, collision=False):
    state = env.sim.get_agent_state()
    return dict(position=state.position.tolist(), rotation=[float(x) for x in state.rotation.components],
                dtg=distance(env), collision=bool(collision))


@dataclass
class HabitatAnchor:
    episode_id: str
    position: np.ndarray
    rotation: object
    env_state: dict
    task_state: dict
    python_rng: object
    numpy_rng: object
    rgb_sha256: str
    sim_collision: bool


def snapshot(env, rgb):
    state = env.sim.get_agent_state()
    return HabitatAnchor(
        str(env.current_episode.episode_id), state.position.copy(), deepcopy(state.rotation),
        {key: getattr(env, key) for key in ("_elapsed_steps", "_episode_over", "_episode_start_time",
                                           "_episode_force_changed", "_episode_from_iter_on_reset")},
        {key: getattr(env.task, key) for key in ("_is_episode_active", "is_stop_called")},
        random.getstate(), np.random.get_state(), frame_digest(rgb), bool(env.sim.previous_step_collided),
    )


def rewind(env, anchor):
    if str(env.current_episode.episode_id) != anchor.episode_id:
        raise ValueError("Snapshot belongs to a different Habitat episode")
    if not env.sim.set_agent_state(anchor.position.copy(), deepcopy(anchor.rotation), reset_sensors=True):
        raise RuntimeError("Habitat rejected the rewind pose")
    for key, value in anchor.env_state.items():
        setattr(env, key, value)
    for key, value in anchor.task_state.items():
        setattr(env.task, key, value)
    env.current_episode._shortest_path_cache = None
    random.setstate(anchor.python_rng)
    np.random.set_state(anchor.numpy_rng)
    rgb = env.sim.get_observations_at()["rgb"]
    env.sim._prev_sim_obs["collided"] = anchor.sim_collision
    state = env.sim.get_agent_state()
    if (frame_digest(rgb) != anchor.rgb_sha256 or not np.array_equal(state.position, anchor.position)
            or state.rotation != anchor.rotation):
        raise AssertionError("Habitat rewind changed exact pose or RGB")
    return rgb


def fork_step(env, action):
    # Native measures belong to the original rollout. The branch recomputes
    # all metrics over its own trajectory. Task stepping still runs sensors.
    result = env.task.step(action={"action": action}, episode=env.current_episode)
    env._update_step_stats()
    return result


def recompute(dataset, poses, stopped, forced, gt=None):
    visited = [row["position"] for row in poses]
    reference_position = None
    distances = []
    for row in poses:
        position = np.asarray(row["position"], dtype=np.float32)
        if reference_position is None or not np.allclose(reference_position, position, atol=1e-4):
            reference_position = position
            current_distance = row["dtg"]
        distances.append(current_distance)
    start, final = distances[0], distances[-1]
    # Match Habitat SPL's FP32 per-transition distance and ordered summation.
    length = 0.
    positions = np.array(visited, dtype=np.float32)
    for first, second in zip(positions, positions[1:]):
        length += np.linalg.norm(second - first, ord=2)
    success = bool(stopped and final < 3.)
    spl = float(success * (start / max(start, length))) if max(start, length) else float(success)
    auto = success and not forced
    autonomous_spl = spl if not forced else 0.
    ndtw = None
    if dataset == "rxr":
        from fastdtw import fastdtw
        from habitat_extensions.measures import euclidean_distance

        locations = [visited[0]] + [cur for prev, cur in zip(visited, visited[1:]) if prev != cur]
        ndtw = float(np.exp(-fastdtw(locations, gt, dist=euclidean_distance)[0] / (3. * len(gt))))
    progress = min(1., max(-1., (start - final) / start)) if start else 0.
    shaped = (auto + .3 * autonomous_spl + .4 * ndtw + .15 * progress - .3 * forced
              if dataset == "rxr" else auto + .5 * autonomous_spl + .2 * progress - .3 * forced)
    return dict(dtg=final, success=int(success), spl=spl, os=int(min(distances) < 3.), ndtw=ndtw,
                collisions=sum(row["collision"] for row in poses), s_auto=int(auto), spl_auto=autonomous_spl,
                paper=float(success) * max(0., 1. - final / 3.), shaped=shaped)


def assert_native(env, metrics, poses):
    observed = env.get_metrics()
    expected = {"dtg": observed["distance_to_goal"], "success": observed["success"],
                "spl": observed["spl"], "collisions": observed["collisions"]["count"],
                "os": observed.get("oracle_success", min(row["dtg"] for row in poses) < 3.)}
    if "ndtw" in observed:
        expected["ndtw"] = observed["ndtw"]
    for key, value in expected.items():
        if not math.isclose(metrics[key], value, rel_tol=0., abs_tol=0.):
            raise AssertionError(f"Independent {key} differs from full Habitat replay: {metrics[key]} != {value}")
