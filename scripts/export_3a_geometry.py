#!/usr/bin/env python3
"""Export causal-step geometry labels with CPU-only Habitat-Sim and resumable scene files."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qwen_vl.data.sft_actions import REPLAY_DATASETS, replay_actions, replay_geometry
from qwen_vl.eval.habitat_r2r import atomic_json, sha256

RESULTS = ROOT / "results/sft"
HORIZONS = (4, 8, 16)
ANGLES_DEG = (15, 0, -15)
BLOCKED_DISTANCE_TOLERANCE = 0.025


def read_json(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as handle:
        return json.load(handle)


def write_npz(path, **arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def rotate(quaternions, vectors):
    """Apply scalar-first unit quaternions to corresponding [..., 3] vectors."""
    xyz = quaternions[..., 1:]
    cross = 2 * np.cross(xyz, vectors)
    return vectors + quaternions[..., :1] * cross + np.cross(xyz, cross)


def pose_trace(sim, episode, actions):
    import habitat_sim
    import quaternion
    from habitat_sim.utils.common import quat_from_coeffs

    start = habitat_sim.AgentState()
    start.position = np.asarray(episode["start_position"], dtype=np.float32)
    start.rotation = quat_from_coeffs(episode["start_rotation"])
    sim.initialize_agent(0, start)
    agent = sim.get_agent(0)
    positions, rotations = [], []
    for action in actions:
        state = agent.get_state()
        positions.append(state.position.copy())
        rotations.append(quaternion.as_float_array(state.rotation).copy())
        if action:
            agent.act(int(action))
    return np.asarray(positions), np.asarray(rotations)


def waypoints(positions, rotations):
    time = np.arange(len(positions))
    future = time[:, None] + HORIZONS
    valid = future < len(time)
    delta = positions[np.minimum(future, len(time) - 1)] - positions[:, None]
    inverse = rotations * np.array([1, -1, -1, -1])
    local = rotate(inverse[:, None, :], delta)[:, :, [0, 2]]
    norm = np.linalg.norm(local, axis=-1)
    bearing = np.arctan2(local[:, :, 0], -local[:, :, 1])
    angle_valid = valid & (norm >= 0.01)
    return (np.where(valid[..., None], local, 0), valid,
            np.where(angle_valid[..., None], np.stack((np.sin(bearing), np.cos(bearing)), axis=-1), 0),
            angle_valid)


def reference_progress(reference, positions, actions):
    # The original GT supplies the initial point and one point per forward action.
    # Counting the executed prefix keeps alignment chronological when routes loop.
    prefix_forward = np.r_[0, np.cumsum(actions[:-1] == 1)]
    if reference.shape != (1 + np.count_nonzero(actions == 1), 3) or not np.isfinite(reference).all():
        raise ValueError("Reference locations do not match the physical forward actions")
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(reference, axis=0), axis=1))]
    error = np.linalg.norm(reference[prefix_forward] - positions, axis=1)
    valid = (arc[-1] > 1e-6) & np.isfinite(error)
    progress = arc[prefix_forward] / max(arc[-1], 1e-6)
    return progress, valid, error


def spatial_labels(pathfinder, episode, positions, rotations, step_size):
    import habitat_sim

    goals = np.asarray([g["position"] for g in episode["goals"]], dtype=np.float32)
    path = habitat_sim.MultiGoalShortestPath()
    path.requested_ends = goals
    # Turns share the same geodesic query with the adjacent states.
    unique, inverse = np.unique(positions, axis=0, return_inverse=True)
    goal_distances = np.full(len(unique), np.nan)
    for index, point in enumerate(unique):
        path.requested_start = point
        if pathfinder.find_path(path) and np.isfinite(path.geodesic_distance):
            goal_distances[index] = path.geodesic_distance
    distances = goal_distances[inverse]

    bearings = np.deg2rad(ANGLES_DEG)
    local = np.stack((-np.sin(bearings), np.zeros(3), -np.cos(bearings)), axis=-1)
    direction = rotate(rotations[:, None], local[None, :])
    direction[:, :, 1] = 0
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    target = positions[:, None] + step_size * direction
    saved = np.full((len(positions), 2, 3), np.nan)
    for t, point in enumerate(positions):
        for d, end in enumerate(target[t]):
            for mode, step in enumerate((pathfinder.try_step_no_sliding, pathfinder.try_step)):
                reached = np.asarray(step(point, end.astype(np.float32)))
                if np.isfinite(reached).all():
                    saved[t, mode, d] = np.clip(np.dot(reached - point, direction[t, d]), 0, step_size)
    valid = np.isfinite(saved)
    blocked = valid & (saved < step_size - BLOCKED_DISTANCE_TOLERANCE)
    return distances, saved, valid, blocked


def create_sim(dataset, mesh):
    import habitat_sim

    profile = replay_geometry(dataset)
    config = habitat_sim.SimulatorConfiguration()
    config.scene_id = str(mesh)
    config.create_renderer = False
    config.load_semantic_mesh = False
    config.enable_physics = False
    config.allow_sliding = True
    config.random_seed = 42
    agent = habitat_sim.AgentConfiguration()
    agent.height = profile["agent_height"]
    agent.radius = profile["agent_radius"]
    agent.action_space = {
        action: habitat_sim.agent.ActionSpec(name, habitat_sim.agent.ActuationSpec(amount))
        for action, name, amount in (
            (1, "move_forward", profile["forward_step_m"]),
            (2, "turn_left", profile["turn_angle_degrees"]),
            (3, "turn_right", profile["turn_angle_degrees"]),
        )
    }
    return habitat_sim.Simulator(habitat_sim.Configuration(config, [agent]))


def collect_episode(sim, episode, gt, actions):
    actions = np.asarray(actions, dtype=np.int8)
    positions, rotations = pose_trace(sim, episode, actions)
    local, local_valid, angle, angle_valid = waypoints(positions, rotations)
    progress, progress_valid, error = reference_progress(np.asarray(gt["locations"]), positions, actions)
    distance, travel, travel_valid, blocked = spatial_labels(sim.pathfinder, episode, positions, rotations, 0.25)
    return dict(actions=actions, position=positions, rotation_wxyz=rotations.astype(np.float32),
                waypoint_xz_m=local.astype(np.float32), waypoint_valid=local_valid,
                waypoint_sin_cos=angle.astype(np.float32), bearing_valid=angle_valid,
                dtg_m=distance.astype(np.float32), dtg_valid=np.isfinite(distance),
                reference_progress=progress.astype(np.float32), progress_valid=progress_valid,
                ref_position_error_m=error.astype(np.float32),
                travel_m=travel.astype(np.float32), travel_valid=travel_valid, blocked=blocked)


def collect_scene(data, out, dataset, scene, rows, expected_mesh):
    destination = out / dataset / f"{Path(scene).stem}.npz"
    if destination.is_file():
        with np.load(destination) as saved:
            if saved["uids"].tolist() != [uid for uid, *_ in rows]:
                raise ValueError(f"Scene archive membership differs: {destination}")
        return destination
    with create_sim(dataset, (data / "scene_datasets" / scene).resolve()) as sim:
        if not sim.pathfinder.is_loaded:
            raise ValueError(f"NavMesh unavailable for {dataset} {scene}")
        with tempfile.TemporaryDirectory() as folder:
            saved = Path(folder) / "active.navmesh"
            if not sim.pathfinder.save_nav_mesh(str(saved)):
                raise ValueError(f"Cannot hash the active NavMesh for {dataset} {scene}")
            mesh_hash = sha256(saved)
        if expected_mesh and mesh_hash != expected_mesh["sha256"]:
            raise ValueError(f"Headless NavMesh differs from Stage 0 for {dataset}:{scene}")
        episodes = [collect_episode(sim, annotation, gt, actions) for _, _, annotation, gt, actions in rows]
    arrays = {name: np.concatenate([episode[name] for episode in episodes]) for name in episodes[0]}
    write_npz(destination, **arrays,
              uids=np.asarray([uid for uid, *_ in rows]), partitions=np.asarray([split for _, split, *_ in rows]),
              offsets=np.r_[0, np.cumsum([len(episode["actions"]) for episode in episodes])],
              mesh_hash=np.asarray(mesh_hash))
    return destination


def resolve_inputs(data, training, panel, index, limit, *, full_train=False):
    training_ids = read_json(training)
    frozen = read_json(training.with_name("manifest.json"))
    if len(training_ids) != 4096 or len(set(training_ids)) != 4096 or sha256(training) != frozen["train_list_sha256"]:
        raise ValueError("Training IDs differ from the frozen 4,096-episode manifest")
    panel_data = read_json(panel)
    train_scenes, dev_scenes = set(panel_data["train_scenes"]), set(panel_data["dev_scenes"])
    if not train_scenes or train_scenes & dev_scenes:
        raise ValueError("Development scenes overlap Stage 1 training")
    dev_ids = [f"{dataset}:train:{episode['episode_id']}"
               for dataset, cohort in panel_data["datasets"].items() for episode in cohort["episodes"]]
    if len(set(dev_ids)) != 400 or set(training_ids) & set(dev_ids):
        raise ValueError("Expected a disjoint held-out 200+200 panel")
    if sha256(index) != frozen["index_sha256"]:
        raise ValueError("Episode index differs from the frozen training manifest")
    partitions = {uid: partition for ids, partition in ((training_ids, "train"), (dev_ids, "dev")) for uid in ids}
    records = read_json(index)
    if full_train:
        training_ids = records["split"]["train"]
        if len(training_ids) != 28735 or len(set(training_ids)) != 28735 or set(training_ids) & set(dev_ids):
            raise ValueError("Full geometry labels require the frozen 28,735-episode train split")
        partitions = dict.fromkeys(training_ids, "train") | dict.fromkeys(dev_ids, "dev")
    selected = {}
    for row in records["episodes"]:
        uid = f"{row['dataset']}:{row['split']}:{row['episode_id']}"
        if uid in partitions:
            selected[uid] = (row["scene"], tuple(row["actions"]))
    if selected.keys() != partitions.keys():
        raise ValueError("Missing selected episode from the SFT index")
    if any(scene not in (train_scenes if partitions[uid] == "train" else dev_scenes)
           for uid, (scene, _) in selected.items()):
        raise ValueError("Scene assignments differ from the frozen train/development split")
    sources, jobs = {}, {}
    for dataset, (stem, *_geometry) in REPLAY_DATASETS.items():
        directory = data / "datasets" / dataset / "train"
        annotations_path, gt_path = directory / f"{stem}.json.gz", directory / f"{stem}_gt.json.gz"
        sources[dataset] = {path.name: sha256(path) for path in (annotations_path, gt_path)}
        if any(digest != records["sources"][dataset][str(directory.relative_to(data) / name)]
               for name, digest in sources[dataset].items()):
            raise ValueError(f"Official annotation or GT changed for {dataset}")
        wanted = sorted(uid for uid in selected if uid.startswith(f"{dataset}:"))
        if limit:
            wanted = [uid for split in ("train", "dev") for uid in
                      sorted((i for i in wanted if partitions[i] == split),
                             key=lambda u: (len(selected[u][1]), u), reverse=True)[:limit]]
        ids = {uid.rsplit(":", 1)[-1] for uid in wanted}
        annotations = {str(row["episode_id"]): row for row in read_json(annotations_path)["episodes"]
                       if str(row["episode_id"]) in ids}
        gt = {str(key): value for key, value in read_json(gt_path).items() if str(key) in ids}
        groups = defaultdict(list)
        for uid in wanted:
            eid = uid.rsplit(":", 1)[-1]
            scene, actions = selected[uid]
            if annotations[eid]["scene_id"] != scene or replay_actions(dataset, gt[eid]["actions"]) != actions:
                raise ValueError(f"Replay annotations and index differ at {uid}")
            groups[scene].append((uid, partitions[uid], annotations[eid], gt[eid], actions))
        jobs.update({(dataset, scene): episodes for scene, episodes in groups.items()})
    return jobs, sources


def pack(out, destinations):
    pieces, entries = defaultdict(list), []
    for (dataset, scene), path in sorted(destinations.items()):
        with np.load(path) as saved:
            uids, partitions = saved["uids"], saved["partitions"]
            offsets = saved["offsets"]
            offset = sum(len(part) for part in pieces["actions"])
            digest = str(saved["mesh_hash"])
            for uid, partition, start, end in zip(uids, partitions, offsets[:-1], offsets[1:]):
                entries.append(dict(uid=str(uid), partition=str(partition), dataset=dataset, scene=scene,
                                    start=int(offset + start), end=int(offset + end), navmesh_sha256=digest))
            for name in saved.files:
                if name not in {"uids", "partitions", "offsets", "mesh_hash"}:
                    pieces[name].append(saved[name])
    arrays = {name: np.concatenate(values) for name, values in pieces.items()}
    train = np.zeros(len(arrays["actions"]), dtype=bool)
    for entry in entries:
        train[entry["start"]:entry["end"]] = entry["partition"] == "train"
    scale = float(np.quantile(arrays["dtg_m"][train & arrays["dtg_valid"]], 0.95))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training DTG p95 must be finite and positive")
    arrays["dtg_normalized"] = np.where(arrays["dtg_valid"], arrays["dtg_m"] / scale, 0).astype(np.float32)
    write_npz(out / "labels.npz", **arrays)
    coverage = {}
    for partition, mask in (("train", train), ("dev", ~train)):
        coverage[partition] = dict(
            episodes=sum(e["partition"] == partition for e in entries), frames=int(mask.sum()),
            dtg_valid=int(arrays["dtg_valid"][mask].sum()),
            waypoint_valid=arrays["waypoint_valid"][mask].sum(0).tolist(),
            bearing_valid=arrays["bearing_valid"][mask].sum(0).tolist(),
            travel_valid=arrays["travel_valid"][mask].sum(0).tolist(),
            progress_valid=int(arrays["progress_valid"][mask].sum()),
            ref_position_p95_error_m=float(np.quantile(arrays["ref_position_error_m"][mask], .95)),
            ref_position_max_error_m=float(arrays["ref_position_error_m"][mask].max()),
        )
    atomic_json(out / "manifest.json", dict(episodes=entries, dtg_scale_m=scale,
                                           labels_sha256=sha256(out / "labels.npz"), coverage=coverage))
    print(json.dumps(coverage), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=RESULTS / "step1_geometry")
    parser.add_argument("--training", type=Path, default=RESULTS / "step1_preflight/train_4096.json")
    parser.add_argument("--panel", type=Path, default=RESULTS / "stage0/panel.json")
    parser.add_argument("--index", type=Path, default=RESULTS / "episodes_v2.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-per-dataset-partition", type=int, default=0)
    parser.add_argument("--full-train", action="store_true", help="Label the full frozen training split")
    args = parser.parse_args()
    if (args.workers < 1 or args.limit_per_dataset_partition < 0
            or (args.full_train and args.limit_per_dataset_partition)):
        parser.error("Expected positive worker count and nonnegative limit")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
    os.environ.setdefault("MAGNUM_LOG", "quiet")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs, sources = resolve_inputs(args.data_root, args.training, args.panel, args.index,
                                       args.limit_per_dataset_partition, full_train=args.full_train)
        active_meshes = read_json(args.panel.with_name("active_panel_navmeshes.json"))
        contract = dict(exporter_sha256=sha256(Path(__file__)), index_sha256=sha256(args.index),
                        train_sha256=sha256(args.training), panel_sha256=sha256(args.panel),
                        sources=sources, horizons=list(HORIZONS), directions_deg=list(ANGLES_DEG),
                        step_m=0.25, direction_order=["left", "center", "right"],
                        modes=["no_sliding", "sliding"], blocked_shortfall_m=BLOCKED_DISTANCE_TOLERANCE,
                        bearing_min_displacement_m=0.01, dtg_scale_rule="valid training frame p95 in meters",
                        waypoint_end="final observation before STOP", coordinates="camera +x right and -z forward",
                        progress_alignment="arc length at the expert forward action index in the executed prefix",
                        limit_per_dataset_partition=args.limit_per_dataset_partition,
                        **({"full_train": True} if args.full_train else {}))
        contract_path = args.out / "contract.json"
        if contract_path.exists() and read_json(contract_path) != contract:
            raise ValueError(f"Label inputs changed for {args.out}. Choose a new output directory.")
        atomic_json(contract_path, contract)
        for dataset in REPLAY_DATASETS:
            (args.out / "scenes" / dataset).mkdir(parents=True, exist_ok=True)
        destinations = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            queued = {
                pool.submit(collect_scene, args.data_root, args.out / "scenes", dataset, scene, rows,
                            active_meshes[dataset].get(scene)): (dataset, scene)
                for (dataset, scene), rows in jobs.items()
            }
            for future in as_completed(queued):
                key = queued[future]
                destinations[key] = future.result()
                print(f"{len(destinations)}/{len(jobs)} {key[0]} {key[1]} {len(jobs[key])} episodes", flush=True)
        pack(args.out, destinations)


if __name__ == "__main__":
    main()
