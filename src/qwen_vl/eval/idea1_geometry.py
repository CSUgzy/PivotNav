"""R2R fork geometry and deterministic proposals from the held-out train scenes."""

import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def reverse_walk(actions):
    """Face back, undo the turns in reverse order, then restore the original heading."""
    inverse = {1: 1, 2: 3, 3: 2}
    return [2] * 12 + [inverse[action] for action in reversed(actions)] + [2] * 12


def heading(rotation):
    import quaternion

    forward = quaternion.rotate_vectors(rotation, np.array([0., 0., -1.]))
    return forward[[0, 2]]


def turn(vector, angle):
    radians = math.radians(angle)
    c, s = math.cos(radians), math.sin(radians)
    x, z = vector
    return np.array([c * x + s * z, -s * x + c * z])


def pose(sim):
    state = sim.get_agent_state()
    forward = heading(state.rotation)
    return dict(position=state.position.tolist(),
                yaw=math.degrees(math.atan2(forward[1], forward[0])))


def close_pose(a, b):
    position = math.dist(a["position"], b["position"])
    yaw = abs((a["yaw"] - b["yaw"] + 180) % 360 - 180)
    return position <= .5 and yaw <= 15


def perceived_direction(view, gate_spec):
    x, _, z = view["position"]
    gx, _, gz = gate_spec["center"]
    angle = (math.degrees(math.atan2(gz - z, gx - x)) - view["yaw"] + 180) % 360 - 180
    if angle <= -45:
        return "left"
    if angle >= 45:
        return "right"
    return "straight"


def approach_gate(view, gate_spec, budget):
    x, _, z = view["position"]
    gx, _, gz = gate_spec["center"]
    yaw = math.degrees(math.atan2(gz - z, gx - x))
    delta = (yaw - view["yaw"] + 180) % 360 - 180
    turns = round(delta / 15)
    if abs(turns) >= budget:
        return []
    return [3 if turns > 0 else 2] * abs(turns) + [1] * (budget - abs(turns))


def gate(origin, vector):
    center = np.asarray(origin, dtype=float).copy()
    center[[0, 2]] += .85 * vector
    return dict(center=center.tolist(), outward=vector.tolist(), half_width=.45)


def crossed_gate(before, after, gates):
    """Find the first outward gate crossing along one physical movement segment."""
    begin, end = map(np.asarray, (before, after))
    crossings = []
    for name, gate_spec in gates.items():
        center = np.asarray(gate_spec["center"])
        vector = np.asarray(gate_spec["outward"])
        a = (begin - center)[[0, 2]] @ vector
        b = (end - center)[[0, 2]] @ vector
        if not a < 0 <= b:
            continue
        fraction = -a / (b - a)
        hit = begin + fraction * (end - begin) - center
        lateral = abs(hit[[0, 2]] @ np.array([-vector[1], vector[0]]))
        if lateral <= gate_spec["half_width"] and abs(hit[1]) <= .5:
            crossings.append((fraction, name))
    return min(crossings)[1] if crossings else None


def delayed_segment(actions, start, crossing, delay, gates):
    end = start + crossing
    extra = actions[end:end + delay]
    if len(extra) != delay or any(row["action"] == 0 for row in extra):
        raise ValueError("insufficient_nonstop_actions")
    for row in extra:
        a, b = row["observation"]["position"], row["after"]["position"]
        if crossed_gate(b, a, {"tried": gates["tried"]}):
            raise ValueError("recrossed_tried_inward")
        if crossed_gate(a, b, {"correct": gates["correct"]}):
            raise ValueError("crossed_correct_before_alarm")
    return [row["action"] for row in actions[start:end + delay]]


def read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def ranked(seed, *key):
    return hashlib.sha256(json.dumps([seed, *key]).encode()).hexdigest()


def straight_walkable(pathfinder, start, direction, count):
    position = np.array(start, dtype=np.float32)
    delta = np.array([direction[0], 0, direction[1]], dtype=np.float32) * .25
    for _ in range(count):
        expected = position + delta
        position = pathfinder.try_step(position, expected)
        if np.linalg.norm(position - expected) > .06:
            return False
    return True


def witness_gate(origin, rotations, actions, locations):
    witness = []
    for action in actions[:9]:
        if action == 0:
            return None
        witness.append(action)
        if action == 1:
            reached = next(locations)
            delta = (np.asarray(reached) - origin)[[0, 2]]
            if np.linalg.norm(delta) >= .9:
                vector = delta / np.linalg.norm(delta)
                if vector @ turn(rotations, 15 * (witness.count(2) - witness.count(3))) < .85:
                    return None
                return gate(origin, vector), witness
    return None


def candidates(data, index_path, seed, *, all_forks=False, episode_ids=None):
    """Propose geometrically viable gates for blind RGB / route review."""
    import habitat_sim
    from habitat_sim.utils.common import quat_from_coeffs

    root = Path(data)
    annotations = read_gzip(root / "datasets/r2r/train/train.json.gz")["episodes"]
    official = {str(ep["episode_id"]): ep for ep in annotations}
    gt = read_gzip(root / "datasets/r2r/train/train_gt.json.gz")
    index = json.loads(Path(index_path).read_text())
    held = set(index["split"]["dev"])
    episodes = [row for row in index["episodes"] if f"r2r:train:{row['episode_id']}" in held]
    episodes.sort(key=lambda row: ranked(seed, row["scene"], row["episode_id"]))
    pathfinders, seen = {}, set()
    for row in episodes:
        uid = row["episode_id"]
        if episode_ids is not None and uid not in episode_ids:
            continue
        annotation = official[uid]
        scene = row["scene"]
        route = (scene, annotation["trajectory_id"])
        if route in seen:
            continue
        if scene not in pathfinders:
            pathfinder = habitat_sim.PathFinder()
            navmesh = (root / "scene_datasets" / scene).with_suffix(".navmesh")
            if not pathfinder.load_nav_mesh(str(navmesh)):
                raise ValueError(f"Could not load {navmesh}")
            pathfinders[scene] = pathfinder
        pathfinder = pathfinders[scene]
        source = gt[uid]
        actions, positions = source["actions"], source["locations"]
        forward = heading(quat_from_coeffs(annotation["start_rotation"]))
        moves = 0
        options = []
        for step, action in enumerate(actions):
            origin = np.asarray(positions[moves])
            outcome = (witness_gate(origin, forward, actions[step:], iter(positions[moves + 1:]))
                       if step >= 8 else None)
            if outcome:
                correct, witness = outcome
                for word, angle, turn_action in (("left", 90, 2), ("right", -90, 3), ("straight", 0, 1)):
                    wrong = turn(forward, angle)
                    if wrong @ np.asarray(correct["outward"]) > .5:
                        continue
                    length = "short" if int(ranked(seed, uid, step, word)[0], 16) < 8 else "long"
                    depth = 3 if length == "short" else 10
                    if not straight_walkable(pathfinder, origin, wrong, 4 + depth):
                        continue
                    outbound = [turn_action] * (abs(angle) // 15) + [1] * (4 + depth)
                    options.append(dict(
                        case_id=f"r2r-{uid}-{step}-{word}", episode_id=uid,
                        scene=scene, trajectory_id=annotation["trajectory_id"],
                        instruction=annotation["instruction"]["instruction_text"].strip(),
                        frame_dir=row["frame_dir"], anchor_frame=row["frames"][step],
                        prefix_actions=actions[:step], outbound_actions=outbound,
                        return_actions=reverse_walk(outbound), witness_actions=witness,
                        gates={"correct": correct, "tried": gate(origin, wrong)},
                        direction=word, wrong_action=turn_action, depth=length,
                    ))
            if action == 1:
                moves += 1
            elif action in (2, 3):
                forward = turn(forward, 15 if action == 2 else -15)
        if options:
            seen.add(route)
            if all_forks:
                yield from options
                continue
            for direction in ("left", "right", "straight"):
                if match := next((option for option in options if option["direction"] == direction), None):
                    yield match
