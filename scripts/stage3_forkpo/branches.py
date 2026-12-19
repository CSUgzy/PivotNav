"""Replay selected prefixes once and execute deduplicated branch suffixes."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from common import OUT, ROOT
from qwen_vl.eval.habitat_r2r import atomic_json
from qwen_vl.stage3.habitat import environment, fork_step, frame_digest, recompute, rewind, sample_pose, snapshot
from rollout import make_model, reference, replay_step, start
from scan import dispatch, record_path


PHASE = OUT / "phase0b"


def key_path(key):
    ident = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
    return PHASE / "branches" / f"{ident}.json"


def expert_action(expert, env):
    state = env.sim.get_agent_state()
    goals = [goal.position for goal in env.current_episode.goals]
    goal = min(goals, key=lambda g: env.sim.geodesic_distance(state.position, g))
    return int(expert.get_next_action(goal))


def execute(env, model, record, rgb, key, gt, expert):
    uid, first_step, first, mode, horizon, _, budget, seed = key
    poses = list(record["poses"][:first_step + 1])
    actions, expert_steps = [], 0
    forced = False
    if first == 0 and not horizon:
        # STOP at this pose changes termination only.
        return dict(metrics=recompute(record["dataset"], poses, True, False, gt),
                    actions=[], poses=[], steps=0, expert_steps=0, first_action=0, forced=False)
    for offset in range(budget):
        forced_action = first if offset == 0 else None
        if offset < horizon:
            forced_action = expert_action(expert, env) if offset else first
            expert_steps += 1
        replay_tokens = None
        if offset == 0 and not horizon and forced_action == record["actions"][first_step]["action"]:
            replay_tokens = record["actions"][first_step]["tokens"]
        cap = offset == budget - 1
        if cap and forced_action not in (None, 0):
            forced_action, replay_tokens, forced = 0, None, True
        response = model.action(uid, first_step + offset, rgb, action=forced_action, replay_tokens=replay_tokens,
                                sample=mode == "sample" and forced_action is None, cap=cap)
        forced = forced or response["forced_stop"]
        executed = response["action"]
        actions.append(executed)
        rgb = fork_step(env, executed)["rgb"]
        poses.append(sample_pose(env, collision=env.sim.previous_step_collided))
        if env.episode_over:
            break
    metrics = recompute(record["dataset"], poses, actions[-1] == 0, forced, gt)
    return dict(metrics=metrics, steps=len(actions), actions=actions, poses=poses[first_step + 1:],
                expert_steps=expert_steps, first_action=actions[0], forced=forced)


def run_episode(env, episode, model, row, keys):
    from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower

    record = json.loads(record_path(row).read_text())
    uid = record["uid"]
    gt = reference(env, record["dataset"], row["episode_id"])
    by_step = defaultdict(list)
    for key in keys:
        if not key_path(key).is_file():
            by_step[key[1]].append(key)
    if not by_step:
        return
    rgb = start(env, episode, model, uid)
    expert = ShortestPathFollower(env.sim, goal_radius=3., return_one_hot=False, stop_on_error=True)
    prefix_step = 0
    for step, group in sorted(by_step.items()):
        replay_steps = step - prefix_step
        while prefix_step < step:
            original = record["actions"][prefix_step]
            rgb = replay_step(env, model, uid, prefix_step, rgb, original, native=False)
            prefix_step += 1
        if frame_digest(rgb) != record["actions"][step]["rgb_sha256"]:
            raise AssertionError(f"Main branch-prefix RGB mismatch {uid}:{step}")
        live = [key for key in group if key[2] != 0 or key[4]]
        if live:
            model.call(operation="snapshot", uid=uid)
            anchor = snapshot(env, rgb)
        for number, key in enumerate(sorted(group, key=lambda value: json.dumps(value))):
            actual = key[:]
            if actual[2] is None:
                actual[2] = expert_action(expert, env)
            if actual[2] != 0 or actual[4]:
                model.call(operation="rewind", uid=uid, seed=key[7] if key[3] == "sample" else None)
                rgb = rewind(env, anchor)
            output = execute(env, model, record, rgb, actual, gt, expert)
            atomic_json(key_path(key), dict(key=actual, requested_key=key,
                                             prefix_replay_steps=replay_steps if number == 0 else 0, **output))
            if output["steps"]:
                model.call(operation="rewind", uid=uid)
                rgb = rewind(env, anchor)
        print(uid, "fork", step, "count", len(group), flush=True)


def worker(job):
    items = json.loads(Path(job).read_text())
    dataset = items[0]["row"]["dataset"]
    model = make_model()
    try:
        ids = [item["row"]["episode_id"] for item in items]
        with environment(ROOT, dataset, ids) as (env, episodes):
            for item in sorted(items, key=lambda value: value["row"]["scene"]):
                row = item["row"]
                run_episode(env, episodes[row["episode_id"]], model, row, item["keys"])
    finally:
        model.close()


def run_branches(rows, keys):
    (PHASE / "branches").mkdir(parents=True, exist_ok=True)
    by_uid = defaultdict(list)
    for key in sorted(set(tuple(key) for key in keys), key=repr):
        if not key_path(key).is_file():
            by_uid[key[0]].append(list(key))
    if not by_uid:
        return
    plans = []
    for gpu, ds in enumerate(("r2r", "rxr")):
        jobs = [dict(row=row, keys=by_uid[row["uid"]]) for row in rows
                if row["dataset"] == ds and row["uid"] in by_uid]
        slots = [[] for _ in range(min(4, len(jobs)))]
        totals = [0] * len(slots)
        for job in sorted(jobs, key=lambda item: -sum(k[6] for k in item["keys"])):
            index = min(range(len(totals)), key=totals.__getitem__)
            slots[index].append(job)
            totals[index] += sum(k[6] for k in job["keys"])
        plans.extend((gpu, slot) for slot in slots)
    dispatch(plans, entry=Path(__file__).resolve(), section="phase0b")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    worker(parser.parse_args().worker)
