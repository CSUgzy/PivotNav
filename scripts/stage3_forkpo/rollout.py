"""Collect exact greedy rollouts and replay their executed histories."""

import time

import numpy as np

from common import MAX_STEPS, MODEL, MODEL_PYTHON, PILOT, ROOT, SEED
from qwen_vl.stage3.client import Stage3Process
from qwen_vl.stage3.habitat import assert_native, fork_step, frame_digest, recompute, sample_pose


def start(env, episode, model, uid):
    env.current_episode = episode
    obs = env.reset()
    model.reset(uid, episode.instruction.instruction_text.strip(), SEED)
    return obs["rgb"]


def reference(env, dataset, episode_id):
    if dataset == "rxr":
        return env.task.measurements.measures["ndtw"].gt_json[episode_id]["locations"]
    return None


def rollout(env, episode, model, row, *, scores):
    started = time.perf_counter()
    uid = row["uid"]
    rgb = start(env, episode, model, uid)
    gt = reference(env, row["dataset"], row["episode_id"])
    poses, actions = [sample_pose(env)], []
    previous = None
    for step in range(MAX_STEPS):
        action = model.action(uid, step, rgb, score=scores, cap=step == MAX_STEPS - 1)
        action["rgb_sha256"] = frame_digest(rgb)
        if scores:
            action["rgb_diff"] = (0. if previous is None else
                                  float(np.abs(rgb.astype(np.int16) - previous).mean() / 255.))
            previous = rgb.astype(np.int16)
        actions.append(action)
        rgb = env.step(action["action"])["rgb"]
        poses.append(sample_pose(env, collision=env.sim.previous_step_collided))
        if env.episode_over:
            break
    last = actions[-1]
    metrics = recompute(row["dataset"], poses, last["action"] == 0, last["forced_stop"], gt)
    assert_native(env, metrics, poses)
    reason = None
    if not metrics["s_auto"]:
        reason = f"OS{metrics['os']}_" + ("timeout" if last["forced_stop"] else "autonomous")
    return dict(row, actions=actions, poses=poses, metrics=metrics, failure_class=reason,
                seconds=time.perf_counter() - started, model_memory=model.call(operation="memory"))


def replay_step(env, model, uid, step, rgb, original, *, native=True):
    if frame_digest(rgb) != original["rgb_sha256"]:
        raise AssertionError(f"Prefix RGB changed at {uid} step {step}")
    replayed = model.action(uid, step, rgb, action=original["action"], replay_tokens=original["tokens"])
    if replayed["tokens"] != original["tokens"]:
        raise AssertionError(f"Prefix tokens changed at {uid} step {step}")
    physical_step = env.step if native else lambda action: fork_step(env, action)
    return physical_step(original["action"])["rgb"]


def replay_prefix(env, episode, model, record, count):
    uid = record["uid"]
    rgb = start(env, episode, model, uid)
    for step in range(count):
        rgb = replay_step(env, model, uid, step, rgb, record["actions"][step])
        pose = sample_pose(env, collision=env.sim.previous_step_collided)
        if pose != record["poses"][step + 1]:
            raise AssertionError(f"Prefix pose changed at {uid} step {step}")
    return rgb


def make_model():
    return Stage3Process(MODEL_PYTHON, PILOT, MODEL)
