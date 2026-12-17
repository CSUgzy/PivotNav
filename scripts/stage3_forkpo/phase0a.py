"""Check real prefix replay, rewind and branch order on the local H200s."""

import argparse
import json
from pathlib import Path
import statistics
import time

from common import OUT, ROOT, verify_frozen
from qwen_vl.contracts import ACTIONS, HABITAT_IDS
from qwen_vl.eval.habitat_r2r import atomic_json
from qwen_vl.stage3.habitat import assert_native, environment, fork_step, frame_digest, recompute, rewind, sample_pose, snapshot
from rollout import make_model, reference, replay_prefix
from scan import dispatch, jobs_for, record_path, run_scan


PHASE = OUT / "phase0a"


def branch(env, model, record, step, rgb, candidate, *, native, horizon=12):
    uid = record["uid"]
    gt = reference(env, record["dataset"], record["episode_id"])
    poses = list(record["poses"][:step + 1])
    history = []
    for offset in range(horizon):
        action = candidate if offset == 0 else 0 if offset == horizon - 1 else None
        result = model.action(uid, step + offset, rgb, action=action, score=offset == 0)
        history.append({key: value for key, value in result.items() if not key.endswith("seconds")})
        if native:
            obs = env.step(result["action"])
        else:
            obs = fork_step(env, result["action"])
        rgb = obs["rgb"]
        poses.append(sample_pose(env, collision=env.sim.previous_step_collided))
        if env.episode_over:
            break
    metrics = recompute(record["dataset"], poses, history[-1]["action"] == 0, False, gt)
    if native:
        assert_native(env, metrics, poses)
    return dict(history=history, poses=poses, metrics=metrics, digest=model.call(operation="digest", uid=uid))


def verify_case(env, episode, model, record):
    uid = record["uid"]
    # Use a committed group boundary after frame promotion where available.
    step = min(40, len(record["actions"]) - 1)
    horizon = min(12, 500 - step)
    rgb = replay_prefix(env, episode, model, record, step)
    if frame_digest(rgb) != record["actions"][step]["rgb_sha256"]:
        raise AssertionError(f"Replay differs from original RGB at the branch boundary: {uid}")
    exact = model.call(operation="reference_scores", uid=uid, step=step, **model.frame(rgb))
    save = model.call(operation="snapshot", uid=uid)
    anchor = snapshot(env, rgb)
    digest = model.call(operation="digest", uid=uid)
    original = record["actions"][step]["action"]
    legal = [a for a in (1, 2, 3) if a != original]
    timings = []
    first = {}
    for candidate in [*legal[:2], *reversed(legal[:2])]:
        if candidate in first or len(first):
            receipt = model.call(operation="rewind", uid=uid)
            timings.append(receipt["seconds"])
            if receipt["step"] != step or model.call(operation="digest", uid=uid) != digest:
                raise AssertionError(f"Model rollback differs at {uid}")
            rgb = rewind(env, anchor)
        current = branch(env, model, record, step, rgb, candidate, native=False, horizon=horizon)
        if candidate in first and current != first[candidate]:
            raise AssertionError(f"Reversed branch order changed {uid}, action {candidate}")
        first[candidate] = current
    for candidate, expected in first.items():
        rgb = replay_prefix(env, episode, model, record, step)
        if model.call(operation="digest", uid=uid) != digest:
            raise AssertionError(f"Full prefix replay differs from rewind at {uid}")
        native = branch(env, model, record, step, rgb, candidate, native=True, horizon=horizon)
        if native != expected:
            raise AssertionError(f"Native branch replay differs at {uid}, action {candidate}")

    # Instant STOP consumes no simulator step in the diagnostic. Its terminal
    # metrics must still agree with an actual Habitat STOP at the same pose.
    replay_prefix(env, episode, model, record, step)
    prefix = record["poses"][:step + 1]
    gt = reference(env, record["dataset"], record["episode_id"])
    stop_now = recompute(record["dataset"], prefix, True, False, gt)
    env.step(0)
    assert_native(env, stop_now, prefix)

    first_action = next(iter(first.values()))["history"][0]
    for name, action in zip(ACTIONS, HABITAT_IDS):
        if first_action["log_probs"][str(action)] != exact["log_probs"][name]:
            raise AssertionError(f"Canonical sequence log probability differs for {uid} {name}")
    if (first_action["ranked"] != sorted(HABITAT_IDS, key=lambda a: -first_action["log_probs"][str(a)])
            or len(first_action["gdn"]) != 8):
        raise AssertionError(f"Sequence ranking or drift layers differ for {uid}")

    rgb = replay_prefix(env, episode, model, record, step)
    model.call(operation="snapshot", uid=uid)
    samples = []
    for _ in range(2):
        model.call(operation="rewind", uid=uid, seed=429)
        sample = model.action(uid, step, rgb, sample=True)
        samples.append((sample["tokens"], model.call(operation="digest", uid=uid)))
    if samples[0] != samples[1]:
        raise AssertionError(f"Explicit seed did not reproduce the same sample at {uid}")
    return dict(uid=uid, passed=True, anchor_step=step, branch_horizon=horizon, candidates=list(first),
                snapshot_seconds=save["seconds"], restore_seconds=timings,
                metrics={str(key): value["metrics"] for key, value in first.items()},
                instant_stop_native_exact=True, deterministic_sample_rewind=True,
                memory=model.call(operation="memory"), digest=digest)


def pressure(env, episode, model, row):
    from rollout import start

    uid = row["uid"]
    rgb = start(env, episode, model, uid)
    scored, unscored, saves, restores = [], [], [], []
    ready = PHASE / "pressure_ready"
    ready.mkdir(exist_ok=True)
    (ready / f"{uid}.ok").touch()
    deadline = time.monotonic() + 600
    while len(list(ready.glob("*.ok"))) < 8:
        if time.monotonic() >= deadline:
            raise TimeoutError("Concurrent pressure workers did not all initialize")
        time.sleep(.2)
    for step in range(500):
        if step in (64, 256, 480):
            saves.append(model.call(operation="snapshot", uid=uid)["seconds"])
            restores.append(model.call(operation="rewind", uid=uid)["seconds"])
        action = model.action(uid, step, rgb, action=2 if step < 499 else 0, score=step % 2 == 0)
        (scored if step % 2 == 0 else unscored).append(action)
        rgb = env.step(action["action"])["rgb"]
    return dict(uid=uid, steps=500, snapshot_seconds=saves, restore_seconds=restores,
                scoring_seconds=statistics.mean(row["scoring_seconds"] for row in scored),
                scored_seconds=statistics.mean(row["seconds"] for row in scored),
                unscored_seconds=statistics.mean(row["seconds"] for row in unscored),
                memory=model.call(operation="memory"), capacity=model.runtime["capacity_bytes"])


def worker(job):
    rows = json.loads(Path(job).read_text())
    model = make_model()
    try:
        dataset = rows[0]["dataset"]
        with environment(ROOT, dataset, [row["episode_id"] for row in rows]) as (env, episodes):
            if rows[0].get("pressure"):
                row = rows[0]
                result = pressure(env, episodes[row["episode_id"]], model, row)
                atomic_json(PHASE / "pressure" / f"{row['uid']}.json", result)
            else:
                for row in rows:
                    path = PHASE / "cases" / f"{row['uid']}.json"
                    if not path.is_file():
                        record = json.loads(record_path(row).read_text())
                        result = verify_case(env, episodes[row["episode_id"]], model, record)
                        atomic_json(path, result)
                        print(result["uid"], result["passed"], flush=True)
    finally:
        model.close()


def stage():
    fingerprints = verify_frozen()
    cohort = run_scan(10)
    plans, pressure_plans = [], []
    for gpu, group in enumerate(cohort.values()):
        failures = group["failures"]
        plans.extend((gpu, part) for part in jobs_for(failures))
        pressure_plans.extend((gpu, [dict(row, pressure=True)]) for row in failures[:4])
    for name in ("cases", "pressure"):
        (PHASE / name).mkdir(parents=True, exist_ok=True)
    try:
        dispatch(plans, entry=Path(__file__).resolve(), section="phase0a")
        if len(list((PHASE / "pressure").glob("*.json"))) != 8:
            dispatch(pressure_plans, entry=Path(__file__).resolve(), section="phase0a")
    except Exception as exc:
        atomic_json(PHASE / "summary.json", dict(status="pause", error=str(exc), stage2_fingerprints=fingerprints))
        raise
    cases = [json.loads(path.read_text()) for path in sorted((PHASE / "cases").glob("*.json"))]
    bench = [json.loads(path.read_text()) for path in sorted((PHASE / "pressure").glob("*.json"))]
    capacity = min(row["capacity"] for row in bench)
    gpu_reserved = {
        ds: sum(row["memory"]["reserved"] for row in bench if row["uid"].startswith(f"{ds}:"))
        for ds in cohort
    }
    checks = dict(twenty_exact_cases=len(cases) == 20 and all(row["passed"] for row in cases),
                  eight_concurrent_500_step_workers=len(bench) == 8 and all(row["steps"] == 500 for row in bench),
                  device_capacity=all(peak < capacity for peak in gpu_reserved.values()),
                  stage2_frozen=fingerprints == verify_frozen())
    scan_rows = [json.loads(record_path(row).read_text())
                 for data in cohort.values() for row in data["failures"] + data["successes"]]
    scan_worker_seconds = sum(row["seconds"] for row in scan_rows)
    pooled_greedy_steps_per_second = 8 / statistics.mean(row["unscored_seconds"] for row in bench)
    summary = dict(status="go" if all(checks.values()) else "pause", checks=checks, stage2_fingerprints=fingerprints,
                   snapshot_strategy="two_pass_one_live_anchor_per_worker", episodes=cases,
                   pressure=bench, summed_worker_peak_reserved_bytes=gpu_reserved,
                   snapshot_seconds_mean=statistics.mean(t for row in bench for t in row["snapshot_seconds"]),
                   four_action_score_seconds_mean=statistics.mean(row["scoring_seconds"] for row in bench),
                   phase0b_projection=dict(scan_worker_hours=scan_worker_seconds * 5 / 3600,
                                           scan_wall_hours_at_8_workers=scan_worker_seconds * 5 / 28800,
                                           greedy_steps_per_second_model_only=pooled_greedy_steps_per_second))
    atomic_json(PHASE / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        stage()
