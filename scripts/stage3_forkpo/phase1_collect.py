"""Collect the Phase 1 policy trajectories with exact Habitat environment replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
from threading import Event
import time

import numpy as np

from branches import expert_action
from common import HABITAT_PYTHON, MAX_STEPS, OUT, ROOT, rank, worker_env
from design import rewind_point
from phase1_inputs import CONFIG, PHASE, frozen, save_json
from rollout import make_model, reference, replay_step
from qwen_vl.contracts import HABITAT_IDS
from qwen_vl.stage3.habitat import assert_native, environment, fork_step, frame_digest, recompute, rewind, sample_pose, snapshot

MOVE_ACTIONS = (1, 2, 3)
TURN_ACTIONS = (2, 3)


def first_wall_stall(main, window=8, max_disp=0.10):
    """Return the start step of the first >=window-step near-zero-displacement stall with FORWARD."""
    if not window or window < 2:
        return None
    actions = main["actions"]
    poses = main["poses"]
    n = len(actions)
    if n < window or len(poses) < n + 1:
        return None
    for s in range(0, n - window + 1):
        seg_actions = actions[s:s + window]
        if not any(a["executed_action"] == 1 for a in seg_actions):
            continue
        disp = sum(math.dist(poses[k]["position"], poses[k + 1]["position"]) for k in range(s, s + window))
        if disp < max_disp and actions[s].get("ranked"):
            return s
    return None


def choose_branch(arm, trigger, s_auto, main=None, *, stall_window=0, branch_only_on_failure=False):
    if branch_only_on_failure and s_auto:
        return None
    if trigger is not None and arm != "A":
        return trigger, {"B": "resampled", "C": "expert", "D": "dtg_top2", "E": "expert"}[arm]
    if arm in ("D", "E") and not s_auto:
        if arm == "E" and stall_window and main is not None:
            stall = first_wall_stall(main, window=stall_window)
            if stall is not None:
                return stall, "stall_turn"
        return 0, "step0"
    return None


def alternative(step):
    return next(action for action in step["ranked"] if action in MOVE_ACTIONS and action != step["sampled_action"])


def alternative_turn(step):
    return next(action for action in step["ranked"] if action in TURN_ACTIONS)


def reset(env, episode, model, uid, seed, loaded_version):
    env.current_episode = episode
    rgb = env.reset()["rgb"]
    response = model.call(operation="reset", uid=uid, instruction=episode.instruction.instruction_text.strip(),
                          seed=seed, policy_version=loaded_version)
    if response.get("policy_version") != loaded_version:
        raise ValueError(f"Unexpected policy loaded at {uid}")
    return rgb


class OnlineAnchors:
    """Remember the minimum preceding the first DTG rise, before its observation."""

    def __init__(self):
        self.step0 = self.best = None
        self.best_dtg = math.inf
        self.best_step = self.trigger = None

    def observe(self, env, model, uid, step, rgb, pose):
        if step == 0:
            model.call(operation="snapshot", uid=uid, name="step0")
            self.step0 = self.best = snapshot(env, rgb)
            self.best_dtg, self.best_step = pose["dtg"], step
        elif self.trigger is None:
            dtg = pose["dtg"]
            if dtg >= self.best_dtg + CONFIG["dtg_rise_m"]:
                self.trigger = self.best_step
            elif dtg < self.best_dtg:
                model.call(operation="snapshot", uid=uid, name="best_dtg")
                self.best = snapshot(env, rgb)
                self.best_dtg, self.best_step = dtg, step

    def select(self, step):
        if step == 0:
            return "step0", self.step0
        if step != self.trigger:
            raise ValueError("Branch does not refer to the causal DTG anchor")
        return "best_dtg", self.best


def rollout(env, model, uid, rgb, poses, gt, dataset, version, image_path, *, start=0, kind=None, first=None,
            anchors=None, expert_goal_radius=3.):
    from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower

    tick = time.perf_counter()
    expert = (ShortestPathFollower(env.sim, goal_radius=expert_goal_radius, return_one_hot=False, stop_on_error=False)
              if kind == "expert" else None)
    actions = []
    calls = 0
    physical = env.step if kind is None else lambda action: fork_step(env, action)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    with image_path.open("wb") as frames:
        for step in range(start, MAX_STEPS):
            if anchors is not None:
                anchors.observe(env, model, uid, step, rgb, poses[-1])
            index = step - start
            cap = step == MAX_STEPS - 1
            forced = False
            specified = None
            source = "policy"
            if expert is not None and index < 16:
                try:
                    calls += 1
                    specified = expert_action(expert, env)
                    if specified not in HABITAT_IDS:
                        raise ValueError(f"Invalid expert action {specified}")
                except Exception as exc:
                    raise RuntimeError(f"expert_error {uid} step={step}") from exc
                source = "expert"
            elif first is not None and step == start:
                specified, source = first, "replacement"
            if cap and specified not in (None, 0):
                specified, forced = 0, True
            np.save(frames, np.ascontiguousarray(rgb), allow_pickle=False)
            result = model.action(uid, step, rgb, action=specified, sample=specified is None,
                                  score=specified is None, cap=cap, policy_trace=True, batched=True)
            forced = forced or result["forced_stop"]
            sampled = result["sampled_action"]
            executed = result["action"]
            raw = normalized = probabilities = None
            if specified is None:
                raw = [result["log_probs"][str(action)] for action in HABITAT_IDS]
                max_log = max(raw)
                denominator = max_log + math.log(math.fsum(math.exp(value - max_log) for value in raw))
                normalized = [value - denominator for value in raw]
                probabilities = [result["probabilities"][str(action)] for action in HABITAT_IDS]
            actions.append(dict(
                step=step, action=executed, tokens=result["tokens"], sampled_action=sampled,
                executed_action=executed, action_source="forced_stop" if forced else source,
                behavior_log_prob=(normalized[HABITAT_IDS.index(sampled)]
                                   if sampled is not None and not forced else None),
                forced_stop=forced, policy_version=version,
                raw_sequence_log_probs=raw, normalized_action_log_probs=normalized,
                action_probabilities=probabilities,
                ranked=result.get("ranked"), retained_frames=result["retained_frames"],
                rgb_sha256=frame_digest(rgb), model_seconds=result["seconds"],
            ))
            rgb = physical(executed)["rgb"]
            poses.append(sample_pose(env, collision=env.sim.previous_step_collided))
            if env.episode_over:
                break
    last = actions[-1]
    if last["action"] != 0:
        raise RuntimeError(f"Habitat terminated without STOP at {uid}:{last['step']}")
    metrics = recompute(dataset, poses, True, last["forced_stop"], gt)
    if kind is None:
        assert_native(env, metrics, poses)
    source = last["action_source"]
    terminal = ("expert_direct_stop" if source == "expert" else
                "forced_stop_after_expert" if source == "forced_stop" and expert is not None else
                "forced_stop" if source == "forced_stop" else
                "policy_stop_after_expert" if expert is not None else "policy_stop")
    return dict(actions=actions, poses=poses, image_file=str(image_path), metrics=metrics,
                expert_calls=calls, expert_executed_steps=sum(a["action_source"] == "expert" for a in actions),
                terminal=terminal, seconds=time.perf_counter() - tick)


def collect(env, episode, model, row, rollout_id, arm, version, location, loaded_version=None, *, audit=False,
            stall_window=0, expert_goal_radius=3., branch_only_on_failure=False):
    seed = row["main_seeds"][rollout_id]
    uid = f"{row['uid']}/{rollout_id}"
    instruction = episode.instruction.instruction_text.strip()
    if instruction != row["instruction"].strip() or episode.scene_id.split("/")[-2] != row["scene"].split("/")[-2]:
        raise ValueError(f"Episode instruction or scene changed: {uid}")
    rgb = reset(env, episode, model, uid, seed, loaded_version)
    gt = reference(env, row["dataset"], row["episode_id"])
    anchors = OnlineAnchors()
    main = rollout(env, model, uid, rgb, [sample_pose(env)], gt, row["dataset"], version,
                   location / "main.npy", anchors=anchors)
    trigger = rewind_point(main)
    if trigger != anchors.trigger:
        raise RuntimeError(f"Online DTG trigger differs from recorded trajectory: {uid}")
    selection = choose_branch(arm, trigger, main["metrics"]["s_auto"], main,
                              stall_window=stall_window, branch_only_on_failure=branch_only_on_failure)
    branch = None
    if selection is not None:
        step, kind = selection
        start = time.perf_counter()
        branch_seed = rank(row["batch_id"], row["uid"], rollout_id, "branch", 0)
        evidence = None
        replayed_steps = 0
        if kind == "stall_turn":
            rgb = reset(env, episode, model, uid, seed, loaded_version)
            for k in range(step):
                rgb = replay_step(env, model, uid, k, rgb, main["actions"][k])
                if sample_pose(env, collision=env.sim.previous_step_collided) != main["poses"][k + 1]:
                    raise ValueError(f"Replayed stall pose changed: {uid}:{k}")
            model.call(operation="snapshot", uid=uid, name="stall_anchor")
            anchor = snapshot(env, rgb)
            restored = model.call(operation="rewind", uid=uid, name="stall_anchor", seed=branch_seed)
            rgb = rewind(env, anchor)
            restored_pose = sample_pose(env, collision=env.sim.previous_step_collided if step else False)
            if (restored["step"] != step or restored_pose != main["poses"][step]
                    or frame_digest(rgb) != main["actions"][step]["rgb_sha256"]):
                raise ValueError(f"Rewound stall anchor changed: {uid}:{step}")
            first = alternative_turn(main["actions"][step])
            replayed_steps = step
            replay_seconds = time.perf_counter() - start
        else:
            name, anchor = anchors.select(step)
            restored = model.call(operation="rewind", uid=uid, name=name, seed=branch_seed)
            rgb = rewind(env, anchor)
            restored_pose = sample_pose(env, collision=env.sim.previous_step_collided if step else False)
            if (restored["step"] != step or restored_pose != main["poses"][step]
                    or frame_digest(rgb) != main["actions"][step]["rgb_sha256"]):
                raise ValueError(f"Rewound anchor changed: {uid}:{step}")
            first = alternative(main["actions"][step]) if kind in ("dtg_top2", "step0") else None
            replay_seconds = time.perf_counter() - start
            if audit:
                online = model.call(operation="digest", uid=uid)["digest"]
                rgb = reset(env, episode, model, uid, seed, loaded_version)
                for k in range(step):
                    rgb = replay_step(env, model, uid, k, rgb, main["actions"][k])
                    if sample_pose(env, collision=env.sim.previous_step_collided) != main["poses"][k + 1]:
                        raise ValueError(f"Replayed pose changed: {uid}:{k}")
                model.call(operation="snapshot", uid=uid, name="oracle")
                model.call(operation="rewind", uid=uid, name="oracle", seed=branch_seed)
                replayed = model.call(operation="digest", uid=uid)["digest"]
                replayed_pose = sample_pose(env, collision=env.sim.previous_step_collided if step else False)
                rgb_sha256 = frame_digest(rgb)
                if replayed_pose != restored_pose or rgb_sha256 != anchor.rgb_sha256 or online != replayed:
                    raise RuntimeError(f"Online anchor differs from exact prefix replay: {uid}:{step}")
                evidence = dict(step=step, kind=kind, position_error_m=0., rgb_sha256=rgb_sha256,
                                model_state_max_error=0., model_digest=online)
        branch = rollout(env, model, uid, rgb, main["poses"][:step + 1], gt, row["dataset"], version,
                         location / "branch.npy", start=step, kind=kind, first=first,
                         expert_goal_radius=expert_goal_radius)
        branch.update(start=step, kind=kind, seed=branch_seed, replay_seconds=replay_seconds,
                      replayed_steps=replayed_steps, replacement=first)
        if evidence is not None:
            branch["anchor_equivalence"] = evidence
    return dict(row=row, rollout_id=rollout_id, main_seed=seed, arm=arm, version=version, main=main, branch=branch,
                trigger=trigger, collector_memory=model.call(operation="memory"))


def worker(jobfile):
    job = json.loads(jobfile.read_text())
    row = job["row"]
    model = make_model()
    try:
        policy = job.get("policy")
        loaded_version = None
        if policy is not None:
            loaded_version = model.call(operation="load_policy", path=policy, version=job["version"],
                                        rank=CONFIG["lora_rank"], alpha=CONFIG["lora_alpha"])["policy_version"]
            if loaded_version != job["version"]:
                raise RuntimeError("Behavior service loaded the wrong policy")
        with environment(ROOT, row["dataset"], [row["episode_id"]]) as (env, episodes):
            episode = episodes[row["episode_id"]]
            for rollout_id in job["rollout_ids"]:
                location = jobfile.parent / str(rollout_id)
                result = location / "rollout.json"
                if not result.is_file():
                    save_json(result, collect(env, episode, model, row, rollout_id, job["arm"], job["version"], location,
                                              loaded_version=loaded_version, audit=job.get("audit_anchors", False),
                                              stall_window=job.get("blindspot_stall_window", 0),
                                              expert_goal_radius=job.get("expert_goal_radius", 3.),
                                              branch_only_on_failure=job.get("branch_only_on_failure", False)))
                print(row["uid"], rollout_id, "finished", flush=True)
    finally:
        model.close()


def collection_tasks(rows):
    if len(rows) != 4 or sorted(row["dataset"] for row in rows) != ["r2r", "r2r", "rxr", "rxr"]:
        raise ValueError("Expected two instructions per dataset")
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["dataset"] != "rxr", i))
    return [(int((i + rollout_id) % 2), i, rollout_id) for i in order for rollout_id in range(4)]


def collect_batch(target, rows, arm, version, policy=None, *, stop=None, stall_window=0,
                  expert_goal_radius=3., branch_only_on_failure=False):
    jobs = []
    for gpu, i, rollout_id in collection_tasks(rows):
        location = target / str(i) / str(rollout_id)
        job = location / "job.json"
        spec = dict(row=rows[i], rollout_ids=[rollout_id], arm=arm, version=version,
                    collector=CONFIG["collector"])
        if stall_window:
            spec["blindspot_stall_window"] = stall_window
        if expert_goal_radius != 3.:
            spec["expert_goal_radius"] = expert_goal_radius
        if branch_only_on_failure:
            spec["branch_only_on_failure"] = True
        if policy is not None:
            spec["policy"] = str(policy)
        if job.exists() and json.loads(job.read_text()) != spec:
            raise ValueError(f"Existing collection job differs: {job}")
        if not job.exists():
            save_json(job, spec)
        if not (location / str(rollout_id) / "rollout.json").is_file():
            jobs.append((gpu, job))
    stop = stop if stop is not None else Event()
    workers_per_gpu = CONFIG["collection_workers_per_gpu"]

    def launch(entry):
        gpu, job = entry
        if stop.is_set():
            return
        with job.with_suffix(".log").open("ab") as log:
            process = subprocess.Popen([str(HABITAT_PYTHON), "-u", __file__, "--job", str(job)],
                                       cwd=ROOT, env=worker_env(gpu), stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                while process.poll() is None:
                    if stop.wait(.25):
                        return
                if process.returncode and not stop.is_set():
                    stop.set()
                    raise RuntimeError(f"Collection worker exited {process.returncode}: {job.with_suffix('.log')}")
            finally:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=10)
                    except ProcessLookupError:
                        process.wait()
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()

    with ThreadPoolExecutor(max_workers=workers_per_gpu) as gpu0, ThreadPoolExecutor(max_workers=workers_per_gpu) as gpu1:
        pools = (gpu0, gpu1)
        futures = [pools[gpu].submit(launch, (gpu, job)) for gpu, job in jobs]
        for future in futures:
            future.result()
    results = sorted(target.rglob("rollout.json"))
    if len(results) != 16:
        raise RuntimeError(f"Collection stopped with {len(results)} complete rollouts in {target}")
    return results


def first_batch(out):
    rows = json.loads((out / "manifest_32.json").read_text())["rows"][:4]
    target = out / "phase1a" / "batch_000000"
    collect_batch(target, rows, "E", "phase1a:0")
    save_json(out / "status.json", dict(status="collected", stage="phase1a", committed_updates=0,
                                       first_batch=str(target)))


def audit_experts(batch, dataset, evidence):
    """Recheck recorded expert actions with follower errors propagated."""
    from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower

    records = [json.loads(path.read_text()) for path in sorted(batch.rglob("rollout.json"))]
    records = [item for item in records if item["row"]["dataset"] == dataset and item["branch"]
               and item["branch"]["expert_calls"]]
    audit = []
    with environment(ROOT, dataset, {record["row"]["episode_id"] for record in records}) as (env, episodes):
        for record in records:
            row, main, branch = (record[name] for name in ("row", "main", "branch"))
            env.current_episode = episodes[row["episode_id"]]
            env.reset()
            for action in main["actions"][:branch["start"]]:
                env.step(action["executed_action"])
            expert = ShortestPathFollower(env.sim, goal_radius=3., return_one_hot=False, stop_on_error=False)
            for action in branch["actions"][:branch["expert_calls"]]:
                step = action["step"]
                if sample_pose(env, collision=env.sim.previous_step_collided) != branch["poses"][step]:
                    raise RuntimeError(f"Expert audit pose differs at {row['uid']}/{record['rollout_id']}:{step}")
                observed = expert_action(expert, env)
                cap = step == MAX_STEPS - 1 and observed != 0
                if (0 if cap else observed) != action["executed_action"]:
                    raise RuntimeError(f"Expert audit action differs at {row['uid']}/{record['rollout_id']}:{step}")
                fork_step(env, action["executed_action"])
            audit.append(dict(uid=row["uid"], rollout_id=record["rollout_id"], calls=branch["expert_calls"],
                              source=branch["terminal"]))
    save_json(evidence, dict(dataset=dataset, verified=audit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--audit-batch", type=Path)
    parser.add_argument("--dataset", choices=["r2r", "rxr"])
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.job:
        worker(args.job)
    elif args.audit_batch:
        audit_experts(args.audit_batch, args.dataset, args.evidence)
    else:
        with (OUT / ".pipeline.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            frozen(PHASE, "phase1a_before")
            save_json(PHASE / "status.json", dict(status="collecting", stage="phase1a", committed_updates=0))
            first_batch(PHASE)
