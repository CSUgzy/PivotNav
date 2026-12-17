#!/usr/bin/env python3
"""Measure the frozen v4 RxR expert's recovery from recorded Pilot states."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import math
import multiprocessing
import os
from pathlib import Path

import numpy as np

import collect_s2_dagger as collect
import stage0
from qwen_vl.eval.habitat_r2r import atomic_json, goal_distance


HORIZONS = (8, 16, 32)
TYPES = {"turn_disagreement": 13, "blocked_forward": 1, "stalled_progress": 16}
REQUIRED_EPISODE = "28407"


def abnormal_segments(rows):
    signals = {kind: [] for kind in TYPES}
    for previous, current in zip(rows, rows[1:]):
        turn = previous["expert_action"]
        signals["turn_disagreement"].append(turn if turn in (2, 3) and previous["executed_action"] != turn else 0)
        signals["blocked_forward"].append(int(previous["executed_action"] == 1 and
                                               math.dist(previous["position"], current["position"]) < .10))
        signals["stalled_progress"].append(int(
            previous["dtg_m"] is not None and current["dtg_m"] is not None
            and min(previous["dtg_m"], current["dtg_m"]) >= 3.
            and current["reference_progress"] - previous["reference_progress"] < .01))
    for kind, values in signals.items():
        start = 0
        for value, group in groupby(values):
            length = sum(1 for _ in group)
            if value and length >= TYPES[kind]:
                yield kind, start, start + TYPES[kind], start + length
            start += length


def freeze_inputs(out, collection):
    contract_path = collection / "contract.json"
    contract = stage0.load(contract_path)
    if contract["route_expert_version"] != 4 or contract["renderer"] != "mesa":
        raise ValueError("Expected the original Pilot's v4 Mesa collection")
    expert_sha = stage0.sha256(collect.SCRIPT)
    if contract["collection_source_sha256"] != expert_sha:
        raise ValueError("Current collection source differs from the recorded Pilot")
    candidates = defaultdict(list)
    successful = 0
    for eid in contract["ids"]["rxr"]:
        path = collection / "rxr" / eid / "episode.json"
        if not path.is_file():
            continue
        record = stage0.load(path)
        successful += 1
        for kind, first, trigger, end in abnormal_segments(record["actions"]):
            candidates[kind].append(dict(episode_id=eid, source_scene=record["source_scene"],
                                         first_step=first, branch_step=trigger, end_step=end))
    selected = {}
    for kind, cases in candidates.items():
        ranked = sorted(cases, key=lambda case: (
            case["episode_id"] != REQUIRED_EPISODE,
            collect.seeded_rank(f"{kind}:{case['episode_id']}", contract["seed"]),
            case["branch_step"],
        ))
        if len(ranked) > 50:
            unique, remaining = {}, []
            for case in ranked:
                eid = case["episode_id"]
                if eid in unique:
                    remaining.append(case)
                else:
                    unique[eid] = case
            ranked = [*unique.values(), *remaining][:50]
        selected[kind] = ranked
    if any(not any(case["episode_id"] == REQUIRED_EPISODE for case in selected.get(kind, [])) for kind in TYPES):
        raise ValueError(f"Expected {REQUIRED_EPISODE} to qualify for all three replay groups")
    manifest = dict(collection=str(collection), collection_contract_sha256=stage0.sha256(contract_path),
                    expert_source_sha256=expert_sha, candidate_counts={k: len(v) for k, v in candidates.items()},
                    valid_rxr_episodes=successful, cases=selected)
    stage0.freeze(out / "manifest.json", manifest)
    return manifest


def state(env, expert):
    position = env.sim.get_agent_state().position
    dtg = goal_distance(env)
    action, _, progress = expert.action(position, dtg)
    return dict(action=action, position=position.tolist(), dtg_m=dtg, progress=progress,
                audit=dict(expert.audit))


def replay(env, episode, reference, record, branch):
    expert = collect.RxRRouteExpertV4(env, reference, [goal.position for goal in episode.goals])
    env.current_episode = episode
    env.reset()
    max_error = 0.
    for expected in record["actions"][:branch + 1]:
        observed = state(env, expert)
        error = math.dist(observed["position"], expected["position"])
        max_error = max(max_error, error)
        if (error > 1e-4 or not np.isclose(observed["dtg_m"], expected["dtg_m"], rtol=0, atol=1e-4)
                or observed["action"] != expected["expert_action"]
                or not np.isclose(observed["progress"], expected["reference_progress"], rtol=0, atol=1e-5)):
            raise ValueError(f"Pilot prefix differs at episode {episode.episode_id} step {expected['step']}: "
                             f"pose error {error}, expected expert {expected['expert_action']} "
                             f"and observed {observed['action']}")
        if expected["step"] < branch:
            env.step(expected["executed_action"])

    trace, first_forward, consecutive_forward = [], None, 0
    error = None
    for i in range(1, HORIZONS[-1] + 1):
        action = observed["action"]
        env.step(action)
        position = env.sim.get_agent_state().position
        motion = math.dist(observed["position"], position)
        consecutive_forward = consecutive_forward + 1 if action == 1 and motion >= .15 else 0
        if consecutive_forward == 2 and first_forward is None:
            first_forward = i
        trace.append(observed | dict(takeover_step=i, displacement_m=motion, post_position=position.tolist(),
                                     post_dtg_m=goal_distance(env), post_progress=observed["progress"]))
        if action == 0 or env.episode_over:
            break
        try:
            observed = state(env, expert)
        except collect.ExpertRouteUnavailable as exc:
            if i < HORIZONS[-1]:
                error = dict(after_step=i, message=str(exc), audit=dict(expert.audit))
            break
        trace[-1]["post_progress"] = observed["progress"]
    terminal = bool(trace and trace[-1]["action"] == 0 and trace[-1]["post_dtg_m"] is not None
                    and trace[-1]["post_dtg_m"] < 3.)
    return dict(episode_id=record["episode_id"], branch_step=branch, max_prefix_position_error_m=max_error,
                recovered_forward_step=first_forward, terminal_stop_step=len(trace) if terminal else None,
                error=error, trace=trace)


def replay_worker(out, collection, cases):
    stem, config, *_ = collect.REPLAY_DATASETS["rxr"]
    refs = stage0.load(stage0.DATA / f"datasets/rxr/train/{stem}_gt.json.gz")
    ordered = sorted(cases, key=lambda case: (case["source_scene"], case["episode_id"], case["branch_step"]))
    with collect.habitat_env("rxr", config, {case["episode_id"] for case in ordered}, "train") as (env, episodes, _):
        # Allow a complete 32-step continuation even for prefixes near the original cap.
        env._max_episode_steps += HORIZONS[-1]
        for eid, group in groupby(ordered, key=lambda case: case["episode_id"]):
            record = stage0.load(collection / "rxr" / eid / "episode.json")
            for case in group:
                branch = case["branch_step"]
                result = replay(env, episodes[eid], refs[eid]["locations"], record, branch)
                atomic_json(out / "traces" / f"{eid}_{branch:03d}.json", result)
                print(f"RxR {eid} step {branch}: recovered={result['recovered_forward_step']} "
                      f"stop={result['terminal_stop_step']} error={result['error']}", flush=True)


def quantiles(values):
    if not values:
        return dict(p50=None, p90=None, max=None)
    return dict(p50=float(np.median(values)), p90=float(np.quantile(values, .90)), max=max(values))


def measure(result, horizon):
    trace = result["trace"][:horizon]
    actions = [step["action"] for step in trace]
    turn_runs = [sum(1 for _ in run) for action, run in groupby(actions) if action in (2, 3)]
    alternation = longest_alternation = 0
    previous = None
    for action in actions:
        alternation = alternation + 1 if action in (2, 3) and previous in (2, 3) and action != previous else int(action in (2, 3))
        longest_alternation = max(longest_alternation, alternation)
        previous = action
    blocked = max((sum(1 for _ in run) for active, run in groupby(
        step["action"] == 1 and step["displacement_m"] < .10 for step in trace) if active), default=0)
    forward = result["recovered_forward_step"]
    terminal = result["terminal_stop_step"]
    no_solution = bool(result["error"] and result["error"]["after_step"] < horizon)
    return dict(recovered=forward is not None and forward <= horizon,
                stopped_at_goal=terminal is not None and terminal <= horizon,
                max_same_turn_run=max(turn_runs, default=0), max_alternating_turn_run=longest_alternation,
                max_blocked_forward_run=blocked, expert_error=no_solution,
                dtg_delta_m=trace[-1]["post_dtg_m"] - trace[0]["dtg_m"],
                progress_delta=trace[-1]["post_progress"] - trace[0]["progress"],
                initial_local_residual_m=trace[0]["audit"]["local_residual_m"],
                final_local_residual_m=trace[-1]["audit"]["local_residual_m"])


def summarize(results):
    by_horizon = {}
    for horizon in HORIZONS:
        metrics = [measure(row, horizon) for row in results]
        counts = Counter()
        for row in metrics:
            counts.update({key: row[key] for key in ("recovered", "stopped_at_goal", "expert_error")})
            counts.update(full_rotations=row["max_same_turn_run"] >= 24,
                          alternating_turn_runs=row["max_alternating_turn_run"] >= 8,
                          blocked_forward_runs=row["max_blocked_forward_run"] >= 8)
        by_horizon[str(horizon)] = dict(
            cases=len(metrics), forward_recovery_rate=counts["recovered"] / len(metrics),
            **counts, steps_to_forward_recovery=quantiles(
                [row["recovered_forward_step"] for row, metric in zip(results, metrics) if metric["recovered"]]),
            **{key: quantiles([row[key] for row in metrics])
               for key in ("max_same_turn_run", "max_alternating_turn_run", "max_blocked_forward_run",
                           "dtg_delta_m", "progress_delta", "initial_local_residual_m", "final_local_residual_m")})
    return by_horizon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = args.out.resolve()
    collection = stage0.ROOT / "results/s2_dagger/pilot/collection"
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(exist_ok=True)
    os.environ.update(collect.worker_environment("", 2))
    with collect.collection_lock(out / ".lock"):
        manifest = freeze_inputs(out, collection)
        by_type = manifest["cases"]
        cases = {(case["episode_id"], case["branch_step"]): case for rows in by_type.values() for case in rows}
        print(f"Replaying {len(cases)} distinct states, by category "
              f"{ {kind: len(rows) for kind, rows in by_type.items()} }", flush=True)
        batches = [[] for _ in range(args.workers)]
        by_scene = defaultdict(list)
        for (eid, branch), case in cases.items():
            if not (out / "traces" / f"{eid}_{branch:03d}.json").is_file():
                by_scene[case["source_scene"]].append(case)
        loads = [0] * args.workers
        for group in sorted(by_scene.values(), key=lambda g: -sum(case["branch_step"] + 32 for case in g)):
            worker = min(range(args.workers), key=loads.__getitem__)
            batches[worker].extend(group)
            loads[worker] += sum(case["branch_step"] + 32 for case in group)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(replay_worker, out, collection, batch) for batch in batches if batch]
            for future in futures:
                future.result()
        traces = {(eid, branch): stage0.load(out / "traces" / f"{eid}_{branch:03d}.json") for eid, branch in cases}
        aggregate = summarize(list(traces.values()))
        groups = {kind: summarize([traces[(case["episode_id"], case["branch_step"])] for case in rows])
                  for kind, rows in by_type.items()}
        problems = []
        for (eid, branch), row in traces.items():
            stats = measure(row, 32)
            if (stats["expert_error"] or stats["max_same_turn_run"] >= 24
                    or stats["max_alternating_turn_run"] >= 8 or stats["max_blocked_forward_run"] >= 8):
                problems.append(dict(episode_id=eid, branch_step=branch, **stats))
        recovery = aggregate["16"]["forward_recovery_rate"]
        status = "go" if recovery >= .90 and not problems else "pause"
        focus = [{"branch_step": branch, "metrics_16": measure(row, 16),
                  "recovered_forward_step": row["recovered_forward_step"],
                  "terminal_stop_step": row["terminal_stop_step"]}
                 for (eid, branch), row in traces.items() if eid == REQUIRED_EPISODE]
        report = dict(status=status, threshold_16=.90, aggregate=aggregate, by_type=groups, expert_problems=problems,
                      episode_28407=focus, prefix_position_error_m=max(r["max_prefix_position_error_m"] for r in traces.values()),
                      manifest_sha256=stage0.sha256(out / "manifest.json"))
        atomic_json(out / "summary.json", report)
        print(f"P0 {status}: 16-step forward recovery {recovery:.2%}, {len(problems)} flagged states", flush=True)


if __name__ == "__main__":
    main()
