#!/usr/bin/env python3
"""Run the RxR terminal and sparse waypoint regressions in Habitat."""

import os
from pathlib import Path

import numpy as np

import collect_s2_dagger as collect
import stage0
from paper_aligned_dagger import PaperRouteExpert
from qwen_vl.eval.habitat_r2r import goal_distance


def regress(output):
    output.mkdir(parents=True, exist_ok=True)
    pilot = stage0.ROOT / "results/s2_dagger/pilot/collection/rxr"
    prior = stage0.ROOT / "results/s2_dagger/pilot_event_trigger/regression"
    prefix = {"43133": stage0.load(pilot / "43133/episode.json")["actions"][:103], "45630": [], "11450": []}
    annotation, ground_truth = collect.paper_reference_paths("rxr")
    sparse = {str(r["episode_id"]): r["reference_path"] for r in stage0.load(annotation)["episodes"]
              if str(r["episode_id"]) in prefix}
    dense = stage0.load(ground_truth)
    os.environ.update(collect.worker_environment("", 1))
    checks = {}
    with collect.habitat_env("rxr", collect.REPLAY_DATASETS["rxr"][1], list(prefix), "train") as (env, episodes, _):
        for uid, rows in prefix.items():
            episode = episodes[uid]
            reference = dense[uid]["locations"]
            goals = [goal.position for goal in episode.goals]
            checks[uid] = {}
            for version in ("paper",) if uid == "11450" else ("v4", "paper"):
                expert_type = collect.RouteExpertV3 if version == "paper" else collect.RxRRouteExpertV4
                expert = expert_type(env, reference, goals)
                if version == "paper":
                    expert = PaperRouteExpert(env, "rxr", sparse[uid], expert, collect.ExpertRouteUnavailable)
                env.current_episode = episode
                env.reset()
                if uid == "11450":
                    failure_path = (stage0.ROOT / "results/s2_dagger/paper_aligned_pilot/collection/parts/smoke"
                                    / "rxr/11450/expert_failure.json")
                    failed = stage0.load(failure_path)["audit"]
                    expert.waypoint = failed["waypoint_index"]
                    expert.dense.distance_along = failed["matched_arc_m"]
                    target = expert.sparse[expert.waypoint]
                    position = env.sim.pathfinder.snap_point(target)
                    rotation = env.sim.get_agent_state().rotation
                    assert env.sim.set_agent_state(position, [rotation.x, rotation.y, rotation.z, rotation.w])
                    assert expert.follower.get_next_action(target) == 0
                    assert expert.waypoint_arcs[expert.waypoint] - expert.dense.distance_along > 12.
                trace, error = [], None
                for step in range(len(rows) + 500):
                    position = env.sim.get_agent_state().position
                    dtg = goal_distance(env)
                    if uid == "11450" and not step:
                        dtg = min(float(env.sim.geodesic_distance(position, goal)) for goal in goals)
                    try:
                        action, _, progress = expert.action(position, dtg)
                    except collect.ExpertRouteUnavailable as exc:
                        error = str(exc)
                        trace.append(dict(step=step, dtg=dtg, position=position.tolist(), audit=expert.audit))
                        break
                    if step < len(rows):
                        np.testing.assert_allclose(position, rows[step]["position"], rtol=0., atol=1e-4)
                        action = rows[step]["executed_action"]
                    trace.append(dict(step=step, action=action, dtg=dtg, progress=progress,
                                      position=position.tolist(), audit=expert.audit))
                    env.step(action)
                    if env.episode_over or action == 0:
                        break
                stopped = trace[-1].get("action") == 0
                if version == "v4":
                    historical = (stage0.load(prior / "43133.json") if uid == "43133"
                                  else stage0.load(prior / "45630/episode.json"))
                    expected = (historical["branch_step"] + historical["terminal_stop_step"] - 1
                                if uid == "43133" else len(historical["actions"]) - 1)
                    passed = (stopped and trace[-1]["audit"]["source"] == "terminal_follower_stop"
                              and trace[-1]["step"] in (expected - 1, expected)
                              and trace[-1]["dtg"] <= .35)
                else:
                    passed = stopped and trace[-1]["dtg"] <= .35
                    if uid == "11450":
                        first = trace[0]["audit"]
                        passed = (passed and first["waypoint_index"] > failed["waypoint_index"]
                                  and first["matched_arc_m"] >= failed["waypoint_arc_m"])
                checks[uid][version] = dict(passed=passed, error=error, steps=len(trace), final=trace[-1])
                stage0.freeze(output / f"{uid}_{version}.json", trace)
                print(uid, version, checks[uid][version], flush=True)
    passed = all(item["passed"] for case in checks.values() for item in case.values())
    source = collect.SCRIPT.with_name("paper_aligned_dagger.py")
    stage0.freeze(output / "summary.json", dict(status="passed" if passed else "pause", cases=checks,
                                                paper_source_sha256=stage0.sha256(source)))
    return passed


if __name__ == "__main__":
    import sys
    raise SystemExit(0 if regress(Path(sys.argv[1])) else 1)
