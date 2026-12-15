#!/usr/bin/env python3
"""Replay recorded Habitat actions and relabel their poses with two expert versions."""

import argparse
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

import collect_s2_dagger as collect
import stage0
from qwen_vl.eval.habitat_r2r import atomic_json, goal_distance


def replay(env, episode, reference, recorded):
    goals = [goal.position for goal in episode.goals]
    experts = [collect.expert_class(recorded["dataset"], version)(env, reference, goals) for version in (3, 4)]
    env.current_episode = episode
    env.reset()
    rows = []
    for expected in recorded["actions"]:
        pose = env.sim.get_agent_state()
        dtg = goal_distance(env)
        np.testing.assert_allclose(pose.position, expected["position"], rtol=0., atol=1e-4)
        if dtg is not None and expected["dtg_m"] is not None:
            np.testing.assert_allclose(dtg, expected["dtg_m"], rtol=0., atol=1e-4)
        variants = []
        for expert in experts:
            try:
                action, _, _ = expert.action(pose.position, dtg)
                error = None
            except collect.ExpertRouteUnavailable as exc:
                action, error = None, str(exc)
            variants.append(dict(action=action, cursor_arc_m=expert.distance_along, error=error, **expert.audit))
        old, new = variants
        if old["action"] != expected["expert_action"]:
            raise ValueError(f"V3 relabel differs at {episode.episode_id} step {expected['step']}")
        rows.append(dict(step=expected["step"], executed=expected["executed_action"], dtg_m=dtg,
                         v3=old, v4=new))
        env.step(expected["executed_action"])
    summary = {}
    for version in ("v3", "v4"):
        near = [row for row in rows if row["v4"]["nearest_route_m"] <= .5]
        variant = [row[version] for row in rows]
        summary[version] = dict(
            disagreements=sum(row["executed"] != row[version]["action"] for row in rows),
            failures=sum(label["error"] is not None for label in variant),
            max_near_route_lag_m=max((row["v4"]["nearest_arc_m"] - row[version]["cursor_arc_m"] for row in near),
                                     default=0.),
            near_route_targets_behind=sum(row[version]["target_arc_m"] is not None
                                          and row[version]["target_arc_m"] + .25 < row["v4"]["nearest_arc_m"]
                                          for row in near),
            expert_turns_on_policy_forward=sum(row["executed"] == 1 and row[version]["action"] in (2, 3)
                                               for row in rows),
            first_stop_step=next((row["step"] for row in rows if row[version]["action"] == 0), None),
        )
    return dict(steps=len(rows), summary=summary, trace=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="+", type=Path, help="V3 episode.json files")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    os.environ.update(collect.worker_environment("", 1))
    by_dataset = defaultdict(list)
    for path in args.episodes:
        record = stage0.load(path)
        by_dataset[record["dataset"]].append((path, record))
    result = {}
    for dataset, records in by_dataset.items():
        stem, config, *_ = collect.REPLAY_DATASETS[dataset]
        refs = stage0.load(stage0.DATA / f"datasets/{dataset}/train/{stem}_gt.json.gz")
        ids = {record["episode_id"] for _, record in records}
        with collect.habitat_env(dataset, config, ids, "train") as (env, episodes, _):
            for path, record in records:
                uid = record["episode_id"]
                result[str(path.resolve())] = replay(env, episodes[uid], refs[uid]["locations"], record)
                print(dataset, uid, result[str(path.resolve())]["summary"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, result)


if __name__ == "__main__":
    main()
