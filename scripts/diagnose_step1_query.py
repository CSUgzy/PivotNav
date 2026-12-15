#!/usr/bin/env python3
"""Compare E1b frame selectors on a fixed exact Habitat development subset."""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import evaluate
import run_step1_batch
import stage0

MODES = ("s8n", "query", "shuffled")
CHECKPOINT = stage0.JOINT.parent / "step1_first_batch/E1b/snapshots/step_000512/checkpoint"


def choose_panel(panel):
    subset = deepcopy(panel)
    for dataset, cohort in subset["datasets"].items():
        rows = cohort["episodes"]
        by_scene = defaultdict(list)
        long = [row for row in rows if dataset == "rxr" and row["expert_steps"] >= 200]
        for row in rows:
            if dataset != "rxr" or row["expert_steps"] < 200:
                by_scene[row["scene"]].append(row)
        order = lambda row: hashlib.sha256(f"429:{dataset}:{row['episode_id']}".encode()).digest()
        scenes = sorted(by_scene)
        count = 18 if dataset == "rxr" else 20
        chosen = long.copy()
        for i, scene in enumerate(scenes):
            quota = count // len(scenes) + (i < count % len(scenes))
            chosen.extend(sorted(by_scene[scene], key=order)[:quota])
        selected = {row["episode_id"] for row in chosen}
        cohort["episodes"] = [row for row in rows if row["episode_id"] in selected]
        if len(chosen) != (40 if dataset == "rxr" else 20):
            raise ValueError("Frozen query panel size differs")
    return subset


def score(rows):
    if not rows:
        raise ValueError("Empty query evaluation cohort")
    steps = sum(len(row["actions"]) for row in rows)
    ndtw = [row["metrics"].get("ndtw") for row in rows]
    return dict(episodes=len(rows), successes=sum(row["metrics"].get("success", 0) for row in rows),
                timeouts=sum(row["forced_stop"] for row in rows), steps=steps,
                ndtw=sum(ndtw) / len(rows) if None not in ndtw else None)


def selection_changes(baseline, candidate):
    total = changed = 0
    differences = []
    for episode_id, left in baseline.items():
        right = candidate[episode_id]
        first = None
        for step, (a, b) in enumerate(zip(left["actions"], right["actions"])):
            if a["retained_frames"] != b["retained_frames"]:
                changed += 1
                if first is None:
                    first = step
            total += 1
            if a["executed"] != b["executed"]:
                break
        differences.append(dict(episode_id=episode_id, first_frame_divergence=first))
    return dict(changed_steps=changed, comparable_steps=total, fraction=changed / total if total else None,
                episodes=differences)


def assess(summary, records, panel):
    long = {row["episode_id"]: row["scene"] for row in panel["datasets"]["rxr"]["episodes"]
            if row["expert_steps"] >= 200}
    scenes = sorted(set(long.values()))
    if len(long) != 22 or len(scenes) != 2:
        raise ValueError("Frozen long RxR cohort differs")
    complete = all(row["complete"] for result in summary.values() for row in result.values())
    valid = complete and all(not row["failures"] and not row["invalid_responses"]
                             for result in summary.values() for row in result.values())
    if not valid:
        return dict(complete=complete, passed=False, checks=dict(valid=False), summaries=summary)
    by_mode = {}
    changes = {}
    for mode, datasets in records.items():
        rows = datasets["rxr"]
        by_mode[mode] = dict(all=score([rows[episode_id] for episode_id in long]),
                            scenes={scene: score([rows[i] for i, s in long.items() if s == scene])
                                    for scene in scenes})
        if mode != "s8n":
            changes[mode] = {dataset: selection_changes(records["s8n"][dataset], cohort)
                             for dataset, cohort in datasets.items()}
    zero, real, shuffled = (by_mode[mode] for mode in MODES)
    long_gain = real["all"]["ndtw"] - zero["all"]["ndtw"]
    shuffled_gain = real["all"]["ndtw"] - shuffled["all"]["ndtw"]
    checks = dict(valid=True, ndtw_vs_baseline=long_gain >= .015,
                  ndtw_vs_shuffled=shuffled_gain > 0,
                  both_scenes=all(real["scenes"][s]["ndtw"] > zero["scenes"][s]["ndtw"] for s in scenes),
                  long_timeouts=real["all"]["timeouts"] <= zero["all"]["timeouts"] + 1,
                  all_successes=all(score(list(records["query"][ds].values()))["successes"] >=
                                    score(list(records["s8n"][ds].values()))["successes"] - 1
                                    for ds in ("r2r", "rxr")))
    paired = [{"episode_id": uid, "scene": scene,
               "success": {mode: records[mode]["rxr"][uid]["metrics"]["success"] for mode in MODES}}
              for uid, scene in long.items()]
    return dict(complete=True, passed=all(checks.values()), checks=checks,
                long_rxr=by_mode, long_rxr_paired_success=paired,
                ndtw_gain_vs_s8n=long_gain, ndtw_gain_vs_shuffled=shuffled_gain,
                selection_changes=changes, summaries=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--workers-per-gpu", type=int, default=6)
    parser.add_argument("--model-python", type=Path,
                        default=Path("/dfs/data/GZY/miniconda3/envs/glancenav/bin/python"))
    parser.add_argument("--habitat-python", type=Path,
                        default=Path("/dfs/data/GZY/miniconda3/envs/glancenav-habitat/bin/python"))
    args = parser.parse_args()
    args.gpus = args.gpus.split(",")
    if len(set(args.gpus)) != len(args.gpus) or args.workers_per_gpu < 1:
        parser.error("Expected distinct GPU IDs and at least one worker")
    _, original, _, _ = run_step1_batch.verify_inputs()
    panel = choose_panel(original)
    args.out.mkdir(parents=True, exist_ok=True)
    stage0.freeze(args.out / "panel.json", panel)
    result, records = {}, {}
    for mode in MODES:
        result[mode] = run_step1_batch.evaluate_snapshot(args, mode, panel, CHECKPOINT,
                                                         frame_selector=mode, report_frames=True)
        records[mode] = {ds: {row["episode_id"]: row for row in stage0.journal(
            args.out / mode / "dev_exact" / ds / "merged/episodes.jsonl")}
                         for ds in ("r2r", "rxr")}
    report = assess(result, records, panel)
    evaluate.write_json(args.out / "summary.json", report)
    print(json.dumps(dict(passed=report["passed"], checks=report["checks"])), flush=True)


if __name__ == "__main__":
    main()
