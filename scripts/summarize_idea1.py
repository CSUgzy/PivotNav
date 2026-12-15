#!/usr/bin/env python3
"""Recompute paired effects and the frame-bank association from a completed fork panel."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen_vl.eval.habitat_r2r import atomic_json
from qwen_vl.eval.idea1 import CONDITIONS, choose_trace, first_crossing, summarize_pairs
from qwen_vl.eval.idea1_failure import GROUPS, PAIRS, summarize_failure_panel
from qwen_vl.eval.idea1_pairs import cluster_interval, metric


def read(path):
    return json.loads(path.read_text())


def spearman(x, y):
    # Average ranks for ties, including many equal binary SR contrasts.
    def ranks(values):
        values = np.asarray(values)
        return np.array([sum(values < v) + (sum(values == v) + 1) / 2 for v in values])
    a, b = ranks(x), ranks(y)
    return float(np.corrcoef(a, b)[0, 1]) if len(x) > 1 and np.ptp(a) and np.ptp(b) else None


def aggregate(root):
    cases = read(root / "locked_cases.json")
    rows, flow, memory, layers = [], [], [], defaultdict(list)
    for case in cases:
        uid = case["case_id"]
        directory = root / "cases" / uid
        if (directory / "ineligible.json").exists():
            flow.append(read(directory / "ineligible.json"))
            continue
        baseline = read(directory / "baseline.json")
        cohort, trace = choose_trace(baseline, read(directory / "fixed_trace.json"))
        flow.append(dict(case_id=uid, **{k: v for k, v in baseline.items() if k != "trace"},
                         valid_natural_return="trace" in baseline))
        item = {g: read(directory / f"{g}.json") for g in CONDITIONS}
        for g, row in item.items():
            if (row["group"] != g or row["case_id"] != uid or row["scene"] != case["scene"]
                    or row["cohort"] != cohort or row["returned_sha256"] != trace["returned_sha256"]
                    or row["prior_steps"] != len(trace["actions"])):
                raise ValueError(f"{uid}/{g} does not match its trace")
        rows.extend(item.values())
        evidence = read(directory / "memory_rgb.json")
        if cohort == "induced":
            counts = evidence["full_counts"]
            occupied = [v["outbound"] + v["back"] for v in counts.values()]
            for k, v in counts.items():
                layers[k].append(v)
            memory.append(dict(case_id=uid, scene=case["scene"], depth=case["depth"],
                               detour_slots_per_layer=float(np.mean(occupied)),
                               delta={k: metric(item["C"], k) - metric(item["A"], k)
                                      for k in ("sr", "spl", "steps_after_return", "forced_stop")}))
    summary = summarize_pairs(rows, flow)
    atomic_json(root / "summary.json", summary)
    if memory:
        x = [r["detour_slots_per_layer"] for r in memory]
        atomic_json(root / "memory_association.json", dict(
            cases=memory, mean_detour_slots_per_layer=float(np.mean(x)), range=[min(x), max(x)],
            mean_slots_by_layer={k: {phase: float(np.mean([v[phase] for v in vs]))
                                      for phase in ("prefix", "outbound", "back")} for k, vs in layers.items()},
            spearman={k: spearman(x, [r["delta"][k] for r in memory]) for k in memory[0]["delta"]}))


def audit_failure_panel(root):
    cases = read(root / "locked_cases.json")
    summary = summarize_failure_panel(root, cases)
    if summary["paired_effects"] != read(root / "summary.json")["paired_effects"]:
        raise ValueError("Cached paired effects differ from the locked rollouts")
    scenes = sorted({case["scene"] for case in cases})
    items = []
    changed_sr = []
    reentries = []
    for case in cases:
        directory = root / "cases" / case["case_id"]
        item = {group: read(directory / f"{group}.json") for group in GROUPS}
        items.append(item)
        full, rewind = item["A_mask"], item["M_branch"]
        if metric(rewind, "sr") != metric(full, "sr"):
            common = zip(full["actions"], rewind["actions"])
            divergence = next((i for i, (a, b) in enumerate(common, 1) if a["action"] != b["action"]), None)
            outcomes = {g: dict(sr=metric(item[g], "sr"), dtg=item[g]["metrics"]["distance_to_goal"],
                                first_gate=item[g]["first_gate"], gate_step=item[g]["first_gate_step"])
                        for g in ("A_mask", "M_branch")}
            changed_sr.append(dict(case_id=case["case_id"], first_action_difference=divergence, outcomes=outcomes))
        if rewind["reentered_tried"]:
            trace = read(directory / "baseline.json")["trace"]
            step, side = first_crossing(rewind["actions"], {"tried": trace["gates"]["tried"]})
            if side != "tried":
                raise ValueError(f"Unwitnessed reentry for {case['case_id']}")
            row = rewind["actions"][step - 1]
            anchor = np.asarray(trace["anchor"]["position"])[[0, 2]]
            radii = [float(np.linalg.norm(np.asarray(p["position"])[[0, 2]] - anchor))
                     for p in (row["observation"], row["after"])]
            axis = rewind["sector"]["tried_bearing"]
            yaw = row["observation"]["yaw"]
            reentries.append(dict(case_id=case["case_id"], step=step, action=row["action"], yaw=yaw,
                                  tried_bearing=axis, heading_gap=abs((yaw - axis + 180) % 360 - 180),
                                  radii_m=radii, active=step <= rewind["sector"]["active_steps"]))

    sensitivity = {}
    for treatment, comparator in PAIRS:
        pair = f"{treatment}-{comparator}"
        sensitivity[pair] = {}
        for key in ("local@12", "reentered", "sr", "spl"):
            values = defaultdict(list)
            for item in items:
                values[item[treatment]["scene"]].append(metric(item[treatment], key) - metric(item[comparator], key))
            omitted = {}
            for scene in scenes:
                kept = [v for other, rows in values.items() if other != scene for v in rows]
                omitted[scene] = dict(n=len(kept), mean_difference=np.mean(kept).item() if kept else None)
            sensitivity[pair][key] = dict(leave_one_scene_out=omitted,
                                          empirical_ci95=cluster_interval(values, method="inverted_cdf"),
                                          linear_ci95=summary["paired_effects"][pair][key]["scene_ci95"])
    atomic_json(root / "scene_sensitivity.json", dict(
        n=len(cases), scene_count=len(scenes), exhaustive=len(scenes) <= 5,
        scene_draws=len(scenes) ** len(scenes) if len(scenes) <= 5 else 10000, sensitivity=sensitivity,
        rewind_sr_changes_with_sector=changed_sr, rewind_sector_reentries=reentries,
        common_positive_scenes=summary["common_positive_scenes"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--failure-audit", action="store_true", help="Audit the completed failure-only natural panel")
    args = parser.parse_args()
    if args.failure_audit:
        audit_failure_panel(args.out)
    else:
        aggregate(args.out)
