#!/usr/bin/env python3
"""Use the completed, paired Step 1 panel to allocate the remaining training rounds."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import time

import numpy as np
import stage0
from stage0_report import compare, success
from qwen_vl.eval.habitat_r2r import atomic_json

RESULTS = stage0.JOINT.parent
ARMS = ("E0", "E1a", "E1b")
DATASETS = ("r2r", "rxr")


def scene_analysis(baseline, candidate):
    scenes = {}
    for uid, row in baseline.items():
        key = row["scene_id"]
        if candidate[uid]["scene_id"] != key:
            raise ValueError(f"Paired scene differs for {uid}")
        scenes.setdefault(key, Counter())[success(candidate[uid]) - success(row)] += 1
    counts = {}
    for scene, paired in sorted(scenes.items()):
        n, delta = sum(paired.values()), paired[1] - paired[-1]
        counts[scene] = dict(n=n, wins=paired[1], losses=paired[-1], ties=paired[0], net=delta)
    values = list(counts.values())
    samples = [sum(x["net"] for x in sample) / sum(x["n"] for x in sample)
               for sample in product(values, repeat=len(values))]
    n, net = (sum(v[key] for v in values) for key in ("n", "net"))
    return dict(scenes=counts, scene_bootstrap_sr_delta_95=np.quantile(samples, [0.025, 0.975]).tolist(),
                leave_one_scene_out={s: (net - d["net"]) / (n - d["n"]) for s, d in counts.items()})


def read_pairs(batch, summary):
    panel = stage0.load(stage0.OUT / "panel.json")
    comparisons, metrics = {}, {}
    for dataset in DATASETS:
        cohort = panel["datasets"][dataset]
        ids = [ep["episode_id"] for ep in cohort["episodes"]]
        rows = {}
        for arm in ARMS:
            merged = batch / arm / "dev_exact" / dataset / "merged"
            contract = stage0.load(merged / "evaluation_contract.json")
            if (contract.get("fast_inference") or contract["episode_ids"] != ids or contract["split"] != "train"
                    or {x["habitat_config_sha256"] for x in contract["groups"].values()}
                    != {cohort["habitat_config_sha256"]}):
                raise ValueError(f"Unexpected exact panel contract in {merged}")
            entries = list(stage0.journal(merged / "episodes.jsonl"))
            if [row["episode_id"] for row in entries] != ids:
                raise ValueError(f"Paired exact journals differ from the 200 frozen IDs in {merged}")
            rows[arm] = {r["episode_id"]: r for r in entries}
            stats = summary["results"][arm][dataset]
            if not stats["complete"] or stats["episodes"] != len(ids):
                raise ValueError(f"Incomplete exact panel for {arm} {dataset}")
            metrics.setdefault(arm, {})[dataset] = {k: stats[k] for k in (
                "sr", "spl", "ndtw", "oracle_success", "forced_stops", "failures")}
        comparisons[dataset] = {}
        for arm in ("E1a", "E1b"):
            pair = compare(rows["E0"], rows[arm])
            pair["sr_delta"] = (pair["wins"] - pair["losses"]) / pair["n"]
            pair.update(scene_analysis(rows["E0"], rows[arm]))
            long_ids = [e["episode_id"] for e in cohort["episodes"] if e["expert_steps"] >= 200]
            pair["200+_steps"] = compare(*({i: rows[model][i] for i in long_ids} for model in ("E0", arm)))
            comparisons[dataset][arm] = pair
    return metrics, comparisons


def decide(batch, summary):
    metrics, pairs = read_pairs(batch, summary)
    gates = {}
    for arm in ("E1a", "E1b"):
        sr = {d: pairs[d][arm]["sr_delta"] for d in DATASETS}
        spl = {d: pairs[d][arm]["metric_deltas"]["spl"]["delta"] for d in DATASETS}
        ndtw = pairs["rxr"][arm]["metric_deltas"]["ndtw"]["delta"]
        if ndtw is None:
            raise ValueError("RxR nDTW is missing from the paired exact panel")
        positive = sum(sr.values()) > 0 and min(sr.values()) >= -.01 and sum(spl.values()) >= 0 and ndtw >= 0
        gates[arm] = dict(sr_delta=sr, spl_delta=spl, rxr_ndtw_delta=ndtw, positive=positive)
    combine = all(g["positive"] for g in gates.values())
    eligible = ["E0", *(arm for arm, gate in gates.items() if gate["positive"])]
    best = max(eligible, key=lambda arm: (sum(metrics[arm][d]["sr"] for d in DATASETS),
                                          sum(metrics[arm][d]["spl"] for d in DATASETS),
                                          metrics[arm]["rxr"]["ndtw"]))
    queue = ([dict(arm="E1ab", rounds=1, depends_on="positive E1a and E1b")] if combine else []) + [
        dict(arm="E1d_stop2", rounds=1, depends_on="selected single-step baseline"),
        dict(arm="E1d_rxr_turn_half", rounds=1, depends_on="same baseline as E1d_stop2"),
        dict(arm="E3a", rounds=1, depends_on="selected baseline plus audited 3a labels and geometry probes"),
        dict(arm="E3a_vggt", rounds=1, depends_on="3a meets the teacher entry criteria"),
        dict(arm="E2", rounds=1, depends_on="causal fixed-weight diagnostics"),
    ]
    planned_rounds = sum(job["rounds"] for job in queue)
    return dict(step=512, metrics=metrics, paired_vs_E0=pairs,
                rule="Positive mean SR, each dataset SR at least E0 minus 1 pp, and mean SPL and RxR nDTW nondecreasing",
                gates=gates, e1ab=combine, best_observed_first_batch_arm=best,
                first_batch_checkpoint=str(batch / best / "snapshots/step_000512/checkpoint"),
                queue=queue, rounds_remaining=6, planned_or_conditional=planned_rounds,
                unallocated_rounds=6 - planned_rounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=RESULTS / "step1_first_batch")
    parser.add_argument("--out", type=Path, default=RESULTS / "step1_followup/decision.json")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    args.batch = args.batch.resolve()
    summary_path = args.batch / "summary.json"
    print(f"Waiting for a complete exact panel at {summary_path}" if args.wait else str(summary_path), flush=True)
    while True:
        summary = stage0.load(summary_path) if summary_path.is_file() else {}
        if summary.get("complete") and summary.get("step") == 512 and set(summary["results"]) == set(ARMS):
            break
        if not args.wait:
            raise SystemExit("The first batch has not completed all three paired exact evaluations")
        time.sleep(30)
    decision = decide(args.batch, summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, decision)
    print(f"E1ab={decision['e1ab']}, best observed={decision['best_observed_first_batch_arm']}, "
          f"plan written to {args.out}", flush=True)


if __name__ == "__main__":
    main()
