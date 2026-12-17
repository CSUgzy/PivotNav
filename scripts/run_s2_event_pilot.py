#!/usr/bin/env python3
"""Gate event takeover, collect the frozen Pilot cohort, and train one expert-supervised run."""

import argparse
from collections import Counter
from itertools import groupby
import math
import os
from pathlib import Path
import subprocess
import sys

import collect_s2_dagger as collect
import evaluate
import numpy as np
import run_step1_batch as batch
import stage0
from run_s2_full import command, panel_checks, run
from run_s2_pilot_diagnostic import rollout_diagnostics
from run_step1_revision import saved_evidence
from stage0_report import compare


ROOT = stage0.ROOT / "results/s2_dagger"
PILOT = ROOT / "pilot"
STAGE0C = ROOT / "preflight/stage0c_v4"
OUT = ROOT / "pilot_event_trigger"
DIAGNOSTIC = ROOT / "pilot_diagnostic"


def episode_diagnostics(record):
    rows = record["actions"]
    runs = []
    direction = None
    streak = 0
    for row in rows:
        expert = row["expert_action"]
        current = expert if row["takeover_id"] is None and row["executed_action"] != expert and expert in (2, 3) else None
        if direction is not None and current != direction:
            runs.append(streak)
        streak = streak + 1 if current is not None and current == direction else int(current is not None)
        direction = current
    if streak:
        runs.append(streak)

    distances = {i: math.dist(row["position"], following["position"])
                 for i, (row, following) in enumerate(zip(rows, rows[1:]))}
    distances.update({i: row["displacement_m"] for i, row in enumerate(rows) if "displacement_m" in row})
    lengths, blocked_recovered = [], 0
    end_turn = 0
    for takeover_id, group in groupby(rows, key=lambda row: row["takeover_id"]):
        if takeover_id is None:
            continue
        block = list(group)
        start = block[0]["step"]
        lengths.append(len(block))
        end_turn += block[-1]["executed_action"] in (2, 3)
        prior = rows[start - 1] if start else None
        blocked = (prior is not None and prior["intervention"] == "policy" and prior["executed_action"] == 1
                   and distances.get(start - 1, math.inf) < .10)
        if blocked:
            blocked_recovered += sum(row["executed_action"] == 1 and distances.get(row["step"], 0.) >= .15
                                     for row in block) >= 2
    idle = [r for r in rows if r["takeover_id"] is None]
    return dict(steps=len(rows), takeover_steps=sum(lengths), idle_steps=len(idle),
                idle_disagreements=sum(r["executed_action"] != r["expert_action"] for r in idle),
                expert_turns=sum(r["expert_action"] in (2, 3) for r in rows),
                turn_disagreement_runs=runs, takeover_lengths=lengths,
                takeover_end_turns=end_turn, blocked_recovered=blocked_recovered,
                release_recurrence=record.get("release_recurrence"),
                metrics=record["metrics"], termination=record["termination"])


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def collection_audit(directory):
    contract = stage0.load(directory / "contract.json")
    summary = stage0.load(directory / "summary.json")
    if not summary["complete"]:
        raise ValueError(f"Incomplete collection at {directory}")
    reports = {}
    focus = None
    for dataset, uids in contract["ids"].items():
        episodes = []
        for uid in uids:
            name, row = collect.episode_outcome(directory, dataset, uid, verify=False)
            if name == "episode.json":
                stats = episode_diagnostics(row)
                episodes.append(stats)
                if dataset == "rxr" and uid == "28407":
                    focus = stats | {"takeover_blocks": row.get("takeover_blocks")}
        totals = Counter()
        lengths, streaks = [], []
        recurrence = {str(w): Counter() for w in (4, 8)}
        for row in episodes:
            totals.update({field: row[field] for field in (
                "steps", "takeover_steps", "idle_steps", "idle_disagreements", "expert_turns",
                "takeover_end_turns", "blocked_recovered")})
            totals["blocked_recovery_episodes"] += row["blocked_recovered"] > 0
            lengths.extend(row["takeover_lengths"])
            streaks.extend(row["turn_disagreement_runs"])
            for window, counts in (row["release_recurrence"] or {}).items():
                recurrence[window].update(counts)
        reports[dataset] = dict(
            totals, scheduled=len(uids), valid=len(episodes), valid_rate=len(episodes) / len(uids),
            takeovers=len(lengths), takeover_fraction=fraction(totals["takeover_steps"], totals["steps"]),
            idle_disagreement_rate=fraction(totals["idle_disagreements"], totals["idle_steps"]),
            expert_turn_fraction=fraction(totals["expert_turns"], totals["steps"]),
            mean_takeover_steps=fraction(sum(lengths), len(lengths)),
            takeover_end_turn_fraction=fraction(totals["takeover_end_turns"], len(lengths)),
            turn_disagreement_length=dict(p95=float(np.quantile(streaks, .95)) if streaks else 0.,
                                         p99=float(np.quantile(streaks, .99)) if streaks else 0.,
                                         max=max(streaks, default=0)),
            release_recurrence={w: dict(counts, rate=fraction(counts["recur"], counts["observed"]))
                                for w, counts in recurrence.items()} if contract.get("takeover_mode") == "event" else None)
    total = Counter()
    for row in reports.values():
        total.update({field: row[field] for field in ("steps", "takeover_steps", "takeovers", "takeover_end_turns")})
    return dict(valid=summary["episodes"], scheduled=summary["scheduled_episodes"],
                expert_failures=summary["expert_failures"], rejected=summary["rejected_episodes"],
                overall=dict(total, takeover_fraction=fraction(total["takeover_steps"], total["steps"]),
                             takeover_end_turn_fraction=fraction(total["takeover_end_turns"], total["takeovers"])),
                by_dataset=reports, episode_28407=focus)


def collection_command(manifest, output, checkpoint, probability, gpus, workers, shards):
    return command("collect_s2_dagger.py", "--checkpoint", checkpoint, "--manifest", manifest, "--out", output,
                   "--takeover-mode", "event", "--expert-prob", probability,
                   "--takeover-min-steps", 4, "--takeover-max-steps", 24, "--route-expert-version", 4,
                   "--protocol", "dagger-step", "--max-steps", 500, "--seed", 429,
                   "--gpus", ",".join(gpus), "--workers-per-gpu", workers, "--num-shards", shards)


def checked_collection(manifest, output, checkpoint, probability, args, shards):
    if not (output / "summary.json").exists():
        run(collection_command(manifest, output, checkpoint, probability, args.gpus, args.workers_per_gpu, shards))
    contract = stage0.load(output / "contract.json")
    fields = dict(manifest_sha256=stage0.sha256(manifest), checkpoint=str(checkpoint),
                  expert_probability=probability, route_expert_version=4, seed=429, protocol="dagger-step",
                  takeover_mode="event", takeover_min_steps=4, takeover_max_steps=24, max_steps=500,
                  collection_source_sha256=stage0.sha256(collect.SCRIPT))
    if any(contract[key] != value for key, value in fields.items()):
        raise ValueError(f"Collection provenance differs at {output}")
    return collection_audit(output)


def smoke_result(audit, old):
    coverage = audit["valid"] == audit["scheduled"] == 64 and not audit["expert_failures"] and not audit["rejected"]
    rate = audit["overall"]["takeover_fraction"]
    cut = audit["overall"]["takeover_end_turn_fraction"]
    old_cut = old["overall"]["takeover_end_turn_fraction"]
    checks = dict(coverage=coverage, takeover_fraction=rate is not None and .20 <= rate <= .48,
                  lower_end_turn_rate=cut is not None and old_cut is not None and cut < old_cut)
    return checks, "go" if all(checks.values()) else "pause"


def expert_training_command(initial, checkpoint):
    original = stage0.load(PILOT / "training/run.json")["args"]
    argv = command("train_sft.py", "--s2-index", OUT / "index", "--init-checkpoint", initial,
                   "--out", OUT / "training", "--gpus", 2, "--supervision", "expert")
    for key in ("updates", "accumulate", "rank", "alpha", "seed", "lr", "warmup", "weight_decay", "gdn_lr",
                "gdn_weight_decay", "mega_batch_size", "prefetch_steps", "activation_checkpoint", "vision_batch",
                "frame_workers", "prefetch_host_mib", "drift_batch"):
        argv.extend(("--" + key.replace("_", "-"), str(original.get(key, 0))))
    argv.extend(("--native-parameters", "gdn", "--save-every", "64", "--eval-every", "0", "--export-every", "0",
                 "--dev-steps", "128", "288", "--snapshot-steps", "128", "288", "--skip-post-training-dev",
                 "--export", str(checkpoint), "--resume"))
    if not original.get("deterministic", True):
        argv.append("--no-deterministic")
    return argv


def frozen_evaluator():
    weighted = DIAGNOSTIC / "turn_weighted"
    source = weighted / "eval_source"
    package = source / "qwen_vl"
    digest = {str(path.relative_to(package)): stage0.sha256(path) for path in package.rglob("*.py")}
    if not digest or any(stage0.load(weighted / "dev_exact" / ds / "merged/evaluation_contract.json")["source_sha256"]
                         != digest for ds in ("r2r", "rxr")):
        raise ValueError("The frozen exact evaluator differs from the previous diagnostic")
    return source


def report_evaluation(initial, checkpoint, panel):
    directories = dict(s1_step_003400=initial.parents[2] / "snapshot_screen/full_panel_3400/dev_exact",
                       pilot_step_000288=PILOT / "dev_exact",
                       turn_weighted_step_000288=DIAGNOSTIC / "turn_weighted/dev_exact",
                       matched_expert_step_000288=DIAGNOSTIC / "matched_only/dev_exact",
                       event_expert_step_000288=OUT / "dev_exact")
    expected = {ds: {row["episode_id"] for row in panel["datasets"][ds]["episodes"]} for ds in ("r2r", "rxr")}
    experiments, evidence = {}, {}
    for name, directory in directories.items():
        metrics, rows = saved_evidence(directory)
        if any(set(rows[ds]) != expected[ds] or not metrics[ds]["complete"] for ds in expected):
            raise ValueError(f"Evaluation panel differs in {directory}")
        evidence[name] = rows
        enriched = {}
        for ds, metric in metrics.items():
            autonomous = sum(row["metrics"].get("success", 0) and not row["failed"] and not row["forced_stop"]
                             for row in rows[ds].values())
            enriched[ds] = metric | rollout_diagnostics(rows[ds]) | {
                "autonomous_sr": autonomous / len(rows[ds]), "os_minus_sr": metric["oracle_success"] - metric["sr"],
            }
        experiments[name] = dict(by_dataset=enriched, total_timeouts=sum(m["forced_stops"] for m in metrics.values()),
                                 average_sr=sum(m["sr"] for m in metrics.values()) / 2,
                                 average_spl=sum(m["spl"] for m in metrics.values()) / 2)
    candidate = experiments["event_expert_step_000288"]["by_dataset"]
    baseline = experiments["s1_step_003400"]["by_dataset"]
    checks = panel_checks(candidate, baseline)
    checks["rxr_ndtw_strict"] = candidate["rxr"]["ndtw"] is not None and candidate["rxr"]["ndtw"] > .6116
    checks["rxr_timeouts_at_most_32"] = candidate["rxr"]["forced_stops"] <= 32
    checks["total_timeouts_at_most_36"] = sum(m["forced_stops"] for m in candidate.values()) <= 36
    current = evidence.pop("event_expert_step_000288")
    paired = {name: {ds: compare(rows[ds], current[ds]) for ds in expected} for name, rows in evidence.items()}
    evaluate.write_json(OUT / "summary.json",
                        dict(status="go" if all(checks.values()) else "pause", checks=checks, step=288,
                             checkpoint=str(checkpoint), panel_sha256=stage0.sha256(stage0.OUT / "panel.json"),
                             supervision="expert", experiments=experiments, paired=paired))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=collect.gpu_list, default=["0", "1"])
    parser.add_argument("--workers-per-gpu", type=int, default=6)
    args = parser.parse_args()
    if len(args.gpus) != 2 or not 4 <= args.workers_per_gpu <= 6:
        parser.error("Expected two GPUs with four to six workers each")
    pilot_manifest = PILOT / "manifest.json"
    initial = Path(stage0.load(pilot_manifest)["checkpoint"])
    if stage0.load(OUT / "regression/summary.json")["status"] != "passed":
        raise ValueError("Expected both directed Habitat regressions")
    panel = batch.verify_panel()
    smoke_manifest = STAGE0C / "manifest.json"
    old_smoke = collection_audit(STAGE0C / "p010")
    with collect.collection_lock(OUT / ".pipeline.lock"):
        probability = .05
        for attempt in range(2):
            directory = OUT / f"smoke_p{round(probability * 100):03d}"
            audit = checked_collection(smoke_manifest, directory, initial, probability, args, 12)
            checks, status = smoke_result(audit, old_smoke)
            report = dict(status=status, probability=probability, checks=checks, old=old_smoke, event=audit)
            evaluate.write_json(directory / "audit.json", report)
            evaluate.write_json(OUT / "smoke_decision.json", report)
            print(f"Smoke p={probability:.2f} {status}: {checks}", flush=True)
            if status == "go":
                break
            rate = audit["overall"]["takeover_fraction"]
            if attempt or not checks["coverage"] or rate is None or .15 <= rate <= .50:
                return
            probability = .02 if rate > .50 else .08
        if status != "go":
            return

        directory = OUT / "collection"
        audit = checked_collection(pilot_manifest, directory, initial, probability, args, 12)
        old = collection_audit(PILOT / "collection")
        evaluate.write_json(OUT / "collection_audit.json", dict(old=old, event=audit, probability=probability))
        if audit["scheduled"] != 1536 or audit["valid"] < 1534:
            raise ValueError("Need 1,534 valid episodes from the frozen 1,536 for the 767-demo index")
        if not (OUT / "index/manifest.json").is_file():
            run(command("build_s2_index.py", "--collection", directory, "--count", 1534, "--seed", 429,
                        "--out", OUT / "index"))
        replay_ids = lambda index: {row["source_uid"] for row in stage0.journal(index / "episodes.jsonl")
                                    if row["source"] == "s1"}
        old_ids = replay_ids(PILOT / "index")
        if len(old_ids) != 767 or replay_ids(OUT / "index") != old_ids:
            raise ValueError("The event index changed the frozen S1 replay set")

        checkpoint = OUT / "training/snapshots/step_000288/checkpoint"
        verification = OUT / "training/verification.json"
        environment = os.environ | {"CUDA_VISIBLE_DEVICES": ",".join(args.gpus)}
        count = subprocess.check_output([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
                                        env=environment, text=True).strip()
        if count != "2":
            raise ValueError(f"Training expected two GPUs and sees {count}")
        if not verification.is_file() or not stage0.load(verification).get("strict_load"):
            run(expert_training_command(initial, checkpoint), env=environment)
        run_record = stage0.load(checkpoint / "sft_run.json")
        if (run_record["step"] != 288 or run_record["args"]["supervision"] != "expert"
                or not stage0.load(verification)["strict_load"]):
            raise ValueError("Event expert checkpoint failed export verification")
        args.out = OUT.parent
        args.model_python = Path(sys.executable)
        args.habitat_python = Path(evaluate.default_python("glancenav-habitat"))
        args.evaluator_source = frozen_evaluator()
        batch.evaluate_snapshot(args, OUT.name, panel, checkpoint)
        report_evaluation(initial, checkpoint, panel)


if __name__ == "__main__":
    main()
