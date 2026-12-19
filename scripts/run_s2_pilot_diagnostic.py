#!/usr/bin/env python3
"""Run the step-128 exact panel or a controlled S2 Pilot supervision comparison."""

import argparse
from collections import Counter
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

import evaluate
import run_step1_batch as batch
import stage0
from collect_s2_dagger import collection_lock, gpu_list
from run_s2_full import panel_checks
from run_step1_revision import saved_evidence
from stage0_report import compare


def rollout_diagnostics(rows):
    actions = Counter()
    counts = Counter(timeouts=0, stationary_last_48=0, spin_last_48=0, blocked_forward_last_48=0)
    for row in rows.values():
        executed = [action["executed"] for action in row["actions"]]
        actions.update(executed)
        if not row["forced_stop"]:
            continue
        counts["timeouts"] += 1
        positions = row["trajectory"][:-1][-49:]
        tail = executed[:-1][-48:]
        if len(positions) != 49 or len(tail) != 48:
            raise ValueError(f"Missing terminal window for {row['episode_id']}")
        if sum(math.dist(start, end) for start, end in zip(positions, positions[1:])) < 0.10:
            counts["stationary_last_48"] += 1
            counts["spin_last_48"] += int(tail[0] in (2, 3) and len(set(tail)) == 1)
            counts["blocked_forward_last_48"] += int(1 in tail)
    total_actions = sum(actions.values())
    return dict(counts, turn_steps=actions[2] + actions[3], executed_steps=total_actions,
                turn_fraction=(actions[2] + actions[3]) / total_actions)


def matched_comparison(variant, pilot, baseline_dir, checkpoint, panel_sha, checks):
    directories = dict(s1_step_003400=baseline_dir, pilot_step_000288=pilot / "dev_exact",
                       turn_weighted_step_000288=variant.parent / "turn_weighted/dev_exact",
                       matched_expert_step_000288=variant / "dev_exact")
    experiments, records = {}, {}
    for name, directory in directories.items():
        metrics, rows = saved_evidence(directory)
        if any(not m["complete"] or m["episodes"] != 200 or len(rows[ds]) != 200
               or m["failures"] or m["invalid_responses"] for ds, m in metrics.items()):
            raise ValueError(f"Incomplete exact panel in {directory}")
        metrics = {ds: m | rollout_diagnostics(rows[ds]) | {"os_minus_sr": m["oracle_success"] - m["sr"]}
                   for ds, m in metrics.items()}
        records[name] = rows
        experiments[name] = dict(directory=str(directory), by_dataset=metrics,
                                 average_sr=sum(m["sr"] for m in metrics.values()) / 2,
                                 average_spl=sum(m["spl"] for m in metrics.values()) / 2)
    current = records.pop("matched_expert_step_000288")
    paired = {}
    for name, rows in records.items():
        paired[name] = {}
        for ds, first in rows.items():
            second = current[ds]
            result = compare(first, second)
            result["timeouts_resolved"] = sum(row["forced_stop"] and not second[uid]["forced_stop"]
                                              for uid, row in first.items())
            result["new_timeouts"] = sum(not row["forced_stop"] and second[uid]["forced_stop"]
                                         for uid, row in first.items())
            paired[name][ds] = result
    training = variant / "training"
    updates = list(stage0.journal(training / "training_metrics.jsonl"))
    if [row["step"] for row in updates] != list(range(1, 289)):
        raise ValueError("Expected 288 saved matched-expert updates")
    supervision = {key: sum(row[key] for row in updates)
                   for key in ("supervised_steps", "masked_disagreement_steps")}
    by_source = {}
    for source in ("s1", "s2"):
        totals = Counter()
        for row in updates:
            totals.update(row["supervision_by_source"].get(source, {}))
        by_source[source] = dict(totals)
    return dict(step=288, checkpoint=str(checkpoint), panel_sha256=panel_sha, checks=checks,
                experiments=experiments, paired=paired, training_supervision=supervision | {"by_source": by_source},
                diagnostics=dict(window_steps=48, stationary_path_length_m_lt=0.10,
                                 exclude_cap_stop_from_terminal_window=True,
                                 terminal_window_only_on_timeouts=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("step_000128", "turn_weighted", "executed", "matched_only"))
    parser.add_argument("--gpus", type=gpu_list, default=["0", "1", "2", "3"])
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--eval-only", action="store_true", help="Resume exact evaluation from the saved snapshot")
    parser.add_argument("--step", type=int, choices=(128, 288), help="Snapshot step for --eval-only")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    original_snapshot = args.variant == "step_000128"
    eval_only = original_snapshot or args.eval_only
    matched_only = args.variant == "matched_only"
    training_gpu_count = 2 if matched_only else 4
    if args.workers_per_gpu < 1 or (not eval_only and len(args.gpus) != training_gpu_count):
        parser.error(f"Training this variant requires {training_gpu_count} GPUs and positive worker counts")
    if args.step is not None and (not eval_only or (original_snapshot and args.step != 128)
                                  or (matched_only and args.step != 288)):
        parser.error("--step selects an evaluation snapshot for the selected variant")

    root = stage0.ROOT / "results/s2_dagger"
    pilot = root / "pilot"
    args.out = root / "pilot_diagnostic"
    variant = args.out / args.variant
    training = pilot / "training" if original_snapshot else variant / "training"
    step = args.step or (128 if original_snapshot else 288)
    arm = args.variant
    if not original_snapshot and step != 288:
        arm = f"{arm}/step_{step:06d}"
    exact = args.out / arm / "dev_exact"
    checkpoint = training / f"snapshots/step_{step:06d}/checkpoint"
    original = stage0.load(pilot / "dev_exact/summary.json")
    manifest = stage0.load(pilot / "manifest.json")
    initial = Path(manifest["checkpoint"])
    panel = batch.verify_panel()
    panel_sha = stage0.sha256(stage0.OUT / "panel.json")
    if original["step"] != 288 or original["panel_sha256"] != panel_sha:
        raise ValueError("The diagnostic panel differs from the original Pilot")
    baseline_dir = initial.parents[2] / "snapshot_screen/full_panel_3400/dev_exact"

    if not eval_only:
        script = stage0.ROOT / "scripts/train_sft.py"
        supervision = "executed"
        weighting = []
        if args.variant == "turn_weighted":
            supervision = "expert"
            weighting = ["--repeated-forward-turn-weight", "0"]
        if matched_only:
            supervision = "matched_expert"
        if not script.is_file():
            raise FileNotFoundError(script)
        original_run = stage0.load(pilot / "training/run.json")["args"]
        argv = [sys.executable, "-u", str(script), "--s2-index", str(pilot / "index"),
                "--init-checkpoint", str(initial), "--out", str(training), "--gpus", str(len(args.gpus)),
                "--supervision", supervision, *weighting]
        for key, default in (("updates", 288), ("accumulate", 8), ("rank", 32), ("alpha", 64),
                             ("seed", 429), ("lr", 3e-5), ("warmup", .05), ("weight_decay", .01),
                             ("gdn_lr", 3e-6), ("gdn_weight_decay", 0), ("mega_batch_size", 0),
                             ("prefetch_steps", 1), ("activation_checkpoint", "full"),
                             ("vision_batch", 32), ("frame_workers", 4), ("prefetch_host_mib", 2048),
                             ("drift_batch", 16)):
            argv += ["--" + key.replace("_", "-"), str(original_run.get(key, default))]
        if original_run["updates"] != 288:
            raise ValueError("The reference Pilot did not use a 288-step schedule")
        argv += ["--native-parameters", "gdn", "--save-every", "64", "--eval-every", "0",
                 "--export-every", "0", "--dev-steps", "128", "288", "--snapshot-steps"]
        argv += ["288"] if matched_only else ["128", "288"]
        if matched_only:
            argv += ["--skip-post-training-dev", "--export", str(checkpoint)]
        argv.append("--resume")
        if not original_run.get("deterministic", True):
            argv.append("--no-deterministic")
        print(shlex.join(argv), flush=True)
    else:
        if stage0.load(checkpoint / "sft_run.json")["step"] != step:
            raise ValueError(f"Expected step {step} at {checkpoint}")
        if not original_snapshot:
            verification = stage0.load(training / "verification.json")
            if verification["step"] < step or not verification["strict_load"]:
                raise ValueError(f"Expected a verified training export covering step {step} in {training}")
    print(f"Exact 200+200 on {checkpoint}", flush=True)
    reference = args.out / "turn_weighted" if matched_only else variant
    frozen_source = reference / "eval_source"
    if frozen_source.is_dir():
        package = frozen_source / "qwen_vl"
        actual = {str(path.relative_to(package)): stage0.sha256(path) for path in package.rglob("*.py")}
        contracts = set((reference / "dev_exact").glob("*/*/shard_*/evaluation_contract.json"))
        contracts.update(exact.glob("*/*/shard_*/evaluation_contract.json"))
        if not contracts or any(stage0.load(path)["source_sha256"] != actual for path in contracts):
            raise ValueError(f"The evaluator source at {frozen_source} differs from its saved shard contracts")
        args.evaluator_source = frozen_source
        print(f"Using frozen evaluator source {frozen_source}", flush=True)
    print(f"Output {exact}", flush=True)
    if args.dry_run:
        return

    args.model_python = Path(sys.executable)
    args.habitat_python = Path(evaluate.default_python("glancenav-habitat"))
    environment = os.environ | {"CUDA_VISIBLE_DEVICES": ",".join(args.gpus)}
    available = subprocess.check_output([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
                                        env=environment, text=True)
    if int(available) != len(args.gpus):
        raise ValueError(f"Requested {len(args.gpus)} visible GPUs, found {available.strip()}")

    args.out.mkdir(exist_ok=True)
    if matched_only:
        variant.mkdir(exist_ok=True)
    lock = variant / ".lock" if matched_only else args.out / f".{args.variant}.lock"
    with collection_lock(lock):
        if not eval_only:
            subprocess.run(argv, env=environment, cwd=stage0.ROOT, check=True)
            if stage0.load(checkpoint / "sft_run.json")["step"] != step:
                raise ValueError(f"Expected step {step} at {checkpoint}")
        metrics = batch.evaluate_snapshot(args, arm, panel, checkpoint)
        baseline, baseline_rows = saved_evidence(baseline_dir)
        _, current = saved_evidence(exact)
        weights = stage0.sha256(checkpoint / "model.safetensors")
        for dataset in metrics:
            contract = stage0.load(exact / dataset / "merged/evaluation_contract.json")
            if contract["weights_sha256"] != weights:
                raise ValueError(f"Evaluation weights differ for {dataset}")
        checks = panel_checks(metrics, baseline)
        evaluate.write_json(exact / "summary.json",
                            dict(step=step, checkpoint=str(checkpoint), panel_sha256=panel_sha, by_dataset=metrics,
                                 baseline=baseline, checks=checks,
                                 paired={ds: compare(baseline_rows[ds], current[ds]) for ds in metrics}))
        if matched_only:
            evaluate.write_json(variant / "summary.json",
                                matched_comparison(variant, pilot, baseline_dir, checkpoint, panel_sha, checks))
        print(f"{args.variant} exact checks {checks}", flush=True)


if __name__ == "__main__":
    main()
