#!/usr/bin/env python3
"""Run the step-128 exact panel or a controlled S2 Pilot supervision comparison."""

import argparse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("step_000128", "turn_weighted", "executed"))
    parser.add_argument("--gpus", type=gpu_list, default=["0", "1", "2", "3"])
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    eval_only = args.variant == "step_000128"
    if args.workers_per_gpu < 1 or (not eval_only and len(args.gpus) != 4):
        parser.error("Training requires four GPUs and evaluation requires positive worker counts")

    root = stage0.ROOT / "results/s2_dagger"
    pilot = root / "pilot"
    args.out = root / "pilot_diagnostic"
    variant = args.out / args.variant
    training = pilot / "training" if eval_only else variant / "training"
    step = 128 if eval_only else 288
    checkpoint = training / f"snapshots/step_{step:06d}/checkpoint"
    original = stage0.load(pilot / "dev_exact/summary.json")
    manifest = stage0.load(pilot / "manifest.json")
    initial = Path(manifest["checkpoint"])
    panel = batch.verify_panel()
    panel_sha = stage0.sha256(stage0.OUT / "panel.json")
    if original["step"] != 288 or original["panel_sha256"] != panel_sha:
        raise ValueError("The diagnostic panel differs from the original Pilot")

    if not eval_only:
        script = stage0.ROOT / "scripts/train_sft.py"
        supervision = "executed"
        weighting = []
        if args.variant == "turn_weighted":
            script = args.out / "turn_workspace/scripts/train_sft.py"
            supervision = "expert"
            weighting = ["--repeated-forward-turn-weight", "0"]
        if not script.is_file():
            raise FileNotFoundError(script)
        original_run = stage0.load(pilot / "training/run.json")["args"]
        argv = [sys.executable, "-u", str(script), "--s2-index", str(pilot / "index"),
                "--init-checkpoint", str(initial), "--out", str(training), "--gpus", "4",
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
                 "--export-every", "0", "--dev-steps", "128", "288", "--snapshot-steps", "128", "288", "--resume"]
        if not original_run.get("deterministic", True):
            argv.append("--no-deterministic")
        print(shlex.join(argv), flush=True)
    elif stage0.load(checkpoint / "sft_run.json")["step"] != step:
        raise ValueError(f"Expected step {step} at {checkpoint}")
    print(f"Exact 200+200 on {checkpoint}", flush=True)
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
    with collection_lock(args.out / f".{args.variant}.lock"):
        if not eval_only:
            subprocess.run(argv, env=environment, cwd=stage0.ROOT, check=True)
            if stage0.load(checkpoint / "sft_run.json")["step"] != step:
                raise ValueError(f"Expected step {step} at {checkpoint}")
        metrics = batch.evaluate_snapshot(args, args.variant, panel, checkpoint)
        baseline_dir = initial.parents[2] / "snapshot_screen/full_panel_3400/dev_exact"
        baseline, baseline_rows = saved_evidence(baseline_dir)
        _, current = saved_evidence(variant / "dev_exact")
        weights = stage0.sha256(checkpoint / "model.safetensors")
        for dataset in metrics:
            contract = stage0.load(variant / "dev_exact" / dataset / "merged/evaluation_contract.json")
            if contract["weights_sha256"] != weights:
                raise ValueError(f"Evaluation weights differ for {dataset}")
        checks = panel_checks(metrics, baseline)
        evaluate.write_json(variant / "dev_exact/summary.json",
                            dict(step=step, checkpoint=str(checkpoint), panel_sha256=panel_sha, by_dataset=metrics,
                                 baseline=baseline, checks=checks,
                                 paired={ds: compare(baseline_rows[ds], current[ds]) for ds in metrics}))
        print(f"{args.variant} exact checks {checks}", flush=True)


if __name__ == "__main__":
    main()
