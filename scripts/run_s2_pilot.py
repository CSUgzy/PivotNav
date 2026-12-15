#!/usr/bin/env python3
"""Train the frozen S2 Pilot for 288 updates and evaluate the exact development panel."""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import evaluate
import run_step1_batch as batch
import stage0
import torch
from collect_s2_dagger import collection_lock
from run_step1_revision import saved_evidence
from stage0_report import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=stage0.ROOT / "results/s2_dagger/pilot")
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers_per_gpu < 1:
        parser.error("--workers-per-gpu must be positive")

    pilot = args.out.resolve()
    training = pilot / "training"
    mixed_index = pilot / "index"
    pilot_manifest = stage0.load(pilot / "manifest.json")
    initial = Path(pilot_manifest["checkpoint"])
    index = stage0.load(mixed_index / "manifest.json")
    if index["weights_sha256"] != pilot_manifest["checkpoint_weights_sha256"]:
        raise ValueError("The Pilot index requires a different Stage 1 checkpoint")
    panel = batch.verify_panel()
    panel_path = stage0.OUT / "panel.json"
    champion_path = pilot.parent / "preflight/stage0c_v4/champion.json"
    champion = stage0.load(champion_path)
    if (stage0.sha256(champion_path) != pilot_manifest["champion_sha256"]
            or stage0.sha256(panel_path) != champion["panel_sha256"]):
        raise ValueError("The Pilot champion or exact panel differs from the frozen inputs")

    command = [sys.executable, "-u", str(stage0.ROOT / "scripts/train_sft.py"),
               "--s2-index", str(mixed_index), "--init-checkpoint", str(initial), "--out", str(training),
               "--gpus", "4", "--updates", "288", "--accumulate", "8", "--rank", "32", "--alpha", "64",
               "--seed", "429", "--lr", "3e-5", "--warmup", ".05", "--weight-decay", ".01",
               "--native-parameters", "gdn", "--gdn-lr", "3e-6", "--gdn-weight-decay", "0",
               "--supervision", "expert", "--mega-batch-size", "0", "--prefetch-steps", "1",
               "--activation-checkpoint", "full", "--save-every", "64", "--eval-every", "0",
               "--export-every", "0", "--dev-steps", "128", "288", "--snapshot-steps", "128", "288",
               "--resume"]
    checkpoint = training / "snapshots/step_000288/checkpoint"
    print(shlex.join(command), flush=True)
    if args.dry_run:
        print(f"Exact 200+200 panel on {checkpoint}", flush=True)
        return

    visible = torch.cuda.device_count()
    if visible < 4:
        raise RuntimeError(f"The Pilot requires four visible GPUs, found {visible}")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    args.gpus = mask.split(",")[:4] if mask else list(range(4))
    args.out = pilot.parent
    args.model_python = Path(sys.executable)
    args.habitat_python = Path(evaluate.default_python("glancenav-habitat"))
    if not args.habitat_python.is_file():
        raise FileNotFoundError(args.habitat_python)

    with collection_lock(pilot / ".train_eval.lock"):
        subprocess.run(command, cwd=stage0.ROOT, check=True)
        if stage0.load(checkpoint / "sft_run.json")["step"] != 288:
            raise ValueError(f"Expected the step-288 snapshot at {checkpoint}")
        metrics = batch.evaluate_snapshot(args, pilot.name, panel, checkpoint)
        baseline_dir = (initial.parents[2] / "snapshot_screen" / f"full_panel_{champion['step']}" / "dev_exact")
        baseline, rows_s1 = saved_evidence(baseline_dir)
        _, rows_s2 = saved_evidence(pilot / "dev_exact")
        paired = {dataset: compare(rows_s1[dataset], rows_s2[dataset]) for dataset in evaluate.DATASETS}
        evaluate.write_json(pilot / "dev_exact/summary.json",
                            dict(step=288, checkpoint=str(checkpoint), panel_sha256=champion["panel_sha256"],
                                 by_dataset=metrics, baseline=baseline, paired=paired))


if __name__ == "__main__":
    main()
