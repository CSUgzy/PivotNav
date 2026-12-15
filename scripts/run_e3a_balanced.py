#!/usr/bin/env python3
"""Calibrate and run the frozen four-GPU E3a diagnostic, stopping after its report."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys

import evaluate
import run_step1_batch as batch
from stage0 import journal, load, sha256, OUT as PANEL
from qwen_vl.training.preflight import inspect_gpus, select_gpus

ROOT = batch.ROOT
SFT = batch.RESULTS
OUT = SFT / "step1_e3a_balanced"
LABELS = SFT / "step1_geometry"
E1B = SFT / "step1_first_batch/E1b"
E3A = SFT / "step1_followup/training/E3a"
SNAP = Path("snapshots/step_000512")


def weight_update(current, ratio, *, pilot=False):
    if not (math.isfinite(ratio) and ratio > 0):
        raise ValueError(f"Invalid calibration ratio {ratio}")
    estimate = current * .2 / (ratio * (2.13 if pilot else 1.))
    weight = min(5., max(.1, estimate))
    in_band = .15 <= ratio <= .25
    return dict(ratio=ratio, raw=estimate if math.isfinite(estimate) else str(estimate),
                clipped=weight != estimate, at_boundary=weight in (.1, 5.),
                weight=weight if pilot or not in_band else current, in_band=in_band)


def window(rows, first, last):
    values = [r["geometry_gradient_ratio"]["aux_over_action"] for r in rows if first <= r["step"] <= last]
    if len(values) != last - first + 1 or any(not x or not math.isfinite(x) or x < 0 for x in values):
        raise ValueError(f"Invalid or incomplete gradient ratios for steps {first} through {last}")
    return median(values)


def verify():
    frozen, panel, train, order = batch.verify_inputs()
    contract = load(LABELS / "contract.json")
    if (contract["train_sha256"] != frozen["train_list_sha256"]
            or contract["panel_sha256"] != sha256(PANEL / "panel.json")
            or contract["index_sha256"] != frozen["index_sha256"]
            or sha256(LABELS / "labels.npz") != load(E3A / "run.json")["geometry"]["labels_sha256"]):
        raise ValueError("Geometry labels differ from the frozen experiment")
    for path in (E1B, E3A):
        rows = list(journal(path / "training_metrics.jsonl"))
        verify_order(rows, order, 512)
    return panel, train, order


def verify_order(rows, order, stop):
    if ([r["step"] for r in rows] != list(range(1, stop + 1))
            or any(r["episodes"] != order[8*i:8*i+8] for i, r in enumerate(rows))):
        raise ValueError("Training journal differs from the frozen batch sequence")


def command(args, argv, log):
    cmd = list(map(str, [args.model_python, "-u", ROOT / "scripts" / argv[0], *argv[1:]]))
    evaluate.log(shlex.join(cmd))
    with log.open("a") as output:
        print(shlex.join(cmd), file=output, flush=True)
        subprocess.run(cmd, env=os.environ | {"CUDA_VISIBLE_DEVICES": ",".join(args.gpus)},
                       cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=True)


def train_phase(args, directory, weight, stop, order, source=None):
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / f"complete_{stop}.json"
    if not done.exists():
        argv = ["train_sft.py", "--out", directory, "--train-list", batch.TRAIN_LIST,
                "--dataset", "both", "--require-complete", "--fixed-calibration", batch.CALIBRATION,
                "--native-parameters", "gdn", "--gdn-weight-decay", 0, "--transition-weight", 1,
                "--accumulate", 8, "--rank", 32, "--alpha", 64, "--seed", 429,
                "--lr", .0001, "--warmup", .05, "--weight-decay", .01,
                "--updates", 1024, "--stop-after", stop, "--export-every", 0,
                "--save-every", 64, "--eval-every", 128 if stop == 512 else 0,
                "--gpus", 4, "--snapshot-steps", 512, "--prefetch-steps", 1,
                "--activation-checkpoint", "full", "--mega-batch-size", 0,
                "--geometry-labels", LABELS, "--geometry-recipe", "balanced",
                "--geometry-layer", 18, "--geometry-loss-weight", weight]
        if source and not (directory / "run.json").exists():
            argv += ["--resume-from", source]
        else:
            argv.append("--resume")
        command(args, argv, directory / "train.log")
    run = load(directory / "run.json")
    cfg = run["args"]
    rows = list(journal(directory / "training_metrics.jsonl"))
    verify_order(rows, order, stop)
    if (cfg["geometry_loss_weight"] != weight or cfg["geometry_recipe"] != "balanced"
            or cfg.get("mega_batch_size", 0) or cfg["updates"] != 1024 or cfg["seed"] != 429
            or run["geometry"]["blocked_pos_weight"] != [4., 4., 4.]
            or any(r["world_size"] != 4 or r["prefetch_steps"] != 1 for r in rows)):
        raise ValueError("Unexpected training configuration")
    if stop == 512:
        # A step-50 import contains the journal but omits derived reports.
        if source is not None:
            evaluate.write_json(directory / "geometry_gradient_report.json",
                                load(source.parent / "geometry_gradient_report.json"))
        snapshot = directory / SNAP
        if (load(snapshot / "checkpoint/sft_run.json") != (run | dict(step=512, shared_text_weights=True))
                or not (snapshot / "training.pt").exists()):
            raise ValueError("Missing or inconsistent step-512 snapshot")
    evaluate.write_json(done, dict(weight=weight, step=stop))
    return rows


def experiment(args, order):
    cal = args.out / "calibration"
    pilot = train_phase(args, cal / "pilot_10", 1., 10, order)
    first = weight_update(1., window(pilot, 6, 10), pilot=True)
    plan = dict(pilot=first, target=[.15, .25], bounds=[.1, 5.], early_factor=2.13)
    evaluate.write_json(cal / "calibration.json", plan)
    initial = train_phase(args, cal / "initial_50", first["weight"], 50, order)
    check = weight_update(first["weight"], window(initial, 21, 50))
    restart = check["weight"] != first["weight"]
    reason = "in_band" if check["in_band"] else ("recalibrate" if restart else "unchanged_at_boundary")
    plan.update(review=check, restart=restart, reason=reason, final_weight=check["weight"])
    evaluate.write_json(cal / "calibration.json", plan)
    training = args.out / "training"
    rows = train_phase(args, training, check["weight"], 512, order,
                       source=None if restart else cal / "initial_50/training.pt")
    ratio = window(rows, 21, 50)
    plan.update(final_ratio=ratio, calibrated=.15 <= ratio <= .25, updates=572 if restart else 522)
    evaluate.write_json(cal / "calibration.json", plan)
    components = [dict(step=r["step"], **r["geometry_gradient_ratio"]) for r in rows
                  if "components" in r.get("geometry_gradient_ratio", {})]
    if [r["step"] for r in components] != load(training / "run.json")["geometry"]["component_steps"]:
        raise ValueError("Missing component gradient observations")
    temp = training / "component_gradients.tmp"
    temp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in components))
    temp.replace(training / "component_gradients.jsonl")
    return training


def replay(args, name, run):
    directory = args.out / "gradient_replay"
    directory.mkdir(exist_ok=True)
    result = directory / f"{name}.json"
    if not result.exists() or load(result)["training_sha256"] != sha256(run / SNAP / "training.pt"):
        command(args, ["replay_e3a_gradients.py", "--run", run, "--out", result], directory / f"{name}.log")


def diagnostics(args, snapshot, digest):
    base = args.out / "diagnostic_a"
    original = base / "original"
    original.mkdir(parents=True, exist_ok=True)
    script = ROOT / "scripts/diagnose_step1_geometry.py"
    command(args, [script, "--merge-only", "--out", original, "--prediction-cache",
                   SFT / "step1_revision/diagnostic_a"], original / "merge.log")
    output = base / "balanced"
    output.mkdir(exist_ok=True)
    contract = dict(weights=digest, training=sha256(snapshot / "training.pt"),
                    labels=sha256(LABELS / "labels.npz"), panel=sha256(PANEL / "panel.json"))
    path = output / "contract.json"
    if ((path.exists() and load(path) != contract) or
            (not path.exists() and any(output.glob("*.npz")))):
        raise ValueError("Mismatched geometry prediction cache")
    evaluate.write_json(path, contract)
    argv = [script, "--snapshot", snapshot, "--out", output, "--recall-reference", original / "summary.json"]
    if not (output / "summary.json").exists():
        with ExitStack() as stack:
            processes = []
            for i, gpu in enumerate(args.gpus):
                log = stack.enter_context((output / f"shard_{i}.log").open("a"))
                proc = subprocess.Popen([args.model_python, "-u", *argv, "--num-shards", str(len(args.gpus)),
                                         "--shard-id", str(i)], cwd=ROOT, env=os.environ | {"CUDA_VISIBLE_DEVICES": gpu},
                                        stdout=log, stderr=subprocess.STDOUT)
                processes.append(stack.enter_context(proc))
            codes = [p.wait() for p in processes]
            if any(codes):
                raise RuntimeError(f"Geometry inference failed, see {output} for shard logs: {codes}")
    command(args, [*argv, "--merge-only"], output / "merge.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="Verify archived inputs only")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.model_python = Path(sys.executable)
    args.habitat_python = Path(evaluate.default_python("glancenav-habitat"))
    os.environ.update(TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", HF_HUB_OFFLINE="1",
                      PYTORCH_ALLOC_CONF="expandable_segments:True")
    panel, train, order = verify()
    if args.dry_run:
        print(f"Frozen inputs verified: {len(train)} training episodes, exact 200+200, output {args.out}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.out / "report.md").is_file():
            evaluate.log("Report already published", args.out / "report.md")
            return
        report = inspect_gpus()
        evaluate.write_json(args.out / "gpu_preflight.json", report)
        args.gpus = select_gpus(report, 8, requested=4)
        evaluate.log("Using four GPUs", args.gpus)
        replay(args, "original", E3A)
        training = experiment(args, order)
        snapshot = training / SNAP
        digest = sha256(snapshot / "checkpoint/model.safetensors")
        batch.evaluate_snapshot(args, "", panel, snapshot / "checkpoint")
        for ds in ("r2r", "rxr"):
            contract = load(args.out / "dev_exact" / ds / "merged/evaluation_contract.json")
            if contract["weights_sha256"] != digest:
                raise ValueError("Exact evaluation weights differ from the selected snapshot")
        replay(args, "balanced", training)
        diagnostics(args, snapshot, digest)
        from report_e3a_balanced import publish
        publish(args.out, panel, E1B, E3A)
        evaluate.log("Report published", args.out / "report.md")


if __name__ == "__main__":
    main()
