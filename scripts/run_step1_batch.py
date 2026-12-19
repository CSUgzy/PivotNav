#!/usr/bin/env python3
"""Run E0, E1a and E1b to step 512 and evaluate each on the frozen exact panel."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import subprocess

import evaluate
import stage0
from stage0_report import compare

ROOT = evaluate.ROOT
RESULTS = ROOT / "results/sft"
PREFLIGHT = RESULTS / "step1_preflight"
TRAIN_LIST = PREFLIGHT / "train_4096.json"
CALIBRATION = stage0.JOINT / "calibration.json"
CONFIG = ROOT / "configs/train/sft.json"
BASE = ROOT / "checkpoints/Qwen3.5-4B"
STOP = 512
TOTAL = 1024
ARMS = {
    "E0": ("lora", ()),
    "E1a": ("merger", ()),
    "E1b": ("gdn", ("--gdn-weight-decay", "0")),
}


def canonical_sha256(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def verify_panel():
    panel = stage0.load(stage0.OUT / "panel.json")
    if panel["annotation_split"] != "train" or panel["inference"] != "exact" or panel["max_steps"] != 500:
        raise ValueError("Stage 0 panel protocol differs from the exact development evaluation")
    for dataset, spec in evaluate.DATASETS.items():
        cohort = panel["datasets"][dataset]
        ids = [row["episode_id"] for row in cohort["episodes"]]
        ids_file = stage0.OUT / f"dev_{dataset}_ids.json"
        if len(set(ids)) != 200 or ids != stage0.load(ids_file):
            raise ValueError(f"Panel membership differs in {ids_file}")
        root = stage0.DATA
        annotation = root / spec["data"].format(split="train", role="guide")
        gt = annotation.with_name(annotation.name.replace(".json.gz", "_gt.json.gz"))
        config = evaluate.CONFIGS / cohort["habitat_config"]
        for path, key in ((annotation, "annotation_sha256"), (gt, "gt_sha256"),
                          (config, "habitat_config_sha256")):
            if stage0.sha256(path) != cohort[key]:
                raise ValueError(f"Frozen panel input changed: {path}")
    return panel


def verify_inputs():
    frozen = stage0.load(PREFLIGHT / "manifest.json")
    panel = verify_panel()
    uids = stage0.load(TRAIN_LIST)
    if len(uids) != 4096 or len(set(uids)) != 4096 or frozen["batch_size"] != 8:
        raise ValueError("Expected the frozen 4,096-episode list and a global batch of eight")
    if stage0.sha256(TRAIN_LIST) != frozen["train_list_sha256"]:
        raise ValueError(f"Training list hash changed: {TRAIN_LIST}")
    if stage0.sha256(stage0.INDEX) != frozen["index_sha256"] or panel["index_sha256"] != frozen["index_sha256"]:
        raise ValueError(f"Training index differs from the frozen input: {stage0.INDEX}")
    if canonical_sha256(stage0.load(CALIBRATION)) != frozen["fixed_calibration_sha256"]:
        raise ValueError(f"Calibration differs from the frozen update schedule inputs: {CALIBRATION}")
    order = sorted(uids)
    random.Random(frozen["seed"]).shuffle(order)
    if canonical_sha256(order) != frozen["epoch_0_permutation_sha256"]:
        raise ValueError("First-epoch sampling order differs from the frozen permutation")
    return frozen, panel, uids, order


def training_command(args, arm, seed):
    native, extra = ARMS[arm]
    return [
        str(args.model_python), "-u", str(ROOT / "scripts/train_sft.py"),
        "--out", str(args.out / arm),
        "--index", str(stage0.INDEX), "--data-root", str(stage0.DATA),
        "--base-model", str(BASE), "--config", str(CONFIG),
        "--dataset", "both", "--train-list", str(TRAIN_LIST),
        "--fixed-calibration", str(CALIBRATION), "--require-complete",
        "--seed", str(seed), "--rank", "32", "--alpha", "64", "--transition-weight", "1",
        "--accumulate", "8", "--lr", "0.0001", "--weight-decay", "0.01", "--warmup", "0.05",
        "--updates", str(TOTAL), "--stop-after", str(STOP),
        "--export-every", str(STOP), "--save-every", "64", "--eval-every", "128",
        "--native-parameters", native, *extra, "--gpus", str(len(args.gpus)), "--resume",
    ]


def verify_snapshot(args, arm, frozen, uids, order, snapshot):
    export = stage0.load(snapshot / "checkpoint/sft_run.json")
    run = stage0.load(args.out / arm / "run.json")
    if export != (run | {"step": STOP, "shared_text_weights": True}):
        raise ValueError(f"{snapshot} does not identify the expected step-{STOP} export")
    config = run["args"]
    if (run["train"] != uids or run["index_sha256"] != frozen["index_sha256"]
            or run["calibration_sha256"] != frozen["fixed_calibration_sha256"]
            or config["updates"] != TOTAL or config["accumulate"] != 8 or config["rank"] != 32
            or config["seed"] != frozen["seed"] or config.get("transition_weight", 1) != 1
            or config.get("init_checkpoint") or config.get("native_parameters", "lora") != ARMS[arm][0]):
        raise ValueError(f"Training contract differs for arm {arm}")
    if arm in ("E1a", "E1b"):
        name, peak_lr = ("merger", 2e-5) if arm == "E1a" else ("gdn", 1e-5)
        groups = [group for key, group in run["optimizer_groups"].items() if key.startswith(f"{name}_")]
        if not groups or any(group["peak_lr"] != peak_lr for group in groups):
            raise ValueError(f"{arm} requires peak LR {peak_lr} for {name}")
        if arm == "E1b" and any(group["decay"] != 0 for group in groups):
            raise ValueError("E1b requires zero native GDN decay")
    journal = args.out / arm / "training_metrics.jsonl"
    rows = [row for row in stage0.journal(journal) if row["step"] <= STOP]
    if ([row["step"] for row in rows] != list(range(1, STOP + 1))
            or [uid for row in rows for uid in row["episodes"]] != order):
        raise ValueError(f"Training journal did not consume the frozen first epoch: {journal}")


def evaluate_snapshot(args, arm, panel, checkpoint, *, frame_selector="checkpoint", report_frames=False,
                      output_directory="dev_exact"):
    plans, jobs = [], []
    for dataset, spec in evaluate.DATASETS.items():
        cohort = panel["datasets"][dataset]
        out = args.out / arm / output_directory / dataset
        launch = stage0.evaluation_args(args, dataset, checkpoint, out)
        launch.stream_worker_logs = True
        launch.evaluator_source = getattr(args, "evaluator_source", None)
        launch.frame_selector = frame_selector
        launch.report_frames = report_frames
        ids = [row["episode_id"] for row in cohort["episodes"]]
        group = "rxr_rxrce_agent" if dataset == "rxr" else "r2r"
        groups = [(group, cohort["habitat_config"], ids)]
        template = str(stage0.DATA / spec["data"])
        jobs.extend(evaluate.plan_jobs(launch, groups, template))
        plans.append((launch, groups, ids, template))
    failed = evaluate.run_jobs(launch, jobs)
    if failed:
        raise RuntimeError(f"{arm} exact evaluation has unfinished shards: {failed}")
    result = {}
    for launch, groups, ids, template in plans:
        summary = evaluate.merge(launch, groups, ids, template)
        contract = stage0.load(launch.out / "merged/evaluation_contract.json")
        if contract.get("fast_inference") or contract["episode_ids"] != ids:
            raise ValueError(f"Exact panel contract changed in {launch.out}")
        evaluate.report(launch, summary)
        result[launch.dataset] = summary
    return result


def run(args, frozen, panel, uids, order):
    for python in (args.model_python, args.habitat_python):
        if not python.is_file():
            raise FileNotFoundError(python)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=",".join(args.gpus),
               HF_HUB_OFFLINE="1", PYTORCH_ALLOC_CONF="expandable_segments:True",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", LP_NUM_THREADS="1")
    count = subprocess.check_output(
        [str(args.model_python), "-c", "import torch; print(torch.cuda.device_count())"], env=env, text=True)
    if int(count) != len(args.gpus):
        raise ValueError(f"Requested CUDA devices {args.gpus}; the training process sees {count.strip()}")
    subprocess.run([str(args.habitat_python), "-c", "import habitat, habitat_sim"], env=env, check=True)

    summaries = {}
    for arm in ARMS:
        out = args.out / arm
        snapshot = out / "snapshots" / f"step_{STOP:06d}"
        checkpoint = snapshot / "checkpoint"
        required = (snapshot / "training.pt", checkpoint / "model.safetensors",
                    checkpoint / "navigation.json", checkpoint / "sft_run.json")
        if not all(p.is_file() for p in required):
            out.mkdir(parents=True, exist_ok=True)
            command = training_command(args, arm, frozen["seed"])
            evaluate.log(arm, shlex.join(command))
            with (out / "train.log").open("a") as log:
                with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, errors="replace") as process:
                    evaluate.relay_log(process.stdout, log)
                    if status := process.wait():
                        raise subprocess.CalledProcessError(status, command)
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise RuntimeError(f"{arm} paused without a complete step-{STOP} snapshot: {missing}")
        verify_snapshot(args, arm, frozen, uids, order, snapshot)
        summaries[arm] = evaluate_snapshot(args, arm, panel, checkpoint)
        evaluate.write_json(args.out / "summary.json", dict(step=STOP, complete=False, results=summaries))

    paired = {}
    for dataset in evaluate.DATASETS:
        rows = {}
        for arm in ARMS:
            path = args.out / arm / "dev_exact" / dataset / "merged/episodes.jsonl"
            rows[arm] = {row["episode_id"]: row for row in stage0.journal(path)}
        paired[dataset] = {arm: compare(rows["E0"], rows[arm]) for arm in ("E1a", "E1b")}
    evaluate.write_json(args.out / "summary.json",
                        dict(step=STOP, complete=True, results=summaries, paired_vs_E0=paired))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    default_gpus = ",".join(visible.split(",")[:4]) if visible else "0,1,2,3"
    parser.add_argument("--gpus", default=default_gpus, help="CUDA GPU IDs or UUIDs, separated by commas")
    parser.add_argument("--workers-per-gpu", type=int, default=4, help="Exact evaluation workers per GPU")
    parser.add_argument("--out", type=Path, default=RESULTS / "step1_first_batch")
    parser.add_argument("--model-python", type=Path, default=Path(evaluate.default_python("glancenav")))
    parser.add_argument("--habitat-python", type=Path, default=Path(evaluate.default_python("glancenav-habitat")))
    parser.add_argument("--dry-run", action="store_true", help="Verify frozen inputs and print the plan")
    args = parser.parse_args()
    args.gpus = [gpu.strip() for gpu in args.gpus.split(",")]
    if any(not gpu for gpu in args.gpus) or len(set(args.gpus)) != len(args.gpus):
        parser.error("--gpus must contain unique device IDs")
    if not 1 <= len(args.gpus) <= 8 or args.workers_per_gpu < 1:
        parser.error("Use one to eight GPUs and a positive number of exact workers")
    args.out = args.out.resolve()
    frozen, panel, uids, order = verify_inputs()
    if args.dry_run:
        for arm in ARMS:
            print(shlex.join(["env", f"CUDA_VISIBLE_DEVICES={','.join(args.gpus)}",
                              *training_command(args, arm, frozen["seed"])]))
            print(f"{arm}: step {STOP} → exact, 200 R2R + 200 English RxR → {args.out / arm / 'dev_exact'}")
        return
    for key, value in (("CUDA_DEVICE_ORDER", "PCI_BUS_ID"), ("OMP_NUM_THREADS", "2"), ("LP_NUM_THREADS", "1")):
        os.environ.setdefault(key, value)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, frozen, panel, uids, order)


if __name__ == "__main__":
    main()
