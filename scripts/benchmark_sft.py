#!/usr/bin/env python3
"""Run the Stage 1 memory, throughput, or frozen-panel performance check."""
import argparse
import fcntl
from itertools import count
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import torch

import evaluate
import run_step1_batch as batch
import stage0

from qwen_vl.data.sft_index import load_index
from qwen_vl.runtime import load_model
from qwen_vl.training.adapters import add_adapters, configure_native, optimizer_groups
from qwen_vl.training.forward import action_losses, encode_episode, supervised_forward
from qwen_vl.training.trainer import EpisodeSampler, apply_calibration, memory_artifacts, seed_everything

ROOT = evaluate.ROOT
SFT = ROOT / "results/sft"
WARMUP_STEPS = 8
TIMED_STEPS = 32
BATCH = 8
SEED = 429


def memory(args):
    seed_everything(SEED)
    device = torch.device("cuda", int(args.gpus[0]))
    calibration = stage0.load(batch.CALIBRATION)
    config = stage0.load(batch.CONFIG)
    config["memory"]["artifacts"] = memory_artifacts(calibration["floors"], calibration)
    model, serializer = load_model(config, str(batch.BASE), device=device.index)
    apply_calibration(model, calibration)
    model.train()
    adapters = add_adapters(model, 32, 64)
    native = configure_native(model, "gdn")
    groups = optimizer_groups(adapters, native, 1e-4, .01, model, gdn_weight_decay=0.)
    optimizer = torch.optim.AdamW(groups, lr=1e-4)
    parameters = [p for group in groups for p in group["params"]]

    manifest, episodes = load_index(stage0.INDEX)
    rxr = [episodes[uid] for uid in manifest["split"]["train"] if episodes[uid].dataset == "rxr"]
    longest = max(rxr, key=lambda ep: (len(ep), ep.uid))
    probes = [longest]
    for low, high in ((0, 120), (120, 240)):
        probes.append(max((ep for ep in rxr if low < len(ep) <= high),
                          key=lambda ep: (len(ep), ep.uid)))
    capacity = torch.cuda.get_device_properties(device).total_memory
    rows = []
    report_path = args.out / f"memory_{args.activation_checkpoint}_{args.vision_batch}.json"
    for episode in probes:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start_reserved = torch.cuda.memory_reserved(device)
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        error = None
        try:
            sequence = encode_episode(model, serializer, stage0.DATA, episode, vision_batch=args.vision_batch)
            logits = supervised_forward(model, sequence, activation_checkpoint=args.activation_checkpoint,
                                        deterministic=not args.no_deterministic)
            loss = action_losses(logits, sequence).mean()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize(device)
        except torch.OutOfMemoryError as exc:
            error = str(exc).splitlines()[0]
        reserved = torch.cuda.max_memory_reserved(device)
        row = dict(episode=episode.uid, actions=len(episode), seconds=time.perf_counter() - started,
                   start_reserved_gib=start_reserved / 2**30,
                   allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                   reserved_gib=reserved / 2**30, reserved_fraction=reserved / capacity,
                   passed=error is None and (len(episode) > 240 or reserved <= .85 * capacity))
        if error is None:
            row.update(loss=float(loss.detach()), gradient_norm=float(grad_norm),
                       input_timings=sequence.input_timings)
            del logits, loss, sequence
        else:
            row["oom"] = error
        rows.append(row)
        print(json.dumps(row), flush=True)
        if error is not None:
            break
    evaluate.write_json(report_path,
                        dict(policy=args.activation_checkpoint, vision_batch=args.vision_batch,
                             device=torch.cuda.get_device_name(device), deterministic=not args.no_deterministic,
                             passed=all(row["passed"] for row in rows), episodes=rows))
    return all(row["passed"] for row in rows)


def training_command(args, out, gpu_count, options):
    command = [str(args.model_python), str(ROOT / "scripts/train_sft.py"), "--out", str(out),
               "--index", str(stage0.INDEX), "--base-model", str(batch.BASE), "--config", str(batch.CONFIG),
               "--dataset", "both", "--require-complete", "--fixed-calibration", str(batch.CALIBRATION),
               "--native-parameters", "gdn", "--gdn-weight-decay", "0", "--rank", "32", "--seed", str(SEED),
               "--accumulate", str(BATCH), "--gpus", str(gpu_count),
               "--vision-batch", str(args.vision_batch), "--resume", *options]
    if args.no_deterministic:
        command.append("--no-deterministic")
    return command


def run_training(args, name, options):
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ | dict(CUDA_VISIBLE_DEVICES=",".join(args.gpus),
                            TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", HF_HUB_OFFLINE="1",
                            PYTORCH_ALLOC_CONF="expandable_segments:True")
    if args.mode == "bucket-gate":
        from qwen_vl.training.preflight import triton_cache_dir

        env["TRITON_CACHE_DIR"] = triton_cache_dir(args.gpus, env.get("TRITON_CACHE_DIR"))
        evaluate.log(f"Triton cache {env['TRITON_CACHE_DIR']}")
    command = training_command(args, out, len(args.gpus), options)
    evaluate.log(shlex.join(command))
    with (out / "train.log").open("a") as log:
        print(shlex.join(command), file=log, flush=True)
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return out


def measured_replay(args, name, options, listing, episodes, warm, mega_batch_size):
    cohort = stage0.load(listing)
    steps = len(cohort) // BATCH
    sampler = EpisodeSampler([episodes[uid] for uid in cohort], SEED, BATCH, mega_batch_size=mega_batch_size)
    expected = [[ep.uid for ep in group] for group in sampler.peek_batches(steps)]
    # Exercise each timed shape on its assigned rank in the same process before timing.
    preheat = args.out / f"{name}_preheat.json"
    stage0.freeze(preheat, warm + [uid for group in expected for uid in group])
    warmup_steps = WARMUP_STEPS + steps
    final_step = warmup_steps + steps

    for attempt in count():
        trial = f"{name}_retry{attempt}" if attempt else name
        out = args.out / trial
        journal = out / "training_metrics.jsonl"
        try:
            recorded = list(stage0.journal(journal)) if journal.is_file() else []
        except json.JSONDecodeError:
            continue
        if recorded and recorded[-1]["step"] == final_step:
            break
        # A partial run could have lost its process-local kernel and autotune caches.
        if out.exists():
            continue
        run_training(args, trial, options + [
            "--train-list", str(listing), "--benchmark-warmup-list", str(preheat),
            "--updates", str(final_step + 1), "--stop-after", str(final_step),
            "--eval-every", "0", "--export-every", "0", "--save-every", str(final_step),
        ])
        recorded = list(stage0.journal(journal))
        break

    replay = recorded[WARMUP_STEPS:warmup_steps]
    timed = recorded[warmup_steps:final_step]
    if ([row["step"] for row in recorded] != list(range(1, final_step + 1))
            or [row["episodes"] for row in replay] != expected
            or [row["episodes"] for row in timed] != expected
            or any(warmed["world_size"] != len(args.gpus) or measured["world_size"] != len(args.gpus)
                   or [rank["episodes"] for rank in warmed["rank_metrics"]] !=
                   [rank["episodes"] for rank in measured["rank_metrics"]]
                   for warmed, measured in zip(replay, timed, strict=True))):
        raise ValueError(f"{trial} did not replay the warmed batches on the same ranks")
    return timed


def throughput(args, uids):
    _, episodes = load_index(stage0.INDEX)
    # Interleave length strata before hashing the warmup and measurement cohort separately.
    ordered = sorted(uids, key=lambda uid: (len(episodes[uid]), uid))
    selected = [ordered[(i * len(ordered)) // 448] for i in range(448)]
    warm = [uid for i, uid in enumerate(selected) if i % 7 == 0]
    timed = [uid for i, uid in enumerate(selected) if i % 7 != 0]
    stage0.freeze(args.out / "preheat_64.json", warm)
    stage0.freeze(args.out / "timed_256.json", timed[::3] + timed[1::3])
    stage0.freeze(args.out / "timed_extra_128.json", timed[2::3])
    window = args.mega_batch_size
    grouped = ["--mega-batch-size", str(window)]
    prefetch = ["--prefetch-steps", "1"]
    arms = {
        "original": [],
        "grouped": grouped,
        "prefetch": grouped + prefetch,
    }
    if args.activation_checkpoint != "full":
        arms["adaptive"] = grouped + prefetch + ["--activation-checkpoint", args.activation_checkpoint]
    timed_steps = TIMED_STEPS
    name_suffix = f"{len(args.gpus)}gpu_v{args.vision_batch}_mega{window}_{args.activation_checkpoint}"
    if args.no_deterministic:
        name_suffix += "_nondet"
    name_suffix += "_warm_replay"
    while True:
        reports = {}
        arm_order = list(arms.items())
        if timed_steps > TIMED_STEPS:
            arm_order.reverse()
        for arm, options in arm_order:
            outcomes = []
            # The additional 16 updates use a matched disjoint cohort if a single outlier changes the ordering.
            cohorts = [("timed", "timed_256.json")]
            if timed_steps > TIMED_STEPS:
                cohorts.append(("extra", "timed_extra_128.json"))
            for tag, listing in cohorts:
                name = f"{arm}_{name_suffix}_{tag}"
                outcomes.extend(measured_replay(args, name, options, args.out / listing,
                                                 episodes, warm, 0 if arm == "original" else window))
            reports[arm] = throughput_metrics(outcomes)
            print(arm, json.dumps(reports[arm]), flush=True)
        order = sorted(reports, key=lambda arm: reports[arm]["actions_per_second"])
        trimmed = sorted(reports, key=lambda arm: reports[arm]["trimmed_actions_per_second"])
        if timed_steps > TIMED_STEPS or order == trimmed:
            break
        timed_steps += 16
    evaluate.write_json(args.out / f"throughput_{name_suffix}.json", reports)


def throughput_metrics(rows):
    by_step = sorted(rows, key=lambda row: row["seconds"])
    seconds = [row["seconds"] for row in by_step]
    ranks = [rank for row in rows for rank in row["rank_metrics"]]
    by_rank = [[rank for rank in ranks if rank["rank"] == i] for i in range(rows[0]["world_size"])]

    def rate(records):
        return sum(row["supervised_actions"] for row in records) / sum(row["seconds"] for row in records)

    def wait_p95(records):
        waits = sorted(rank["input_timings"]["wait_seconds"] for rank in records)
        return waits[math.ceil(.95 * len(waits)) - 1]

    return dict(updates=len(rows), actions_per_second=rate(rows), trimmed_actions_per_second=rate(by_step[:-1]),
                p50_seconds=(seconds[(len(seconds) - 1) // 2] + seconds[len(seconds) // 2]) / 2,
                p95_seconds=seconds[math.ceil(.95 * len(seconds)) - 1],
                rank_work_seconds=[sum(rank["episode_work_seconds"] for rank in records) for records in by_rank],
                rank_actions=[sum(rank["supervised_actions"] for rank in records) for records in by_rank],
                input_seconds_per_rank=[{key: sum(rank["input_timings"][key] for rank in records)
                                         for key in ("read_decode_seconds", "processor_seconds", "wait_seconds")}
                                        for records in by_rank],
                wait_p95_seconds_per_rank=[wait_p95(records) for records in by_rank],
                peak_reserved_gib=max(r["peak_reserved_gib"] for r in rows),
                peak_host_rss_gib_per_rank=[max(rank["host_peak_rss_bytes"] for rank in records) / 2**30
                                            for records in by_rank],
                peak_prefetch_bytes_per_rank=[max(rank["prefetch_peak_bytes"] for rank in records)
                                              for records in by_rank])


def quality(args, panel):
    baseline = SFT / "step1_first_batch/E1b/dev_exact"
    reference = {ds: stage0.load(baseline / ds / "merged/summary.json") for ds in ("r2r", "rxr")}
    for window in (256, 128, 64):
        name = f"quality_mega{window}_v{args.vision_batch}_{args.activation_checkpoint}"
        if args.no_deterministic:
            name += "_nondet"
        checkpoint = args.out / name / "snapshots/step_000512/checkpoint"
        if not (checkpoint / "model.safetensors").is_file():
            run_training(args, name, ["--train-list", str(batch.TRAIN_LIST), "--mega-batch-size", str(window),
                                      "--prefetch-steps", "1", "--activation-checkpoint", args.activation_checkpoint,
                                      "--updates", "1024", "--stop-after", "512", "--snapshot-steps", "512",
                                      "--eval-every", "128", "--export-every", "0"])
        results = batch.evaluate_snapshot(args, name, panel, checkpoint)
        delta = dict(r2r_sr=results["r2r"]["sr"] - reference["r2r"]["sr"],
                     rxr_sr=results["rxr"]["sr"] - reference["rxr"]["sr"],
                     rxr_ndtw=results["rxr"]["ndtw"] - reference["rxr"]["ndtw"])
        eligible = (all(value >= -.01 - 1e-12 for value in delta.values())
                    and all(row["complete"] and not row["failures"] and not row["invalid_responses"]
                            for row in results.values()))
        report = dict(window=window, passed=eligible, deltas=delta, summary=results)
        evaluate.write_json(args.out / name / "decision.json", report)
        if eligible:
            break
    chosen = window if eligible else 0
    options = ["--epochs", "1", "--mega-batch-size", str(chosen), "--prefetch-steps", "1",
               "--activation-checkpoint", args.activation_checkpoint, "--export-every", "0",
               "--snapshot-steps", "3000", "3200", "3400", "3500", "3592"]
    commands = {str(gpus): shlex.join(training_command(args, args.out / f"full_stage1_{gpus}gpu", gpus, options))
                for gpus in (4, 8)}
    evaluate.write_json(args.out / "quality_selection.json",
                        dict(mega_batch_size=chosen, comparison=report, commands=commands))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("memory", "throughput", "quality", "dagger-branch", "bucket-gate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--model-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--habitat-python", type=Path, default=Path(evaluate.default_python("glancenav-habitat")))
    parser.add_argument("--activation-checkpoint", choices=("full", "adaptive", "adaptive-attention"))
    parser.add_argument("--vision-batch", type=int, default=32)
    parser.add_argument("--mega-batch-size", type=int, choices=(64, 128, 256, 512), default=256)
    parser.add_argument("--no-deterministic", action="store_true")
    parser.add_argument("--checkpoint", type=Path, help="Engineering-test S1 snapshot for dagger-branch")
    parser.add_argument("--episode", help="Optional frozen RxR training UID with at least 576 actions")
    parser.add_argument("--branch-mode", choices=("both", "decoder", "end_to_end"), default="both")
    parser.add_argument("--branch-warmup", type=int, default=2)
    parser.add_argument("--branch-repeats", type=int, default=5)
    parser.add_argument("--branch-block", type=int, choices=(4, 8, 16), default=16)
    parser.add_argument("--branch-short-only", action="store_true")
    from benchmark_dagger_branch import CASES

    parser.add_argument("--branch-case", action="append", choices=tuple(case[0] for case in CASES),
                        help="Measure the named case plus the 500-step baseline. May be repeated")
    parser.add_argument("--no-branch-profile", action="store_false", dest="branch_profile")
    parser.add_argument("--dry-run", action="store_true", help="Verify and print the four-GPU bucket-gate commands")
    args = parser.parse_args()
    args.activation_checkpoint = args.activation_checkpoint or ("adaptive" if args.mode == "memory" else "full")
    args.gpus = args.gpus.split(",")
    if not all(gpu.isdigit() for gpu in args.gpus) or len(set(args.gpus)) != len(args.gpus):
        parser.error("Expected distinct GPU IDs")
    if args.mode == "memory" and len(args.gpus) != 1:
        parser.error("Pass one GPU ID per allocator pressure check")
    if not args.workers_per_gpu > 0 or not args.vision_batch > 0:
        parser.error("Vision batch and worker count must be positive")
    if args.mode == "dagger-branch":
        if len(args.gpus) != 1 or args.checkpoint is None or args.activation_checkpoint != "full":
            parser.error("dagger-branch requires one H200, --checkpoint and full activation checkpointing")
        if args.branch_warmup < 0 or args.branch_repeats < 1:
            parser.error("Expected nonnegative warmups and positive repetitions")
    if args.mode == "bucket-gate" and (len(args.gpus) != 4 or args.activation_checkpoint != "full"
                                      or args.no_deterministic or args.vision_batch != 32):
        parser.error("bucket-gate requires four GPUs, deterministic attention, full checkpointing and vision batch 32")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "dagger-branch":
            from benchmark_dagger_branch import benchmark

            if not benchmark(args):
                raise SystemExit("DAgger branch benchmark did not pass")
        elif args.mode == "bucket-gate":
            from benchmark_bucket_gate import bucket_gate

            if not bucket_gate(args):
                raise SystemExit("4K bucket gate did not pass")
        elif args.mode == "memory":
            if not memory(args):
                raise SystemExit("Activation checkpoint policy exceeded the memory limit")
        else:
            _, panel, uids, _ = batch.verify_inputs()
            if args.mode == "throughput":
                throughput(args, uids)
            else:
                quality(args, panel)


if __name__ == "__main__":
    main()
