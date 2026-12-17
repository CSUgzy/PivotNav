#!/usr/bin/env python3
"""Train a Stage 1 GlanceNav SFT checkpoint on one node."""

import argparse
import fcntl
import json
import logging
import math
import os
import shlex
import shutil
import socket
import sys
import time
from copy import deepcopy
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from torch.distributed.elastic.multiprocessing.errors import record

from qwen_vl.contracts import HABITAT_IDS
from PIL import Image

from qwen_vl.data.sft_actions import replay_geometry
from qwen_vl.data.sft_index import context_contract, load_index
from qwen_vl.eval.habitat_r2r import atomic_json, sha256
from qwen_vl.memory.contract import MIN_DRIFT_FLOOR, QWEN35_4B_PAIRS, canonical_sha256
from qwen_vl.training.adapters import (
    add_adapters, configure_native, export_merged_checkpoint, optimizer_groups, shared_text_weights,
)
from qwen_vl.training.geometry import COMPONENT_STEPS, GRADIENT_MONITOR_STEPS, MAX_REFERENCE_ERROR_M, RECIPES, GeometryTask
from qwen_vl.memory.query import frame_selection
from qwen_vl.training.distributed import TrainingProcess, launch_workers
from qwen_vl.training.forward import encode_episode
from qwen_vl.training.prefetch import ObservationPrefetch, observation_bytes
from qwen_vl.training.preflight import (
    DEFAULT_MIN_FREE_GIB, describe_gpu, inspect_gpus, minimum_free_gib, select_gpus, triton_cache_dir,
)
from qwen_vl.training.resume import import_state, resume_origin, training_contract
from qwen_vl.training.trainer import (
    EpisodeSampler, apply_calibration, balanced_dev, calibrate, calibration_episodes,
    collect_norms, drift_alerts, evaluate_accuracy,
    memory_artifacts, persistent_zero_stop, resolve_floor_scale, seed_everything, shortest, summarize_norms, train,
)

logger = logging.getLogger("qwen_vl.training")
GPU_LAUNCH_VALUES = {"gpus", "gpu_policy", "min_gpus", "max_gpus", "gpu_min_free_gib"}


def configure_logging(out):
    directory = (out / "logs").resolve()
    directory.mkdir(parents=True, exist_ok=True)
    role = f"rank-{int(os.environ['RANK'])}" if "RANK" in os.environ else "launcher"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = directory / f"{stamp}-{role}-{os.getpid()}.log"
    formatter = logging.Formatter(f"%(asctime)s %(levelname)s [{role}] %(message)s",
                                  datefmt="%Y-%m-%dT%H:%M:%S%z")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return path


def gpu_count(value):
    return value if value == "auto" else int(value)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=ROOT / "results/sft/episodes_v2.json")
    parser.add_argument("--s2-index", type=Path, help="Frozen mixed DAgger index directory or manifest.json")
    parser.add_argument("--supervision", choices=("expert", "executed", "matched_expert"),
                        help="DAgger target policy (default: expert)")
    parser.add_argument("--repeated-forward-turn-weight", type=float,
                        help="CE weight after the first same-direction turn label on uninterrupted policy FORWARD steps")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train/sft.json")
    parser.add_argument("--base-model", type=Path, default=ROOT / "checkpoints/Qwen3.5-4B")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Initialize a fresh LoRA and optimizer on a merged SFT checkpoint with its frozen calibration")
    parser.add_argument("--native-parameters", choices=("lora", "merger", "gdn", "merger-gdn"),
                        help="Train the selected native modules alongside LoRA (default: lora)")
    parser.add_argument("--fixed-calibration", type=Path,
                        help="Reuse the given drift floors while starting from the base model")
    parser.add_argument("--geometry-labels", type=Path, help="Training archive for E3a auxiliary supervision")
    parser.add_argument("--geometry-layer", type=int)
    parser.add_argument("--geometry-recipe", choices=RECIPES, help="Defaults to original or inherits on resume")
    parser.add_argument("--geometry-loss-weight", type=float)
    parser.add_argument("--frame-selector", choices=("s8n", "query"))
    parser.add_argument("--transition-weight", type=float,
                        help="Relative loss weight when the expert action changes (default: 1)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--export", type=Path, help="Defaults to <out>/checkpoint")
    parser.add_argument("--dataset", choices=("r2r", "rxr", "both"))
    parser.add_argument("--smoke", action="store_true",
                        help="Use only 8 short R2R training episodes for overfit diagnostics")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--dev-limit", type=int, default=0)
    parser.add_argument("--skip-post-training-dev", action="store_true",
                        help="Skip the full dev pass after strict checkpoint reload")
    parser.add_argument("--train-list", type=Path, help="JSON array of training episode UIDs")
    parser.add_argument("--dev-list", type=Path, help="JSON array of development episode UIDs")
    parser.add_argument("--require-complete", action="store_true",
                        help="Require every official episode except context-overflow exclusions")
    parser.add_argument("--attention", choices=("dense", "sparse"), default="sparse")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--epochs", type=int, help="Number of full passes over the selected training episodes")
    duration.add_argument("--updates", type=int, help="Number of optimizer updates (default: one epoch, or 80 for --smoke)")
    parser.add_argument("--stop-after", type=int, help="Pause after this absolute optimizer update")
    parser.add_argument("--accumulate", type=int)
    parser.add_argument("--mega-batch-size", type=int,
                        help="Length-group this many episodes at a time (default: 0, or inherit on resume)")
    parser.add_argument("--benchmark-warmup-list", type=Path,
                        help="Process these episodes in order before the first timed benchmark epoch")
    parser.add_argument("--gpus", type=gpu_count, metavar="N|auto",
                        help="Number of local GPUs, or auto to select healthy GPUs (default: 1)")
    parser.add_argument("--health-check", action="store_true", help="Require N healthy GPUs for a fixed GPU count")
    parser.add_argument("--gpu-policy", choices=("balanced", "max"),
                        help="Selection policy for --gpus auto (default: balanced)")
    parser.add_argument("--min-gpus", type=int, help="Minimum healthy GPUs for --gpus auto (default: 2, or 1 for batch 1)")
    parser.add_argument("--max-gpus", type=int, help="Maximum GPUs for --gpus auto (default: global batch size)")
    parser.add_argument("--gpu-min-free-gib", type=minimum_free_gib,
                        help="Minimum free VRAM per card for GPU preflight (default: 100 GiB)")
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--eval-every", type=int, help="0 disables periodic dev evaluation")
    parser.add_argument("--dev-steps", type=int, nargs="+", default=(),
                        help="Also run development probes at these absolute updates, including the final update")
    parser.add_argument("--export-every", type=int, default=500, help="0 disables intermediate exports")
    parser.add_argument("--snapshot-steps", type=int, nargs="+", default=(),
                        help="Keep resumable exports at these absolute updates, including the last update")
    parser.add_argument("--rank", type=int)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--warmup", type=float, help="Fraction of updates used for linear warmup")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gdn-lr", type=float, help="Native GDN peak LR (SFT: 1e-5, DAgger: 3e-6)")
    parser.add_argument("--gdn-weight-decay", type=float,
                        help="Decay on native GDN convolution weights (default: 0.01, or inherit on resume)")
    parser.add_argument("--seed", type=int, default=429)
    parser.add_argument("--calibration-episodes", type=int)
    parser.add_argument("--calibration-steps", type=int)
    parser.add_argument("--drift-floor-scale", type=float,
                        help="Multiplier on the pooled p05 norm (new run: 0.5; resume: inherit)")
    parser.add_argument("--vision-batch", type=int, default=32)
    parser.add_argument("--frame-workers", type=int, default=4, help="0 reads and processes frames inline")
    parser.add_argument("--prefetch-steps", type=int, choices=(0, 1, 2),
                        help="CPU observation lookahead in optimizer steps")
    parser.add_argument("--prefetch-host-mib", type=int, default=2048, help="CPU tensor budget per rank")
    parser.add_argument("--activation-checkpoint", choices=("full", "adaptive", "adaptive-attention"),
                        default="full", help="Decoder activation recomputation policy")
    parser.add_argument("--drift-batch", type=int, default=16, help="1 uses per-segment scoring")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                        help="Use deterministic FlashAttention backward")
    parser.add_argument("--profile", action="store_true", help="Record synchronized component timings")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true",
                        help="Resume from <out>/training.pt or start at step 0 if no training progress exists")
    resume.add_argument("--resume-from", type=Path, help="Start in a fresh --out from an existing state")
    args = parser.parse_args()
    args.dataset = args.dataset or ("both" if args.s2_index else "r2r")
    for name, smoke, formal in (
        ("accumulate", 1, 8), ("rank", 8, 32), ("lr", 3e-4, 3e-5 if args.s2_index else 1e-4), ("warmup", 0., 0.05),
        ("calibration_episodes", 4, 64), ("calibration_steps", 12, 128),
    ):
        if getattr(args, name) is None:
            setattr(args, name, smoke if args.smoke else formal)
    if args.alpha is None:
        args.alpha = 2 * args.rank
    if args.save_every is None:
        args.save_every = 64 if args.s2_index else 100
    if args.eval_every is None:
        args.eval_every = 128 if args.s2_index else 200
    if args.prefetch_steps is None:
        args.prefetch_steps = int(bool(args.s2_index))
    if args.s2_index:
        if args.smoke or args.train_limit or args.train_list or args.benchmark_warmup_list:
            parser.error("--s2-index consumes the frozen mixed training selection")
        if args.dataset != "both":
            parser.error("--s2-index requires --dataset both")
        if args.activation_checkpoint != "full":
            parser.error("--s2-index requires full activation checkpointing")
    elif args.supervision is not None:
        parser.error("--supervision applies only with --s2-index")
    if args.repeated_forward_turn_weight is not None and (
            not args.s2_index or args.supervision not in (None, "expert")
            or not 0. <= args.repeated_forward_turn_weight <= 1.):
        parser.error("--repeated-forward-turn-weight requires expert DAgger supervision and a weight in [0, 1]")
    if args.gdn_lr is not None and (not math.isfinite(args.gdn_lr) or args.gdn_lr <= 0):
        parser.error("--gdn-lr must be positive and finite")
    if min(args.dev_steps, default=0) < 0:
        parser.error("--dev-steps must be nonnegative")
    args.dev_steps = sorted(set(args.dev_steps))
    positive = (args.accumulate, args.save_every, args.rank, args.vision_batch, args.drift_batch,
                args.calibration_episodes, args.calibration_steps, args.prefetch_host_mib)
    nonnegative = (args.train_limit, args.dev_limit, args.eval_every, args.export_every,
                   args.frame_workers)
    if min(positive) < 1 or min(nonnegative) < 0:
        parser.error("Invalid episode, batch, checkpoint, or LoRA size")
    if args.mega_batch_size is not None and (args.mega_batch_size < 0 or args.mega_batch_size % args.accumulate):
        parser.error("--mega-batch-size must be zero or a multiple of --accumulate")
    if any(value is not None and value < 1 for value in (args.epochs, args.updates, args.stop_after)):
        parser.error("--epochs, --updates and --stop-after must be positive")
    if args.benchmark_warmup_list is not None and args.updates is None:
        parser.error("--benchmark-warmup-list requires an explicit --updates")
    if args.seed not in range(2**32):
        parser.error("Invalid seed")
    if args.transition_weight is not None and (not math.isfinite(args.transition_weight) or args.transition_weight <= 0):
        parser.error("--transition-weight must be positive and finite")
    if isinstance(args.gpus, int) and args.gpus < 1:
        parser.error("--gpus must be a positive integer or auto")
    if args.gpus != "auto" and any(value is not None for value in (args.gpu_policy, args.min_gpus, args.max_gpus)):
        parser.error("--gpu-policy, --min-gpus and --max-gpus require --gpus auto")
    if any(value is not None and value < 1 for value in (args.min_gpus, args.max_gpus)):
        parser.error("--min-gpus and --max-gpus must be positive")
    if args.min_gpus is not None and args.max_gpus is not None and args.min_gpus > args.max_gpus:
        parser.error("--min-gpus cannot exceed --max-gpus")
    if args.gpu_min_free_gib is not None and args.gpus != "auto" and not args.health_check:
        parser.error("--gpu-min-free-gib requires GPU preflight")
    if (not all(map(math.isfinite, (args.alpha, args.lr, args.weight_decay, args.warmup)))
            or min(args.alpha, args.lr) <= 0 or args.weight_decay < 0
            or not 0 <= args.warmup < 1):
        parser.error("Invalid LoRA scale or optimizer hyperparameters")
    if args.gdn_weight_decay is not None and (not math.isfinite(args.gdn_weight_decay)
                                              or args.gdn_weight_decay < 0):
        parser.error("--gdn-weight-decay must be finite and nonnegative")
    if ((args.geometry_layer is not None and args.geometry_layer < 0)
            or (args.geometry_loss_weight is not None and
                (not math.isfinite(args.geometry_loss_weight) or args.geometry_loss_weight <= 0))):
        parser.error("Geometry requires a nonnegative GDN layer and a finite positive weight")
    if args.init_checkpoint and args.fixed_calibration:
        parser.error("--init-checkpoint already supplies frozen calibration")
    if args.smoke and (args.train_limit or args.train_list or args.dataset != "r2r"):
        parser.error("--smoke selects its own eight short R2R training episodes")
    if args.drift_floor_scale is not None and (not math.isfinite(args.drift_floor_scale)
                                              or args.drift_floor_scale <= 0):
        parser.error("--drift-floor-scale must be positive and finite")
    return args


def read_origin(args):
    """Resolve the training start while rank 0 holds the output directory lock."""
    run_path = args.out / "run.json"
    if args.resume_from:
        if run_path.exists():
            raise FileExistsError(f"Use a new destination for --resume-from: {args.out}")
        origin = resume_origin(args.resume_from)
        return origin, json.loads((origin / "run.json").read_text()), True

    checkpoint = args.out / "training.pt"
    if args.resume and checkpoint.is_file():
        logger.info("Found training checkpoint %s", checkpoint.resolve())
        return args.out, json.loads(run_path.read_text()), True
    if not args.resume:
        if run_path.exists() or args.export.exists() or checkpoint.exists():
            raise FileExistsError(f"Run or export already exists under {args.out}. Use --resume.")
        return args.out, None, False

    journal = args.out / "training_metrics.jsonl"
    if (checkpoint.exists() or args.export.exists()
            or (journal.exists() and journal.stat().st_size > 0)
            or any((args.out / name).exists() for name in (
                "snapshots", "checkpoint", "verification.json", "resume_import.json", ".resume-import-pending.json",
            ))):
        raise FileNotFoundError(f"No usable training checkpoint at {checkpoint.resolve()} with existing training "
                                "artifacts. Restore a checkpoint or use a new --out.")
    previous = json.loads(run_path.read_text()) if run_path.exists() else None
    logger.info("No training checkpoint at %s. Starting from step 0.", checkpoint.resolve())
    return args.out, previous, False


def execute(args, process):
    # Model imports can initialize CUDA. Wait until the launcher has selected the devices.
    from qwen_vl.runtime import load_checkpoint, load_model

    started = time.monotonic()
    logger.info("Reading SFT index %s", args.index.resolve())
    if args.s2_index:
        from qwen_vl.data.dagger_index import load_dagger_index

        manifest, episodes = load_dagger_index(args.s2_index, expected_parent=args.index)
    else:
        manifest, episodes = load_index(args.index)
    logger.info("SFT index v%s loaded in %.1fs (indexed=%d anomalies=%d)",
                manifest["version"], time.monotonic() - started, len(episodes),
                len(manifest.get("anomalies", ())))
    datasets = ("r2r", "rxr") if args.dataset == "both" else (args.dataset,)
    if manifest["version"] != 2 and not args.smoke:
        raise ValueError("Stage 1 training requires a v2 index built from 79-degree replays")
    if manifest["version"] == 2:
        for dataset in datasets:
            geometry = manifest["geometry"].get(dataset, {})
            if any(geometry.get(k) != v for k, v in replay_geometry(dataset).items()):
                raise ValueError(f"Invalid replay geometry for {dataset}")
    if args.require_complete:
        remaining = [row for row in manifest["anomalies"]
                     if row["dataset"] in datasets and row.get("code") != "context_overflow"]
        if remaining:
            raise ValueError(f"Index has {len(remaining)} unresolved episodes, first is {remaining[0]}")

    def select(partition, list_path=None):
        available = [uid for uid in manifest["split"][partition] if episodes[uid].dataset in datasets]
        if list_path is None:
            return [episodes[uid] for uid in available]
        wanted = json.loads(list_path.read_text())
        if not isinstance(wanted, list) or not wanted or len(wanted) != len(set(wanted)):
            raise ValueError(f"{list_path} must contain a non-empty list of unique UIDs")
        missing = set(wanted) - set(available)
        if missing:
            raise ValueError(f"{list_path} has unavailable {partition} UIDs: {sorted(missing)[:8]}")
        return [episodes[uid] for uid in wanted]

    train_set, dev_set = select("train", args.train_list), select("dev", args.dev_list)
    preheat = select("train", args.benchmark_warmup_list) if args.benchmark_warmup_list else []
    run_path = args.out / "run.json"
    args.export = args.export or args.out / "checkpoint"

    origin, previous, args.resume = process.primary_call(read_origin, args)
    saved_args = previous["args"] if previous is not None else {}
    if args.s2_index and args.supervision is None:
        args.supervision = saved_args.get("supervision", "expert")
    if args.repeated_forward_turn_weight is None:
        args.repeated_forward_turn_weight = saved_args.get("repeated_forward_turn_weight")
    if args.repeated_forward_turn_weight is not None and (not args.s2_index or args.supervision != "expert"):
        raise ValueError("Repeated forward-turn weighting requires expert DAgger supervision")
    if args.mega_batch_size is None:
        args.mega_batch_size = saved_args.get("mega_batch_size", 0)
    if previous is not None and args.mega_batch_size != saved_args.get("mega_batch_size", 0):
        raise ValueError("Resume requires the original --mega-batch-size")
    if args.init_checkpoint is None and saved_args.get("init_checkpoint"):
        args.init_checkpoint = Path(saved_args["init_checkpoint"])
    if args.native_parameters is None:
        args.native_parameters = saved_args.get("native_parameters", "gdn" if args.s2_index else "lora")
    if args.gdn_weight_decay is None:
        args.gdn_weight_decay = saved_args.get("gdn_weight_decay", 0. if args.s2_index else None)
    if args.gdn_lr is None:
        args.gdn_lr = saved_args.get("gdn_lr", 3e-6 if args.s2_index else None)
    if (args.gdn_lr is not None or args.gdn_weight_decay is not None) and args.native_parameters not in ("gdn", "merger-gdn"):
        raise ValueError("--gdn-lr and --gdn-weight-decay require native GDN parameters")
    if args.fixed_calibration is None and saved_args.get("fixed_calibration"):
        args.fixed_calibration = Path(saved_args["fixed_calibration"])
    if args.init_checkpoint and args.fixed_calibration:
        raise ValueError("Use a single calibration source")
    if args.smoke and args.native_parameters != "lora":
        raise ValueError("--smoke caches frozen episode embeddings and requires LoRA-only training")
    if args.transition_weight is None:
        args.transition_weight = saved_args.get("transition_weight", 1.)
    if args.geometry_labels is None and saved_args.get("geometry_labels"):
        args.geometry_labels = Path(saved_args["geometry_labels"])
    if args.geometry_layer is None:
        args.geometry_layer = saved_args.get("geometry_layer", 18)
    if args.geometry_loss_weight is None:
        args.geometry_loss_weight = saved_args.get("geometry_loss_weight", .1)
    if args.geometry_recipe is None:
        args.geometry_recipe = saved_args.get("geometry_recipe", "original")
    if args.geometry_recipe != "original" and not args.geometry_labels:
        raise ValueError("Balanced geometry requires --geometry-labels")
    if args.frame_selector is None:
        args.frame_selector = saved_args.get("frame_selector", "s8n")
    if args.s2_index and (args.init_checkpoint is None or args.native_parameters != "gdn"
                          or args.geometry_labels or args.transition_weight != 1 or args.frame_selector != "s8n"):
        raise ValueError("DAgger requires its merged S1 initialization, native GDN and S8N action-only supervision")
    if args.smoke:
        train_set = shortest(train_set, 8, args.seed)
        args.dev_limit = args.dev_limit or 8
    elif args.train_limit:
        train_set = sorted(train_set, key=lambda ep: canonical_sha256([args.seed, ep.uid]))[:args.train_limit]
    if preheat and (len(preheat) % args.accumulate or args.updates <= len(preheat) // args.accumulate):
        raise ValueError("Benchmark preheat needs complete batches followed by timed updates")
    dev_set.sort(key=lambda ep: canonical_sha256([args.seed, ep.uid]))
    if previous is None or "dev_probe" in previous:
        if args.dev_limit:
            dev_set = balanced_dev(dev_set, args.dev_limit)
        dev_probe = balanced_dev(dev_set, 32)
    else:
        dev_set = dev_set[:args.dev_limit or None]
        dev_probe = dev_set[:32]
    if {ep.dataset for ep in train_set} != set(datasets):
        raise ValueError("Training selection needs episodes from each requested dataset")
    if args.smoke and (len(train_set) != 8 or
                       {action for ep in train_set for action in ep.actions} != set(HABITAT_IDS)):
        raise ValueError("Smoke training requires eight episodes covering all four actions")
    if args.attention == "dense" and max(map(len, train_set)) > 32:
        raise ValueError("Dense reference training is limited to episodes of 32 steps; use sparse")
    updates_per_epoch = math.ceil(len(train_set) / args.accumulate)
    if args.epochs is not None:
        args.updates = args.epochs * updates_per_epoch
    elif args.updates is None:
        args.updates = 80 if args.smoke else updates_per_epoch
    calibration_path = args.out / "calibration.json"

    config = json.loads(args.config.read_text())
    if any(not 1 <= step <= args.updates for step in args.snapshot_steps):
        raise ValueError("Snapshot steps must be within the training schedule")
    if any(step > args.updates for step in args.dev_steps):
        raise ValueError("Dev steps must be within the training schedule")
    if args.frame_selector == "query":
        config["memory"]["frame_selection"] = frame_selection(config, "query")
    config["memory"]["artifacts"] = memory_artifacts({i: MIN_DRIFT_FLOOR for i, _ in QWEN35_4B_PAIRS})
    seed_everything(args.seed)
    if process.primary:
        logger.info("Training plan dataset=%s train=%d dev=%d periodic_dev=%d epochs=%g updates=%d updates_per_epoch=%d "
                    "global_batch=%d frame_workers_per_rank=%d save_every=%d eval_every=%d export_every=%d",
                    args.dataset, len(train_set), len(dev_set), len(dev_probe), args.updates / updates_per_epoch,
                    args.updates, updates_per_epoch,
                    args.accumulate, args.frame_workers, args.save_every, args.eval_every,
                    args.export_every)
        logger.info("Training performance settings mega_batch_size=%d prefetch_steps=%d "
                    "prefetch_host_mib_per_rank=%d activation_checkpoint=%s",
                    args.mega_batch_size, args.prefetch_steps, args.prefetch_host_mib,
                    args.activation_checkpoint)
    started = time.monotonic()
    logger.info("Loading base model %s on %s", args.base_model, process.device)
    initial_sha = None
    if args.init_checkpoint:
        initial_calibration = json.loads((args.init_checkpoint / "calibration.json").read_text())
        config["memory"]["artifacts"] = memory_artifacts(initial_calibration["floors"], initial_calibration)
        initial_sha = process.primary_call(sha256, args.init_checkpoint / "model.safetensors")
        if args.s2_index:
            provenance = manifest["dagger"]
            if (initial_sha != provenance["weights_sha256"]
                    or sha256(args.init_checkpoint / "calibration.json") != provenance["calibration_sha256"]
                    or sha256(args.init_checkpoint / "navigation.json") != provenance["navigation_sha256"]):
                raise ValueError("DAgger initialization differs from the collection checkpoint")
        model, serializer = load_checkpoint(args.init_checkpoint, str(args.base_model), device=process.device.index)
        if model.navigation_config != config:
            raise ValueError("Initial checkpoint configuration or frozen calibration differs from the training configuration")
    else:
        model, serializer = load_model(config, str(args.base_model), device=process.device.index)
    logger.info("Base model loaded in %.1fs", time.monotonic() - started)
    prefetch = None
    if manifest["version"] == 2 or args.prefetch_steps:
        block = serializer.encode_observation(Image.new("RGB", (640, 480)))
        if (manifest["version"] == 2 and
                context_contract(serializer, block["input_ids"].numel()) != manifest["context"]):
            raise ValueError("Training serializer or context differs from index")
        if args.prefetch_steps:
            # Fast tokenizer padding and truncation settings are mutable during processor calls.
            prefetch = ObservationPrefetch(deepcopy(serializer), args.data_root, args.vision_batch, args.frame_workers,
                                           args.prefetch_host_mib * 2**20, observation_bytes(block))
    index_sha = sha256(args.index)
    encoding = dict(vision_batch=args.vision_batch, frame_workers=args.frame_workers)
    calib_source = [ep for ep in train_set if not getattr(ep, "frame_root", None)] if args.s2_index else train_set
    calib_set = calibration_episodes(calib_source, args.calibration_episodes, args.seed, args.smoke)

    def prepare_calibration():
        if previous is not None:
            logger.info("Reading saved calibration %s", origin / "calibration.json")
            return json.loads((origin / "calibration.json").read_text())
        if args.init_checkpoint:
            return initial_calibration
        if args.fixed_calibration:
            return json.loads(args.fixed_calibration.read_text())

    started = time.monotonic()
    if previous is not None or args.init_checkpoint or args.fixed_calibration:
        calibration = process.primary_call(prepare_calibration)
    else:
        scale = resolve_floor_scale(args.drift_floor_scale, None)
        logger.info("Calibrating drift floors on %d episodes across %d GPUs, max_steps=%d scale=%g",
                    len(calib_set), process.world_size, args.calibration_steps, scale)
        calibration = calibrate(model, serializer, args.data_root, calib_set, index_sha,
                                args.calibration_steps, encoding, args.drift_batch, scale, process=process)
    logger.info("Calibration ready in %.1fs", time.monotonic() - started)
    args.drift_floor_scale = resolve_floor_scale(args.drift_floor_scale, calibration)
    if not args.init_checkpoint:
        calib_set = [episodes[uid] for uid in calibration["episodes"]]
    apply_calibration(model, calibration)
    adapters = add_adapters(model, args.rank, args.alpha, expanded=not args.smoke)
    native = configure_native(model, args.native_parameters)
    gdn_decay = 0.01 if args.gdn_weight_decay is None else args.gdn_weight_decay
    groups = optimizer_groups(adapters, native, args.lr, args.weight_decay, model, gdn_weight_decay=gdn_decay, gdn_lr=1e-5 if args.gdn_lr is None else args.gdn_lr)
    geometry = None
    if args.geometry_labels is not None:
        text = model.backbone.model.language_model
        if args.geometry_layer >= len(text.layers) or text.layers[args.geometry_layer].layer_type != "linear_attention":
            raise ValueError("Geometry readout must be at a GDN layer")
        geometry = GeometryTask(args.geometry_labels, [ep.uid for ep in train_set],
                                model.config.text_config.hidden_size, args.geometry_layer,
                                args.geometry_recipe).to(process.device)
        groups.append(dict(params=list(geometry.parameters()), lr=args.lr, weight_decay=args.weight_decay,
                           name="geometry_head"))
    parameters = [p for group in groups for p in group["params"]]
    # Store the resolved number of updates so equivalent --epochs and --updates can share a checkpoint.
    mutable = {"out", "export", "epochs", "stop_after", "resume", "resume_from",
               "save_every", "export_every", "eval_every", "profile", "snapshot_steps", "dev_steps",
               "health_check", "skip_post_training_dev"} | GPU_LAUNCH_VALUES
    requested_run = dict(
        version=2, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(process.device),
        args={k: v if not isinstance(v, Path) else str(v.resolve()) for k, v in vars(args).items()
              if k not in mutable},
        index_sha256=index_sha, train=[ep.uid for ep in train_set], dev=[ep.uid for ep in dev_set],
        navigation=serializer.metadata(), calibration_sha256=canonical_sha256(calibration),
        lora_ranks={name: adapter.a.shape[0] for name, (_, _, adapter) in adapters.items()},
        trainable_parameters=sum(p.numel() for p in parameters),
        optimizer="AdamW", scheduler="linear warmup and cosine to 0.1 x target LR",
    )
    if args.s2_index:
        requested_run["dagger_index"] = manifest["dagger"]
    else:
        del requested_run["args"]["s2_index"], requested_run["args"]["supervision"]
    if args.repeated_forward_turn_weight is None:
        del requested_run["args"]["repeated_forward_turn_weight"]
    if args.gdn_lr is None:
        del requested_run["args"]["gdn_lr"]
    if args.native_parameters == "lora":
        del requested_run["args"]["native_parameters"]
    else:
        requested_run["native_trainable"] = {name: [group, list(param.shape), decayed]
                                             for name, (group, param, decayed) in native.items()}
        requested_run["optimizer_groups"] = {g["name"]: dict(peak_lr=g["lr"], decay=g["weight_decay"],
                                                              parameters=sum(p.numel() for p in g["params"]))
                                             for g in groups}
    if args.fixed_calibration is None:
        del requested_run["args"]["fixed_calibration"]
    if geometry is None:
        for key in ("geometry_labels", "geometry_layer", "geometry_loss_weight"):
            del requested_run["args"][key]
    if args.geometry_recipe == "original":
        # Keep the exact contract of historical checkpoints.
        del requested_run["args"]["geometry_recipe"]
    if args.frame_selector == "s8n":
        del requested_run["args"]["frame_selector"]
    if not args.mega_batch_size:
        del requested_run["args"]["mega_batch_size"]
    if preheat:
        requested_run["benchmark_warmup"] = [ep.uid for ep in preheat]
    else:
        del requested_run["args"]["benchmark_warmup_list"]
    if geometry is not None:
        requested_run["geometry"] = dict(labels_sha256=geometry.digest, layer=geometry.layer,
                                          waypoint_scale=geometry.waypoint_scale,
                                          blocked_pos_weight=geometry.blocked_weight,
                                          blocked_counts=geometry.blocked_counts,
                                          max_reference_error_m=MAX_REFERENCE_ERROR_M,
                                          excluded_train_frames=geometry.excluded_train_frames,
                                          gradient_monitor_steps=GRADIENT_MONITOR_STEPS,
                                          readout="GDN layer output at last observation token before action")
        if geometry.recipe == "balanced":
            requested_run["geometry"].update(recipe=geometry.recipe, **geometry.settings,
                                              component_steps=list(COMPONENT_STEPS))

    if args.gdn_weight_decay is None:
        del requested_run["args"]["gdn_weight_decay"]
    if previous is None or "dev_probe" in previous:
        requested_run["dev_probe"] = [ep.uid for ep in dev_probe]
    if args.init_checkpoint:
        requested_run["initial_weights_sha256"] = initial_sha
    else:
        del requested_run["args"]["init_checkpoint"]
    if args.transition_weight == 1. and "transition_weight" not in saved_args:
        del requested_run["args"]["transition_weight"]
    if previous is not None and "drift_floor_scale" not in previous["args"]:
        del requested_run["args"]["drift_floor_scale"]

    def prepare_run():
        if previous is not None:
            if training_contract(previous) != training_contract(requested_run):
                raise ValueError("Run configuration or data has changed since checkpoint")
            if args.resume_from:
                limit = min(args.stop_after or args.updates, args.updates)
                logger.info("Importing training state %s into %s", args.resume_from, args.out)
                import_state(args.resume_from, origin, args.out, previous, limit)
                logger.info("Training state import complete")
            return previous
        atomic_json(calibration_path, calibration)
        atomic_json(run_path, requested_run)
        return requested_run

    run = process.primary_call(prepare_run)
    if training_contract(run) != training_contract(requested_run):
        raise ValueError(f"Rank {process.rank} training configuration differs from rank 0")
    sampler = EpisodeSampler(train_set, args.seed, args.accumulate, mega_batch_size=args.mega_batch_size,
                             warmup_episodes=preheat)
    cache = {}
    smoke_ids = {ep.uid for ep in train_set} if args.smoke else set()

    def get_sequence(episode, *, prepared_blocks=None):
        if prepared_blocks is None and episode.uid in cache:
            return cache[episode.uid]
        sequence = encode_episode(model, serializer, args.data_root, episode,
                                  prepared_blocks=prepared_blocks, **encoding)
        if episode.uid in smoke_ids:
            cache[episode.uid] = sequence
        return sequence

    online_probe = sorted((ep for ep in train_set if getattr(ep, "frame_root", None)),
                          key=lambda ep: (ep.expert_actions == ep.actions, canonical_sha256([args.seed, ep.uid])))[:32]
    if args.s2_index:
        requested_online_probe = [ep.uid for ep in online_probe]
        # Its derivation is bound to the frozen mixed-index digest and seed.
        logger.info("DAgger train probe %s", requested_online_probe)

    def report_dev(step):
        if not dev_probe:
            return
        started = time.monotonic()
        if process.primary:
            logger.info("Step %d evaluating %d dev episodes across %d GPUs", step, len(dev_probe), process.world_size)
        result, _ = evaluate_accuracy(process, model, dev_probe, get_sequence, "sparse", args.drift_batch)
        drift = step in (200, 400, 600)
        if drift:
            panel = calibration_episodes(calib_set, min(8, len(calib_set)), args.seed)
            if process.primary:
                logger.info("Step %d checking drift on %d calibration episodes across %d GPUs",
                            step, len(panel), process.world_size)
            norms = collect_norms(model, serializer, args.data_root, panel, args.calibration_steps,
                                  encoding, args.drift_batch, process=process)
        online_result = None
        if online_probe and step in args.dev_steps:
            online_result, _ = evaluate_accuracy(process, model, online_probe, get_sequence, args.attention,
                                                 args.drift_batch, supervision=args.supervision, serializer=serializer)

        def write_report():
            report = dict(step=step, episodes=[ep.uid for ep in dev_probe],
                          by_dataset=result.pop("by_dataset"), metrics=result)
            if drift:
                for dataset, stats in report["by_dataset"].items():
                    stop = stats["per_action"]["STOP"]
                    logger.info("dev step %d %s STOP %d/%d", step, dataset, stop["correct"], stop["count"])
                if step == 600:
                    report["persistent_zero_stop"] = persistent_zero_stop(args.out, report)
                    if report["persistent_zero_stop"]:
                        logger.warning("Zero STOP hits at steps 200/400/600 for %s",
                                       report["persistent_zero_stop"])
                distribution = summarize_norms(norms, calibration["floors"])
                name = f"drift_step_{step:06d}.json"
                atomic_json(args.out / name, dict(episodes=[ep.uid for ep in panel], distribution=distribution))
                report["drift"] = drift_alerts(distribution, name)
            if online_result is not None:
                report["online_train_probe"] = dict(episodes=[ep.uid for ep in online_probe], metrics=online_result)
            path = args.out / f"dev_step_{step:06d}.json"
            atomic_json(path, report)
            logger.info("dev step %d loss=%.4f accuracy=%.3f took=%.1fs report=%s",
                        step, result["loss"], result["action_accuracy"], time.monotonic() - started, path)

        process.primary_call(write_report)

    def publish(path, step):
        started = time.monotonic()
        if path.exists():
            exported = json.loads((path / "sft_run.json").read_text())
            if exported != (run | {"step": step, "shared_text_weights": shared_text_weights(model)}):
                raise ValueError(f"Export at {path} belongs to a different training state")
            logger.info("Step %d using existing export %s", step, path)
        else:
            logger.info("Step %d exporting merged checkpoint to %s", step, path)
            export_merged_checkpoint(model, serializer, adapters, path, calibration, run | {"step": step})
            logger.info("Step %d exported checkpoint in %.1fs to %s", step, time.monotonic() - started, path)

    def snapshot(step, state_path):
        directory = args.out / "snapshots" / f"step_{step:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        saved = directory / "training.pt"
        if not saved.exists():
            saved.hardlink_to(state_path)
        publish(directory / "checkpoint", step)
        completed = sorted(path for path in directory.parent.glob("step_*")
                           if (path / "checkpoint/model.safetensors").is_file())
        rolling = [path for path in completed if int(path.name.split("_")[1]) not in args.snapshot_steps]
        for old in rolling[:-2]:
            shutil.rmtree(old)

    if not args.resume and (args.eval_every or 0 in args.dev_steps):
        report_dev(0)
    step = train(model, adapters, parameters, sampler, run, args, get_sequence, snapshot, report_dev,
                 process, native=native, groups=groups, geometry=geometry, prefetch=prefetch, serializer=serializer,
                 distributed_dev=True)
    logger.info("Training loop closed at step %d/%d", step, args.updates)
    if step < args.updates:
        logger.info("Training saved at step %d. Resume with --resume.", step)
        return

    process.primary_call(publish, args.export, step)
    probe = shortest(train_set, min(8, len(train_set)), args.seed)
    before, premerge_tokens = evaluate_accuracy(process, model, probe, get_sequence, args.attention,
                                               args.drift_batch, return_predictions=True)
    del model, adapters, parameters, cache, native, groups
    torch.cuda.empty_cache()
    logger.info("Strictly reloading exported checkpoint %s", args.export)
    loaded, serializer = load_checkpoint(args.export, str(args.base_model), device=process.device.index)
    def encode_export(episode):
        return encode_episode(loaded, serializer, args.data_root, episode, **encoding)

    after, merged_tokens = evaluate_accuracy(process, loaded, probe, encode_export, args.attention,
                                             args.drift_batch, return_predictions=True)
    verification = args.out / "verification.json"

    def verify_export():
        logger.info("Strict reload verified at %s on %d GPUs", args.export, process.world_size)
        matches = premerge_tokens.eq(merged_tokens)
        lengths = [len(serializer.action_ids[HABITAT_IDS.index(action)])
                   for ep in probe for action in ep.actions]
        responses = [bool(tokens.all()) for tokens in matches.split(lengths)]
        metrics = [json.loads(line) for line in (args.out / "training_metrics.jsonl").open()]
        seconds = sum(row["seconds"] for row in metrics)
        report = dict(step=step, train_probe=before, merged_train_probe=after, strict_load=True,
                      shared_text_weights=shared_text_weights(loaded),
                      merge_top_token_agreement=float(matches.float().mean()),
                      merge_action_response_agreement=sum(responses) / len(responses),
                      supervised_actions=sum(row["supervised_actions"] for row in metrics),
                      train_seconds=seconds, peak_allocated_gib=max(row["peak_allocated_gib"] for row in metrics),
                      peak_reserved_gib=max(row["peak_reserved_gib"] for row in metrics))
        report["actions_per_second"] = report["supervised_actions"] / seconds
        atomic_json(verification, report)
        return report

    report = process.primary_call(verify_export)
    if dev_set and not args.skip_post_training_dev:
        if process.primary:
            logger.info("Evaluating exported checkpoint on %d dev episodes across %d GPUs",
                        len(dev_set), process.world_size)
        report["dev"], _ = evaluate_accuracy(process, loaded, dev_set, encode_export, "sparse",
                                            args.drift_batch, progress=True)
        process.primary_call(atomic_json, verification, report)
    if not args.smoke:
        if process.primary:
            logger.info("Checking exported checkpoint drift on %d calibration episodes across %d GPUs",
                        len(calib_set), process.world_size)
        post = collect_norms(loaded, serializer, args.data_root, calib_set, args.calibration_steps,
                             encoding, args.drift_batch, process=process)

        def write_drift():
            distribution = summarize_norms(post, calibration["floors"])
            name = "post_training_drift.json"
            atomic_json(args.out / name, distribution)
            report["post_training_drift"] = drift_alerts(distribution, name)
            atomic_json(verification, report)

        process.primary_call(write_drift)
    if process.primary:
        logger.info("Final verification saved to %s\n%s", verification, json.dumps(report, indent=2))


def preflight_launch(args, argv, log_dir):
    if args.gpus != "auto" and not args.health_check:
        return argv
    if "LOCAL_RANK" in os.environ:
        raise ValueError("GPU preflight must run from a direct Python launch before torchrun sets LOCAL_RANK")

    minimum = DEFAULT_MIN_FREE_GIB if args.gpu_min_free_gib is None else args.gpu_min_free_gib
    requested = None if args.gpus == "auto" else args.gpus or 1
    policy = args.gpu_policy or "balanced"
    logger.info("Checking GPUs before training (requested=%s global_batch=%d min_free_gib=%g)",
                requested or "auto", args.accumulate, minimum)
    report = inspect_gpus(minimum, deterministic=args.deterministic)
    report.update(requested_gpus=args.gpus or 1, global_batch=args.accumulate, policy=policy,
                  min_gpus=args.min_gpus, max_gpus=args.max_gpus, selected_uuids=[])
    try:
        selected = select_gpus(report, args.accumulate, requested=requested, policy=policy,
                               min_gpus=args.min_gpus, max_gpus=args.max_gpus)
        report["selected_uuids"] = selected
    except ValueError as exc:
        report["selection_error"] = str(exc)
        raise
    finally:
        path = log_dir / "gpu_preflight.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.write(json.dumps(report, allow_nan=False) + "\n")
        for card in report["gpus"]:
            log = logger.warning if card["warnings"] else logger.info
            log("GPU preflight %s", describe_gpu(card))
        logger.info("GPU preflight report %s", path)

    visibility = ",".join(selected)
    os.environ["CUDA_VISIBLE_DEVICES"] = visibility
    args.gpus = len(selected)
    logger.info("Selected %d GPUs: CUDA_VISIBLE_DEVICES=%s", args.gpus, visibility)

    # Strip the launcher options so torchrun workers parse only the resolved GPU count.
    valued_options = {"--" + name.replace("_", "-") for name in GPU_LAUNCH_VALUES}
    launch_options = valued_options | {"--health-check"}
    forwarded = []
    options = iter(argv)
    for token in options:
        name, equals, _ = token.partition("=")
        if name.startswith("--") and name not in launch_options:
            matches = [option for option in launch_options if option.startswith(name)]
            if len(matches) == 1:
                name = matches[0]
        if name in valued_options:
            if not equals:
                next(options)
        elif name != "--health-check":
            forwarded.append(token)
    return [*forwarded, "--gpus", str(args.gpus)]


@record
def main():
    args = arguments()
    path = configure_logging(args.out)
    logger.info("SFT starting host=%s pid=%d python=%s cwd=%s log=%s",
                socket.gethostname(), os.getpid(), sys.executable, Path.cwd(), path)
    logger.info("Command %s", shlex.join([sys.executable, *sys.argv]))
    try:
        if not args.index.is_file():
            raise FileNotFoundError(f"SFT index is missing: {args.index.resolve()}. "
                                    "Build it with scripts/build_sft_index.py after the replay data is ready.")
        if args.s2_index and not args.s2_index.exists():
            raise FileNotFoundError(f"DAgger index is missing: {args.s2_index.resolve()}")
        if args.resume_from and not args.resume_from.is_file():
            raise FileNotFoundError(f"Resume checkpoint is missing: {args.resume_from.resolve()}.")
        worker_logs = path.parent / "torchrun"
        worker_args = preflight_launch(args, sys.argv[1:], path.parent)
        if args.s2_index and "LOCAL_RANK" not in os.environ:
            count = args.gpus or 1
            if count > torch.cuda.device_count():
                raise ValueError(f"DAgger requires {count} visible CUDA devices")
            os.environ["TRITON_CACHE_DIR"] = triton_cache_dir(range(count), os.environ.get("TRITON_CACHE_DIR"))
            logger.info("Triton cache %s", os.environ["TRITON_CACHE_DIR"])
        launch_workers(args.gpus, Path(__file__).resolve(), worker_args, log_dir=worker_logs)
        logger.info("Initializing device local_rank=%s world_size=%s CUDA_VISIBLE_DEVICES=%s",
                    os.environ.get("LOCAL_RANK", "0"), os.environ.get("WORLD_SIZE", "1"),
                    os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"))
        process = TrainingProcess.from_environment()
        try:
            logger.info("Device ready rank=%d/%d device=%s gpu=%s", process.rank, process.world_size,
                        process.device, torch.cuda.get_device_name(process.device))
            with ExitStack() as stack:
                def lock_run():
                    lock = stack.enter_context((args.out / ".lock").open("a"))
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

                process.primary_call(lock_run)
                execute(args, process)
        finally:
            process.close()
    except Exception:
        logger.exception("SFT process failed")
        raise


if __name__ == "__main__":
    main()
