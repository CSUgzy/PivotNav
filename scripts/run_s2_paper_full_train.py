#!/usr/bin/env python3
"""Merge, audit, index, and train the full Paper-aligned Stage 2 DAgger run (28,735 episodes)."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_s2_paper as audit
import collect_s2_dagger as collect
from paper_aligned_dagger import ndtw, path_length
import stage0

PILOT_PARTS = ROOT / "results/s2_dagger/paper_aligned_pilot/waypoint_sync/collection/parts"
FULL_OUT = ROOT / "results/s2_dagger/paper_aligned_full"
INITIAL = ROOT / "results/sft/E1b_full_4gpu_from800/snapshots/step_003400/checkpoint"
SEED = 429
UPDATES = 3592  # ceil(28,735 / 8) = 1.00 epoch at global batch size 8
SNAPSHOT_STEPS = (2800, 3000, 3200, 3400, 3592)
DEV_STEPS = (1000, 2000, 2800, 3200, 3592)

_WORKER_REFS = {}
_WORKER_GOALS = {}
_WORKER_COLLECTION = None


def _init_audit_worker(collection_str, refs, goals):
    global _WORKER_COLLECTION, _WORKER_REFS, _WORKER_GOALS
    _WORKER_COLLECTION = Path(collection_str)
    _WORKER_REFS = refs
    _WORKER_GOALS = goals


def _audit_one(item):
    dataset, uid = item
    key = f"{dataset}:train:{uid}"
    outcome = collect.episode_outcome(_WORKER_COLLECTION, dataset, uid)
    if outcome is None or outcome[0] != "episode.json":
        failure = None if outcome is None else dict(kind=outcome[0], evidence=outcome[1])
        return key, dict(keep=False, raw_steps=0), failure, None
    directory = _WORKER_COLLECTION / dataset / uid
    record = outcome[1]
    reference = _WORKER_REFS[dataset][uid]
    goal = _WORKER_GOALS[dataset][uid]
    finding = audit.audit_episode(directory, record, reference, goal)
    fallback = None
    if finding["stop_risks"] and finding["keep"] and finding["stop_step"] is not None:
        # Never allow a risky truncation into training; fall back to the full verified rollout.
        fallback = dict(uid=key, original_stop_step=finding["stop_step"], risks=list(finding["stop_risks"]))
        rows = record["actions"]
        raw = record["raw_rollout_metrics"]
        positions = [r["position"] for r in rows] + [record["final_position"]]
        ref_arr = np.asarray(reference, dtype=np.float32)
        if len(ref_arr) > 1:
            ref_arr = ref_arr[np.r_[True, np.linalg.norm(np.diff(ref_arr, axis=0), axis=1) > 1e-6]]
        finding["stop_step"] = None
        finding["stop_risks"] = []
        finding["actual_truncation"] = False
        finding["corrected_training_metrics"] = dict(
            steps=len(rows),
            final_dtg=raw["raw_final_dtg"],
            path_length_m=path_length(positions),
            ndtw=ndtw(positions, ref_arr),
            disagreement_steps=audit.differences(rows, "executed_action"),
        )
    return key, finding, None, fallback


def merge_three_parts(out_dir):
    collection = out_dir / "collection"
    manifest_path = out_dir / "full_manifest.json"
    part_dirs = (
        PILOT_PARTS / "smoke",
        PILOT_PARTS / "remainder",
        collection / "parts" / "full_remainder",
    )
    combined = collect.group_ids(collect.manifest_entries(manifest_path))
    contracts = [stage0.load(d / "contract.json") for d in part_dirs]
    shared = {k: v for k, v in contracts[0].items() if k not in ("ids", "manifest_sha256", "shards")}
    for d, c in zip(part_dirs[1:], contracts[1:]):
        diffs = {k: (shared.get(k), c.get(k)) for k in shared if c.get(k) != shared[k]}
        if diffs:
            raise ValueError(f"Collection contract mismatch in {d}: {diffs}")

    parts = {}
    for d, c in zip(part_dirs, contracts):
        for dataset, ids in c["ids"].items():
            for uid in ids:
                key = (dataset, uid)
                if key in parts:
                    raise ValueError(f"Duplicate episode across parts: {key}")
                parts[key] = d / dataset / uid
    expected = {(dataset, uid) for dataset, ids in combined.items() for uid in ids}
    if set(parts) != expected:
        raise ValueError(f"Merged part coverage mismatch: got {len(parts)}, expected {len(expected)}")

    print(f"[Step 1/4] Merging {len(parts)} episodes from 3 parts into {collection} ...", flush=True)
    collection_resolved = collection.resolve()
    hardlinked = 0
    for (dataset, uid), source in parts.items():
        if not source.is_dir():
            raise ValueError(f"Missing episode directory: {source}")
        folder = collection / dataset
        folder.mkdir(parents=True, exist_ok=True)
        link = folder / uid
        source_resolved = source.resolve()
        if source_resolved.is_relative_to(collection_resolved):
            if not link.is_symlink():
                if link.exists():
                    raise ValueError(f"Unexpected non-symlink path: {link}")
                link.symlink_to(os.path.relpath(source, folder), target_is_directory=True)
            elif link.resolve() != source_resolved:
                raise ValueError(f"Symlink target mismatch at {link}: {link.resolve()} != {source_resolved}")
        else:
            # Pilot episodes live outside collection_resolved; materialize via zero-copy hard links
            # so dagger_index._contained() stays strictly within collection_resolved.
            if link.is_symlink():
                link.unlink()
            if not link.exists():
                with TemporaryDirectory(prefix=".link-", dir=folder) as tmp:
                    stage = Path(tmp) / uid
                    shutil.copytree(source_resolved, stage, copy_function=os.link)
                    stage.rename(link)
                hardlinked += 1
            elif not link.is_dir():
                raise ValueError(f"Unexpected non-directory path: {link}")
    if hardlinked:
        print(f"  materialized {hardlinked} Pilot episodes via zero-copy hard links inside {collection}", flush=True)

    merged_contract = shared | dict(
        ids=combined,
        manifest_sha256=stage0.sha256(manifest_path),
        parts={d.name: stage0.sha256(d / "contract.json") for d in part_dirs},
    )
    stage0.freeze(collection / "contract.json", merged_contract)
    print(f"[Step 1/4] Merge complete: R2R={len(combined['r2r'])}, RxR={len(combined['rxr'])}, Total={len(parts)}",
          flush=True)
    return collection


def run_parallel_audit(collection, out_dir, workers, max_expert_failures):
    audit_path = out_dir / "collection_audit.json"
    contract_file = collection / "contract.json"
    if audit_path.is_file():
        existing = stage0.load(audit_path)
        if existing.get("status") == "go" and existing.get("collection_sha256") == stage0.sha256(contract_file):
            print(f"[Step 2/4] Reusing verified audit at {audit_path}", flush=True)
            return audit_path
        raise ValueError(f"Existing audit at {audit_path} is not 'go' or has mismatched contract SHA256")

    frozen_rows = collect.manifest_entries(out_dir / "full_manifest.json")
    expected = collect.group_ids(frozen_rows)
    contract = stage0.load(contract_file)
    if {k: set(v) for k, v in contract["ids"].items()} != {k: set(v) for k, v in expected.items()}:
        raise ValueError("Merged contract IDs differ from full_manifest.json")

    print(f"[Step 2/4] Loading GT paths and running parallel audit ({workers} workers) on {len(frozen_rows)} episodes ...",
          flush=True)
    refs, goals = {}, {}
    tasks = []
    for dataset, ids in expected.items():
        annotation, gt = collect.paper_reference_paths(dataset)
        gt_data = stage0.load(gt)
        selected = set(ids)
        refs[dataset] = {uid: gt_data[uid]["locations"] for uid in ids}
        goals[dataset] = {
            str(row["episode_id"]): row["goals"][0]["position"]
            for row in stage0.load(annotation)["episodes"]
            if str(row["episode_id"]) in selected
        }
        tasks.extend((dataset, uid) for uid in ids)

    findings, failures, fallbacks = {}, {}, []
    done = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_audit_worker,
                             initargs=(str(collection), refs, goals)) as pool:
        for key, finding, failure, fallback in pool.map(_audit_one, tasks, chunksize=64):
            findings[key] = finding
            if failure is not None:
                failures[key] = failure
            if fallback is not None:
                fallbacks.append(fallback)
            done += 1
            if done % 5000 == 0 or done == len(tasks):
                print(f"  audited {done}/{len(tasks)} (failures={len(failures)}, stop_fallbacks={len(fallbacks)})",
                      flush=True)

    groups = {"overall": frozen_rows}
    groups.update({dataset: [r for r in frozen_rows if r["dataset"] == dataset] for dataset in expected})
    stats = {}
    for group, rows in groups.items():
        eps = [findings[f"{r['dataset']}:train:{r['episode_id']}"] for r in rows]
        s1_backfill_steps = sum(
            r["steps"] for r, res in zip(rows, eps) if not res["keep"]
        )
        stats[group] = audit.summary(eps, s1_backfill_steps)
    overall = stats["overall"]

    hard_counts = Counter()
    kept_hard_counts = Counter()
    for result in findings.values():
        issues = result.get("issues", {})
        hard_counts.update(issues)
        if result.get("keep"):
            kept_hard_counts.update(issues)

    source_uids = [r.get("source_uid", f"{r['dataset']}:train:{r['episode_id']}") for r in frozen_rows]
    all_failures_are_expert = all(r is not None and r["kind"] == "expert_failure.json" for r in failures.values())
    checks = dict(
        unique_sources=(len(findings) == len(frozen_rows) == len(set(source_uids))
                        and set(source_uids) == findings.keys()),
        all_failures_are_expert=all_failures_are_expert,
        expert_failures_within_budget=len(failures) <= max_expert_failures,
        coverage_accounting=(overall["valid"] + len(failures) == len(frozen_rows)),
        zero_kept_invalid_actions=not kept_hard_counts["invalid_action"],
        unkept_invalid_actions_within_budget=(hard_counts["invalid_action"] - kept_hard_counts["invalid_action"]) <= max_expert_failures,
        zero_frame_faults=not hard_counts["frame_alignment"],
        zero_history_faults=not hard_counts["history_action_mismatch"],
        zero_stop_risks=not overall["stop_audit_risks"],
        zero_waypoint_faults=not hard_counts["waypoint_geometry"],
        **audit.distribution_checks(stats),
    )
    status = "go" if all(checks.values()) else "pause"
    report = dict(
        status=status,
        checks=checks,
        max_expert_failures_allowed=max_expert_failures,
        expert_failure_count=len(failures),
        stop_risk_fallbacks=fallbacks,
        failure_counts=dict(hard_counts),
        kept_failure_counts=dict(kept_hard_counts),
        correction_policy="C_all_learner",
        original_audit_sha256=None,
        failures=failures,
        collection_sha256=stage0.sha256(contract_file),
        distribution=stats,
        episodes=findings,
    )
    stage0.freeze(audit_path, report)
    print(f"[Step 2/4] Audit {status}: checks={checks}", flush=True)
    for ds in ("overall", "r2r", "rxr"):
        d = stats[ds]
        print(f"  {ds}: valid={d['valid']}/{d['scheduled']}, retained={d['retained']} ({d['retention']*100:.2f}%), "
              f"retained_disagreement={d['disagreements']['retained_rollouts']*100:.2f}%, "
              f"stop_truncations={d['stop_actual_truncations']}", flush=True)
    if status != "go":
        raise RuntimeError(f"Full collection audit failed gate: {checks}. See {audit_path}")
    return audit_path


def run_build_index(collection, audit_path, out_dir, index_workers):
    index_dir = out_dir / "index"
    if (index_dir / "manifest.json").is_file() and (index_dir / "audit.json").is_file():
        print(f"[Step 3/4] Reusing existing complementary index at {index_dir}", flush=True)
        return index_dir
    cmd = [
        sys.executable, "-u", str(ROOT / "scripts/build_s2_index.py"),
        "--collection", str(collection),
        "--corrections", str(audit_path),
        "--out", str(index_dir),
        "--seed", str(SEED),
        "--workers", str(index_workers),
    ]
    print(f"[Step 3/4] Building complementary index: {shlex.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    idx_audit = stage0.load(index_dir / "audit.json")
    print(f"[Step 3/4] Index built: {json.dumps(idx_audit)}", flush=True)
    return index_dir


def run_training(index_dir, out_dir, gpus):
    train_dir = out_dir / "training"
    final_ckpt = train_dir / f"snapshots/step_{UPDATES:06d}/checkpoint"
    cmd = [
        sys.executable, "-u", str(ROOT / "scripts/train_sft.py"),
        "--s2-index", str(index_dir),
        "--init-checkpoint", str(INITIAL),
        "--out", str(train_dir),
        "--gpus", str(len(gpus)),
        "--supervision", "expert",
        "--native-parameters", "gdn",
        "--updates", str(UPDATES),
        "--accumulate", "8",
        "--rank", "32",
        "--alpha", "64",
        "--seed", str(SEED),
        "--lr", "3e-5",
        "--warmup", "0.05",
        "--weight-decay", "0.01",
        "--gdn-lr", "3e-6",
        "--gdn-weight-decay", "0.0",
        "--mega-batch-size", "0",
        "--prefetch-steps", "1",
        "--prefetch-host-mib", "2048",
        "--activation-checkpoint", "full",
        "--vision-batch", "32",
        "--frame-workers", "4",
        "--drift-batch", "16",
        "--save-every", "128",
        "--eval-every", "0",
        "--export-every", "0",
        "--dev-steps", *map(str, DEV_STEPS),
        "--snapshot-steps", *map(str, SNAPSHOT_STEPS),
        "--skip-post-training-dev",
        "--export", str(final_ckpt),
        "--resume",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_HUB_OFFLINE", "1")
    print(f"[Step 4/4] Launching Full Stage 2 training ({len(gpus)} GPUs, {UPDATES} updates): {shlex.join(cmd)}",
          flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    print(f"[Step 4/4] Full Stage 2 training complete! Final checkpoint: {final_ckpt}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FULL_OUT)
    parser.add_argument("--gpus", type=collect.gpu_list, default=["0", "1"])
    parser.add_argument("--audit-workers", type=int, default=16)
    parser.add_argument("--index-workers", type=int, default=32)
    parser.add_argument("--max-expert-failures", type=int, default=10)
    parser.add_argument("--prepare-only", action="store_true", help="Only merge, audit, and build index; skip training")
    args = parser.parse_args()
    out_dir = args.out.resolve()
    with collect.collection_lock(out_dir / ".full_train.lock"):
        collection = merge_three_parts(out_dir)
        audit_path = run_parallel_audit(collection, out_dir, args.audit_workers, args.max_expert_failures)
        index_dir = run_build_index(collection, audit_path, out_dir, args.index_workers)
        if not args.prepare_only:
            run_training(index_dir, out_dir, args.gpus)


if __name__ == "__main__":
    main()
