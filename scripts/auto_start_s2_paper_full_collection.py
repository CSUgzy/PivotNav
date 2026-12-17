#!/usr/bin/env python3
"""Wait for paper-aligned Pilot completion, verify gate, then launch full Stage 2 collection.

Standalone watcher that touches zero existing source files so active Pilot
fingerprints remain intact. Automatically reuses the 2,304 Pilot episodes by
scheduling only the remaining 26,431 unique train instructions from episodes_v2.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path("/dfs/data/GZY/workspace/GlanceNav")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import stage0
from qwen_vl.data.sft_index import load_index

PILOT_ROOT = ROOT / "results/s2_dagger/paper_aligned_pilot"
PILOT_RUN = PILOT_ROOT / "waypoint_sync"
FULL_OUT = ROOT / "results/s2_dagger/paper_aligned_full"
INITIAL = ROOT / "results/sft/E1b_full_4gpu_from800/snapshots/step_003400/checkpoint"
SEED = 429


def ts():
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def pid_alive(pid):
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def lock_is_free(lock_path):
    if not lock_path.exists():
        return True
    with lock_path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(handle, fcntl.LOCK_UN)
            return True
        except BlockingIOError:
            return False


def collection_fingerprints():
    paths = [
        ROOT / "scripts/collect_s2_dagger.py",
        ROOT / "scripts/paper_aligned_dagger.py",
        ROOT / "src/qwen_vl/stream/session.py",
        ROOT / "src/qwen_vl/stream/server.py",
        ROOT / "src/qwen_vl/eval/habitat_r2r.py",
    ]
    return {str(p.relative_to(ROOT)): stage0.sha256(p) for p in paths}


def evaluate_handoff_gate(pilot_run):
    audit_path = pilot_run / "collection_audit.json"
    summary_path = pilot_run / "summary.json"
    verif_path = pilot_run / "training/verification.json"
    sources_path = pilot_run / "collection_sources.json"

    missing = [str(p) for p in (audit_path, summary_path, verif_path, sources_path) if not p.is_file()]
    if missing:
        return False, "missing_pilot_outputs", dict(missing=missing)

    audit = stage0.load(audit_path)
    summary = stage0.load(summary_path)
    verif = stage0.load(verif_path)
    pilot_sources = stage0.load(sources_path)
    current_sources = collection_fingerprints()

    exp = summary.get("experiments", {}).get("paper_aligned_step_000288", {})
    r2r = exp.get("by_dataset", {}).get("r2r", {})
    rxr = exp.get("by_dataset", {}).get("rxr", {})

    metrics = dict(
        pilot_status=summary.get("status"),
        audit_status=audit.get("status"),
        strict_load=bool(verif.get("strict_load")),
        sources_match=(pilot_sources == current_sources),
        average_sr=exp.get("average_sr"),
        average_spl=exp.get("average_spl"),
        total_timeouts=exp.get("total_timeouts"),
        r2r_sr=r2r.get("sr"),
        r2r_autonomous_sr=r2r.get("autonomous_sr"),
        r2r_spl=r2r.get("spl"),
        r2r_timeouts=r2r.get("forced_stops"),
        r2r_spin48=r2r.get("spin_last_48"),
        r2r_failures=r2r.get("failures"),
        rxr_sr=rxr.get("sr"),
        rxr_autonomous_sr=rxr.get("autonomous_sr"),
        rxr_spl=rxr.get("spl"),
        rxr_ndtw=rxr.get("ndtw"),
        rxr_timeouts=rxr.get("forced_stops"),
        rxr_spin48=rxr.get("spin_last_48"),
        rxr_failures=rxr.get("failures"),
    )

    hard_ok = (
        audit.get("status") == "go"
        and bool(verif.get("strict_load"))
        and pilot_sources == current_sources
        and r2r.get("failures") == 0
        and rxr.get("failures") == 0
        and bool(summary.get("checks", {}).get("coverage"))
    )
    if not hard_ok:
        return False, "hard_prerequisite_failed", metrics

    if summary.get("status") == "go":
        return True, "strict_pilot_go", metrics

    # Smart overnight near-pass: clearly strong result that beats S1 cleanly on
    # SR, RxR nDTW, and stability, even if off by 1-6 timeouts on the 400-ep dev panel.
    near_pass_checks = dict(
        average_sr_ge_575=(metrics["average_sr"] or 0) >= 0.575,
        r2r_sr_ge_570=(metrics["r2r_sr"] or 0) >= 0.57,
        rxr_sr_ge_530=(metrics["rxr_sr"] or 0) >= 0.53,
        rxr_ndtw_ge_6116=(metrics["rxr_ndtw"] or 0) >= 0.6116,
        rxr_timeouts_le_36=(metrics["rxr_timeouts"] if metrics["rxr_timeouts"] is not None else 999) <= 36,
        total_timeouts_le_42=(metrics["total_timeouts"] if metrics["total_timeouts"] is not None else 999) <= 42,
        rxr_spin48_le_8=(metrics["rxr_spin48"] if metrics["rxr_spin48"] is not None else 999) <= 8,
        r2r_spin48_le_3=(metrics["r2r_spin48"] if metrics["r2r_spin48"] is not None else 999) <= 3,
    )
    metrics["near_pass_checks"] = near_pass_checks
    if all(near_pass_checks.values()):
        return True, "smart_overnight_near_pass", metrics
    return False, "gate_failed", metrics


def freeze_full_manifests(out_dir):
    index, episodes = load_index(stage0.INDEX)
    train_uids = list(index["split"]["train"])
    pilot_manifest = stage0.load(PILOT_ROOT / "manifest.json")
    pilot_uids = {row["source_uid"] for row in pilot_manifest["episodes"]}
    if not pilot_uids.issubset(set(train_uids)):
        raise ValueError("Pilot manifest contains UIDs outside stage0 train split")
    remaining_uids = [uid for uid in train_uids if uid not in pilot_uids]
    if len(remaining_uids) + len(pilot_uids) != len(train_uids):
        raise ValueError("Mismatch when computing remaining full train UIDs")

    shared = dict(
        version=1,
        seed=SEED,
        checkpoint=str(INITIAL),
        index_sha256=stage0.sha256(stage0.INDEX),
        pilot_manifest_sha256=stage0.sha256(PILOT_ROOT / "manifest.json"),
    )

    def make_rows(uids):
        return [
            dict(
                dataset=episodes[uid].dataset,
                episode_id=episodes[uid].episode_id,
                scene=episodes[uid].scene,
                steps=len(episodes[uid]),
                source_uid=uid,
            )
            for uid in uids
        ]

    full_path = out_dir / "full_manifest.json"
    rem_path = out_dir / "remaining_manifest.json"
    stage0.freeze(full_path, shared | {"episodes": make_rows(train_uids)})
    stage0.freeze(rem_path, shared | {"episodes": make_rows(remaining_uids)})
    stage0.freeze(out_dir / "collection_sources.json", collection_fingerprints())
    return full_path, rem_path, len(train_uids), len(remaining_uids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=PILOT_RUN)
    parser.add_argument("--pilot-pid", type=int, default=518924)
    parser.add_argument("--out", type=Path, default=FULL_OUT)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--workers-per-gpu", type=int, default=6)
    parser.add_argument("--num-shards", type=int, default=48)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        full_p, rem_p, n_all, n_rem = freeze_full_manifests(args.out)
        log(f"DRY RUN OK: full={n_all} ({full_p}), remaining={n_rem} ({rem_p})")
        ok, reason, metrics = evaluate_handoff_gate(args.pilot_dir)
        log(f"DRY RUN gate preview: ok={ok}, reason={reason}, metrics={json.dumps(metrics)}")
        return

    lock_path = args.out / ".auto_handoff.lock"
    with lock_path.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log(f"Watcher started. Monitoring Pilot dir={args.pilot_dir}, pid={args.pilot_pid}")
        pilot_lock = args.pilot_dir / ".pipeline.lock"

        while True:
            alive = pid_alive(args.pilot_pid)
            unlocked = lock_is_free(pilot_lock)
            if not alive and unlocked:
                log("Pilot process exited and pipeline lock is released.")
                break
            time.sleep(args.poll_seconds)

        # Brief grace period for final file flushes
        time.sleep(10)

        ok, reason, metrics = evaluate_handoff_gate(args.pilot_dir)
        decision = dict(
            timestamp=ts(),
            pilot_dir=str(args.pilot_dir),
            approved=ok,
            reason=reason,
            metrics=metrics,
        )
        decision_path = args.out / "auto_handoff_decision.json"
        decision_path.write_text(json.dumps(decision, indent=2) + "\n")
        log(f"Gate evaluation complete: approved={ok}, reason={reason}")
        log(f"Decision written to {decision_path}")

        if not ok:
            log("Handoff blocked by safety gate. Exiting without starting full collection.")
            return

        full_p, rem_p, n_all, n_rem = freeze_full_manifests(args.out)
        log(f"Frozen full manifests: total={n_all}, remaining={n_rem} (reusing 2,304 Pilot episodes)")

        coll_out = args.out / "collection/parts/full_remainder"
        coll_log = args.out / "collection.log"
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/collect_s2_dagger.py"),
            "--checkpoint",
            str(INITIAL),
            "--manifest",
            str(rem_p),
            "--out",
            str(coll_out),
            "--takeover-mode",
            "paper",
            "--route-expert-version",
            "4",
            "--max-steps",
            "500",
            "--seed",
            str(SEED),
            "--gpus",
            args.gpus,
            "--workers-per-gpu",
            str(args.workers_per_gpu),
            "--num-shards",
            str(args.num_shards),
        ]
        log(f"Launching full collection ({n_rem} episodes, {args.num_shards} shards): {' '.join(cmd)}")
        with coll_log.open("a") as logf:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)
        log(f"Full collection exited with code {proc.returncode}")


if __name__ == "__main__":
    main()
