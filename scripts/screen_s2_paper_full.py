#!/usr/bin/env python3
"""Wait for Full Paper-aligned Stage 2 training to finish, then screen all 5 late snapshots on the frozen 200+200 exact panel."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import collect_s2_dagger as collect
import evaluate
import run_s2_event_pilot as event
import run_step1_batch as batch
from run_s2_full import panel_checks
from run_s2_pilot_diagnostic import rollout_diagnostics
from run_step1_revision import objective, saved_evidence
import stage0
from stage0_report import compare

FULL_OUT = ROOT / "results/s2_dagger/paper_aligned_full"
S1_BASE = ROOT / "results/sft/E1b_full_4gpu_from800/snapshot_screen/full_panel_3400/dev_exact"
PILOT_BASE = ROOT / "results/s2_dagger/paper_aligned_pilot/waypoint_sync/dev_exact"
FINAL_STEP = 3592
# Screen the final 1-epoch checkpoint first so results arrive early, then the 4 earlier late checkpoints.
SCREEN_STEPS = (3592, 3400, 3200, 3000, 2800)


def lock_is_held(lock_path):
    if not lock_path.exists():
        return False
    with lock_path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        else:
            fcntl.flock(handle, fcntl.LOCK_UN)
            return False


def latest_training_step(out_dir):
    tm = out_dir / "training/training_metrics.jsonl"
    if not tm.is_file():
        return None
    try:
        lines = [line for line in tm.read_text().splitlines() if line.strip()]
        if not lines:
            return None
        row = json.loads(lines[-1])
        return row.get("step"), row.get("loss"), row.get("seconds")
    except Exception:
        return None


def verify_training_finished(out_dir, steps):
    verification_path = out_dir / "training/verification.json"
    if not verification_path.is_file():
        return False, f"missing {verification_path}"
    ver = stage0.load(verification_path)
    if ver.get("strict_load") is not True or ver.get("step") != FINAL_STEP:
        return False, f"unexpected verification.json: {ver}"
    for step in steps:
        ckpt = out_dir / f"training/snapshots/step_{step:06d}/checkpoint"
        for name in ("model.safetensors", "navigation.json", "sft_run.json"):
            if not (ckpt / name).is_file():
                return False, f"missing {ckpt / name}"
        if stage0.load(ckpt / "sft_run.json").get("step") != step:
            return False, f"step mismatch in {ckpt / 'sft_run.json'}"
    return True, "ok"


def training_process_alive():
    proc = subprocess.run(
        ["pgrep", "-f", "run_s2_paper_full_train.py|paper_aligned_full/index"],
        capture_output=True, text=True,
    )
    return proc.returncode == 0


def wait_for_training(out_dir, steps, poll_seconds):
    lock_path = out_dir / ".full_train.lock"
    print(f"[Wait] Waiting for Full Stage 2 training ({out_dir}) to finish and release {lock_path} ...", flush=True)
    last_log = 0.0
    while True:
        held = lock_is_held(lock_path) or training_process_alive()
        ready, detail = verify_training_finished(out_dir, steps)
        if not held:
            if ready:
                print(f"[Wait] Training process exited and all {len(steps)} snapshots + strict_load verified!", flush=True)
                time.sleep(5)
                return
            raise RuntimeError(
                f"Training lock {lock_path} is not held and no training process is active, "
                f"but training artifacts are incomplete ({detail}). Check {out_dir / 'full_train.log'}."
            )
        now = time.time()
        if now - last_log >= 600 or last_log == 0.0:
            prog = latest_training_step(out_dir)
            if prog is not None:
                step, loss, secs = prog
                pct = step / FINAL_STEP * 100
                print(f"  [{time.strftime('%Y-%m-%d %H:%M:%S')}] training active: step {step}/{FINAL_STEP} "
                      f"({pct:.1f}%), loss={loss:.4f}, last_step={secs:.1f}s", flush=True)
            else:
                print(f"  [{time.strftime('%Y-%m-%d %H:%M:%S')}] training active (waiting for metrics...)", flush=True)
            last_log = now
        time.sleep(poll_seconds)


def enrich_metrics(metrics, rows):
    by_ds = {}
    for ds, metric in metrics.items():
        autonomous = sum(
            row["metrics"].get("success", 0) and not row["failed"] and not row["forced_stop"]
            for row in rows[ds].values()
        )
        n = len(rows[ds])
        by_ds[ds] = metric | rollout_diagnostics(rows[ds]) | dict(
            autonomous_sr=autonomous / n if n else 0.0,
            os_minus_sr=metric["oracle_success"] - metric["sr"],
        )
    return dict(
        by_dataset=by_ds,
        total_timeouts=sum(m["forced_stops"] for m in metrics.values()),
        average_sr=sum(m["sr"] for m in metrics.values()) / 2,
        average_autonomous_sr=sum(m["autonomous_sr"] for m in by_ds.values()) / 2,
        average_spl=sum(m["spl"] for m in metrics.values()) / 2,
    )


def load_verified_eval(directory, expected_ids, checkpoint=None):
    for ds in ("r2r", "rxr"):
        if not (directory / ds / "merged/summary.json").is_file():
            return None
    metrics, rows = saved_evidence(directory)
    if any(set(rows[ds]) != expected_ids[ds] or not metrics[ds]["complete"] for ds in ("r2r", "rxr")):
        raise ValueError(f"Saved evaluation panel differs or is incomplete in {directory}")
    if checkpoint is not None:
        weights = stage0.sha256(checkpoint / "model.safetensors")
        navigation = stage0.sha256(checkpoint / "navigation.json")
        for ds in ("r2r", "rxr"):
            contract = stage0.load(directory / ds / "merged/evaluation_contract.json")
            if (contract["weights_sha256"], contract["navigation_sha256"]) != (weights, navigation):
                raise ValueError(f"Evaluation checkpoint digest mismatch in {directory / ds}")
    return metrics, rows


def format_markdown(records, ranking, selected, strict_selected):
    lines = [
        "# Full Stage 2 (Paper-aligned 28,735 eps) 末段快照筛选报告",
        "",
        "冻结评测面板：`200 R2R + 200 RxR`，纯 RGB greedy `exact`（500 步上限，无推理启发式）。",
        "",
        "| 模型 / 快照 | R2R SR (Auto) | R2R SPL | R2R OS (OS-SR) | R2R TO (spin/blk) | RxR SR (Auto) | RxR SPL | RxR nDTW | RxR OS (OS-SR) | RxR TO (spin/blk) | Mean SR (Auto) | Mean SPL | Total TO |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order = ["s1_step_003400", "paper_pilot_step_000288"] + [f"full_step_{s:06d}" for s in sorted(SCREEN_STEPS)]
    for name in order:
        if name not in records:
            continue
        rec = records[name]
        r2r = rec["by_dataset"]["r2r"]
        rxr = rec["by_dataset"]["rxr"]
        tag = " **★**" if selected and name == f"full_step_{selected:06d}" else ""
        lines.append(
            f"| {name}{tag} "
            f"| {r2r['sr']*100:.2f}% ({r2r['autonomous_sr']*100:.2f}%) "
            f"| {r2r['spl']*100:.2f}% "
            f"| {r2r['oracle_success']*100:.2f}% ({r2r['os_minus_sr']*100:.2f}) "
            f"| {r2r['forced_stops']} ({r2r['spin_last_48']}/{r2r['blocked_forward_last_48']}) "
            f"| {rxr['sr']*100:.2f}% ({rxr['autonomous_sr']*100:.2f}%) "
            f"| {rxr['spl']*100:.2f}% "
            f"| {rxr['ndtw']*100:.2f}% "
            f"| {rxr['oracle_success']*100:.2f}% ({rxr['os_minus_sr']*100:.2f}) "
            f"| {rxr['forced_stops']} ({rxr['spin_last_48']}/{rxr['blocked_forward_last_48']}) "
            f"| {rec['average_sr']*100:.2f}% ({rec['average_autonomous_sr']*100:.2f}%) "
            f"| {rec['average_spl']*100:.2f}% "
            f"| {rec['total_timeouts']} |"
        )
    lines.extend([
        "",
        f"- **主目标排名**（Average SR → RxR nDTW → Average SPL）：`{ranking}`",
        f"- **严格全门禁冠军**：`step_{strict_selected:06d}`" if strict_selected else "- **严格全门禁冠军**：无（请查看各快照 `checks` 详情）",
        f"- **综合最优候选（★）**：`step_{selected:06d}`" if selected else "- **综合最优候选**：无",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FULL_OUT)
    parser.add_argument("--gpus", type=collect.gpu_list, default=["0", "1"])
    parser.add_argument("--workers-per-gpu", type=int, default=6)
    parser.add_argument("--steps", type=int, nargs="+", default=list(SCREEN_STEPS))
    parser.add_argument("--wait", action="store_true", help="Wait for training lock release before screening")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--dry-run", action="store_true", help="Verify panel, evaluator, and baselines only")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    screen_dir = out_dir / "snapshot_screen"
    screen_dir.mkdir(parents=True, exist_ok=True)

    panel = batch.verify_panel()
    expected_ids = {ds: {row["episode_id"] for row in panel["datasets"][ds]["episodes"]} for ds in ("r2r", "rxr")}
    evaluator_source = event.frozen_evaluator()

    s1_metrics, s1_rows = load_verified_eval(S1_BASE, expected_ids)
    pilot_metrics, pilot_rows = load_verified_eval(PILOT_BASE, expected_ids)
    records = dict(
        s1_step_003400=enrich_metrics(s1_metrics, s1_rows),
        paper_pilot_step_000288=enrich_metrics(pilot_metrics, pilot_rows),
    )

    if args.dry_run:
        print("DRY RUN OK: panel, frozen evaluator, S1 baseline, and Paper Pilot baseline all verified.")
        print(f"  S1 step_003400: Mean SR={records['s1_step_003400']['average_sr']*100:.2f}%, TO={records['s1_step_003400']['total_timeouts']}")
        print(f"  Pilot step_288: Mean SR={records['paper_pilot_step_000288']['average_sr']*100:.2f}%, TO={records['paper_pilot_step_000288']['total_timeouts']}")
        return

    with collect.collection_lock(screen_dir / ".screen.lock"):
        if args.wait:
            wait_for_training(out_dir, args.steps, args.poll_seconds)
        else:
            ready, detail = verify_training_finished(out_dir, args.steps)
            if not ready:
                raise RuntimeError(f"Training artifacts not ready: {detail}")

        eval_ns = argparse.Namespace(
            out=screen_dir,
            gpus=args.gpus,
            workers_per_gpu=args.workers_per_gpu,
            model_python=Path(sys.executable),
            habitat_python=Path(evaluate.default_python("glancenav-habitat")),
            evaluator_source=evaluator_source,
        )

        snapshots = {}
        paired_vs_s1 = {}
        paired_vs_pilot = {}
        strict_eligible = {}
        all_objectives = {}

        for step in args.steps:
            arm = f"step_{step:06d}"
            checkpoint = out_dir / f"training/snapshots/{arm}/checkpoint"
            eval_dir = screen_dir / arm / "dev_exact"
            cached = load_verified_eval(eval_dir, expected_ids, checkpoint)
            if cached is None:
                print(f"[Screen] Evaluating {arm} on frozen 200 R2R + 200 RxR exact ({len(args.gpus)} GPUs x {args.workers_per_gpu} workers) ...",
                      flush=True)
                t0 = time.time()
                batch.evaluate_snapshot(eval_ns, arm, panel, checkpoint)
                print(f"[Screen] Finished {arm} in {(time.time() - t0)/60:.1f} min", flush=True)
                metrics, rows = load_verified_eval(eval_dir, expected_ids, checkpoint)
            else:
                print(f"[Screen] Reusing verified exact evaluation for {arm}", flush=True)
                metrics, rows = cached

            enriched = enrich_metrics(metrics, rows)
            records[f"full_{arm}"] = enriched
            checks = panel_checks(enriched["by_dataset"], records["s1_step_003400"]["by_dataset"])
            checks.update(
                rxr_ndtw_strict=enriched["by_dataset"]["rxr"]["ndtw"] > 0.6116,
                rxr_timeouts_at_most_32=enriched["by_dataset"]["rxr"]["forced_stops"] <= 32,
                total_timeouts_at_most_36=enriched["total_timeouts"] <= 36,
            )
            obj = objective(enriched["by_dataset"])
            all_objectives[step] = obj
            if all(checks.values()):
                strict_eligible[step] = obj

            paired_vs_s1[arm] = {ds: compare(s1_rows[ds], rows[ds]) for ds in ("r2r", "rxr")}
            paired_vs_pilot[arm] = {ds: compare(pilot_rows[ds], rows[ds]) for ds in ("r2r", "rxr")}
            snapshots[arm] = dict(
                step=step,
                checkpoint=str(checkpoint),
                weights_sha256=stage0.sha256(checkpoint / "model.safetensors"),
                navigation_sha256=stage0.sha256(checkpoint / "navigation.json"),
                summary=enriched,
                objective=list(obj),
                checks=checks,
                all_checks_passed=all(checks.values()),
            )
            r2r = enriched["by_dataset"]["r2r"]
            rxr = enriched["by_dataset"]["rxr"]
            print(
                f"  >> {arm}: R2R SR={r2r['sr']*100:.2f}% (auto {r2r['autonomous_sr']*100:.2f}%) SPL={r2r['spl']*100:.2f}% TO={r2r['forced_stops']} | "
                f"RxR SR={rxr['sr']*100:.2f}% (auto {rxr['autonomous_sr']*100:.2f}%) SPL={rxr['spl']*100:.2f}% nDTW={rxr['ndtw']*100:.2f}% TO={rxr['forced_stops']} | "
                f"Mean SR={enriched['average_sr']*100:.2f}% SPL={enriched['average_spl']*100:.2f}% TotalTO={enriched['total_timeouts']} | "
                f"checks={sum(checks.values())}/{len(checks)}",
                flush=True,
            )
            evaluate.write_json(screen_dir / "progress.json", dict(completed=list(snapshots), snapshots=snapshots))

        ranking = sorted(all_objectives, key=lambda s: (*all_objectives[s], -s), reverse=True)
        strict_ranking = sorted(strict_eligible, key=lambda s: (*strict_eligible[s], -s), reverse=True)
        strict_selected = strict_ranking[0] if strict_ranking else None
        selected = strict_selected if strict_selected is not None else (ranking[0] if ranking else None)

        selection = dict(
            status="candidate" if strict_selected else "review_needed",
            selected_step=selected,
            selected_checkpoint=snapshots[f"step_{selected:06d}"]["checkpoint"] if selected else None,
            strict_selected_step=strict_selected,
            ranking=ranking,
            strict_ranking=strict_ranking,
            panel_sha256=stage0.sha256(stage0.OUT / "panel.json"),
            baselines=dict(
                s1_step_003400=records["s1_step_003400"],
                paper_pilot_step_000288=records["paper_pilot_step_000288"],
            ),
            snapshots=snapshots,
            paired_vs_s1=paired_vs_s1,
            paired_vs_pilot=paired_vs_pilot,
        )
        evaluate.write_json(screen_dir / "selection.json", selection)
        md = format_markdown(records, ranking, selected, strict_selected)
        (screen_dir / "summary.md").write_text(md, encoding="utf-8")
        print("\n" + md, flush=True)
        print(f"[Screen] Done! Selection saved to {screen_dir / 'selection.json'} and {screen_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
