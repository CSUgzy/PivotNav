#!/usr/bin/env python3
"""Run ForkPO Phase 1 v2 (per-trajectory GRPO normalization + 1.5e-5 LR + stalled-wall blindspot): C32_v2 -> E32_v2."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "scripts"))

from common import HABITAT_PYTHON, MODEL_PYTHON, OUT, PILOT, worker_env
from phase1_collect import collect_batch
from phase1_eval import full_panel_evaluation
from phase1_inputs import ARMS, CONFIG, GRADIENT_EVIDENCE, PHASE, PILOT_ORDER, frozen, save_json, training_config
from phase1_report import paired, panel, report
from phase1_resources import monitor
from phase1_run import audit_release, completed, env, guarded_command, runtime_flags, status, synchronize_journals
from phase1_train import read
from qwen_vl.eval.habitat_r2r import sha256

PHASE_V2 = OUT / "phase1_v2"


def prepare_v2(root):
    root.mkdir(parents=True, exist_ok=True)
    for name in ("arms", "paired", "logs", "diagnostics", "diagnostics/batched_release"):
        (root / name).mkdir(parents=True, exist_ok=True)
    frozen(root, "startup")

    # Copy immutable shared artifacts from phase1 so cohort, provenance, and gradient evidence are bit-identical.
    for rel in ("manifest_256.json", "provenance.json", GRADIENT_EVIDENCE):
        src = PHASE / rel
        dst = root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Required phase1 artifact missing: {src}")
        if not dst.is_file():
            shutil.copy2(src, dst)
        elif sha256(src) != sha256(dst):
            raise ValueError(f"Copied v2 artifact differs from phase1: {dst}")

    v2_cfg = dict(CONFIG)
    v2_cfg.update(
        schema=4,
        arm_order=["C", "E"],
        pilot_updates=64,
        stop_after_updates=32,
        batch_budget_seconds=1200,
        core_budget_seconds=20 * 3600,
        lora_lr=1.5e-5,
        gdn_lr=1.5e-6,
        loss_normalization="per_trajectory",
        blindspot_stall_window=8,
    )
    cfg_path = root / "config.json"
    if cfg_path.exists():
        existing = read(cfg_path)
        if training_config(existing) != training_config(v2_cfg):
            raise ValueError(f"Existing phase1_v2 config differs: {cfg_path}")
        v2_cfg = existing
    else:
        save_json(cfg_path, v2_cfg)
    CONFIG.update(v2_cfg)
    (root / "protocol.md").write_text(
        "# ForkPO Phase 1 v2 协议\n\n"
        "- 修复 GRPO 长度偏置：主轨与分支损失改为标准 GRPO 按轨迹长度归一（`loss_normalization=per_trajectory`），消除失败长轨相对成功短轨 +27% 的负向权重偏置。\n"
        "- 上调 RL 峰值学习率：`lora_lr=1.5e-5`、`gdn_lr=1.5e-6`（保留 64 步契约与 4 步 warmup，`stop_after_updates=32`）。\n"
        "- `E_v2` 盲区升级：未触发 DTG 回升且自主失败时，若首次出现连续 ≥8 步位移 <0.10 m 且含 FORWARD 的顶墙受阻，则回卷至受阻起点执行最高分转向动作；否则回卷 `step=0` 执行次优移动动作（零新增专家调用）。\n"
        "- 复用 `phase1` 完全相同的 256 指令 manifest、S2 初始底模、冻结 200+200 exact 面板与全部 Gate 1/2 门禁。\n",
        encoding="utf-8",
    )
    return v2_cfg


def collect_guarded_v2(root, run, name, step, rows, arm, version, source, *, stall_window=0):
    batch = run / f"batch_{step:06d}"
    receipt = run / "logs" / f"collection_{step:06d}.json"
    if receipt.is_file():
        evidence = read(receipt)
        if len(list(batch.rglob("rollout.json"))) != 16:
            raise RuntimeError(f"Incomplete cached batch: {batch}")
        return evidence
    tick = time.perf_counter()
    with monitor(root / "logs" / f"device_{name}_collect_{step:06d}.jsonl", f"{name}:collect:{step}") as guard:
        paths = collect_batch(batch, rows, arm, version, source, stop=guard["stop"], stall_window=stall_window)
    evidence = dict(seconds=time.perf_counter() - tick, trajectories=len(paths),
                    device_peaks=guard["peak"], collector=CONFIG["collector"],
                    blindspot_stall_window=stall_window)
    save_json(receipt, evidence)
    return evidence


def stage_inputs_v2(root, run, arm, manifest):
    run.mkdir(exist_ok=True)
    (run / "logs").mkdir(exist_ok=True)
    contracts = dict(
        config=training_config(read(root / "config.json")) | dict(arm=arm, smoke=False),
        provenance=read(root / "provenance.json"),
        manifest_ref=dict(path=str(manifest), sha256=sha256(manifest)),
    )
    for name, content in contracts.items():
        path = run / f"{name}.json"
        if path.exists() and read(path) != content:
            raise ValueError(f"Incompatible v2 resume contract {path}")
        if not path.exists():
            save_json(path, content)
    return read(manifest)["rows"]


def train_arm_v2(root, run, arm, stop):
    total = CONFIG["pilot_updates"]
    name = ARMS[arm]
    manifest = root / "manifest_256.json"
    data = stage_inputs_v2(root, run, arm, manifest)
    start = completed(run)
    if start > stop:
        raise ValueError(f"Unexpected extra committed updates in {run}")
    if start:
        frozen(root, f"{name}_resume_{start:06d}")
        synchronize_journals(run, start)
    stall_window = CONFIG.get("blindspot_stall_window", 0) if arm == "E" else 0
    for step in range(start, stop):
        version = f"{arm}:{step}"
        batch = run / f"batch_{step:06d}"
        source = run / "resume" / f"step_{step:06d}" / "policy.pt" if step else None
        status(root, "collecting", stage=name, committed_updates=step, intended_updates=total)
        collection = collect_guarded_v2(root, run, name, step, data[4 * step:4 * step + 4],
                                        arm, version, source, stall_window=stall_window)
        status(root, "backward", stage=name, committed_updates=step, intended_updates=total)
        argv = [MODEL_PYTHON, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                SCRIPTS / "phase1_train.py", *runtime_flags(root, run, arm, step, False), "--batch", batch]
        tick = time.perf_counter()
        train_peaks = guarded_command(root, f"{name}_step_{step:06d}", argv, env("0,1"))
        training_wall = time.perf_counter() - tick
        if completed(run) != step + 1:
            raise RuntimeError(f"Optimizer update failed to commit exactly once in {run}")
        total_wall = collection["seconds"] + training_wall
        save_json(run / "logs" / f"batch_wall_{step:06d}.json",
                  dict(update=step + 1, collection_seconds=collection["seconds"], train_seconds=training_wall,
                       total_seconds=total_wall, training_device_peaks=train_peaks,
                       collection_device_peaks=collection.get("device_peaks")))
        synchronize_journals(run, step + 1)
        status(root, "committed", stage=name, committed_updates=step + 1, intended_updates=total)
        if total_wall > CONFIG["batch_budget_seconds"]:
            raise RuntimeError(f"{name} update {step + 1} batch wall {total_wall:.1f}s exceeds budget")
    frozen(root, f"{name}_training_after")
    checkpoint = run / "snapshots" / f"step_{stop:06d}" / "checkpoint"
    receipt = checkpoint.parent / "strict_readback.json"
    if not receipt.is_file():
        status(root, "exporting", stage=name, committed_updates=stop, intended_updates=total)
        guarded_command(root, f"{name}_export_{stop:06d}", [MODEL_PYTHON, "-u", SCRIPTS / "phase1_train.py",
                        *runtime_flags(root, run, arm, stop, False), "--export"], env("0"))
    readback = read(receipt)
    if (not readback["passed"] or readback["step"] != stop or readback["intended_updates"] != total
            or sha256(checkpoint / "model.safetensors") != readback["weights_sha256"]):
        raise RuntimeError(f"Strict readback checksum differs in {checkpoint}")
    return checkpoint


def write_v1_vs_v2_summary(root, stop):
    """Write a direct comparison of S2, v1 C32, v1 E32, and completed v2 arms."""
    rows_m, rows_e = {}, {}
    rows_m["S2"], rows_e["S2"] = panel(PILOT.parents[3] / "dev_exact")
    for label, path in (
        ("C32_v1", PHASE / "arms/C_core/eval_step_000032"),
        ("E32_v1", PHASE / "arms/E_core_blindspot/eval_step_000032"),
        ("C32_v2", root / f"arms/C_core/eval_step_{stop:06d}"),
        ("E32_v2", root / f"arms/E_core_blindspot/eval_step_{stop:06d}"),
    ):
        if (path / "summary.json").is_file():
            rows_m[label], rows_e[label] = panel(path)
    lines = [
        "# ForkPO Phase 1 v2 vs v1 对照总结",
        "",
        "| 模型 | R2R SR (自主) | R2R SPL | R2R OS | RxR SR (自主) | RxR SPL | RxR nDTW | 双榜 SR (自主) | 双榜 SPL | 总超时 | spin48 | blocked_fwd48 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in rows_m.items():
        r2r, rxr = m["r2r"], m["rxr"]
        lines.append(
            f"| {label} | {r2r['sr']:.2%} ({r2r['sr_auto']:.2%}) | {r2r['spl']:.2%} | {r2r['os']:.2%} "
            f"| {rxr['sr']:.2%} ({rxr['sr_auto']:.2%}) | {rxr['spl']:.2%} | {rxr['ndtw']:.2%} "
            f"| {m['mean']['sr']:.2%} ({m['mean']['sr_auto']:.2%}) | {m['mean']['spl']:.2%} "
            f"| {m['sum']['forced_stop']} | {m['sum']['spin48']} | {m['sum']['blocked_fwd48']} |"
        )
    pair_out = {}
    lines.extend(["", "| 配对 | 官方 SR 差值 | 95% CI | McNemar p | 自主 SR 差值 | SPL 差值 |", "|---|---:|---|---:|---:|---:|"])
    for cand in ("C32_v2", "E32_v2"):
        if cand not in rows_e:
            continue
        for ref in ("S2", "C32_v1", "E32_v1", "C32_v2"):
            if ref == cand or ref not in rows_e:
                continue
            p = paired(rows_e[cand], rows_e[ref])
            pair_out[f"{cand}_vs_{ref}"] = p
            sr = p["metrics"]["sr"]["mean"]
            lo, hi = sr["ci95"]
            lines.append(
                f"| {cand}_vs_{ref} | {sr['delta']:+.2%} | [{lo:+.2%}, {hi:+.2%}] | "
                f"{sr['mcnemar_exact_two_sided']:.4g} | {p['metrics']['sr_auto']['mean']['delta']:+.2%} | "
                f"{p['metrics']['spl']['mean']['delta']:+.2%} |"
            )
    (root / "summary_vs_v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json(root / "paired_vs_v1.json", pair_out)


def execute_v2(root, stop):
    prepare_v2(root)
    for arm in PILOT_ORDER:
        name = ARMS[arm]
        audit_release(root, arm)
        run = root / "arms" / name
        directory = run / f"eval_step_{stop:06d}"
        if not (directory / "summary.json").is_file():
            checkpoint = train_arm_v2(root, run, arm, stop)
            status(root, "evaluating", stage=name, committed_updates=stop, intended_updates=CONFIG["pilot_updates"])
            with monitor(root / "logs" / f"device_{name}_eval_step_{stop:06d}.jsonl", f"{name}:evaluation"):
                full_panel_evaluation(root, arm, checkpoint)
            frozen(root, f"{name}_evaluation_after")
        for dataset in ("r2r", "rxr"):
            out = directory / f"offline_dtg_{dataset}.json"
            if not out.exists():
                guarded_command(root, f"{name}_{stop:06d}_offline_dtg_{dataset}", [HABITAT_PYTHON, "-u",
                                SCRIPTS / "phase1_eval.py", "--offline-directory", directory,
                                "--dataset", dataset, "--out", out], worker_env(0))
        report(root, stop)
        write_v1_vs_v2_summary(root, stop)
        status(root, "evaluated", stage=name, committed_updates=stop, intended_updates=CONFIG["pilot_updates"])
    status(root, "complete", stage="phase1b_v2", arms=list(PILOT_ORDER), committed_updates_per_arm=stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PHASE_V2)
    parser.add_argument("--stop-after-updates", type=int, default=32)
    args = parser.parse_args()
    root = args.root.resolve()
    with (OUT / ".pipeline_v2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            execute_v2(root, args.stop_after_updates)
        except Exception as exc:
            previous = read(root / "status.json") if (root / "status.json").exists() else {}
            previous.pop("status", None)
            previous.pop("pid", None)
            previous.pop("error", None)
            save_json(root / "logs" / "pause.json", dict(error=str(exc), trace=traceback.format_exc(), **previous))
            status(root, "pause", error=str(exc), **previous)
            raise


if __name__ == "__main__":
    main()
