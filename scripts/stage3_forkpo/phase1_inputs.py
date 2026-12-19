"""Freeze and audit the Phase 1 inputs and shared experimental protocol."""

import fcntl
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import tempfile

from common import HABITAT_PYTHON, INDEX, MODEL, MODEL_PYTHON, OUT, PILOT, ROOT, SEED, rank
from qwen_vl.eval.habitat_r2r import sha256

PHASE = OUT / "phase1"
PANEL = ROOT / "results/sft/stage0/panel.json"
PILOT_RUN = PILOT.parents[3]
PANEL_HASH = "324a41b8de6ec82e305b740c9ef224bd7691c16012415357b478dc49ea247cda"
ARMS = dict(B="B_self_rewind", C="C_core", D="D_forkpo_zeroexpert", E="E_core_blindspot", A="A_grpo")
PILOT_ORDER = ("C", "E")
RUNTIME_FIELDS = ("stop_after_updates", "batch_budget_seconds", "core_budget_seconds")
GRADIENT_EVIDENCE = "diagnostics/batched_release/gradient_equivalence.json"
CONFIG = dict(
    schema=3, seed=SEED, gpus=[0, 1], arms=ARMS, arm_order=list(PILOT_ORDER), collection_workers_per_gpu=8,
    smoke_arm="E", smoke_updates=8, pilot_updates=64, stop_after_updates=32,
    batch_budget_seconds=600, core_budget_seconds=20 * 3600,
    collector="batched_response_online_anchors_v1",
    batch_instructions=4, group_size=4, updates_per_batch=1, reroll_all_fail_groups=False,
    temperature=1.0, max_steps=500, max_expert_steps=16, dtg_rise_m=1.0,
    reward="paper", objective="direct_action_log_probability", beta_kl=0.01,
    advantage_epsilon=1e-6, branch_std_floor=0.1,
    lora_rank=32, lora_alpha=64, lora_lr=5e-6, gdn_lr=5e-7,
    adamw_betas=[0.9, 0.95], weight_decay=0., grad_clip=1.,
    lr_schedule=dict(warmup_fraction=.05, warmup_steps_rule="ceil", after_warmup="constant"),
    scoring=dict(actions="all_four_canonical_sequences_including_eos", temperature=1.,
                 gradients="all_candidates_and_action_normalizer", active="batched",
                 policy_frames="recorded_rollout", reference_frames="recorded_rollout"),
    gate1=dict(retained_frame_mismatch_steps=0, four_action_kl_mean_lt=2e-3, ratio_p50_lt=1e-3,
               ratio_mae_lt=.03, top1_match_rate_ge=.98, gradient_cosine_ge=.999, gradient_relative_l2_le=.02),
    gate2_device_fraction_lt=.85, gate2_device_gib_lt=120,
    panel_sha256=PANEL_HASH,
)
PROTOCOL = """# ForkPO Phase 1 补充开工约定

- 训练采用高速批量前向和单扫描 GDN 边界伴随，四个规范动作按完整 token 序列打分，包含 EOS。归一化分母、GDN 状态和私有分支对真实前缀保留梯度。训练策略与冻结参考各自用自己的权重在同一条 rollout 记录的关键帧窗口上重新算概率。
- 每批优化器提交前核验全量有效采样动作。保留帧差异为 0，四动作 KL 均值 < `2e-3`，ratio 绝对误差 p50 < `1e-3`、均值 < `0.03`，Top1 一致率 ≥ `0.98`。放行还要求真实短轨迹的独立同算子逐候选反传校验通过，LoRA 与 GDN 余弦均 ≥ `0.999`、相对 L2 均 ≤ `2.0%`。记录两组梯度范数比。
- 每批拆为 16 个独立 rollout，同时启动每卡 8 个采集任务。两卡各分担每条指令的 2 个 rollout，优先派发 RxR。记录采集、重放反传、同步与提交的耗时，并监测每张卡实际设备峰值显存。
- 策略动作按两层候选批量打分，直接提交选定叶子的缓存。专家与替代动作使用原始 token 分段、跳过候选打分。主轨在观测前保存 step 0 与首次 DTG 触发前的滚动历史最低点，分支回卷时核验原位姿和 RGB SHA256。
- 以总更新数的 5% 向上取整作为线性 warmup 步数，随后保持 LoRA `5e-6` 和原生 GDN `5e-7`。冒烟 8 步的 warmup 为 1 步，正式 64 步为 4 步。第 8 步后用当时训练策略与冻结 S2 参考比较动作 KL，并核对 LoRA、GDN 分组的实际参数更新量及有限性。
- 每批仅更新一次，使用直接动作 log-prob 目标，按主轨有效策略动作数归一化。固定每条指令四条主轨并关闭全失败重采。
- 本轮完成 8 步冒烟后按 C、E 顺序训练，每臂在第 32 步原子提交后暂停。正式 manifest 仍为 256 条指令，原始 64 步优化器契约与 4 步 warmup 在第 32 步 checkpoint 中保留。严格回读第 32 步独立导航快照后，在 `eval_step_000032` 评测冻结的 200 R2R 与 200 RxR，使用 500 步纯 RGB greedy exact。
- 单批预算为 {batch_budget_seconds} 秒，本轮 C/E 训练与评测总预算为 20 小时。首批必须重采并通过真实轨迹等价性及无参数更新的全量 Gate 1 和双卡显存检查，再开始 8 步冒烟。
"""


def training_config(config):
    return {key: value for key, value in config.items() if key not in RUNTIME_FIELDS}


def gate1_checks(summary, equivalence):
    thresholds = CONFIG["gate1"]
    count = summary["count"]
    quantiles = summary["ratio_error"] or {}
    actual = dict(
        retained_frame_mismatch_steps=summary["retained_frame_mismatch_steps"],
        four_action_kl_mean=summary["four_action_kl_mean"], ratio_p50=quantiles.get("p50"),
        ratio_mae=summary["ratio_mae"], top1_match_rate=summary["top1_matches"] / count if count else None,
    )
    checks = {}
    for field, condition, threshold in (
        ("retained_frame_mismatch_steps", "eq", thresholds["retained_frame_mismatch_steps"]),
        ("four_action_kl_mean", "lt", thresholds["four_action_kl_mean_lt"]),
        ("ratio_p50", "lt", thresholds["ratio_p50_lt"]),
        ("ratio_mae", "lt", thresholds["ratio_mae_lt"]),
        ("top1_match_rate", "ge", thresholds["top1_match_rate_ge"]),
    ):
        value = actual[field]
        passed = (count > 0 and value is not None and math.isfinite(value)
                  and {"eq": value == threshold, "lt": value < threshold, "ge": value >= threshold}[condition])
        checks[field] = dict(actual=value, condition=condition, threshold=threshold, passed=passed)
    groups = equivalence.get("gradient", {})
    gradient_passed = equivalence.get("passed") is True and set(groups) == {"lora", "gdn"} and all(
        math.isfinite(group["cosine"]) and group["cosine"] >= thresholds["gradient_cosine_ge"]
        and math.isfinite(group["relative_l2"]) and group["relative_l2"] <= thresholds["gradient_relative_l2_le"]
        and not group["missing_gradient_disagreements"] for group in groups.values()
    )
    checks["same_operator_gradient"] = dict(actual=groups, threshold=dict(cosine=thresholds["gradient_cosine_ge"],
                                            relative_l2=thresholds["gradient_relative_l2_le"]),
                                            passed=gradient_passed)
    return dict(passed=all(check["passed"] for check in checks.values()), checks=checks)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def frozen(out, label):
    completed = subprocess.run(["sha256sum", "-c", str(OUT / "stage2_frozen.sha256")],
                               cwd=ROOT, capture_output=True, text=True)
    save_json(out / "logs" / f"frozen_{label}.json", dict(returncode=completed.returncode,
                                                        stdout=completed.stdout, stderr=completed.stderr))
    completed.check_returncode()


def build_manifests(index, digest):
    split = index["split"]
    held_out = set(split["dev_scenes"])
    if len(held_out) != 4 or len(split["train"]) != len(set(split["train"])):
        raise ValueError("Invalid index split")
    members = set(split["train"])
    validation = set(split["dev"])
    candidates = {"r2r": [], "rxr": []}
    seen = set()
    found = set()
    for row in index["episodes"]:
        dataset, partition, episode_id = (row[key] for key in ("dataset", "split", "episode_id"))
        uid = f"{dataset}:{partition}:{episode_id}"
        if uid not in members:
            continue
        instruction_id = str(row.get("instruction_id", episode_id))
        identity = (dataset, instruction_id)
        if (partition != "train" or row["scene"] in held_out or uid in validation
                or identity in seen or uid in found):
            raise ValueError(f"Invalid or duplicate training instruction {uid}")
        found.add(uid)
        seen.add(identity)
        candidates[dataset].append(dict(uid=uid, dataset=dataset, split=partition, episode_id=episode_id,
                                        instruction_id=instruction_id, instruction=row["instruction"],
                                        scene=row["scene"]))
    if found != members:
        raise ValueError("Training split references missing episodes")
    for rows in candidates.values():
        rows.sort(key=lambda row: (rank("phase1-manifest", row["uid"]), row["uid"]))
    manifests = {}
    for size, start in ((32, 0), (256, 16)):
        rows = []
        for batch in range(size // 4):
            offset = start + 2 * batch
            group = candidates["r2r"][offset:offset + 2] + candidates["rxr"][offset:offset + 2]
            if len(group) != 4:
                raise ValueError(f"Insufficient indexed instructions for manifest {size}")
            for row in group:
                rows.append(dict(row, order=len(rows), batch_id=batch, seed=SEED,
                                 main_seeds=[rank(batch, row["uid"], g, "main", 0) for g in range(4)]))
        manifests[size] = dict(index_sha256=digest, seed=SEED, held_out_scenes=sorted(held_out), rows=rows,
                               audit=dict(membership="split.train", dev_scene_leaks=0,
                                          identity_duplicates=0, cross_manifest_duplicates=0))
    if {r["uid"] for r in manifests[32]["rows"]} & {r["uid"] for r in manifests[256]["rows"]}:
        raise ValueError("Smoke and pilot manifests overlap")
    return manifests


def ensure_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Existing Phase 1 artifact has a different contract: {path}")
    else:
        save_json(path, value)


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    for name in ("tests", "phase1a", "arms", "paired", "logs", "diagnostics"):
        (out / name).mkdir(exist_ok=True)
    frozen(out, "startup")
    reference = json.loads((PILOT_RUN / "summary.json").read_text())
    if sha256(PANEL) != PANEL_HASH or reference["panel_sha256"] != PANEL_HASH:
        raise ValueError("Frozen panel digest does not match the S2 reference")
    config_file = out / "config.json"
    if config_file.exists():
        declared = json.loads(config_file.read_text())
        if set(declared) != set(CONFIG) or training_config(declared) != training_config(CONFIG):
            raise ValueError(f"Existing Phase 1 artifact has a different training contract: {config_file}")
        for field in RUNTIME_FIELDS:
            value = declared[field]
            if type(value) is not int or value <= 0:
                raise ValueError(f"Invalid Phase 1 run control {field} in {config_file}")
            CONFIG[field] = value
    ensure_json(config_file, CONFIG)
    protocol = out / "protocol.md"
    rendered = PROTOCOL.format(batch_budget_seconds=CONFIG["batch_budget_seconds"])
    if protocol.exists() and protocol.read_text() != rendered:
        raise ValueError(f"Existing Phase 1 protocol differs: {protocol}")
    protocol.write_text(rendered)
    index_sha = sha256(INDEX)
    for size, manifest in build_manifests(json.loads(INDEX.read_text()), index_sha).items():
        ensure_json(out / f"manifest_{size}.json", manifest)
    ensure_json(out / "provenance.json", dict(
        index=str(INDEX), index_sha256=index_sha, panel=str(PANEL), panel_sha256=PANEL_HASH,
        checkpoint=str(PILOT), checkpoint_sha256={p.name: sha256(p) for p in sorted(PILOT.iterdir()) if p.is_file()},
        model_path=str(MODEL), model_python=str(MODEL_PYTHON), habitat_python=str(HABITAT_PYTHON),
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        plan_sha256=sha256(ROOT / "doc/Stage3_ForkPO_Phase1执行计划.md"),
    ))
    if not (out / "status.json").exists():
        save_json(out / "status.json", dict(status="preparing", stage="phase1a", committed_updates=0,
                                            hostname=socket.gethostname(), root=str(out)))


if __name__ == "__main__":
    with (OUT / ".pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(PHASE)
