"""Exact-panel comparisons, paired uncertainty and Pilot screening."""

from collections import Counter
from math import comb
from pathlib import Path
import shlex

import numpy as np

from common import MODEL_PYTHON, SEED
from phase1_inputs import ARMS, PILOT_ORDER, PILOT_RUN, save_json
from phase1_train import read
from run_s2_pilot_diagnostic import rollout_diagnostics
from run_step1_revision import saved_evidence

DATASETS = ("r2r", "rxr")


def features(row):
    metrics = row["metrics"]
    success = int(metrics["success"])
    forced = row["forced_stop"]
    end = rollout_diagnostics({row["episode_id"]: row})
    return dict(
        sr=success, sr_auto=int(success and not forced), spl=metrics["spl"],
        spl_auto=metrics["spl"] if not forced else 0., os=metrics["oracle_success"],
        ndtw=metrics.get("ndtw"), distance=metrics["distance_to_goal"], steps=len(row["actions"]),
        forced_stop=int(forced), forced_stop_success=int(forced and success),
        stationary=end["stationary_last_48"], spin48=end["spin_last_48"], blocked_fwd48=end["blocked_forward_last_48"],
        missed_stop=int(metrics["oracle_success"] and not success),
    )


def panel(directory):
    persisted, full = saved_evidence(directory)
    metrics, episodes = {}, {}
    for dataset in DATASETS:
        rows = full[dataset]
        episodes[dataset] = {row["episode_uid"]: features(row) for row in rows.values()}
        population = list(episodes[dataset].values())
        if len(population) != len(rows) or not population:
            raise ValueError(f"Duplicate or missing evaluator identities {dataset} in {directory}")
        avg = {key: float(np.mean([row[key] for row in population]))
               for key in ("sr", "sr_auto", "spl", "spl_auto", "os", "distance", "steps")}
        total = {key: sum(row[key] for row in population)
                 for key in ("forced_stop", "forced_stop_success", "stationary", "spin48", "blocked_fwd48")}
        p = persisted[dataset]
        action_counts = p["executed_action_counts"]
        metrics[dataset] = dict(episodes=len(rows), coverage=len(rows) / 200, **avg, **total,
                                os_minus_sr=avg["os"] - avg["sr"], ndtw=p["ndtw"],
                                turns=rollout_diagnostics(rows)["turn_fraction"],
                                forward=action_counts.get("MOVE_FORWARD", action_counts.get("1", 0)) /
                                sum(action_counts.values()), invalid=p["invalid_responses"], failures=p["failures"])
    metrics["mean"] = {key: sum(metrics[ds][key] for ds in DATASETS) / 2
                       for key in ("sr", "sr_auto", "spl", "spl_auto", "os", "os_minus_sr")}
    metrics["sum"] = {key: sum(metrics[ds][key] for ds in DATASETS)
                      for key in ("forced_stop", "forced_stop_success", "stationary", "spin48", "blocked_fwd48",
                                  "invalid", "failures")}
    return metrics, episodes


def both_success(first, second):
    wins = int(np.sum((first == 1) & (second == 0)))
    losses = int(np.sum((first == 0) & (second == 1)))
    decision = wins + losses
    ties = len(first) - decision
    lower = min(wins, losses)
    p = min(1., 2 * sum(comb(decision, i) / (2 ** decision) for i in range(lower + 1)))
    return dict(wins=wins, losses=losses, ties=ties, both_success=int(np.sum(first * second)),
                both_failure=int(np.sum((1 - first) * (1 - second))), mcnemar_exact_two_sided=p)


def paired(candidate, baseline):
    draws = {}
    uids = {}
    rng = np.random.default_rng(SEED)
    for dataset in DATASETS:
        a, b = candidate[dataset], baseline[dataset]
        if a.keys() != b.keys():
            raise ValueError(f"Evaluation episode UIDs differ for {dataset}")
        uids[dataset] = sorted(a)
        draws[dataset] = rng.integers(0, len(a), size=(10000, len(a)))

    def ci(values):
        return np.quantile(values, [.025, .975]).tolist()

    results, migrations = {}, {}
    for ds in DATASETS:
        parts = [(candidate[ds][uid], baseline[ds][uid]) for uid in uids[ds]]
        migrations[ds] = dict(
            blocked_to_success=sum(b["blocked_fwd48"] and a["sr_auto"] for a, b in parts),
            spin_to_success=sum(b["spin48"] and a["sr_auto"] for a, b in parts),
            success_to_blocked=sum(b["sr_auto"] and a["blocked_fwd48"] for a, b in parts),
            success_to_spin=sum(b["sr_auto"] and a["spin48"] for a, b in parts),
            timeout_to_success=sum(b["forced_stop"] and a["sr_auto"] for a, b in parts),
            success_to_timeout=sum(b["sr_auto"] and a["forced_stop"] for a, b in parts),
            failure_status={
                field: dict(cleared=sum(b[field] and not a[field] for a, b in parts),
                            appeared=sum(not b[field] and a[field] for a, b in parts),
                            persisted=sum(a[field] and b[field] for a, b in parts))
                for field in ("forced_stop", "spin48", "blocked_fwd48")
            },
            auto_to_forced_success=sum(b["sr_auto"] and a["forced_stop_success"] for a, b in parts),
            missed_stop_to_auto=sum(b["missed_stop"] and a["sr_auto"] for a, b in parts),
            os_0_to_1=sum(not b["os"] and a["os"] for a, b in parts),
            os_1_to_0=sum(b["os"] and not a["os"] for a, b in parts),
        )
    for key in ("sr", "sr_auto", "spl", "ndtw"):
        eligible = ("rxr",) if key == "ndtw" else DATASETS
        result, samples, candidate_groups, baseline_groups = {}, [], [], []
        for ds in eligible:
            left = np.array([candidate[ds][uid][key] for uid in uids[ds]], dtype=np.float64)
            right = np.array([baseline[ds][uid][key] for uid in uids[ds]], dtype=np.float64)
            difference = left - right
            sampled = difference[draws[ds]].mean(axis=1)
            result[ds] = dict(delta=float(difference.mean()), ci95=ci(sampled), n=len(left))
            if key in ("sr", "sr_auto"):
                result[ds].update(both_success(left, right))
            samples.append(sampled)
            candidate_groups.append(left)
            baseline_groups.append(right)
        if len(eligible) == 2:
            result["mean"] = dict(delta=float(np.mean([result[ds]["delta"] for ds in eligible])),
                                  ci95=ci(np.mean(samples, axis=0)), n=sum(map(len, candidate_groups)))
            if key in ("sr", "sr_auto"):
                result["mean"].update(both_success(np.concatenate(candidate_groups), np.concatenate(baseline_groups)))
        results[key] = result
    return dict(metrics=results, migrations=migrations, bootstrap=dict(seed=SEED, resamples=10000, stratified=True))


def pilot(candidate, baseline, safe):
    specs = [
        ("mean_official_sr", candidate["mean"]["sr"], .6125, baseline["mean"]["sr"], ">="),
        ("mean_autonomous_sr", candidate["mean"]["sr_auto"], .61, baseline["mean"]["sr_auto"], ">="),
        ("mean_spl", candidate["mean"]["spl"], baseline["mean"]["spl"], baseline["mean"]["spl"], ">="),
        ("r2r_official_sr", candidate["r2r"]["sr"], .63, baseline["r2r"]["sr"], ">="),
        ("rxr_official_sr", candidate["rxr"]["sr"], .555, baseline["rxr"]["sr"], ">="),
        ("rxr_ndtw", candidate["rxr"]["ndtw"], baseline["rxr"]["ndtw"] - .005, baseline["rxr"]["ndtw"], ">="),
        ("timeouts", candidate["sum"]["forced_stop"], 30, baseline["sum"]["forced_stop"], "<="),
        ("spin48", candidate["sum"]["spin48"], 9, baseline["sum"]["spin48"], "<="),
        ("blocked_fwd48", candidate["sum"]["blocked_fwd48"], 18, baseline["sum"]["blocked_fwd48"], "<="),
        ("coverage", min(candidate[ds]["episodes"] for ds in DATASETS), 200, 200, ">="),
        ("invalid_or_failed", candidate["sum"]["invalid"] + candidate["sum"]["failures"], 0, 0, "<="),
        ("final_snapshot_and_safety", int(safe), 1, 1, ">="),
    ]
    checks = {}
    for name, actual, threshold, s2, relation in specs:
        valid = actual >= threshold if relation == ">=" else actual <= threshold
        checks[name] = dict(actual=actual, threshold=threshold, relation=relation, delta_vs_s2=actual - s2,
                            passed=valid)
    missed = [key for key, value in checks.items() if not value["passed"]]
    return dict(status="pause" if missed else "go", checks=checks, missed=missed)


def aggregate_training(run, step):
    batch = [read(run / "resume" / f"step_{i:06d}" / "metrics.json") for i in range(1, step + 1)]
    counters = Counter()
    for update in batch:
        counters.update({key: value for key, value in update["branch"].items() if type(value) is int})
        counters.update({key: value for key, value in update["rollout"].items() if type(value) is int})
    effective = sum(counters[key] for key in ("branch_nonzero_decisions", "expert_nonzero_decisions"))
    environment_steps = sum(counters[key] for key in ("main_env_steps", "branch_env_steps", "prefix_replay_env_steps"))
    diagnostics = {}
    for label in ("all", "step0"):
        rows = [update["branch"]["suffix_by_type"][label] for update in batch]
        values = {key: sum(row[key] for row in rows) for key in rows[0] if key != "instructions"}
        values["unique_instructions"] = len({uid for row in rows for uid in row["instructions"]})
        values["rescue_rate"] = values["rescues"] / values["failed_mains"] if values["failed_mains"] else None
        diagnostics[label] = values
    failures = sum(row["rollout"]["triggers"].get("untriggered_failure", 0) for row in batch)
    return dict(updates=len(batch), **counters, total_env_steps=environment_steps,
                untriggered_failures=failures, untriggered_failure_rate=failures / counters["main_rollouts"],
                suffix=diagnostics,
                effective_branch_decisions_per_1000_env_steps=1000 * effective / environment_steps,
                train_gpu_hours=sum(update["elapsed"] for update in batch) * 2 / 3600,
                mean_return=float(np.mean([row["rollout"]["paper_reward"]["mean"] for row in batch])))


def blindspot_training(run):
    counters = Counter()
    for path in sorted(run.glob("batch_*/*/*/*/rollout.json")):
        rec = read(path)
        main, branch = rec["main"], rec["branch"]
        if rec["trigger"] is not None or main["metrics"]["s_auto"]:
            continue
        counters["untriggered_failures"] += 1
        trajectory = dict(episode_id=rec["row"]["episode_id"], actions=[dict(executed=a["action"])
                          for a in main["actions"]], trajectory=[a["position"] for a in main["poses"]],
                          forced_stop=main["actions"][-1]["forced_stop"])
        blocked = rollout_diagnostics({rec["row"]["uid"]: trajectory})["blocked_forward_last_48"]
        counters["untriggered_blocked_fwd48"] += blocked
        if branch is None or branch["kind"] != "step0":
            continue
        counters["step0_attempts"] += 1
        counters["step0_rescues"] += branch["metrics"]["s_auto"]
        counters["step0_blocked_rescues"] += blocked and branch["metrics"]["s_auto"]
        counters["step0_env_steps"] += len(branch["actions"])
        counters["step0_with_nonzero_suffix_credit"] += (
            any(step["action_source"] == "policy" for step in branch["actions"])
            and branch["metrics"]["paper"] != main["metrics"]["paper"]
        )
    return {name: counters[name] for name in (
        "untriggered_failures", "untriggered_blocked_fwd48", "step0_attempts", "step0_rescues",
        "step0_blocked_rescues", "step0_env_steps", "step0_with_nonzero_suffix_credit",
    )}


def report(root, step):
    metrics, episodes = {}, {}
    baseline_directory = PILOT_RUN / "dev_exact"
    metrics["S2"], episodes["S2"] = panel(baseline_directory)
    arms, pairs = {}, {}
    for arm in PILOT_ORDER:
        name = ARMS[arm]
        run = root / "arms" / name
        directory = run / f"eval_step_{step:06d}"
        receipt = run / "snapshots" / f"step_{step:06d}" / "strict_readback.json"
        if not (directory / "summary.json").is_file() or not receipt.is_file():
            continue
        ident = f"{arm}{step}"
        metrics[ident], episodes[ident] = panel(directory)
        cost = aggregate_training(run, step)
        evaluation = read(directory / "summary.json")
        collection = sum(read(run / "logs" / f"collection_{i:06d}.json")["seconds"] for i in range(step))
        cost.update(collection_gpu_hours=2 * collection / 3600,
                    eval_gpu_hours=2 * evaluation["evaluation_seconds"] / 3600)
        cost["sample_and_train_gpu_hours"] = cost["collection_gpu_hours"] + cost["train_gpu_hours"]
        cost["total_gpu_hours"] = cost["sample_and_train_gpu_hours"] + cost["eval_gpu_hours"]
        delta = metrics[ident]["mean"]["sr"] - metrics["S2"]["mean"]["sr"]
        cost["sr_delta_per_gpu_hour_including_eval"] = delta / cost["total_gpu_hours"]
        cost["sr_delta_per_gpu_hour_excluding_eval"] = delta / cost["sample_and_train_gpu_hours"]
        screening = pilot(metrics[ident], metrics["S2"], read(receipt)["passed"])
        arms[ident] = dict(metrics=metrics[ident], cost=cost, pilot=screening)
        save_json(directory / "comparison.json", arms[ident])
        (directory / "comparison.md").write_text(f"# ForkPO {ident}\n\nPilot {screening['status']}\n\n"
                                       + "、".join(screening["missed"]) + "\n")
    c, e = (f"{arm}{step}" for arm in PILOT_ORDER)
    for arm in arms:
        for ref in ("S2", c):
            if ref == arm or ref not in episodes:
                continue
            ident = f"{arm}_vs_{ref}"
            pairs[ident] = paired(episodes[arm], episodes[ref])
            save_json(root / "paired" / f"{ident}.json", pairs[ident])
    e_vs_c = None
    if e in arms and c in arms:
        e_vs_c = dict(train={ident: dict(untriggered_failure_rate=arms[ident]["cost"]["untriggered_failure_rate"],
                                       suffix=arms[ident]["cost"]["suffix"]) for ident in (c, e)})
        for ds in DATASETS:
            after_rows, before_rows = [read(root / "arms" / ARMS[a] / f"eval_step_{step:06d}" /
                                           f"offline_dtg_{ds}.json") for a in ("E", "C")]
            if after_rows.keys() != before_rows.keys():
                raise ValueError("Offline DTG UIDs differ")
            before = {uid for uid, row in before_rows.items() if row["trigger_step"] is None and not row["autonomous_success"]}
            after = {uid for uid, row in after_rows.items() if row["trigger_step"] is None and not row["autonomous_success"]}
            e_vs_c[ds] = dict(c_untriggered_failures=len(before), e_untriggered_failures=len(after),
                             c_blindspot_to_e_success=sum(after_rows[uid]["autonomous_success"] for uid in before),
                             c_blindspot_blocked_to_e_success=sum(before_rows[uid]["blocked_fwd48"] and
                                                                   after_rows[uid]["autonomous_success"] for uid in before))
    complete = len(arms) == len(PILOT_ORDER)
    command = shlex.join([str(MODEL_PYTHON), "-u", str(Path(__file__).with_name("phase1_run.py")),
                          "--root", str(root), "--stop-after-updates", str(step)])
    result = dict(status="complete" if complete else "in_progress", panel_sha256=read(root / "config.json")["panel_sha256"],
                  panel=metrics, arms=arms, paired=pairs, e_vs_c=e_vs_c, launch_and_resume_command=command)
    save_json(root / f"summary_step_{step:06d}.json", result)
    headings = [
        "# ForkPO Phase 1",
        "",
        "| 实验 | R2R 官方 SR | R2R 自主 SR | R2R SPL | R2R OS | RxR 官方 SR | RxR 自主 SR | RxR SPL | RxR OS | RxR nDTW | 双榜 SR | 双榜 SPL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, values in metrics.items():
        by_dataset = [values[ds][key] for ds in DATASETS for key in ("sr", "sr_auto", "spl", "os")]
        data = [*by_dataset, values["rxr"]["ndtw"], values["mean"]["sr"], values["mean"]["spl"]]
        headings.append(f"| {arm} | " + " | ".join(f"{x:.2%}" for x in data) + " |")
    headings.extend(["", "| 实验 | R2R OS−SR | RxR OS−SR | R2R TURN | RxR TURN | 总超时 | spin48 | blocked_fwd48 | 强停成功 | 非法输出 | 运行异常 |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for arm, values in metrics.items():
        data = [values["sum"][key] for key in ("forced_stop", "spin48", "blocked_fwd48",
                                              "forced_stop_success", "invalid", "failures")]
        fractions = [values[ds][key] for key in ("os_minus_sr", "turns") for ds in DATASETS]
        headings.append(f"| {arm} | " + " | ".join([f"{x:.2%}" for x in fractions] + list(map(str, data))) + " |")
    headings.extend(["", "| 实验 | 更新 | 主轨 | 分支 | 救回 | 专家调用 | 交互步 | GPU 小时 | Pilot |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|---|"])
    for arm, meta in arms.items():
        cost = meta["cost"]
        data = [cost[key] for key in ("updates", "main_rollouts", "branches", "rescued_autonomous_failures",
                                      "expert_calls", "total_env_steps")]
        headings.append(f"| {arm} | " + " | ".join(map(str, data)) +
                        f" | {cost['total_gpu_hours']:.2f} | {meta['pilot']['status']} |")
    headings.extend(["", "| 配对 | 官方 SR 差值 | 95% CI | McNemar p | 自主 SR 差值 | SPL 差值 |",
                     "|---|---:|---|---:|---:|---:|"])
    for ident, comparison in pairs.items():
        model = comparison["metrics"]
        sr = model["sr"]["mean"]
        lower, upper = sr["ci95"]
        headings.append(f"| {ident} | {sr['delta']:+.2%} | [{lower:+.2%}, {upper:+.2%}] | "
                        f"{sr['mcnemar_exact_two_sided']:.4g} | {model['sr_auto']['mean']['delta']:+.2%} | "
                        f"{model['spl']['mean']['delta']:+.2%} |")
    if complete:
        headings.extend(["", f"## {e} 对 {c} 的逐集配对", "",
                         "| 数据集 | 指标 | 胜 | 负 | 平 | 差值 | Bootstrap 95% CI | McNemar p |",
                         "|---|---|---:|---:|---:|---:|---|---:|"])
        model = pairs[f"{e}_vs_{c}"]["metrics"]
        for ds in DATASETS:
            for key, label in (("sr", "官方 SR"), ("sr_auto", "自主 SR")):
                row = model[key][ds]
                lo, hi = row["ci95"]
                headings.append(f"| {ds} | {label} | {row['wins']} | {row['losses']} | {row['ties']} | "
                                f"{row['delta']:+.2%} | [{lo:+.2%}, {hi:+.2%}] | {row['mcnemar_exact_two_sided']:.4g} |")
        headings.extend(["", "| 实验 | 范围 | DTG 未触发失败占比 | 分支 | 唯一指令 | 救援率 | 正回报差分支 | 有效后缀动作 | 后缀绝对权重 | 零有效后缀 | 额外交互 | 专家步 |",
                         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for ident, entry in e_vs_c["train"].items():
            for label, values in entry["suffix"].items():
                rescue = values["rescue_rate"]
                rate = f"{rescue:.2%}" if rescue is not None else "—"
                headings.append(f"| {ident} | {label} | {entry['untriggered_failure_rate']:.2%} | "
                                f"{values['branches']} | {values['unique_instructions']} | {rate} | "
                                f"{values['positive_return_branches']} | {values['effective_suffix_actions']} | "
                                f"{values['effective_suffix_absolute_weight']:.3f} | "
                                f"{values['zero_effective_suffix_branches']} | {values['interaction_steps']} | "
                                f"{values['expert_steps']} |")
    headings.extend(["", f"完整配对统计与失败迁移见 summary_step_{step:06d}.json 与 paired/。",
                     "", "启动与断点恢复使用同一命令。已有提交由训练状态判断。", "", f"`{command}`"])
    (root / f"summary_step_{step:06d}.md").write_text("\n".join(headings) + "\n")
    return result
