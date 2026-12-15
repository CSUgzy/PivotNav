"""Paired evidence for the step-512 geometry diagnostic."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import numpy as np

from stage0 import journal, load
from stage0_report import compare, success
from qwen_vl.eval.habitat_r2r import atomic_json
from qwen_vl.eval.metrics import summarize


def evidence(directory, panel):
    summaries, rows = {}, {}
    for ds in ("r2r", "rxr"):
        merged = directory / ds / "merged"
        meta = load(merged / "evaluation_contract.json")
        ids = [ep["episode_id"] for ep in panel["datasets"][ds]["episodes"]]
        data = list(journal(merged / "episodes.jsonl"))
        rows[ds] = {ep["episode_id"]: ep for ep in data}
        info = load(merged / "summary.json")
        if (not info["complete"] or len(data) != 200 or info["episodes"] != 200
                or meta["episode_ids"] != ids or set(rows[ds]) != set(ids)
                or meta.get("fast_inference") or meta["max_steps"] != 500 or meta["split"] != "train"
                or info["failures"] or info["invalid_responses"] or any(ep["failed"] for ep in data)
                or (ds == "rxr" and info["ndtw_coverage"] != 200)):
            raise ValueError(f"Incomplete or incompatible exact panel in {merged}")
        summaries[ds] = info
    long_ids = {ep["episode_id"] for ep in panel["datasets"]["rxr"]["episodes"] if ep["expert_steps"] >= 200}
    rows["rxr_long"] = {uid: ep for uid, ep in rows["rxr"].items() if uid in long_ids}
    summaries["rxr_long"] = summarize(list(rows["rxr_long"].values()))
    summaries["average_sr"] = (summaries["r2r"]["sr"] + summaries["rxr"]["sr"]) / 2
    return summaries, rows


def paired(first, second):
    result = compare(first, second)
    scenes = Counter()
    transitions = {}
    for uid, old in first.items():
        new = second[uid]
        if Path(old["scene_id"]).stem != Path(new["scene_id"]).stem:
            raise ValueError("Paired scene mismatch")
        delta = success(new) - success(old)
        scenes[Path(old["scene_id"]).stem] += delta
        timeout = int(new["forced_stop"]) - int(old["forced_stop"])
        transitions[uid] = dict(success=delta, timeout=timeout)
    total = sum(scenes.values())
    result.update(transitions=transitions, scene_net_wins=dict(scenes),
                  without_best=total - max(scenes.values()), new_timeouts=sum(
                      row["timeout"] > 0 for row in transitions.values()),
                  recovered_timeouts=sum(row["timeout"] < 0 for row in transitions.values()))
    rng = np.random.default_rng(429)
    samples = rng.integers(len(first), size=(10000, len(first)))
    for field, key in [("success", "sr"), ("spl", "spl"), ("ndtw", "ndtw")]:
        if result["metric_deltas"].get(field, {}).get("n") == 0:
            continue
        diff = np.asarray([second[i]["metrics"][field] - first[i]["metrics"][field] for i in first])
        interval = np.quantile(diff[samples].mean(axis=1), [.025, .975])
        result["metric_deltas"][key] = dict(n=len(first), delta=float(diff.mean()), ci95=interval.tolist())
    return result


def classify(new, old, r2r_net):
    rxr = new["rxr"]
    gain = new["average_sr"] - old["average_sr"]
    checks = dict(r2r=new["r2r"]["sr"] >= .505, rxr=rxr["sr"] > .375,
                  ndtw=rxr["ndtw"] > old["rxr"]["ndtw"], timeouts=rxr["forced_stops"] <= 44,
                  scenes=sum(x > 0 for x in r2r_net.values()) >= 2)
    if all(checks.values()):
        grade = "强正向"
    elif (gain >= .01 - 1e-12 and rxr["sr"] >= old["rxr"]["sr"] and checks["timeouts"]
          and rxr["ndtw"] >= old["rxr"]["ndtw"]):
        grade = "弱正向"
    else:
        grade = "无明显收益"
    return dict(grade=grade, gain=gain, checks=checks)


def train_stats(path):
    rows = list(journal(path / "training_metrics.jsonl"))
    result = dict(seconds=sum(x["seconds"] for x in rows), peak_gib=max(x["peak_allocated_gib"] for x in rows),
                  clipped=sum(x["gradient_norm"] > 1. for x in rows))
    for label, part in (("1–50", rows[:50]), ("51–462", rows[50:-50]), ("463–512", rows[-50:])):
        values = {key: mean(x["geometry_weighted_losses"][key] for x in part) for key in rows[0]["geometry_losses"]}
        result[label] = dict(action_loss=mean(x["action_loss"] for x in part), weighted=values,
                             shares={key: val / sum(values.values()) for key, val in values.items()})
    result["dev"] = {step: load(path / f"dev_step_{step:06d}.json")["by_dataset"]
                     for step in (128, 256, 384, 512)}
    return result


def markdown(data):
    decision, cal = data["decision"], data["calibration"]
    lines = ["# E3a_balanced · 4K 诊断", "",
             f"**{decision['grade']}**，相对 E1b 平均 SR 变化 {decision['gain'] * 100:+.2f} pp。",
             f"最终 w = {cal['final_weight']:.6g}，第 21–50 步梯度比中位数为 {cal['final_ratio']:.4f}。"
             + ("校准达标。" if cal["calibrated"] else "**校准未达标，机制判断受限。**"),
             "本轮使用单种子 429、全局 batch 8 和 1,024 步日程，固定第 512 步评测。E1b 和新版使用四卡，旧 E3a 使用两卡。",
             "", "## 闭环表现", "",
             "| 配方 | R2R SR | SPL | RxR SR | SPL | nDTW | 超时 | 平均 SR |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, info in data["summary"].items():
        a, b = info["r2r"], info["rxr"]
        lines.append(f"| {name} | {a['sr']:.1%} | {a['spl']:.2%} | {b['sr']:.1%} | {b['spl']:.2%} | "
                     f"{b['ndtw']:.3%} | {b['forced_stops']} | {info['average_sr']:.2%} |")
    lines += ["", "### RxR 专家长度至少 200 步", ""]
    for name, info in data["summary"].items():
        b = info["rxr_long"]
        lines.append(f"- {name} 共 {b['episodes']} 集，SR {b['sr']:.2%}，nDTW {b['ndtw']:.2%}，"
                     f"平均路径 {b['trajectory_length']:.2f} m，预测 STOP {b['predicted_stops']}，超时 {b['forced_stops']}。")
    lines += ["", "### 配对变化", "", "按回合配对重采样 10,000 次，报告 95% 区间，单位为百分点。", ""]
    for name, groups in data["paired"].items():
        for ds, p in groups.items():
            stats = "，".join(f"{k} {v['delta'] * 100:+.2f} [{v['ci95'][0] * 100:.2f}, {v['ci95'][1] * 100:.2f}]"
                              for k, v in p["metric_deltas"].items() if v["n"])
            lines.append(f"- {ds} 相对 {name}，胜/负/平 {p['wins']}/{p['losses']}/{p['ties']}，"
                         f"新增/消除超时 {p['new_timeouts']}/{p['recovered_timeouts']}。{stats}。")
            scenes = "，".join(f"{k} {v:+d}" for k, v in p["scene_net_wins"].items())
            lines.append(f"  场景净胜为 {scenes}，移除最大贡献场景后净胜 {p['without_best']:+d} 集。")
    train = data["training"]
    lines += ["", "## 损失与梯度", "",
              f"有效训练步累计 {train['seconds'] / 3600:.2f} 小时，显存峰值 {train['peak_gib']:.2f} GiB，"
              f"触发梯度裁剪 {train['clipped']} 步。"]
    for label in ("1–50", "51–462", "463–512"):
        lines.append(f"- 第 {label} 步平均动作损失 {train[label]['action_loss']:.5f}，"
                     f"blocked 加权损失占比 {train[label]['shares']['blocked']:.2%}。")
    lines += ["", "用同一组冻结训练批次回放两份最终快照。下表给出各项梯度范数占六项范数之和的均值。",
              "", "| 任务 | E3a | balanced |", "|---|---:|---:|"]
    summaries = {}
    for arm, replay in data["replay"].items():
        rows = replay["batches"]
        summaries[arm] = {task: mean(x["components"][task]["share"] for x in rows) for task in rows[0]["components"]}
    for key, value in summaries["original"].items():
        lines.append(f"| {key} | {value:.2%} | {summaries['balanced'][key]:.2%} |")
    for arm, stats in summaries.items():
        lines.append(f"\n{arm} 梯度占比最高的任务为 {max(stats, key=stats.get)}。"
                     f"路标、DTG 与进度合计 {sum(stats[k] for k in ('waypoints','dtg','progress')):.2%}。")
    lines += ["", "## RGB 依赖与受阻误报", "",
              "打乱后消失的相对收益以动作历史探针为参考。超过 100% 表示打乱后的表现低于探针。", ""]
    for arm, report in data["diagnostics"].items():
        for key, stats in report["rgb_dependence"].items():
            lost = stats["fraction_lost"]
            value = f"{lost:.2%}" if lost is not None else "无正收益或样本不足"
            lines.append(f"- {arm} 的 {key} 正常 / 打乱 / 探针为 {stats['geometry']:.4f} / "
                         f"{stats['shuffled']:.4f} / {stats['shortcut']:.4f}，消失比例为 {value}。")
        for ds in ("r2r", "rxr"):
            scores = report["results"][f"dev/{ds}"]["geometry"]
            for direction, item in zip(("左", "中", "右"), scores["blocked"][:3]):
                lines.append(f"- {arm} {ds} {direction}侧 AP {item['average_precision']:.3f}，"
                             f"召回 {item['recall']['mean']:.2%}，误报 {item['false_positive_rate']['mean']:.2%}，"
                             f"匹配原版召回时误报 {item['fpr_at_reference_recall']:.2%}。")
    lines += ["", "## 判断", "",
              "本轮只检验组合配方。误报与闭环变化的相关性不能确定因果。RGB 诊断仅用于解释机制。",
              {"强正向": "建议保留几何监督候选，结合全量 E1b 结果再决定下一轮。",
               "弱正向": "证据有限，暂保留 E1b 作为主线。", "无明显收益": "当前结果支持保留 E1b 主线。"}[decision["grade"]],
              "完整指标、分方向误差与配对明细见 [comparison.json](comparison.json)。"]
    return "\n".join(lines) + "\n"


def publish(out, panel, e1b, e3a):
    summary, rows = {}, {}
    for name, path in (("E1b", e1b), ("E3a", e3a), ("balanced", out)):
        summary[name], rows[name] = evidence(path / "dev_exact", panel)
    changes = {name: {ds: paired(group, rows["balanced"][ds]) for ds, group in rows[name].items()}
               for name in ("E1b", "E3a")}
    decision = classify(summary["balanced"], summary["E1b"], changes["E1b"]["r2r"]["scene_net_wins"])
    data = dict(summary=summary, paired=changes, decision=decision, training=train_stats(out / "training"),
                calibration=load(out / "calibration/calibration.json"),
                replay={k: load(out / f"gradient_replay/{k}.json") for k in ("original", "balanced")},
                diagnostics={k: load(out / f"diagnostic_a/{k}/summary.json") for k in ("original", "balanced")})
    atomic_json(out / "comparison.json", data)
    temp = out / "report.md.tmp"
    temp.write_text(markdown(data))
    temp.replace(out / "report.md")
