"""Paired inference, reward and selector diagnostics for Phase 0B."""

from collections import Counter
from itertools import combinations
import math

import numpy as np

from common import SEED
from design import K, METHODS, mean_drift, stop_order


REWARDS = ("paper", "shaped")


def portion(numerator, denominator):
    return numerator / denominator if denominator else None


def distribution(values):
    if not values:
        return dict(n=0)
    return dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                p90=float(np.percentile(values, 90)), maximum=float(np.max(values)))


def scores_for(names, plans, results, originals):
    methods = {}
    rescues = {}
    for method in names:
        outcomes = {}
        attempted = steps = 0
        differences = {reward: [] for reward in REWARDS}
        observed = []
        for uid, plan in plans.items():
            keys = plan[method]
            rows = [results[tuple(key)] for key in keys]
            outcomes[uid] = [int(result["metrics"]["s_auto"]) for result in rows]
            attempted += bool(rows)
            steps += sum(result["steps"] for result in rows)
            observed.extend(rows)
            for reward in REWARDS:
                differences[reward].extend(result["metrics"][reward] - originals[uid]["metrics"][reward]
                                           for result in rows)
        rescues[method] = {uid: int(any(values[:K])) for uid, values in outcomes.items()}
        per_class, per_dataset = {}, {}
        for uid, values in outcomes.items():
            record = originals[uid]
            for key, target in ((record["failure_class"], per_class), (record["dataset"], per_dataset)):
                group = target.setdefault(key, Counter())
                group.update(n=1, rescue_at_1=int(any(values[:1])), rescue_at_3=int(any(values[:K])),
                             triggered=bool(values))
        rescued = sum(rescues[method].values())
        methods[method] = dict(
            n=len(plans), attempted=attempted, coverage=portion(attempted, len(plans)),
            rescue_at_1=portion(sum(any(values[:1]) for values in outcomes.values()), len(plans)),
            rescue_at_3=portion(rescued, len(plans)), rescues_per_1000_theoretical_steps=portion(1000 * rescued, steps),
            theoretical_steps=steps, oracle_expert_steps=sum(row["expert_steps"] for row in observed),
            per_class={key: dict(value) for key, value in per_class.items()},
            per_dataset={key: dict(value) for key, value in per_dataset.items()},
            reward_delta={name: dict(
                distribution=distribution(values), positive_gt_point1=portion(sum(v > .1 for v in values), len(values)),
                absolute_gt_point1=portion(sum(abs(v) > .1 for v in values), len(values)))
                for name, values in differences.items()},
            s_auto=distribution([row["metrics"]["s_auto"] for row in observed]),
            spl_auto=distribution([row["metrics"]["spl_auto"] for row in observed]),
        )
    return methods, rescues


def paired(candidate, reference):
    ordered = sorted(candidate)
    delta = np.array([candidate[uid] - reference[uid] for uid in ordered], dtype=np.int8)
    wins, losses = int(np.sum(delta > 0)), int(np.sum(delta < 0))
    discordant = wins + losses
    p = min(1., 2 * sum(math.comb(discordant, count) / (2 ** discordant)
                        for count in range(min(wins, losses) + 1)))
    rng = np.random.default_rng(SEED)
    replicates = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
    return dict(wins=wins, losses=losses, ties=len(delta) - discordant, mcnemar_exact_p=p,
                gain=float(delta.mean()), bootstrap_ci95=np.quantile(replicates, [.025, .975]).tolist(),
                episode_deltas=dict(zip(ordered, map(int, delta))))


def stop_recall(records):
    names = ("Random", "Max STOP prob", "Min STOP margin", "GDN-8 peak", "STOP+GDN-8")
    results = {}
    for method in names:
        evaluation = {}
        for budget in (1, 3):
            eligible = found = success = early_wrong = early_safe = 0
            for record in records:
                choices = stop_order(record, method)
                distances = [pose["dtg"] for pose in record["poses"][:-1]]
                found_near = any(distances[i] < 3. for i in choices[:budget])
                if record["failure_class"] is not None and any(distances[i] < 3. for i in choices):
                    eligible += 1
                    found += found_near
                if record["failure_class"] is None:
                    success += 1
                    early_wrong += any(distances[i] >= 3. for i in choices[:budget])
                    early_safe += found_near
            evaluation[str(budget)] = dict(recall=portion(found, eligible), recalled=found,
                                           eligible_failures=eligible, successes=success,
                                           successful_rollout_early_false_stop_rate=portion(early_wrong, success),
                                           successful_rollout_early_valid_stop_rate=portion(early_safe, success))
        results[method] = evaluation
    return results


def attribution(records, plans):
    rgb, gdn, by_action = [], [], {a: [] for a in range(4)}
    transitions = {True: [], False: []}
    for record in records:
        prior = None
        for row in record["actions"]:
            energy = mean_drift(row)
            gdn.append(energy)
            rgb.append(row["rgb_diff"])
            by_action[row["action"]].append(energy)
            if prior is not None:
                transitions[prior != row["action"]].append(energy)
            prior = row["action"]
    selected = {}
    for method in ("GDN-8-K", "Margin-K", "RGB-Diff-K", "Action-Transition-K", "Margin+Stop"):
        previous = [record["actions"][key[1] - 1]["action"] for record in records
                    for key in plans[record["uid"]][method] if key[1]]
        selected[method] = portion(sum(a in (2, 3) for a in previous), len(previous))
    return dict(gdn_rgb_pearson=float(np.corrcoef(gdn, rgb)[0, 1]) if np.std(rgb) and np.std(gdn) else None,
                action_drift={str(action): distribution(values) for action, values in by_action.items()},
                transition_drift={str(transition): distribution(values) for transition, values in transitions.items()},
                preceding_turn_fraction=selected)


def point_overlap(plans):
    overlap = {}
    for first, second in combinations(METHODS, 2):
        intersection = union = 0
        for method in plans.values():
            a = {key[1] for key in method[first]}
            b = {key[1] for key in method[second]}
            intersection += len(a & b)
            union += len(a | b)
        overlap[f"{first} vs {second}"] = portion(intersection, union)
    return overlap


def variance(pairs, results):
    output = []
    for point in pairs:
        comparison = dict(uid=point["uid"], fork_step=point["step"], actions=point["actions"])
        for reward in REWARDS:
            differences = [results[tuple(alt)]["metrics"][reward] - results[tuple(orig)]["metrics"][reward]
                           for orig, alt in zip(point["original"], point["alternate"])]
            greedy_sign = np.sign(point["greedy_delta"][reward])
            comparison[reward] = dict(deltas=differences, variance=float(np.var(differences, ddof=1)),
                                      preference_flip_rate=portion(sum(np.sign(x) == -greedy_sign and x != 0.
                                                                      for x in differences), len(differences)),
                                      preference_tie_rate=portion(sum(x == 0. for x in differences), len(differences)))
        output.append(comparison)
    summary = {}
    for reward in REWARDS:
        summary[reward] = {measure: portion(sum(row[reward][measure] for row in output), len(output))
                           for measure in ("variance", "preference_flip_rate", "preference_tie_rate")}
    return dict(points=output, average=summary)


def markdown(methods):
    def fmt(value):
        return "—" if value is None else f"{value:.3f}"

    lines = ["# ForkPO Phase 0B", "", "| 方法 | Rescue@1 | Rescue@3 | 触发覆盖率 | 每千理论步救回数 | 理论交互步 | 专家步 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in methods.items():
        lines.append(f"| {name} | {fmt(row['rescue_at_1'])} | {fmt(row['rescue_at_3'])} | {fmt(row['coverage'])} | "
                     f"{fmt(row['rescues_per_1000_theoretical_steps'])} | {row['theoretical_steps']} | "
                     f"{row['oracle_expert_steps']} |")
    return "\n".join(lines) + "\n"
