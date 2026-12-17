"""Select and deduplicate proposed forks from fully recorded main trajectories."""

import random

from common import MAX_STEPS, rank


K = 3
METHODS = ("Random-K", "Action-matched Random-K", "Margin-K", "GDN-8-K", "Margin+GDN-8",
           "Margin+Stop", "Self-rewind", "DTG+Top2", "CoRe")


def mean_drift(action):
    return sum(action["gdn"].values()) / 8.


def nms(order, count=K):
    chosen = []
    for step in order:
        if all(abs(step - previous) >= 6 for previous in chosen):
            chosen.append(step)
        if len(chosen) == count:
            break
    return chosen


def legal(record, step, kind):
    row = record["actions"][step]
    orig = row["action"]
    if kind == "navigation" and orig and step < MAX_STEPS - 1:
        return {1, 2, 3} - {orig}
    if kind == "stop" and orig:
        return {0}
    if kind == "continue" and not orig and not row["forced_stop"] and step < MAX_STEPS - 1:
        return {1, 2, 3}
    return set()


def spec(record, step, first, *, mode="greedy", horizon=0, seed=0):
    key = [record["uid"], step, first, mode, horizon, "canonical_temperature_1" if mode == "sample" else "greedy",
           MAX_STEPS - step, seed]
    return key


def rewind_point(record):
    distance = [row["dtg"] for row in record["poses"][:-1]]
    best = 0
    for step, value in enumerate(distance):
        if value >= distance[best] + 1. and step:
            return best
        if value < distance[best]:
            best = step
    return None


def top_actions(record, step, kind):
    actions = legal(record, step, kind)
    return [action for action in record["actions"][step]["ranked"] if action in actions]


def sampled_first(row, seed):
    return random.Random(seed).choices(row["ranked"], [row["probabilities"][str(a)] for a in row["ranked"]])[0]


def plans(record):
    rows = record["actions"]
    candidates = [step for step in range(len(rows)) if legal(record, step, "navigation")]
    uid = record["uid"]
    rng = random.Random(rank(uid, "random-K"))
    shuffled = candidates[:]
    rng.shuffle(shuffled)

    def nav(steps):
        return [spec(record, t, top_actions(record, t, "navigation")[0]) for t in steps]

    margin_order = sorted(candidates, key=lambda t: (rows[t]["margin"], t))
    margin_steps = nms(margin_order)
    drift_order = sorted(candidates, key=lambda t: (-mean_drift(rows[t]), t))
    margin_rank = {step: i for i, step in enumerate(margin_order)}
    drift_rank = {step: i for i, step in enumerate(drift_order)}
    joint_order = sorted(candidates, key=lambda t: (margin_rank[t] + drift_rank[t], t))
    matched = []
    for target in margin_steps:
        pool = [step for step in candidates if step != target and rows[step]["action"] == rows[target]["action"]
                and all(abs(step - old) >= 6 for old in matched)]
        if not pool:
            continue
        # Match normalized time by quartile, with deterministic nearest-quarter
        # fallback when a random eligible match is unavailable in that quartile.
        quarter = lambda step: min(3, 4 * step // len(rows))
        gap = min(abs(quarter(step) - quarter(target)) for step in pool)
        matched.append(rng.choice([step for step in pool if abs(quarter(step) - quarter(target)) == gap]))

    methods = {
        "Random-K": nav(nms(shuffled)),
        "Action-matched Random-K": nav(matched),
        "Margin-K": nav(margin_steps),
        "GDN-8-K": nav(nms(drift_order)),
        "Margin+GDN-8": nav(nms(joint_order)),
        "RGB-Diff-K": nav(nms(sorted(candidates, key=lambda t: (-rows[t]["rgb_diff"], t)))),
        "Action-Transition-K": nav(nms(sorted(candidates, key=lambda t: (
            not (t and rows[t - 1]["action"] != rows[t]["action"]), t)))),
    }
    # Preserve the three disjoint branches. The first slot is the best
    # navigation candidate, then STOP and continuation if available.
    priority = nav(margin_steps[:1])
    stops = stop_order(record, "Max STOP prob")
    if stops:
        priority.append(spec(record, stops[0], 0))
    continuation = [step for step in range(len(rows)) if legal(record, step, "continue")]
    if continuation:
        step = continuation[0]
        priority.extend(spec(record, step, a) for a in top_actions(record, step, "continue"))
    priority.extend(nav(margin_steps[1:]))
    methods["Margin+Stop"] = priority[:K]

    point = rewind_point(record)
    for method in ("Self-rewind", "CoRe", "DTG+Top2"):
        methods[method] = []
    if point is not None:
        navigation = top_actions(record, point, "navigation") or top_actions(record, point, "continue")
        methods["DTG+Top2"] = [spec(record, point, a) for a in navigation[:1]]
        for number in range(K):
            seed = rank(uid, point, "rewind-sampling", number)
            methods["Self-rewind"].append(spec(record, point, sampled_first(rows[point], seed),
                                               mode="sample", seed=seed))
            # Resolved to a concrete Habitat action before the branch is executed.
            methods["CoRe"].append(spec(record, point, None, mode="sample", horizon=16, seed=seed))
    return methods


def stop_order(record, method):
    actions = record["actions"]
    options = [step for step in range(len(actions)) if legal(record, step, "stop")]
    rng = random.Random(rank(record["uid"], "stop-recall"))
    if method == "Random":
        rng.shuffle(options)
        return options
    probability = {step: actions[step]["probabilities"]["0"] for step in options}
    drift = sorted(options, key=lambda step: (-mean_drift(actions[step]), step))
    ranked = sorted(options, key=lambda step: (-probability[step], step))
    if method == "Max STOP prob":
        return ranked
    if method == "Min STOP margin":
        return sorted(options, key=lambda step: (
            max(actions[step]["probabilities"][str(a)] for a in (1, 2, 3)) - probability[step], step))
    if method == "GDN-8 peak":
        return drift
    weights = {step: score for score, step in enumerate(drift)}
    return [step for _, step in sorted((index + weights[step], step) for index, step in enumerate(ranked))]
