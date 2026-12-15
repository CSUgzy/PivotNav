"""Within-route contrasts and percentile intervals from resampling whole scenes."""

from collections import defaultdict
from itertools import product

import numpy as np

PAIRS = (("C", "A"), ("E", "D"), ("E", "F"), ("E", "C"), ("D", "A"))
METRICS = ("local@12", "local@16", "local@20", "sr", "spl", "steps_after_return", "forced_stop", "reentered")


def metric(row, name):
    if name.startswith("local@"):
        return int(row["local_success"][name.split("@")[1]])
    if name in ("sr", "spl"):
        return row["metrics"]["success" if name == "sr" else "spl"]
    if name == "steps_after_return":
        return row["total_steps"] - row["prior_steps"]
    return int(row["reentered_tried" if name == "reentered" else name])


def cluster_interval(scenes, *, method="linear"):
    """Case-weighted estimator, scene clusters sampled equiprobably with replacement."""
    if len(scenes) < 2:
        return None
    # The development panel has at most four distinct scenes (256 ordered draws).
    n = len(scenes)
    draws = (np.array(list(product(range(n), repeat=n))) if n <= 5 else
             np.random.default_rng(429).integers(n, size=(10000, n)))
    counts = np.array([len(v) for v in scenes.values()])
    sums = np.array([sum(v) for v in scenes.values()])
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.percentile(means, [2.5, 97.5], method=method).tolist()


def effect_stats(by_scene, name, *, method="linear"):
    lower_better = name in ("steps_after_return", "forced_stop", "reentered")

    def stats(values):
        direction = -1 if lower_better else 1
        wins = sum(direction * x > 1e-12 for x in values)
        losses = sum(direction * x < -1e-12 for x in values)
        return dict(n=len(values), mean_difference=sum(values) / len(values) if values else None,
                    wins=wins, losses=losses, ties=len(values) - wins - losses)

    return dict(**stats([x for values in by_scene.values() for x in values]),
                scene_ci95=cluster_interval(by_scene, method=method), by_scene={k: stats(v) for k, v in by_scene.items()})


def contrast(items, treatment, comparator, name, *, method="linear"):
    by_scene = defaultdict(list)
    for item in items:
        t, c = item[treatment], item[comparator]
        by_scene[t["scene"]].append(metric(t, name) - metric(c, name))
    return effect_stats(by_scene, name, method=method)


def paired_effects(items, pairs=PAIRS):
    return {f"{t}-{c}": {key: contrast(items, t, c, key) for key in METRICS} for t, c in pairs}


def validate_pair(item, groups):
    if set(item) != set(groups):
        raise ValueError("Incomplete condition set")
    matched = {(r["case_id"], r["scene"], r["cohort"], r["returned_sha256"], r["prior_steps"])
               for r in item.values()}
    if len(matched) != 1:
        raise ValueError("Unmatched return view, history length or case")
    for row in item.values():
        if (row["prior_steps"] + len(row["actions"]) != row["total_steps"]
                or row["total_steps"] > 500 or
                (row["actions"] and row["actions"][0]["observation"]["rgb_sha256"] != row["returned_sha256"])):
            raise ValueError("Inconsistent branch budget or initial observation")
