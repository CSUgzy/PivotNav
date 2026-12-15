"""Summarize verified same-return pairs and same-anchor depth interactions."""

from collections import defaultdict
import math

from qwen_vl.eval.habitat_r2r import atomic_json
from qwen_vl.eval.idea1_failure import bearing, passive_stop, read
from qwen_vl.eval.idea1_pairs import METRICS, contrast, effect_stats, metric, validate_pair

GROUPS = ("A_mask", "M_branch")


def summarize(root, old):
    screen = read(root / "screen.json")
    old_ids = {c["case_id"] for c in read(old / "locked_cases.json")}
    items, cases = defaultdict(dict), []
    spatially_deep = defaultdict(set)
    for route in screen["routes"]:
        if "case" not in route:
            continue
        case = route["case"]
        uid = case["case_id"]
        record = dict(case_id=uid, scene=case["scene"], original=uid in old_ids, depths={})
        cases.append(record)
        axis = None
        for delay in route["depths"]:
            dest = root / f"delay_{delay:02d}" / uid
            trace = read(dest / "baseline.json")["trace"]
            start, crossing = route["start"], route["crossing"]
            if (len(trace["prefix"]) != start or len(trace["outbound"]) != crossing + delay
                    or trace.get("sector_reference_steps", len(trace["outbound"])) != crossing):
                raise ValueError(f"Invalid extension {dest}")
            tried = bearing(trace["anchor"]["position"], trace["actions"][start + crossing - 1]["after"]["position"])
            if axis is not None and axis != tried:
                raise ValueError(f"Cross-depth sector mismatch {dest}")
            axis = tried
            anchor = trace["anchor"]["position"]
            position_at_crossing = trace["actions"][start + crossing - 1]["after"]["position"]
            position_at_alarm = trace["actions"][start + crossing + delay - 1]["after"]["position"]
            radial_gain = math.dist(anchor, position_at_alarm) - math.dist(anchor, position_at_crossing)
            if radial_gain >= 1.:
                spatially_deep[delay].add(uid)
            pair = {g: read(dest / f"{g}.json") for g in GROUPS}
            validate_pair(pair, GROUPS)
            for g, row in pair.items():
                if (row["failed"] or passive_stop(row) or row["case_id"] != uid or row["group"] != g
                        or row["scene"] != case["scene"] or row["returned_sha256"] != trace["returned_sha256"]
                        or row["prior_steps"] != len(trace["actions"]) or row["sector"]["tried_bearing"] != tried
                        or not row["actions"] or row["actions"][-1]["action"] != 0):
                    raise ValueError(f"Invalid {dest}/{g}")
            items[delay][uid] = pair
            record["depths"][delay] = {g: {k: metric(row, k) for k in METRICS} for g, row in pair.items()}
            record["depths"][delay]["additional_radial_m"] = radial_gain

    def panel(pairs):
        pairs = list(pairs)
        return dict(n=len(pairs), groups={g: {k: sum(metric(i[g], k) for i in pairs) / len(pairs)
                                               for k in METRICS} for g in GROUPS} if pairs else {},
                    effects={k: contrast(pairs, "M_branch", "A_mask", k, method="inverted_cdf") for k in METRICS})

    results, interactions = {}, {}
    for delay in (0, 15, 20, 25):
        results[delay] = panel(items[delay].values())
        if delay == 0:
            continue
        matched = items[delay].keys() & items[0].keys()
        stats = {}
        for key in METRICS:
            differences = defaultdict(list)
            for uid in sorted(matched):
                deep, shallow = items[delay][uid], items[0][uid]
                delta = (metric(deep["M_branch"], key) - metric(deep["A_mask"], key)
                         - metric(shallow["M_branch"], key) + metric(shallow["A_mask"], key))
                differences[deep["A_mask"]["scene"]].append(delta)
            stats[key] = effect_stats(differences, key, method="inverted_cdf")
        same_rgb = sum(items[delay][u]["A_mask"]["returned_sha256"] == items[0][u]["A_mask"]["returned_sha256"]
                       for u in matched)
        interactions[delay] = dict(n=len(matched), same_return_rgb_count=same_rgb,
                                   same_anchor_shallow=panel(items[0][u] for u in sorted(matched)), effects=stats)
    shallow = {u: pair for u, pair in items[0].items() if u in old_ids}
    if set(shallow) != old_ids:
        raise ValueError("Missing original shallow pair")
    primary = results[20]["effects"]
    keys = ("local@12", "sr", "spl")
    scenes = sorted(s for s in primary["sr"]["by_scene"] if all(
        primary[k]["by_scene"][s]["mean_difference"] > 0 for k in keys))
    positive = {d: all((results[d]["effects"][k]["mean_difference"] or 0) > 0 for k in keys) for d in (15, 20, 25)}
    common = set.intersection(*(set(items[d]) for d in (15, 20, 25)))
    common_panels = {d: panel(items[d][u] for u in sorted(common)) for d in (15, 20, 25)}
    radial = {d: panel(items[d][u] for u in sorted(spatially_deep[d])) for d in (15, 20, 25)}
    atomic_json(root / "summary.json", dict(common_deep_routes=common_panels, extra_radius_at_least_1m=radial,
                original_shallow=panel(shallow.values()), by_delay=results,
                deep_minus_matched_shallow=interactions, cases=cases, screening=screen["counts"],
                primary_joint_positive_scenes=scenes, all_three_metrics_positive=positive,
                decision="Go" if len(scenes) >= 2 and all(positive.values()) else "No-Go"))
