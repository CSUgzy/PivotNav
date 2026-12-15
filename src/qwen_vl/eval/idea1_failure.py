"""Failure-only natural fork panel and local suppression of a previously walked bearing."""

from collections import Counter
import json
import math

from qwen_vl.eval.habitat_r2r import atomic_json, sha256
from qwen_vl.eval.idea1_geometry import read_gzip
from qwen_vl.eval.idea1_pairs import METRICS, metric, paired_effects, validate_pair

GROUPS = {"A": ("full", "free"), "C": ("anchor", "free"), "M1": ("anchor", "single"),
          "A_mask": ("full", "sector"), "M_branch": ("anchor", "sector")}
PAIRS = (("C", "A"), ("M_branch", "A_mask"), ("M_branch", "C"), ("A_mask", "A"),
         ("M_branch", "M1"), ("M1", "C"))
RADIUS = 0.8
HALF_ANGLE = 45.


def read(path):
    return json.loads(path.read_text())


def lock_record(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Cached experiment differs from {path}")
    else:
        atomic_json(path, value)


def bearing(start, end):
    dx, dz = end[0] - start[0], end[2] - start[2]
    if math.hypot(dx, dz) < 1e-6:
        raise ValueError("Tried walk has no measurable planar displacement")
    return math.degrees(math.atan2(dz, dx))


def sector_forbidden(yaw, tried_bearing):
    def gap(heading):
        return abs((heading - tried_bearing + 180.) % 360. - 180.)
    current = gap(yaw)
    forbidden = [1] if current <= HALF_ANGLE else []
    for action, delta in ((2, -15.), (3, 15.)):
        after = gap(yaw + delta)
        if after <= HALF_ANGLE and after < current:
            forbidden.append(action)
    return forbidden


def within_radius(position, anchor):
    return math.hypot(position[0] - anchor[0], position[2] - anchor[2]) <= RADIUS


def failure_filter(stopped, final_dtg, anchor_dtg):
    if stopped and final_dtg < 3.:
        return "baseline_success"
    return "anchor_within_3m" if anchor_dtg <= 3. else "included"


def passive_stop(row):
    mask = row.get("mask") or {}
    if mask.get("applied") and mask["executed"] == 0 and mask["greedy"] != 0:
        return True
    return any(c["executed"] == 0 and c["greedy"] != 0 for c in (row.get("sector") or {}).get("changes", []))


def prepare_failure_panel(source, out, data, contract):
    import habitat_sim
    import numpy as np

    visits = source / "autonomous_visits"
    if any(read(d / "contract.json") != contract for d in (source, visits)):
        raise ValueError("Survey and evaluation contracts differ")
    routes = read(source / "locked_cases.json")
    original = {r["episode_id"]: r["case_id"] for r in read(visits / "natural_cases.json")}
    annotations = {str(r["episode_id"]): r for r in read_gzip(data / "datasets/r2r/train/train.json.gz")["episodes"]}
    design = dict(source=str(source), source_manifest_sha256=sha256(source / "locked_cases.json"),
                  radius_m=RADIUS, half_angle_degrees=HALF_ANGLE, groups={k: list(v) for k, v in GROUPS.items()},
                  bearing="anchor to end of actual attempted walk in xz",
                  active="from return until first exit from disk or episode end",
                  suppressed="forward inside wedge; turns ending inside wedge and reducing angular distance",
                  eligibility="witnessed return, actual autonomous SR=0 and actual anchor DTG>3.0m",
                  primary="first correct exit within 12 physical steps",
                  gate="positive local@12 rewind and sector effects in at least two common scenes")
    lock_record(out / "design.json", design)
    finders, records, selected, reused, residuals = {}, [], [], [], []
    for route in routes:
        uid, scene = route["episode_id"], route["scene"]
        if scene not in finders:
            mesh = (data / "scene_datasets" / scene).with_suffix(".navmesh")
            finder = habitat_sim.PathFinder()
            if not finder.load_nav_mesh(str(mesh)):
                raise ValueError(f"Missing navigation mesh: {mesh}")
            finders[scene] = finder
        finder = finders[scene]
        episode = annotations[uid]
        goals = np.array([g["position"] for g in episode["goals"]], dtype=np.float32)

        def distance(position):
            path = habitat_sim.MultiGoalShortestPath()
            path.requested_start = np.array(position, dtype=np.float32)
            path.requested_ends = goals
            if not finder.find_path(path) or not math.isfinite(path.geodesic_distance):
                raise ValueError(f"Missing geodesic distance for episode {uid}")
            return float(path.geodesic_distance)

        filename = f"{uid}.json"
        rollout = read(source / "survey" / filename)
        actions = rollout["actions"]
        stopped = actions[-1]["action"] == 0
        if (rollout["failure"] or (not stopped and len(actions) != 500) or rollout["scene"] != scene
                or rollout["trajectory_id"] != route["trajectory_id"] or episode["scene_id"] != scene):
            raise ValueError(f"Inconsistent survey record {uid}")
        final_dtg = distance(actions[-1]["after"]["position"])
        row = dict(episode_id=uid, scene=scene, trajectory_id=route["trajectory_id"], steps=len(actions),
                   stopped=stopped, base_dtg=final_dtg, base_sr=int(stopped and final_dtg < 3.),
                   old_panel=uid in original, reason="no_witnessed_return")
        records.append(row)
        screen = read(source / "screen" / filename)
        directory = source if "trace" in screen else visits
        screen = read(directory / "screen" / filename)
        if "trace" not in screen:
            continue
        case, trace = screen["case"], screen["trace"]
        k = len(trace["prefix"])
        if (actions[k]["observation"]["position"] != trace["anchor"]["position"]
                or actions[:k + len(trace["outbound"])] != trace["actions"][:k + len(trace["outbound"])]):
            raise ValueError(f"Witness does not originate from survey {uid}")
        anchor_dtg = distance(trace["anchor"]["position"])
        row.update(case_id=case["case_id"], anchor_dtg=anchor_dtg, source=str(directory / "screen" / filename),
                   reason=failure_filter(stopped, final_dtg, anchor_dtg))
        old = visits / "cases" / case["case_id"]
        if uid in original:
            if original[uid] != case["case_id"] or trace != read(old / "baseline.json")["trace"]:
                raise ValueError(f"Previous panel used a different trace for {uid}")
            for group in ("C", "M"):
                cached = read(old / f"{group}.json")
                delta = distance(cached["actions"][-1]["after"]["position"]) - cached["metrics"]["distance_to_goal"]
                residuals.append(abs(delta))
                if abs(delta) > 1e-4:
                    raise ValueError("Navigation mesh and recorded Habitat DTG disagree")
        if row["reason"] != "included":
            continue
        selected.append(case)
        dest = out / "cases" / case["case_id"]
        dest.mkdir(exist_ok=True, parents=True)
        lock_record(dest / "baseline.json", dict(trace=trace, eligibility=row))
        if uid in original:
            for group, label in (("C", "C"), ("M", "M1")):
                file = old / f"{group}.json"
                cached = read(file)
                if cached["group"] != group or cached["hint"] is not None or cached["returned_sha256"] != trace["returned_sha256"]:
                    raise ValueError(f"Unmatched cached control {file}")
                if passive_stop(cached):
                    continue
                lock_record(dest / f"{label}.json", dict(cached, group=label))
                reused.append(dict(case_id=case["case_id"], group=label, source=str(file), sha256=sha256(file)))
    atomic_json(out / "screen.json", dict(routes=records, counts=dict(Counter(r["reason"] for r in records)),
                included=len(selected), check_count=len(residuals), max_cached_dtg_error=max(residuals, default=None),
                reused=reused))
    lock_record(out / "locked_cases.json", selected)
    return selected


def summarize_failure_panel(root, cases):
    items, old_membership = [], {}
    for case in cases:
        directory = root / "cases" / case["case_id"]
        baseline = read(directory / "baseline.json")
        trace = baseline["trace"]
        old_membership[case["case_id"]] = baseline["eligibility"]["old_panel"]
        item = {g: read(directory / f"{g}.json") for g in GROUPS}
        validate_pair(item, GROUPS)
        for g, row in item.items():
            if (row["case_id"] != case["case_id"] or row["group"] != g or row["scene"] != case["scene"]
                    or row["returned_sha256"] != trace["returned_sha256"] or row["prior_steps"] != len(trace["actions"])):
                raise ValueError(f"Invalid paired row {directory}/{g}")
        for masked, free in (("A_mask", "A"), ("M_branch", "C")):
            if not item[masked]["sector"]["changes"] and not item[masked]["failed"] and not item[free]["failed"]:
                if [r["action"] for r in item[masked]["actions"]] != [r["action"] for r in item[free]["actions"]]:
                    raise ValueError(f"Inactive sector changed the free policy for {case['case_id']}")
        items.append(item)
    effects = paired_effects(items, pairs=PAIRS)

    def positive(pair):
        return {s for s, r in effects[pair]["local@12"]["by_scene"].items() if r["mean_difference"] > 0}

    strata = {}
    for name, subset in (("previous_panel", True), ("added", False)):
        chosen = [i for i in items if old_membership[i["C"]["case_id"]] == subset]
        strata[name] = paired_effects(chosen, pairs=PAIRS)
    gate_counts = {g: dict(Counter(i[g]["first_gate"] or "none" for i in items)) for g in GROUPS}
    sector_audit = {}
    for g in ("A_mask", "M_branch"):
        changes = [edit for i in items for edit in i[g]["sector"]["changes"]]
        sector_audit[g] = dict(changed_routes=sum(bool(i[g]["sector"]["changes"]) for i in items),
                               replaced_actions=dict(Counter(str(c["executed"]) for c in changes)),
                               exited_disk=sum(i[g]["sector"]["exit_step"] is not None for i in items),
                               early_stops=sum(i[g]["early_stop"] for i in items))
    return dict(n=len(items), gate_counts=gate_counts, sector_audit=sector_audit, failures=sum(r["failed"] for item in items for r in item.values()),
                group_means={g: {m: sum(metric(i[g], m) for i in items)/len(items) for m in METRICS} for g in GROUPS},
                paired_effects=effects, strata=strata,
                common_positive_scenes={p: sorted(positive(p) & positive("M_branch-C")) for p in ("C-A", "M_branch-A_mask")})
