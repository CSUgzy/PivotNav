"""Audit raw paper rollouts and derive the STOP decision for each source UID."""

from collections import Counter
import hashlib
import math

import numpy as np
from PIL import Image

import collect_s2_dagger as collect
from paper_aligned_dagger import ndtw, path_length, raw_metrics
import stage0

STOP_VERSIONS = ("A", "B", "C", "C_autonomous_only")


def ratio(n, d):
    return n / d if d else None


def stop_candidates(rows):
    candidates = dict.fromkeys(STOP_VERSIONS)
    for row in rows:
        if type(row["proposed_action"]) is not int or row["proposed_action"] != 0 or row["dtg_m"] >= 3.:
            continue
        audit = row["expert_audit"]
        rescue = (row["dtg_m"] <= .35 and audit["final_waypoint_active"]
                  and audit["terminal_geometry_verified"] and not audit["loop_ambiguous"])
        normal = row["reference_progress"] >= .80
        safe = normal and audit["route_match_reliable"] and not audit["loop_ambiguous"]
        for name, eligible in (("A", True), ("B", normal), ("C", safe or rescue),
                               ("C_autonomous_only", (safe or rescue) and row["autonomous_proposal"])):
            if eligible and candidates[name] is None:
                candidates[name] = row["step"]
    return candidates


def independent_stop_risks(row, reference, goal, dataset):
    """Check the candidate against raw 3D geometry without using the expert cursor."""
    risks = []
    if type(row["proposed_action"]) is not int or row["proposed_action"] != 0:
        risks.append("non_learner_stop")
    if dataset != "rxr":
        return risks
    points, position = np.asarray(reference), np.asarray(row["position"])
    remaining = np.r_[np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)[::-1])[::-1], 0.]
    distances = np.linalg.norm(points - position, axis=1)
    near = int(np.argmin(distances))
    # A late reference location close to the candidate must also have a
    # short remaining path.
    tail = (remaining <= max(4., row["dtg_m"] + 1.8)) & (distances <= max(1.5, row["dtg_m"] + .25))
    if not tail.any() or (remaining[near] > max(6., row["dtg_m"] + 3.) and distances[near] < .5):
        risks.append("unfinished_reference_tail")
    if abs(float(position[1] - goal[1])) > 1.0:
        risks.append("goal_floor_differs")
    if row["expert_audit"]["loop_ambiguous"]:
        risks.append("loop_ambiguous")
    if row["expert_audit"]["matched_arc_m"] - row["expert_audit"]["previous_arc_m"] > 2.:
        risks.append("dense_projection_jump")
    if row["reference_progress"] < .80 and (
            not row["expert_audit"]["terminal_geometry_verified"] or math.dist(position, goal) > .35):
        risks.append("terminal_geometry_unverified")
    return risks


def differences(rows, key):
    return sum(row[key] is not None and row[key] != row["expert_action"] for row in rows)


def retention_diagnostics(rows, raw):
    gt_length = raw["gt_length_m"]
    rollout_length = raw["executed_length_m"]
    return dict(forced_expert_ever=any(row["force_expert"] for row in rows),
                gt_has_natural_detour=raw["pl_gt"] < .85,
                rollout_pl_below_085=raw["pl_rollout"] < .85,
                rollout_pl_below_093=raw["pl_rollout"] < .93,
                excess_vs_gt_m=rollout_length - gt_length)


def stop_observations(rows):
    counts = Counter()
    for row in rows:
        if row["dtg_m"] < 3.:
            controller = "autonomous" if row["autonomous_proposal"] else "expert_control"
            counts[f"{controller}_near_goal_steps"] += 1
            counts[f"{controller}_near_goal_stop_proposals"] += int(type(row["proposed_action"]) is int
                                                                   and row["proposed_action"] == 0)
        if row["expert_audit"]["final_waypoint_active"]:
            counts["final_waypoint_steps"] += 1
            counts["final_waypoint_expert_steps"] += int(row["force_expert"])
    return dict(counts)


def audit_episode(directory, record, reference, goal):
    rows = record["actions"]
    dataset = record["dataset"]
    raw = record["raw_rollout_metrics"]
    reference = np.asarray(reference, dtype=np.float32)
    if len(reference) > 1:
        reference = reference[np.r_[True, np.linalg.norm(np.diff(reference, axis=0), axis=1) > 1e-6]]
    checked = raw_metrics(rows, record["final_position"], raw["raw_final_dtg"], reference,
                          all(row["model_success"] for row in rows))
    # Habitat and the audit use different Python environments. Float summation
    # may round differently, while the strict retention decision must agree.
    if checked.keys() != raw.keys() or any(
            not math.isclose(value, raw[key], rel_tol=1e-12, abs_tol=1e-12)
            if type(value) is float else value != raw[key]
            for key, value in checked.items()):
        raise ValueError(f"Raw retention or metrics changed in {directory}")
    issues = Counter()
    if len(record["frame_sha256"]) != len(rows) or len(list(directory.glob("*.png"))) != len(rows):
        issues["frame_alignment"] += 1
    jumps = []
    for step, row in enumerate(rows):
        issues["invalid_action"] += int(
            row["model_error"] is not None or type(row["proposed_action"]) is not int
            or row["proposed_action"] not in (0, 1, 2, 3)
            or any(type(row[key]) is not int or row[key] not in (0, 1, 2, 3)
                   for key in ("executed_action", "expert_action")))
        issues["history_action_mismatch"] += int(
            row["committed_action"] != row["executed_action"] or row["step"] != step)
        if step and rows[step - 1]["executed_action"] == 0:
            issues["history_action_mismatch"] += 1
        frame = directory / f"{step:04d}.png"
        try:
            with Image.open(frame) as image:
                if image.mode != "RGB" or image.size != (640, 480) or (
                        hashlib.sha256(image.tobytes()).hexdigest() != row["frame_rgb_sha256"]):
                    issues["frame_alignment"] += 1
        except OSError:
            issues["frame_alignment"] += 1
        audit = row["expert_audit"]
        reached = audit["waypoints_reached"]
        if reached:
            jumps.append(dict(step=step, span=len(reached), dense_span_m=max(
                0., reached[-1]["dense_arc_m"] - reached[0]["dense_arc_m"])))
        if (len(reached) != audit["waypoint_index"] - audit["waypoint_before"]
                or any(p["index"] != audit["waypoint_before"] + offset
                       or p["dtw_m"] > 1.8 or p["floor_delta_m"] > .75
                       or (offset > 0 and p["dense_ahead_m"] > 1.8 and p["dtw_m"] > .25)
                       for offset, p in enumerate(reached))):
            issues["waypoint_geometry"] += 1
    versions = stop_candidates(rows) if raw["keep"] else None
    stop = None if versions is None else versions["A" if dataset == "r2r" else "C"]
    if stop == len(rows) - 1 and rows[stop]["executed_action"] == rows[stop]["expert_action"] == 0:
        stop = None
    risks = independent_stop_risks(rows[stop], reference, goal, dataset) if stop is not None else []
    corrected = None
    if raw["keep"]:
        training = rows if stop is None else rows[:stop + 1]
        final = record["final_position"] if stop is None else rows[stop]["position"]
        positions = [r["position"] for r in training] + [final]
        count = differences(training, "executed_action")
        if stop is not None:
            count -= int(rows[stop]["executed_action"] != rows[stop]["expert_action"])
        corrected = dict(steps=len(training), final_dtg=raw["raw_final_dtg"] if stop is None else rows[stop]["dtg_m"],
                         path_length_m=path_length(positions), ndtw=ndtw(positions, reference),
                         disagreement_steps=count)
    return dict(keep=raw["keep"], stop_step=stop, raw_episode_sha256=stage0.sha256(directory / "episode.json"),
                raw_rollout_metrics=raw, corrected_training_metrics=corrected, stop_candidates=versions,
                stop_observations=stop_observations(rows), **retention_diagnostics(rows, raw),
                stop_risks=risks, issues=dict(issues), raw_steps=len(rows), waypoint_jumps=jumps,
                raw_disagreements=differences(rows, "executed_action"),
                proposed_disagreements=differences(rows, "proposed_action"),
                rxr_progress_guard_triggered=any(row["rxr_progress_guard_triggered"] for row in rows),
                actual_truncation=stop is not None and stop < len(rows) - 1)


def summary(rows, s1_steps):
    ready = [r for r in rows if r["raw_steps"]]
    kept = [r for r in ready if r["keep"]]
    raw_steps = sum(r["raw_steps"] for r in ready)
    kept_steps = sum(r["raw_steps"] for r in kept)
    corrected = [r["corrected_training_metrics"] for r in kept]
    s2_steps = sum(m["steps"] for m in corrected)
    s2_diff = sum(m["disagreement_steps"] for m in corrected)
    reasons = Counter(r["raw_rollout_metrics"]["keep_reason"] for r in kept)
    spans = [j["span"] for r in ready for j in r["waypoint_jumps"]]
    distances = [j["dense_span_m"] for r in ready for j in r["waypoint_jumps"]]
    observations = Counter()
    for episode in ready:
        observations.update(episode["stop_observations"])
    truncated_lengths = [r["raw_steps"] - r["stop_step"] - 1 for r in kept if r["actual_truncation"]]
    stop_stats = {}
    for name in STOP_VERSIONS:
        candidates = [r for r in kept if r["stop_candidates"][name] is not None]
        removed = [r["raw_steps"] - r["stop_candidates"][name] - 1 for r in candidates]
        truncated = [length for length in removed if length > 0]
        stop_stats[name] = dict(candidates=len(candidates), truncated=len(truncated),
                                mean_steps_removed=ratio(sum(truncated), len(truncated)))
    stop_rates = {
        f"{controller}_near_goal_stop_proposal_rate": ratio(
            observations[f"{controller}_near_goal_stop_proposals"], observations[f"{controller}_near_goal_steps"])
        for controller in ("autonomous", "expert_control")
    }
    stop_rates["final_waypoint_expert_control_rate"] = ratio(
        observations["final_waypoint_expert_steps"], observations["final_waypoint_steps"])

    def quantiles(values):
        return dict(zip(("p50", "p90", "p99", "max"), np.percentile(values, (50, 90, 99, 100)).tolist())) if values else {}

    return dict(scheduled=len(rows), valid=len(ready), retained=len(kept),
                retention=ratio(len(kept), len(ready)), completion=ratio(len(ready), len(rows)),
                retain_reasons=dict(reasons), mean_retained_steps=ratio(kept_steps, len(kept)),
                disagreements=dict(all_rollouts=ratio(sum(r["raw_disagreements"] for r in ready), raw_steps),
                                   retained_rollouts=ratio(sum(r["raw_disagreements"] for r in kept), kept_steps),
                                   corrected_dagger=ratio(s2_diff, s2_steps), mixed=ratio(s2_diff, s2_steps + s1_steps)),
                proposed_disagreement=ratio(sum(r["proposed_disagreements"] for r in ready), raw_steps),
                waypoint_indices_advanced=quantiles(spans), waypoint_arc_span_m=quantiles(distances),
                rxr_progress_guard_episodes=sum(r["rxr_progress_guard_triggered"] for r in ready),
                stop_versions=stop_stats, stop_observation_counts=dict(observations), **stop_rates,
                stop_actual_truncations=len(truncated_lengths),
                mean_steps_removed=ratio(sum(truncated_lengths), len(truncated_lengths)),
                mean_truncated_trajectory_steps=ratio(
                    sum(r["stop_step"] + 1 for r in kept if r["actual_truncation"]), len(truncated_lengths)),
                stop_audit_risks=dict(Counter(risk for r in kept for risk in r["stop_risks"])))


def distribution_checks(stats):
    checks = {}
    for dataset in ("r2r", "rxr"):
        rate = stats[dataset]["retention"]
        disagreement = stats[dataset]["disagreements"]["retained_rollouts"]
        checks[f"{dataset}_retention"] = rate is not None and .20 <= rate <= .70
        checks[f"{dataset}_retained_disagreement"] = disagreement is not None and .15 <= disagreement <= .45
    return checks


def audit_collection(collection, frozen_rows, out, *, original_audit=None):
    contract_file = collection / "contract.json"
    contract = stage0.load(contract_file)
    expected = collect.group_ids(frozen_rows)
    if {key: set(ids) for key, ids in contract["ids"].items()} != {key: set(ids) for key, ids in expected.items()}:
        raise ValueError("Collection IDs differ from frozen manifest")
    findings, failures = {}, {}
    originals = None
    if original_audit is not None:
        original = stage0.load(original_audit)
        if original["collection_sha256"] != stage0.sha256(contract_file):
            raise ValueError("Smoke contract differs from the original audit")
        originals = {uid: finding["raw_episode_sha256"] for uid, finding in original["episodes"].items()
                     if finding["raw_steps"]}
    for dataset, ids in expected.items():
        annotation, gt = collect.paper_reference_paths(dataset)
        refs = stage0.load(gt)
        selected = set(ids)
        goals = {str(row["episode_id"]): row["goals"][0]["position"]
                 for row in stage0.load(annotation)["episodes"] if str(row["episode_id"]) in selected}
        for uid in ids:
            key = f"{dataset}:train:{uid}"
            if originals is not None and key not in originals:
                findings[key] = dict(keep=False, raw_steps=0)
                continue
            outcome = collect.episode_outcome(collection, dataset, uid)
            if outcome is None or outcome[0] != "episode.json":
                failures[key] = None if outcome is None else dict(kind=outcome[0], evidence=outcome[1])
                findings[key] = dict(keep=False, raw_steps=0)
            else:
                finding = audit_episode(collection / dataset / uid, outcome[1], refs[uid]["locations"], goals[uid])
                if originals is not None and finding["raw_episode_sha256"] != originals[key]:
                    raise ValueError(f"Raw episode differs from the original audit: {key}")
                findings[key] = finding
    groups = {"overall": frozen_rows}
    groups.update({dataset: [r for r in frozen_rows if r["dataset"] == dataset] for dataset in expected})
    stats = {}
    for group, rows in groups.items():
        episodes = [findings[f"{r['dataset']}:train:{r['episode_id']}"] for r in rows]
        stats[group] = summary(episodes, sum(r["steps"] for r, result in zip(rows, episodes)
                                             if result["raw_steps"] and not result["keep"]))
    overall = stats["overall"]
    hard_counts = Counter()
    for result in findings.values():
        hard_counts.update(result.get("issues", {}))
    source_uids = [r.get("source_uid", f"{r['dataset']}:train:{r['episode_id']}") for r in frozen_rows]
    checks = dict(unique_sources=len(findings) == len(frozen_rows) == len(set(source_uids))
                  and set(source_uids) == findings.keys(),
                  zero_expert_errors=not any(r and r["kind"] == "expert_failure.json" for r in failures.values()),
                  zero_invalid_actions=not hard_counts["invalid_action"],
                  zero_frame_faults=not hard_counts["frame_alignment"],
                  zero_history_faults=not hard_counts["history_action_mismatch"],
                  zero_stop_risks=not overall["stop_audit_risks"],
                  zero_waypoint_faults=not hard_counts["waypoint_geometry"])
    if originals is None:
        checks.update(full_coverage=overall["valid"] == len(frozen_rows) and not failures,
                      **distribution_checks(stats))
    else:
        checks["original_episodes_verified"] = (len(originals) == overall["valid"] == 39 and not failures)
    report = dict(status="go" if all(checks.values()) else "pause", checks=checks, failure_counts=dict(hard_counts),
                  correction_policy="C_all_learner", original_audit_sha256=stage0.sha256(original_audit)
                  if original_audit is not None else None,
                  failures=failures, collection_sha256=stage0.sha256(contract_file), distribution=stats,
                  episodes=findings)
    stage0.freeze(out, report)
    print(f"{collection.name} {report['status']} {checks} {overall}", flush=True)
    return report
