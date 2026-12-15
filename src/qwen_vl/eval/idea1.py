"""Paired fork rollouts for the R2R episodic-memory pilot."""

from collections import Counter, defaultdict
import hashlib
import json
import time

import numpy as np

from qwen_vl.contracts import ACTIONS, HABITAT_IDS
from qwen_vl.eval.habitat_r2r import atomic_json, scalar_metrics, validate_prediction
from qwen_vl.eval.idea1_geometry import approach_gate, close_pose, crossed_gate, perceived_direction, pose, reverse_walk

CONDITIONS = {
    "A": ("full", False), "B": ("prefix", False), "C": ("anchor", False),
    "D": ("full", True), "E": ("anchor", True), "F": ("prefix", True),
}
BUDGETS = (12, 16, 20)
MAX_STEPS = 500
PROBE_MIN_DROP = .001


def notes(direction, variant):
    if variant == "experience":
        side = "straight ahead" if direction == "straight" else f"on the {direction}"
        neutral = ("This is the current view. Keep following the instruction." if direction == "straight"
                   else "This is the current view. Keep following the navigation instruction.")
        return f"You already tried the branch {side} from this view.", neutral
    if variant != "short":
        raise ValueError(f"Unknown prompt variant {variant}")
    if direction == "straight":
        return ("The branch straight ahead has already been tried.",
                "Use the original instruction to continue from here.")
    return (f"The {direction} branch has already been tried.",
            "Keep following the original instruction from here.")


def rgb_hash(observation):
    return hashlib.sha256(observation["rgb"].tobytes()).hexdigest()


def reset_env(env, episode):
    env.current_episode = episode
    return env.reset()


def run_step(env, observation, action):
    before = dict(rgb_sha256=rgb_hash(observation), **pose(env.sim))
    next_observation = env.step(action)
    return next_observation, dict(observation=before, action=action, after=pose(env.sim))


def forced_walk(env, observation, actions, save_frame=None):
    records = []
    for action in actions:
        if env.episode_over:
            raise ValueError("Habitat ended during the fixed walk")
        if type(action) is not int or action not in (1, 2, 3):
            raise ValueError(f"Invalid fixed action {action!r}")
        if save_frame is not None:
            save_frame(observation)
        observation, row = run_step(env, observation, action)
        records.append(row)
    return observation, records


def first_crossing(rows, gates):
    for step, row in enumerate(rows, 1):
        side = crossed_gate(row["observation"]["position"], row["after"]["position"], gates)
        if side is not None:
            return step, side
    return None, None


def validate_trace(env, episode, case, prefix, outbound, back, *, verify_witness, frames_dir=None,
                   aim_at_gate=False):
    if len(prefix) < 8 or len(prefix) + len(outbound) + len(back) + max(BUDGETS) > MAX_STEPS:
        raise ValueError("Anchor history or remaining step budget is insufficient")
    save_frame = None
    if frames_dir is not None:
        from itertools import count
        from PIL import Image

        frames_dir.mkdir(exist_ok=True)
        frame_ids = count()

        def save_frame(observation):
            Image.fromarray(observation["rgb"]).save(frames_dir / f"{next(frame_ids):04d}.png", compress_level=1)

    started = time.perf_counter()
    observation, prefix_rows = forced_walk(env, reset_env(env, episode), prefix, save_frame)
    anchor, anchor_hash = pose(env.sim), rgb_hash(observation)
    observation, wrong_rows = forced_walk(env, observation, outbound, save_frame)
    if first_crossing(wrong_rows, case["gates"])[1] != "tried":
        raise ValueError("Outbound walk does not first cross the marked wrong gate")
    observation, back_rows = forced_walk(env, observation, back, save_frame)
    returned = pose(env.sim)
    if not close_pose(anchor, returned):
        raise ValueError(f"Return pose outside tolerance: {anchor} -> {returned}")
    result = dict(anchor=anchor, anchor_sha256=anchor_hash, returned=returned,
                  returned_sha256=rgb_hash(observation), prefix=prefix, outbound=outbound,
                  back=back, actions=prefix_rows + wrong_rows + back_rows,
                  gates=case["gates"], direction=perceived_direction(returned, case["gates"]["tried"]),
                  remaining=MAX_STEPS - len(prefix_rows + wrong_rows + back_rows),
                  replay_seconds=time.perf_counter() - started)
    if save_frame is not None:
        save_frame(observation)
        result["frames_dir"] = str(frames_dir)
    if verify_witness:
        witness_actions = (approach_gate(returned, case["gates"]["correct"], 9)
                           if aim_at_gate else case["witness_actions"])
        _, witness = forced_walk(env, observation, witness_actions)
        hit, side = first_crossing(witness, case["gates"])
        if side != "correct" or hit > 9:
            raise ValueError("The witness does not reach the correct gate within nine steps after returning")
        result["witness_steps"] = hit
        result["witness_actions"] = witness_actions[:hit]
    return result


def choose_trace(baseline, fixed):
    if "trace" in baseline:
        return "natural", baseline["trace"]
    return "induced", fixed


def prepare_branch(env, episode, case, trace, model, uid, memory):
    observation = reset_env(env, episode)
    model.reset(uid, case["instruction"])
    if memory == "prefix":
        model.snapshot(uid, "prefix")
    for step, logged in enumerate(trace["actions"]):
        if step == len(trace["prefix"]) and memory == "anchor":
            model.snapshot(uid, "anchor")
        if rgb_hash(observation) != logged["observation"]["rgb_sha256"]:
            raise ValueError(f"Fixed-walk frame changed at step {step}")
        action = logged["action"]
        old_rgb = observation["rgb"].copy()
        observation = env.step(action)
        model.advance(uid, step, old_rgb, action)
    if rgb_hash(observation) != trace["returned_sha256"] or pose(env.sim) != trace["returned"]:
        raise ValueError("Branches did not reach the same return observation")
    step = len(trace["actions"])
    if memory != "full":
        model.restore(uid, step, memory)
    return observation, step


def masked_action(probe, forbidden):
    greedy = probe["greedy_action"]
    if greedy == 0 or greedy not in forbidden:
        return greedy
    allowed = [action for action in HABITAT_IDS if action != 0 and action not in forbidden]
    return max(allowed, key=lambda action: probe["log_probs"][ACTIONS[HABITAT_IDS.index(action)]])


def rollout_branch(env, episode, case, trace, model, uid, memory, note, *, limit=MAX_STEPS, avoid_reentry=False, suppress_sector=False):
    started = time.perf_counter()
    observation, offset = prepare_branch(env, episode, case, trace, model, uid, memory)
    records, failure = [], None
    forced_stop = False
    mask = None
    if avoid_reentry:
        # Use only the attempted action sequence. Target its first turn, or its
        # first forward move on a straight branch, while still following its prefix.
        tried = trace["outbound"]
        index = next((i for i, action in enumerate(tried) if action in (2, 3)), 0)
        mask = dict(index=index, forbidden=tried[index], evaluated=False, applied=False)
    sector = None
    if suppress_sector:
        from qwen_vl.eval.idea1_failure import bearing, sector_forbidden, within_radius
        if avoid_reentry or note is not None:
            raise ValueError("Sector control requires an unprompted, independent condition")
        start = trace["anchor"]["position"]
        branch_step = trace.get("sector_reference_steps", len(trace["outbound"]))
        if not 1 <= branch_step <= len(trace["outbound"]):
            raise ValueError("Sector reference must be on the actual outbound walk")
        last_reference = len(trace["prefix"]) + branch_step - 1
        axis = bearing(start, trace["actions"][last_reference]["after"]["position"])
        sector = dict(tried_bearing=axis, active_steps=0, changes=[], exit_step=None)
    for step in range(offset, min(offset + limit, MAX_STEPS)):
        try:
            forbidden = []
            if sector is not None and sector["exit_step"] is None:
                current = pose(env.sim)
                if within_radius(current["position"], start):
                    forbidden = sector_forbidden(current["yaw"], axis)
                    sector["active_steps"] += 1
                else:
                    sector["exit_step"] = step - offset
            if (mask is not None and step - offset == mask["index"]
                    and [r["action"] for r in records] == tried[:mask["index"]]):
                forbidden = [mask["forbidden"]]
            if forbidden:
                probe = model.probe(uid, step, observation["rgb"], include_greedy=True)
                greedy = probe["greedy_action"]
                alternative = masked_action(probe, forbidden)
                prediction = model.advance(uid, step, observation["rgb"], alternative)
                if mask is not None:
                    mask.update(evaluated=True, applied=alternative != greedy, greedy=greedy,
                                executed=alternative, probabilities=probe["probabilities"])
                if sector is not None and greedy != alternative:
                    sector["changes"].append(dict(step=step-offset, forbidden=forbidden,
                                                  greedy=greedy, executed=alternative))
            else:
                prediction = model.observe(uid, step, observation["rgb"], note=note if step == offset else None)
            action = validate_prediction(prediction)
        except ValueError as exc:
            failure = str(exc)
            break
        forced_stop = step == MAX_STEPS - 1 and action != 0
        observation, row = run_step(env, observation, 0 if forced_stop else action)
        records.append(dict(row, prediction=prediction))
        if env.episode_over:
            break
    gates = trace.get("gates", case["gates"])
    crossing_step, side = first_crossing(records, gates)
    metrics = {k: v for k, v in scalar_metrics(env).items() if np.isfinite(v)}
    if failure:
        metrics.update(success=0., spl=0.)
    return dict(**({"mask": mask} if mask is not None else {}),
                **({"sector": sector} if sector is not None else {}),
                actions=records, failed=failure is not None, failure_reason=failure,
                early_stop=side is None and bool(records) and records[-1]["action"] == 0
                and not forced_stop, forced_stop=forced_stop, metrics=metrics,
                first_gate=side, first_gate_step=crossing_step,
                reentered_tried=any(crossed_gate(row["observation"]["position"],
                                                row["after"]["position"], gates) == "tried"
                                    for row in records),
                local_success={str(k): side == "correct" and crossing_step <= k for k in BUDGETS},
                returned_sha256=trace["returned_sha256"], prior_steps=offset,
                total_steps=offset + len(records), wall_seconds=time.perf_counter() - started)


def natural_outcome(env, episode, case, model, target, frames_dir=None):
    observation = reset_env(env, episode)
    uid = f"{case['case_id']}:baseline"
    model.reset(uid, case["instruction"])
    actions, anchor, at_step = [], None, None
    outcome, failure, side = "not_reached", None, None
    for step in range(MAX_STEPS):
        current = pose(env.sim)
        if anchor is None and close_pose(current, target):
            anchor, at_step = current, step
            outcome = "no_crossing"
        if anchor is not None and step - at_step == BUDGETS[0]:
            break
        try:
            prediction = model.observe(uid, step, observation["rgb"])
            action = validate_prediction(prediction)
        except ValueError as exc:
            failure = str(exc)
            break
        if action == 0:
            break
        observation = env.step(action)
        actions.append(action)
        if anchor is not None:
            side = crossed_gate(current["position"], pose(env.sim)["position"], case["gates"])
            if side:
                outcome = "correct" if side == "correct" else "wrong_gate"
                break
        if env.episode_over:
            break
    correct = {"correct": True, "wrong_gate": False}.get(outcome)
    result = dict(baseline_at_fork_correct=correct, outcome=outcome, first_gate=side,
                  anchor=anchor, failure=failure)
    if outcome == "wrong_gate":
        prefix, outbound = actions[:at_step], actions[at_step:]
        gates = {("tried" if name == side else "other_original" if name == "tried" else name): value
                 for name, value in case["gates"].items()}
        try:
            result["trace"] = validate_trace(env, episode, dict(case, gates=gates), prefix, outbound,
                                             reverse_walk(outbound), verify_witness=True, frames_dir=frames_dir,
                                             aim_at_gate=True)
        except ValueError as exc:
            result["return_failure"] = str(exc)
    return result


def first_probabilities(env, episode, case, trace, model, uid, note):
    observation, step = prepare_branch(env, episode, case, trace, model, uid, "anchor")
    probe = model.probe(uid, step, observation["rgb"], note=note)
    prediction = model.observe(uid, step, observation["rgb"], note=note)
    return probe, validate_prediction(prediction)


def check_variant(env, episodes, selected, model, variant, directory):
    directory.mkdir(parents=True, exist_ok=True)
    reports = []
    for case, trace in selected:
        uid = case["case_id"]
        path = directory / f"{uid}.json"
        if path.exists():
            reports.append(json.loads(path.read_text()))
            continue
        episode = episodes[case["episode_id"]]
        direction, neutral = notes(case["direction"], variant)
        label = ACTIONS[HABITAT_IDS.index(case["wrong_action"])]
        report = dict(case_id=uid, direction=case["direction"], target_action=label,
                      target_action_id=case["wrong_action"],
                      hint=direction, neutral=neutral, conditions={})
        for memory in ("full", "prefix", "anchor"):
            runs = {}
            for kind, note in (("direction", direction), ("neutral", neutral)):
                runs[kind] = rollout_branch(env, episode, case, trace, model, f"{uid}:{memory}:{kind}",
                                            memory, note, limit=max(BUDGETS))
            report["conditions"][memory] = runs
        for kind, note in (("direction", direction), ("neutral", neutral)):
            try:
                probe, action = first_probabilities(env, episode, case, trace, model,
                                                    f"{uid}:{kind}:probe", note)
            except ValueError as exc:
                report[f"{kind}_probe_error"] = str(exc)
            else:
                report[f"{kind}_probabilities"] = probe["probabilities"]
                report[f"{kind}_action"] = action
                report[f"{kind}_logical_tokens"] = probe["logical_tokens"]
        if all(f"{kind}_probabilities" in report for kind in ("direction", "neutral")):
            if report["direction_logical_tokens"] != report["neutral_logical_tokens"]:
                raise ValueError(f"Prompt and neutral token counts differ for {uid}")
            report["probability_drop"] = (report["neutral_probabilities"][label]
                                          - report["direction_probabilities"][label])
        reports.append(report)
        atomic_json(path, report)
        print(f"{variant} {uid}: probability drop={report.get('probability_drop')}", flush=True)
    clean = all(not outcome["failed"] for case in reports for conditions in case["conditions"].values()
                for outcome in conditions.values())
    no_added_stop = all(not conditions["direction"]["early_stop"] or conditions["neutral"]["early_stop"]
                        for case in reports for conditions in case["conditions"].values())
    responsive = sum(report.get("probability_drop", 0.) >= PROBE_MIN_DROP
                     and report.get("neutral_action") == report["target_action_id"]
                     for report in reports)
    return dict(variant=variant, clean=clean, no_added_stop=no_added_stop,
                responsive=responsive, passed=clean and no_added_stop and responsive >= 2, cases=reports)


def summarize_pairs(results, flow):
    from qwen_vl.eval.idea1_pairs import paired_effects, validate_pair

    by_cohort = defaultdict(dict)
    for row in results:
        group_rows = by_cohort[row["cohort"]].setdefault(row["case_id"], {})
        if row["group"] in group_rows:
            raise ValueError(f"Duplicate condition for {row['case_id']}")
        group_rows[row["group"]] = row
    baseline = {r["case_id"]: r for r in flow}
    expected = {r["case_id"] for r in flow if r["outcome"] != "ineligible"}
    if len(baseline) != len(flow) or expected != {r["case_id"] for r in results}:
        raise ValueError("A geometry-eligible case is missing all conditions")
    summary = {}
    for cohort in ("induced", "natural"):
        items = list(by_cohort[cohort].values())
        for item in items:
            validate_pair(item, CONDITIONS)
        pairs, by_group = {}, {}
        for treatment, comparator in (("E", "D"), ("E", "F"), ("C", "A"), ("E", "C")):
            for budget in BUDGETS:
                differences, scenes = Counter(), defaultdict(int)
                for item in items:
                    if treatment in item and comparator in item:
                        diff = (int(item[treatment]["local_success"][str(budget)])
                                - int(item[comparator]["local_success"][str(budget)]))
                        differences[diff] += 1
                        scenes[item[treatment]["scene"]] += diff
                count = sum(differences.values())
                pairs[f"{treatment}-{comparator}@{budget}"] = dict(
                    wins=differences[1], losses=differences[-1], ties=differences[0], episodes=count,
                    difference_pp=100 * (differences[1] - differences[-1]) / count if count else None,
                    scene_net_wins=dict(scenes))
        for group in CONDITIONS:
            rows = [item[group] for item in items if group in item]
            if rows:
                by_group[group] = dict(episodes=len(rows),
                                       local_success={str(budget): sum(row["local_success"][str(budget)]
                                                                      for row in rows) / len(rows)
                                                      for budget in BUDGETS},
                                       sr=sum(row["metrics"].get("success", 0) for row in rows) / len(rows),
                                       spl=sum(row["metrics"].get("spl", 0) for row in rows) / len(rows),
                                       mean_steps_after_return=sum(row["total_steps"] - row["prior_steps"]
                                                                   for row in rows) / len(rows),
                                       forced_stops=sum(row["forced_stop"] for row in rows),
                                       reentered=sum(row["reentered_tried"] for row in rows),
                                       failures=sum(row["failed"] for row in rows))
        signal = all(comparison["wins"] > comparison["losses"]
                     and sum(wins > 0 for wins in comparison["scene_net_wins"].values()) >= 2
                     for comparison in (pairs["E-D@12"], pairs["E-F@12"]))
        summary[cohort] = dict(pairs=pairs, groups=by_group, expansion_signal=signal,
                               paired_effects=paired_effects(items))
        if cohort == "induced":
            strata = defaultdict(list)
            for uid, item in by_cohort[cohort].items():
                base = baseline[uid]
                strata["reached" if base["anchor"] is not None else "not_reached"].append(item)
                strata["correct" if base["outcome"] == "correct" else "other_than_correct"].append(item)
            summary[cohort]["strata"] = {name: dict(n=len(subset), paired_effects=paired_effects(subset))
                                          for name, subset in strata.items()}
    review = []
    for cohort, items in by_cohort.items():
        for case_id, rows in items.items():
            outcomes = {group: row["first_gate"] for group, row in rows.items()}
            if len(set(outcomes.values())) > 1:
                review.append(dict(cohort=cohort, case_id=case_id, first_gate=outcomes))
    counts = Counter(row["outcome"] for row in flow)
    reached = sum(row.get("anchor") is not None for row in flow)
    surveyed = len(flow) - counts["ineligible"]
    return dict(primary_contrast="induced C-A", primary_metric="sr",
                difference="treatment minus comparator, raw fraction or physical steps",
                interval="95% percentile bootstrap of entire scenes, case-weighted mean; one scene undefined",
                cohorts=summary, sample_flow=flow, flow_counts=dict(counts), surveyed=surveyed,
                forks_reached=reached, natural_wrong_gates=counts["wrong_gate"],
                natural_wrong_gate_rate_at_reached=counts["wrong_gate"] / reached if reached else None,
                natural_returns=sum(row.get("valid_natural_return", False) for row in flow),
                differing_cases=review[:10])
