"""Lock delayed autonomous excursions before evaluating either memory condition."""

from collections import Counter, defaultdict
import math

from eval_idea1 import ROOT, add_other_gates, habitat_env
from qwen_vl.eval.habitat_r2r import atomic_json, sha256
from qwen_vl.eval.idea1 import validate_trace
from qwen_vl.eval.idea1_failure import read
from qwen_vl.eval.idea1_geometry import candidates, delayed_segment, reverse_walk
from qwen_vl.eval.idea1_screen import wrong_gate_hits

DEPTHS = (20, 15, 25)


def trace_for(env, episode, case, actions, start, crossing, delay):
    outbound = delayed_segment(actions, start, crossing, delay, case["gates"])
    prefix = [row["action"] for row in actions[:start]]
    trace = validate_trace(env, episode, case, prefix, outbound, reverse_walk(outbound),
                           verify_witness=True, aim_at_gate=True)
    upto = start + len(outbound)
    if trace["actions"][:upto] != actions[:upto]:
        raise RuntimeError(f"Frozen autonomous RGB/action/pose mismatch for {case['case_id']}")
    trace["sector_reference_steps"] = crossing
    return trace


def geometry(trace, crossing):
    start = len(trace["prefix"])
    steps = trace["actions"][start:start + len(trace["outbound"])]
    anchor = trace["anchor"]["position"]
    end = steps[-1]["after"]["position"]
    extra = steps[crossing:]
    return dict(extra_path_m=sum(math.dist(s["observation"]["position"], s["after"]["position"]) for s in extra),
                alarm_anchor_m=math.dist(anchor, end), crossing_alarm_m=math.dist(steps[crossing-1]["after"]["position"], end),
                return_error_m=math.dist(trace["returned"]["position"], anchor),
                return_yaw_error_deg=abs((trace["returned"]["yaw"] - trace["anchor"]["yaw"] + 180) % 360 - 180),
                witness_steps=trace["witness_steps"], remaining=trace["remaining"])


def screen_route(env, episode, row, hits, survey, root, old_case, old):
    uid = row["episode_id"]
    actions = read(survey / "survey" / f"{uid}.json")["actions"]
    # Try the treatment-blind ranked anchors. Keep one common anchor across depths.
    trials, traces = {}, {}
    if old_case:
        shallow = read(old / "cases" / old_case["case_id"] / "baseline.json")["trace"]
        start, crossing = len(shallow["prefix"]), len(shallow["outbound"])
        hits = [(dict(old_case, gates=shallow["gates"]), start, crossing)]
        if shallow["actions"][:start + crossing] != actions[:start + crossing]:
            raise RuntimeError("Original shallow trace no longer matches the survey")
        traces[0, 0] = shallow
    selected = 0 if old_case else None
    for delay in DEPTHS:
        for i in ([selected] if selected is not None else range(len(hits))):
            case, start, crossing = hits[i]
            position = actions[start]["observation"]["position"]
            dtg = float(env.sim.geodesic_distance(position, [g.position for g in episode.goals]))
            if not math.isfinite(dtg):
                raise RuntimeError(f"Invalid anchor geodesic for {uid}")
            trial = trials.setdefault(i, dict(case_id=case["case_id"], start=start, first_crossing=crossing,
                                               anchor_dtg=dtg, status={}))
            if dtg <= 3:
                trial["status"][delay] = "anchor_within_3m"
                continue
            try:
                trace = trace_for(env, episode, case, actions, start, crossing, delay)
            except ValueError as exc:
                trial["status"][delay] = str(exc)
                continue
            trial["status"][delay] = "included"
            traces[i, delay] = trace
            if selected is None:
                selected = i
            break
    result = dict(row, trials=list(trials.values()), original_anchor=bool(old_case))
    if selected is None:
        return dict(result, status="no_deep_excursion")
    case, start, crossing = hits[selected]
    trial = trials[selected]
    if not old_case:
        try:
            traces[selected, 0] = trace_for(env, episode, case, actions, start, crossing, 0)
            trial["status"][0] = "included"
        except ValueError as exc:
            trial["status"][0] = str(exc)
    depths = [d for d in (0, 15, 20, 25) if (selected, d) in traces]
    info = {}
    for d in depths:
        trace = traces[selected, d]
        info[d] = geometry(trace, crossing)
        if old_case and d == 0:
            continue
        dest = root / f"delay_{d:02d}" / case["case_id"]
        dest.mkdir(parents=True, exist_ok=True)
        atomic_json(dest / "baseline.json", dict(trace=trace, anchor_dtg=trial["anchor_dtg"], base_sr=row["base_sr"]))
    return dict(result, status="included" if any(depths) else "shallow_only", case=case, depths=depths,
                start=start, crossing=crossing, anchor_dtg=trial["anchor_dtg"], geometry=info)


def screen(root, data, config, index, old, survey):
    visits = survey / "autonomous_visits"
    source = read(old / "screen.json")["routes"]
    original = {c["episode_id"]: c for c in read(old / "locked_cases.json")}
    routes = {r["episode_id"]: r for r in source}
    if len(routes) != len(source) or len({(r["scene"], r["trajectory_id"]) for r in source}) != len(source):
        raise ValueError("Survey routes must be independent")
    records, pending = {}, []
    for uid, row in routes.items():
        if row["base_sr"]:
            records[uid] = dict(row, status="baseline_success")
            continue
        if not read(visits / "screen" / f"{uid}.json")["wrong"] and uid not in original:
            records[uid] = dict(row, status="no_survey_wrong_gate")
            continue
        pending.append(row)
    audit = root / "screen_routes"
    audit.mkdir(exist_ok=True)
    grouped = defaultdict(list)
    added = {r["episode_id"] for r in pending} - set(original)
    for case in candidates(data, index, 429, all_forks=True, episode_ids=added):
        grouped[case["episode_id"]].append(case)
    proposals = ROOT / "results/idea1/r2r_pilot/candidates.json"
    if sha256(proposals) != read(visits / "screen_contract.json")["proposals_sha256"]:
        raise ValueError("Original proposals changed")
    originals = {c["case_id"] for c in read(proposals)}
    with habitat_env(data, config, pending) as (env, episodes):
        for row in sorted(pending, key=lambda r: (r["scene"], r["episode_id"])):
            uid = row["episode_id"]
            path = audit / f"{uid}.json"
            if path.exists():
                records[uid] = read(path)
                continue
            episode = episodes[uid]
            env.current_episode = episode
            env.reset()
            hits = []
            if uid in added:
                rollout = read(survey / "survey" / f"{uid}.json")
                ranked_hits, _, _ = wrong_gate_hits(env, episode, grouped[uid], rollout, originals, add_other_gates,
                                                    search_visits=True)
                for _, case, start, length, side in ranked_hits:
                    gates = {("tried" if k == side else "other_original" if k == "tried" else k): v
                             for k, v in case["gates"].items()}
                    hits.append((dict(case, gates=gates), start, length))
            result = screen_route(env, episode, row, hits, survey, root, original.get(uid), old)
            atomic_json(path, result)
            records[uid] = result
            print(f"screened {uid}: {result['status']} {result.get('depths', [])}", flush=True)
    atomic_json(root / "screen.json", dict(routes=[records[uid] for uid in routes],
                                           counts=dict(Counter(r["status"] for r in records.values()))))


def verify_baselines(root, data, config, old, survey):
    from qwen_vl.eval.idea1 import reset_env, rgb_hash

    routes = [r for r in read(root / "screen.json")["routes"] if "case" in r]
    prior = {r["episode_id"]: r for r in read(old / "baseline_replay.json")["routes"]}
    verified, extra = [], []
    for r in routes:
        if r["original_anchor"]:
            row = prior[r["episode_id"]]
            if row["sr"] != 0 or abs(row["anchor_dtg"] - r["anchor_dtg"]) > 1e-4:
                raise ValueError("Original failure baseline audit mismatch")
            verified.append(dict(row, source="natural_failure/baseline_replay.json"))
        else:
            extra.append(r)
    if extra:
        with habitat_env(data, config, extra) as (env, episodes):
            for r in extra:
                uid = r["episode_id"]
                observation = reset_env(env, episodes[uid])
                actions = read(survey / "survey" / f"{uid}.json")["actions"]
                for step, action in enumerate(actions):
                    if env.episode_over or rgb_hash(observation) != action["observation"]["rgb_sha256"]:
                        raise ValueError(f"Baseline replay mismatch at {uid}/{step}")
                    if step == r["start"]:
                        anchor_dtg = env.get_metrics()["distance_to_goal"]
                    observation = env.step(action["action"])
                metrics = env.get_metrics()
                if (not env.episode_over or metrics["success"] != 0 or abs(anchor_dtg - r["anchor_dtg"]) > 1e-4
                        or abs(metrics["distance_to_goal"] - r["base_dtg"]) > 1e-4):
                    raise ValueError(f"Extended cohort baseline mismatch for {uid}")
                verified.append(dict(episode_id=uid, sr=0, anchor_dtg=anchor_dtg,
                                     final_dtg=metrics["distance_to_goal"], steps=len(actions), source="replayed"))
    atomic_json(root / "baseline_replay.json", dict(verified_routes=len(verified), routes=verified))
