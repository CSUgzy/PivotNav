"""Identify witnessed, physically reversible wrong exits on independent baseline routes."""

from collections import Counter, defaultdict
import json
import math

from qwen_vl.eval.habitat_r2r import atomic_json, sha256
from qwen_vl.eval.idea1 import first_crossing, reset_env, validate_trace
from qwen_vl.eval.idea1_geometry import candidates, close_pose, pose, ranked, reverse_walk


def wrong_gate_hits(env, episode, proposals, rollout, original_ids, add_other_gates, search_visits=False):
    # All proposals on this episode share the same GT prefix. Render it once.
    proposals = sorted(proposals, key=lambda c: len(c["prefix_actions"]))
    reset_env(env, episode)
    longest = proposals[-1]["prefix_actions"]
    actions = rollout["actions"]
    cursor, hits = 0, []
    reached = Counter()
    wrong = Counter()
    for case in proposals:
        n = len(case["prefix_actions"])
        if case["prefix_actions"] != longest[:n]:
            raise ValueError("Inconsistent GT prefixes")
        while cursor < n:
            env.step(longest[cursor])
            cursor += 1
        anchor = pose(env.sim)
        if search_visits:
            # The autonomous arrival heading may already differ from the GT heading.
            # The physical return still has to match the actual autonomous anchor in yaw and position.
            starts = [i for i, row in enumerate(actions) if i >= 8 and
                      math.dist(row["observation"]["position"], anchor["position"]) <= .5]
        else:
            start = next((i for i, row in enumerate(actions) if close_pose(row["observation"], anchor)), None)
            starts = [] if start is None else [start]
        if not starts:
            continue
        tier = "original" if case["case_id"] in original_ids else "additional"
        reached[tier] += 1
        case = add_other_gates(env, case, dict(anchor=anchor))
        wrong_here = False
        for start in starts:
            length, side = first_crossing(actions[start:start + 12], case["gates"])
            if side is not None and side != "correct":
                wrong_here = True
                hits.append((tier, case, start, length, side))
        if wrong_here:
            wrong[tier] += 1
    # Fix priority independently of rewind, note, RGB and mask outcomes.
    hits.sort(key=lambda h: (h[0] != "original", h[2], h[3], h[1]["case_id"]))
    return hits, reached, wrong


def route_screen(env, episode, proposals, rollout, original_ids, add_other_gates, search_visits=False):
    hits, reached, wrong = wrong_gate_hits(env, episode, proposals, rollout, original_ids, add_other_gates, search_visits)
    failures = []
    actions = rollout["actions"]
    result = dict(episode_id=rollout["episode_id"], scene=rollout["scene"],
                  trajectory_id=rollout["trajectory_id"], baseline_failure=rollout["failure"],
                  proposals=dict(Counter("original" if c["case_id"] in original_ids else "additional"
                                         for c in proposals)),
                  reached=dict(reached), wrong=dict(wrong), return_failures=failures)
    if rollout["failure"]:
        return result
    for tier, case, start, length, side in hits:
        gates = {("tried" if name == side else "other_original" if name == "tried" else name): spec
                 for name, spec in case["gates"].items()}
        prefix = [row["action"] for row in actions[:start]]
        outbound = [row["action"] for row in actions[start:start + length]]
        try:
            trace = validate_trace(env, episode, dict(case, gates=gates), prefix, outbound,
                                   reverse_walk(outbound), verify_witness=True, aim_at_gate=True)
        except ValueError as exc:
            failures.append(dict(case_id=case["case_id"], reason=str(exc)))
            continue
        upto = start + length
        if trace["actions"][:upto] != actions[:upto]:
            raise ValueError("Autonomous prefix/outbound replay mismatch")
        result.update(tier=tier, case=case, trace=trace, original_wrong_gate=side)
        break
    return result


def screen_routes(args, cases, data, root, habitat_env, add_other_gates):
    routes = {c["episode_id"]: c for c in cases}
    spec = dict(proposals_sha256=sha256(args.proposals), routes_sha256=sha256(root / "locked_cases.json"),
                primary="first proposed anchor per direction", fallback="all geometry-eligible GT anchors",
                split="R2R train held-out scenes", route_limit=20, minimum_target=15,
                max_crossing_steps=12, max_witness_steps=9)
    output = root / "autonomous_visits" if args.search_visits else root
    output.mkdir(exist_ok=True)
    if args.search_visits:
        spec["anchor_rule"] = "all observed visits within 0.5m of GT fork, actual anchor yaw for return"
    receipt = output / "screen_contract.json"
    if receipt.exists() and json.loads(receipt.read_text()) != spec:
        raise ValueError("The natural-route screening contract changed")
    if not receipt.exists():
        atomic_json(receipt, spec)
    records_dir = output / "screen"
    records_dir.mkdir(exist_ok=True)
    pending = {uid for uid in routes if (root / "survey" / f"{uid}.json").exists()
               and not (records_dir / f"{uid}.json").exists()}
    if pending:
        grouped = defaultdict(list)
        for c in candidates(data, args.index, 429, all_forks=True, episode_ids=pending):
            grouped[c["episode_id"]].append(c)
        originals = json.loads(args.proposals.read_text())
        original_ids = {c["case_id"] for c in originals}
        # Group by scene to avoid reloading assets.
        ordered = sorted((routes[uid] for uid in pending), key=lambda c: (c["scene"], c["episode_id"]))
        with habitat_env(data, args.config, ordered) as (env, episodes):
            for case in ordered:
                uid = case["episode_id"]
                rollout = json.loads((root / "survey" / f"{uid}.json").read_text())
                result = route_screen(env, episodes[uid], grouped[uid], rollout, original_ids, add_other_gates,
                                      search_visits=args.search_visits)
                atomic_json(records_dir / f"{uid}.json", result)
    if not all((records_dir / f"{uid}.json").exists() for uid in routes):
        return
    screened = [json.loads((records_dir / f"{uid}.json").read_text()) for uid in routes]
    if args.search_visits:
        if not (root / "screen_summary.json").exists():
            return
        # Strict first-arrival cases take precedence on the same route.
        prior = [json.loads((root / "screen" / f"{uid}.json").read_text()) for uid in routes]
        eligible = {r["episode_id"]: r for r in prior if "trace" in r}
        combined = []
        for row in screened:
            strict = eligible.get(row["episode_id"])
            if strict is not None:
                combined.append(dict(strict, tier="strict_" + strict["tier"]))
            else:
                combined.append(row)
    else:
        combined = screened
    selected = []
    # Prefer the original proposal list. Balance remaining slots by scene within tier.
    for tier in ("strict_original", "strict_additional", "original", "additional"):
        available = [r for r in combined if r.get("tier") == tier]
        while len(selected) < 20 and available:
            counts = Counter(r["scene"] for r in selected)
            choice = min(available, key=lambda r: (counts[r["scene"]], ranked(429, r["case"]["case_id"])))
            selected.append(choice)
            available.remove(choice)
        if len(selected) >= 15:
            break
    manifest = [r["case"] for r in selected]
    atomic_json(output / "natural_cases.json", manifest)
    for r in selected:
        directory = output / "cases" / r["case"]["case_id"]
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / "baseline.json", dict(outcome="wrong_gate", anchor=r["trace"]["anchor"],
                    trace=r["trace"], selection_tier=r["tier"], baseline_at_fork_correct=False,
                    first_gate=r["original_wrong_gate"]))
    def flow(records):
        return dict(routes=len(records), failures=sum(bool(r["baseline_failure"]) for r in records),
                    reached=sum(bool(r["reached"]) for r in records), wrong=sum(bool(r["wrong"]) for r in records),
                    eligible=sum("trace" in r for r in records),
                    original_reached=sum(bool(r["reached"].get("original")) for r in records),
                    original_wrong=sum(bool(r["wrong"].get("original")) for r in records),
                    original_eligible=sum(r.get("tier") == "original" for r in records))
    atomic_json(output / "contract.json", json.loads((root / "contract.json").read_text()))
    atomic_json(output / "screen_summary.json", dict(**flow(screened), selected=len(selected),
                eligible_union=sum("trace" in r for r in combined),
                tiers=dict(Counter(r["tier"] for r in selected)),
                by_scene={s: flow([r for r in screened if r["scene"] == s]) for s in sorted({c["scene"] for c in cases})}))
