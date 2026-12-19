"""Run nine paired baselines and the prespecified Phase 0B diagnostics."""

from collections import Counter
import json

from common import OUT, SEED, rank, verify_frozen
from branches import PHASE, key_path, run_branches
from design import METHODS, plans, spec
from qwen_vl.eval.habitat_r2r import atomic_json
from report import REWARDS, attribution, markdown, paired, point_overlap, scores_for, stop_recall, variance
from scan import record_path, run_scan


def sample_pairs(records, plan, results):
    ranked = []
    for uid, methods in plan.items():
        original = records[uid]
        for key in set(tuple(item) for name in METHODS for item in methods[name]):
            _, step, alternate, mode, *_ = key
            action = original["actions"][step]["action"]
            if mode != "greedy" or alternate not in (1, 2, 3) or action not in (1, 2, 3):
                continue
            metrics = results[key]["metrics"]
            baseline = original["metrics"]
            delta = {reward: metrics[reward] - baseline[reward] for reward in REWARDS}
            ranked.append((metrics["s_auto"] - baseline["s_auto"], abs(delta["shaped"]), uid, step, alternate, delta))
    result, selected = [], set()
    for _, _, uid, step, alternate, delta in sorted(ranked, key=lambda x: (-x[0], -x[1], *x[2:5])):
        if (uid, step) in selected:
            continue
        record = records[uid]
        action = record["actions"][step]["action"]
        seeds = [rank(uid, step, "sample-paired", i) for i in range(3)]
        result.append(dict(uid=uid, step=step, actions=[action, alternate], greedy_delta=delta,
                           original=[spec(record, step, action, mode="sample", seed=seed) for seed in seeds],
                           alternate=[spec(record, step, alternate, mode="sample", seed=seed) for seed in seeds]))
        selected.add((uid, step))
        if len(result) == 20:
            break
    if len(result) != 20:
        raise ValueError("Fewer than twenty eligible paired continuation points")
    return result


def read_results(keys):
    results = {}
    actual_keys = set()
    for key in set(tuple(key) for key in keys):
        run = json.loads(key_path(key).read_text())
        if tuple(run["requested_key"]) != key or run["steps"] > run["key"][6]:
            raise ValueError(f"Branch result violates its frozen key: {key}")
        actual = tuple(run["key"])
        if actual in actual_keys:
            raise ValueError(f"Resolved branch was executed more than once: {actual}")
        actual_keys.add(actual)
        results[key] = run
    return results


def stage():
    if json.loads((OUT / "phase0a/summary.json").read_text())["status"] != "go":
        raise ValueError("Phase 0A gate failed")
    fingerprints = verify_frozen()
    cohort = run_scan(50)
    failures = [row for data in cohort.values() for row in data["failures"]]
    successes = [row for data in cohort.values() for row in data["successes"]]
    originals = {row["uid"]: json.loads(record_path(row).read_text()) for row in failures}
    plan = {uid: plans(record) for uid, record in originals.items()}
    expanded = ("Self-rewind", "CoRe")
    for variants in plan.values():
        for name in expanded:
            variants[f"{name} native"] = variants[name][:1]
    keys = [key for methods in plan.values() for forks in methods.values() for key in forks]
    PHASE.mkdir(exist_ok=True)
    atomic_json(PHASE / "plan.json", dict(seed=SEED, cohort=cohort, selection=plan))
    run_branches(failures, keys)
    results = read_results(keys)
    pairs = sample_pairs(originals, plan, results)
    sampled = [key for point in pairs for field in ("original", "alternate") for key in point[field]]
    atomic_json(PHASE / "sample_pairs.json", pairs)
    run_branches(failures, sampled)
    sampled_results = read_results(sampled)
    methods, rescued = scores_for((*METHODS, "Self-rewind native", "CoRe native", "RGB-Diff-K",
                                   "Action-Transition-K"), plan, results, originals)
    executed = {**results, **sampled_results}
    report = dict(
        status="complete", stage2_fingerprints=verify_frozen(), methods=methods,
        cohort_size=dict(failures=len(failures), successes=len(successes)),
        failure_counts=dict(Counter(record["failure_class"] for record in originals.values())),
        paired={name: paired(rescued["Margin+Stop"], rescued[name])
                for name in ("Random-K", "Action-matched Random-K", "Self-rewind", "Self-rewind native", "DTG+Top2")},
        accounting=dict(actual_greedy_and_baseline_suffix_steps=sum(row["steps"] for row in results.values()),
                        actual_sample_paired_steps=sum(row["steps"] for row in sampled_results.values()),
                        actual_prefix_replay_steps=sum(row["prefix_replay_steps"] for row in executed.values()),
                        actual_total_branch_steps=sum(row["steps"] + row["prefix_replay_steps"]
                                                      for row in executed.values()),
                        logical_branches=sum(len(keys) for variants in plan.values() for keys in variants.values()),
                        unique_primary_branches=len(results), unique_sampled_branches=len(sampled_results),
                        main_scan_steps=sum(len(row["actions"]) for row in originals.values()) +
                        sum(len(json.loads(record_path(row).read_text())["actions"]) for row in successes)),
        sampling=dict(temperature=1., support="four full canonical action sequences", seeds_per_side=3),
        attribution=attribution(list(originals.values()), plan),
        point_overlap=point_overlap(plan),
        stop_recall=stop_recall(list(originals.values()) +
                               [json.loads(record_path(row).read_text()) for row in successes]),
        sample_paired=variance(pairs, sampled_results),
    )
    if report["stage2_fingerprints"] != fingerprints:
        raise ValueError("Stage 2 provenance changed")
    atomic_json(PHASE / "report.json", report)
    path = PHASE / "summary.md"
    path.write_text(markdown(methods))
    return report


if __name__ == "__main__":
    stage()
