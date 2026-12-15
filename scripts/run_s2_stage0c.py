#!/usr/bin/env python3
"""Freeze the 0C cohort, collect three exact groups, and score takeover candidates."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import collect_s2_dagger as collect
from freeze_step1 import apportion
import numpy as np
import stage0
from qwen_vl.eval.habitat_r2r import atomic_json

PROBABILITIES = {"p000": 0., "p008": .08, "p030": .30}
COHORT_SIZE = 32
SEED = 429
EXPERT_VERSION = 4


def freeze_champion(selection, out):
    selected = stage0.load(selection)
    step = selected["step"]
    checkpoint = Path(selected["checkpoint"]).resolve()
    panel_path = stage0.OUT / "panel.json"
    panel = stage0.load(panel_path)
    if (panel["inference"], panel["max_steps"], checkpoint.parent.name) != ("exact", 500, f"step_{step:06d}"):
        raise ValueError("Expected an exact 500-step panel and the selected snapshot")
    by_step = selected["snapshots"]
    if set(by_step) != {"3000", "3200", "3400", "3500", "3592"}:
        raise ValueError("The selection record must cover all five Stage 1 snapshots")
    for rows in by_step.values():
        if any(not row["complete"] or (row["episodes"], row["failures"]) != (200, 0)
               for row in (rows["r2r"], rows["rxr"])):
            raise ValueError("Incomplete or failed Stage 1 panel evaluation")

    def rank(key):
        r2r, rxr = (by_step[key][dataset] for dataset in ("r2r", "rxr"))
        return (r2r["sr"] + rxr["sr"], rxr["ndtw"], r2r["spl"] + rxr["spl"], -int(key))

    if str(step) != max(by_step, key=rank):
        raise ValueError("Stage 1 champion differs from the frozen ranking")
    files = {name: stage0.sha256(checkpoint / name) for name in
             ("model.safetensors", "navigation.json", "calibration.json", "sft_run.json")}
    for dataset in collect.REPLAY_DATASETS:
        merged = selection.parent / f"full_panel_{step}/dev_exact/{dataset}/merged"
        contract = stage0.load(merged / "evaluation_contract.json")
        ids = [str(row["episode_id"]) for row in panel["datasets"][dataset]["episodes"]]
        actual = [str(row["episode_id"]) for row in stage0.journal(merged / "episodes.jsonl")]
        if (len(ids) != 200 or len(set(ids)) != 200 or sorted(actual) != sorted(ids)
                or set(map(str, contract["episode_ids"])) != set(ids) or contract["max_steps"] != 500
                or Path(contract["checkpoint"]).resolve() != checkpoint
                or contract["weights_sha256"] != files["model.safetensors"]
                or contract["navigation_sha256"] != files["navigation.json"]):
            raise ValueError(f"The selected {dataset} panel does not match the frozen cohort or weights")
    index_sha = stage0.sha256(stage0.INDEX)
    if index_sha != panel["index_sha256"] or index_sha != stage0.load(checkpoint / "sft_run.json")["index_sha256"]:
        raise ValueError("Panel, checkpoint, and Stage 1 training index differ")
    stage0.freeze(out / "champion.json", dict(step=step, checkpoint=str(checkpoint), files=files,
                                               selection_sha256=stage0.sha256(selection),
                                               panel_sha256=stage0.sha256(panel_path), index_sha256=index_sha))
    return checkpoint, index_sha


def audit_tags(locations):
    points = np.asarray(locations, dtype=np.float32)
    if len(points) < 2:
        return []
    arc = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    if arc[-1] <= 4.:
        return []
    close = np.linalg.norm(points - points[-1], axis=1) < 3.
    tags = []
    if np.any(close & (arc < .8 * arc[-1]) & (arc[-1] - arc > 8.)):
        tags.append("loop_near_goal")
    if np.any(close & (arc >= .8 * arc[-1]) & (arc[-1] - arc > 4.)):
        tags.append("near_goal_before_tail")
    return tags


def freeze_cohort(path, index_sha, count):
    index = stage0.load(stage0.INDEX)
    allowed = set(index["split"]["train"])
    selected = []
    for dataset, (stem, *_) in collect.REPLAY_DATASETS.items():
        gt = stage0.load(stage0.DATA / f"datasets/{dataset}/train/{stem}_gt.json.gz")
        spec = collect.evaluate.DATASETS[dataset]
        annotations = stage0.load(stage0.DATA / spec["data"].format(split="train", role="guide"))["episodes"]
        language = {str(row["episode_id"]): row["instruction"].get("language", "en") for row in annotations}
        strata = defaultdict(list)
        for ep in index["episodes"]:
            uid = ep["episode_id"]
            if (ep["dataset"] != dataset or ep["split"] != "train" or f"{dataset}:train:{uid}" not in allowed
                    or (dataset == "rxr" and language[uid] not in ("en-US", "en-IN"))):
                continue
            steps = len(ep["actions"])
            key = ep["scene"], min(4, steps // 50)
            strata[key].append(dict(dataset=dataset, episode_id=uid, scene=ep["scene"], steps=steps))
        quotas = apportion({key: len(rows) for key, rows in strata.items()}, count)
        for key, rows in sorted(strata.items()):
            rows.sort(key=lambda row: collect.seeded_rank(f"{dataset}:train:{row['episode_id']}", SEED))
        chosen = [row for key, rows in sorted(strata.items()) for row in rows[:quotas[key]]]
        # Keep coverage while preferring a geometry audit case within a selected stratum.
        if count == COHORT_SIZE:
            tags = {tag for row in chosen for tag in audit_tags(gt[row["episode_id"]]["locations"])}
            for tag in ("loop_near_goal", "near_goal_before_tail"):
                if tag in tags:
                    continue
                for i, old in enumerate(chosen):
                    key = old["scene"], min(4, old["steps"] // 50)
                    if audit_tags(gt[old["episode_id"]]["locations"]):
                        continue
                    replacement = next((row for row in strata[key][quotas[key]:]
                                        if row not in chosen and tag in audit_tags(gt[row["episode_id"]]["locations"])),
                                       None)
                    if replacement is not None:
                        chosen[i] = replacement
                        break
        if len(chosen) != count:
            raise ValueError(f"Expected {count} frozen episodes for {dataset}")
        selected.extend(dict(row, audit_tags=audit_tags(gt[row["episode_id"]]["locations"])) for row in chosen)
    stage0.freeze(path, dict(version=1, index_sha256=index_sha, seed=SEED, episodes=selected))


def group_report(out, manifest, probability, *, max_steps, verify_frames=True):
    contract = stage0.load(out / "contract.json")
    ids = collect.group_ids(collect.manifest_entries(manifest))
    if (contract["ids"] != ids or contract["manifest_sha256"] != stage0.sha256(manifest)
            or (contract["expert_probability"], contract["takeover_length"], contract["route_expert_version"],
                contract["max_steps"], contract["seed"], contract["protocol"], contract["inference"])
            != (probability, 4, EXPERT_VERSION, max_steps, SEED, "dagger-step", "exact")):
        raise ValueError(f"Unexpected collection contract in {out}")
    if not stage0.load(out / "summary.json")["complete"]:
        raise ValueError(f"Incomplete collection in {out}")
    reports = {}
    for dataset, uids in ids.items():
        by_uid, totals, audit = {}, Counter(), Counter()
        nearest, local = [], []
        outcomes = collect.read_shards(out, {dataset: uids}, verify=verify_frames)
        for uid, (name, episode) in zip(uids, outcomes, strict=True):
            row = {"outcome": name.removesuffix(".json"), "executed_disagreements": 0}
            if name == "episode.json":
                actions = episode["actions"]
                row.update(steps=len(actions), arrived=bool(episode["metrics"].get("success")),
                           termination=episode["termination"])
                streak = longest = 0
                for action in actions:
                    proposed, expert, executed = (action[f"{key}_action"]
                                                  for key in ("proposed", "expert", "executed"))
                    totals["invalid_proposals"] += proposed is None
                    totals["proposed_disagreements"] += proposed is not None and proposed != expert
                    totals["overrides"] += executed != proposed
                    totals["random_block_steps"] += action["takeover_id"] is not None
                    row["executed_disagreements"] += executed != expert
                    evidence = action["expert_audit"]
                    audit[evidence["source"]] += 1
                    audit["relocated"] += evidence["relocated"]
                    nearest.append(evidence["nearest_route_m"])
                    local.append(evidence["local_residual_m"])
                    streak = streak + 1 if nearest[-1] > 1.5 else 0
                    longest = max(longest, streak)
                totals.update(valid=1, steps=len(actions), arrived=row["arrived"],
                              executed_disagreements=row["executed_disagreements"],
                              early_stop=int(row["termination"] == "executed_stop" and not row["arrived"]),
                              step_cap=int(row["termination"] == "step_cap"))
                row["max_off_route_streak"] = longest
            else:
                totals[row["outcome"]] += 1
                row["reason"] = episode["reason"]
            by_uid[uid] = row
        steps = totals["steps"]
        rates = {key: totals[key] / steps if steps else 0. for key in
                 ("invalid_proposals", "proposed_disagreements", "executed_disagreements", "overrides", "random_block_steps")}
        reports[dataset] = dict(planned=len(uids), totals=dict(totals), per_step_rates=rates,
                                nearest_route_p50_p90_m=np.percentile(nearest, [50, 90]).tolist() if nearest else [],
                                local_residual_p50_p90_m=np.percentile(local, [50, 90]).tolist() if local else [],
                                off_route_fraction=sum(distance > 1.5 for distance in nearest) / steps if steps else 0.,
                                expert_sources=dict(audit), by_uid=by_uid)
    return contract, reports


def select_probability(reports):
    candidates = {}
    for group in ("p000", "p008"):
        datasets = reports[group].values()
        if all(row["planned"] == 32 and row["totals"].get("valid", 0) >= 30
               and row["totals"].get("expert_failure", 0) <= 1
               and .03 <= row["per_step_rates"]["executed_disagreements"] <= .4 for row in datasets):
            score = sum(sum(min(100, ep["executed_disagreements"]) for ep in row["by_uid"].values())
                        / row["planned"] for row in datasets) / len(datasets)
            failures = sum(row["totals"].get("expert_failure", 0) for row in datasets)
            candidates[group] = (score, failures)
    if not candidates:
        return None, candidates
    best = max(score for score, _ in candidates.values())
    eligible = [group for group, (score, _) in candidates.items() if score >= .95 * best]
    return min(eligible, key=lambda group: (candidates[group][1], PROBABILITIES[group])), candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=collect.gpu_list, default=["0"])
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--smoke-per-dataset", type=int)
    parser.add_argument("--smoke-steps", type=int, default=8)
    args = parser.parse_args()
    if (args.prepare_only and args.summarize_only or args.workers_per_gpu < 1
            or args.num_shards is not None and args.num_shards < 1
            or args.smoke_per_dataset is not None and not 1 <= args.smoke_per_dataset < COHORT_SIZE
            or not 1 <= args.smoke_steps <= 500):
        parser.error("Invalid mode or worker/smoke counts")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with collect.collection_lock(out / ".stage0c.lock"):
        manifest = out / "manifest.json"
        checkpoint, index_sha = freeze_champion(args.selection.resolve(), out)
        count = args.smoke_per_dataset or COHORT_SIZE
        max_steps = args.smoke_steps if args.smoke_per_dataset is not None else 500
        freeze_cohort(manifest, index_sha, count)
        if args.prepare_only:
            print(manifest, flush=True)
            return
        inputs, reports = {}, {}
        shard_args = [] if args.num_shards is None else ["--num-shards", str(args.num_shards)]
        for group, probability in PROBABILITIES.items():
            destination = out / group
            if not args.summarize_only:
                collect.main(["--checkpoint", str(checkpoint), "--manifest", str(manifest), "--out", str(destination),
                              "--gpus", ",".join(args.gpus), "--workers-per-gpu", str(args.workers_per_gpu),
                              "--expert-probability", str(probability), "--takeover-length", "4",
                              "--route-expert-version", str(EXPERT_VERSION), "--protocol", "dagger-step",
                              "--max-steps", str(max_steps), *shard_args])
            # A normal launch has just verified every PNG in merge_shards.
            inputs[group], reports[group] = group_report(destination, manifest, probability, max_steps=max_steps,
                                                          verify_frames=args.summarize_only)
        common = {key for key in inputs["p000"] if key not in ("expert_probability", "shards")}
        if any(any(inputs[group][key] != inputs["p000"][key] for key in common) for group in inputs):
            raise ValueError("The groups changed inputs beyond takeover probability")
        chosen, scores = select_probability(reports)
        status = "smoke" if count != COHORT_SIZE else "candidate" if chosen else "pause"
        report = dict(status=status, expert_probability=PROBABILITIES.get(chosen), takeover_length=4,
                      route_expert_version=EXPERT_VERSION, scores=scores, groups=reports,
                      manifest_sha256=stage0.sha256(manifest), champion_sha256=stage0.sha256(out / "champion.json"),
                      contracts_sha256={group: stage0.sha256(out / group / "contract.json") for group in inputs})
        result = out / "takeover_selection.json"
        atomic_json(result, report)
        print(f"{status} {result}", flush=True)


if __name__ == "__main__":
    main()
