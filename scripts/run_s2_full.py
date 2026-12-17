#!/usr/bin/env python3
"""Collect, index, train, and screen the full Stage 2 run with repeated-turn weighting."""

import argparse
from collections import Counter
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import collect_s2_dagger as collect
import evaluate
import run_step1_batch as batch
from run_step1_revision import objective, saved_evidence
import stage0

STEPS = (2100, 2363, 2494, 2625)
SHARDS = 128
DATASETS = tuple(collect.REPLAY_DATASETS)
REPEATED_FORWARD_TURN_WEIGHT = 0.0


def uid(row):
    return row["dataset"], row["episode_id"]


def stratum(row):
    return row["dataset"], row["scene"], stage0.BUCKETS[min(4, row["steps"] // 50)]


def cohort_plan(pool, pilot_rows, accepted):
    attempted = {uid(row) for row in pilot_rows}
    if len(attempted) != len(pilot_rows) or not accepted <= attempted:
        raise ValueError("Invalid Pilot UID coverage")
    retained = Counter(stratum(row) for row in pilot_rows if uid(row) in accepted)
    primaries, reserves = [], {}
    targets = Counter()
    seen = set(attempted)
    for layer in pool["strata"]:
        key = tuple(layer[name] for name in ("dataset", "scene", "step_bucket"))
        need = layer["full_target"] - retained.pop(key, 0)
        targets[key[0]] += layer["full_target"]
        if key in reserves or need < 0:
            raise ValueError(f"Unexpected or oversubscribed stratum {key}")
        available = [row for row in layer["ordered_candidates"] if uid(row) not in attempted]
        if len(available) < need or any(stratum(row) != key for row in available):
            raise ValueError(f"Invalid candidate pool for {key}")
        keys = {uid(row) for row in available}
        if len(keys) != len(available) or keys & seen:
            raise ValueError(f"Repeated candidate in {key}")
        seen.update(keys)
        primaries.extend(available[:need])
        reserves[key] = iter(available[need:])
    if retained or targets != pool["target_by_dataset"]:
        raise ValueError("Pilot stratum coverage or full targets differ")
    return primaries, reserves


def replacements(failed, reserves, remaining_budget):
    if len(failed) > remaining_budget:
        raise ValueError("The full collection exhausted its 2% replacement budget")
    rows = []
    for row in failed:
        key = stratum(row)
        candidate = next(reserves[key], None)
        if candidate is None:
            raise ValueError(f"No frozen replacement remains in stratum {key}")
        rows.append(candidate)
    return rows


def panel_checks(candidate, baseline):
    coverage = all(row["complete"] and row["episodes"] == row["scheduled_episodes"] == 200
                   and not row["failures"] and not row["invalid_responses"]
                   and row["oracle_success_coverage"] == 200
                   for metrics in (candidate, baseline) for row in metrics.values())
    coverage &= all(metrics["rxr"]["ndtw_coverage"] == 200 for metrics in (candidate, baseline))
    if not coverage:
        return dict(coverage=False)
    sr, ndtw, spl = objective(candidate)
    base_sr, base_ndtw, base_spl = objective(baseline)
    eps = 1e-12
    timeouts = sum(row["forced_stops"] for row in candidate.values())
    base_timeouts = sum(row["forced_stops"] for row in baseline.values())
    gap = sum(row["oracle_success"] - row["sr"] for row in candidate.values())
    base_gap = sum(row["oracle_success"] - row["sr"] for row in baseline.values())
    return dict(coverage=True, average_sr=sr - base_sr >= .01 - eps,
                per_dataset_sr=all(candidate[ds]["sr"] >= baseline[ds]["sr"] - .005 - eps for ds in DATASETS),
                average_spl=spl >= base_spl - eps,
                per_dataset_spl=all(candidate[ds]["spl"] >= baseline[ds]["spl"] - .01 - eps for ds in DATASETS),
                rxr_ndtw=ndtw >= base_ndtw - eps,
                rxr_timeouts=candidate["rxr"]["forced_stops"] <= baseline["rxr"]["forced_stops"],
                total_timeouts=timeouts <= base_timeouts, oracle_success_gap=gap <= base_gap + eps,
                strict_improvement=gap < base_gap - eps or timeouts < base_timeouts)


def command(script, *args):
    return [sys.executable, "-u", str(stage0.ROOT / "scripts" / script), *map(str, args)]


def collect_command(args, manifest, directory, pool):
    p = pool["collection_parameters"]
    return command("collect_s2_dagger.py", "--checkpoint", pool["checkpoint"],
                   "--manifest", manifest, "--out", directory, "--gpus", ",".join(args.gpus),
                   "--workers-per-gpu", args.workers_per_gpu, "--num-shards", SHARDS, "--seed", pool["seed"],
                   "--expert-probability", p["expert_probability"], "--takeover-length", p["takeover_length"],
                   "--route-expert-version", p["route_expert_version"], "--protocol", p["protocol"],
                   "--max-steps", p["max_steps"])


def run(argv, *, env=None):
    print(shlex.join(argv), flush=True)
    subprocess.run(argv, cwd=stage0.ROOT, env=env, check=True)


def collection_protocol(contract):
    return {key: value for key, value in contract.items() if key not in ("ids", "manifest_sha256", "shards")}


def collect_round(args, pool, pilot_contract, round_dir, rows):
    round_dir.mkdir(parents=True, exist_ok=True)
    manifest = round_dir / "manifest.json"
    directory = round_dir / "collection"
    stage0.freeze(manifest, dict(version=1, index_sha256=pool["index_sha256"], episodes=rows))
    if len(rows) < SHARDS:
        # A replacement round can have fewer episodes than fixed shard slots.
        # The collector resumes this frozen layout and skips the empty slots.
        directory.mkdir(exist_ok=True)
        params = argparse.Namespace(out=directory, full_train=False, seed=pool["seed"],
                                    **pool["collection_parameters"])
        shards = collect.plan_shards(rows, len(rows), params.max_steps) + [{} for _ in range(SHARDS - len(rows))]
        collect.collection_contract(params, Path(pool["checkpoint"]), collect.group_ids(rows),
                                    manifest_sha=stage0.sha256(manifest), shards=shards)
    summary_path = directory / "summary.json"
    if not summary_path.is_file():
        run(collect_command(args, manifest, directory, pool))
    contract = stage0.load(directory / "contract.json")
    if (collection_protocol(contract) != collection_protocol(pilot_contract)
            or contract["manifest_sha256"] != stage0.sha256(manifest)
            or len(contract["shards"]) != SHARDS or contract["ids"] != collect.group_ids(rows)):
        raise ValueError(f"Collection contract differs in {directory}")
    result = stage0.load(summary_path)
    if not result["complete"] or result["scheduled_episodes"] != len(rows):
        raise ValueError(f"Incomplete collection round in {directory}")
    return directory


def episode_sources(directory, rows):
    accepted, failed = [], []
    for row in rows:
        dataset, eid = uid(row)
        outcome = collect.episode_outcome(directory, dataset, eid, verify=False)
        if outcome is None:
            raise ValueError(f"Missing outcome for {dataset}:train:{eid} in {directory}")
        if outcome[0] == "episode.json":
            source = directory / dataset / eid
            accepted.append(dict(row, source=str(source), episode_sha256=stage0.sha256(source / "episode.json")))
        else:
            failed.append(row)
    return accepted, failed


def assemble(collection, pilot_collection, selected, contract):
    collection.mkdir(exist_ok=True)
    for row in selected:
        dataset, eid = uid(row)
        directory = collection / dataset
        directory.mkdir(exist_ok=True)
        source, target = Path(row["source"]), directory / eid
        if not target.exists():
            if source.is_relative_to(pilot_collection):
                with TemporaryDirectory(prefix=".link-", dir=directory) as staging:
                    stage = Path(staging) / eid
                    shutil.copytree(source, stage, copy_function=os.link)
                    stage.rename(target)
            else:
                source.rename(target)
        if stage0.sha256(target / "episode.json") != row["episode_sha256"]:
            raise ValueError(f"Episode digest differs in {target}")
    stage0.freeze(collection / "contract.json", contract)


def training_command(args, pool, mega):
    return command("train_sft.py", "--s2-index", args.out / "index", "--init-checkpoint", pool["checkpoint"],
                   "--out", args.out / "training", "--gpus", len(args.gpus), "--updates", STEPS[-1],
                   "--accumulate", 8, "--rank", 32, "--alpha", 64, "--seed", pool["seed"], "--lr", "3e-5",
                   "--warmup", ".05", "--weight-decay", ".01", "--native-parameters", "gdn", "--gdn-lr", "3e-6",
                   "--gdn-weight-decay", 0, "--supervision", "expert",
                   "--repeated-forward-turn-weight", REPEATED_FORWARD_TURN_WEIGHT, "--mega-batch-size", mega,
                   "--prefetch-steps", 1, "--activation-checkpoint", "full", "--save-every", 64,
                   "--eval-every", 128, "--export-every", 0, "--snapshot-steps", *STEPS, "--resume")


def weighted_pilot_gate(variant, pilot, pool, panel, panel_sha, baseline, baseline_rows):
    training = variant / "training"
    checkpoint = training / "snapshots/step_000288/checkpoint"
    snapshot = stage0.load(checkpoint / "sft_run.json")
    verification = stage0.load(training / "verification.json")
    saved = snapshot["args"]
    if (snapshot["step"] != 288 or verification["step"] != 288 or verification["strict_load"] is not True
            or saved.get("repeated_forward_turn_weight") != REPEATED_FORWARD_TURN_WEIGHT
            or saved.get("supervision") != "expert" or saved.get("s2_index") != str(pilot / "index")
            or saved.get("init_checkpoint") != pool["checkpoint"]
            or snapshot.get("initial_weights_sha256") != pool["checkpoint_weights_sha256"]
            or not (checkpoint / "model.safetensors").is_file()):
        raise ValueError("The weighted Pilot checkpoint differs from the full training recipe")

    directory = variant / "dev_exact"
    summary_path = directory / "summary.json"
    if not summary_path.is_file():
        return ["incomplete_exact"]
    result = stage0.load(summary_path)
    metrics, rows = saved_evidence(directory)
    if (result["step"] != 288 or result["checkpoint"] != str(checkpoint) or result["panel_sha256"] != panel_sha
            or result["baseline"] != baseline or result["by_dataset"] != metrics
            or any(set(baseline_rows[ds]) != set(rows[ds])
                   or set(baseline_rows[ds]) != {row["episode_id"] for row in panel["datasets"][ds]["episodes"]}
                   for ds in DATASETS)):
        raise ValueError("Weighted Pilot exact evaluation differs from the frozen 200+200 panel")
    weights = stage0.sha256(checkpoint / "model.safetensors")
    for dataset in DATASETS:
        contract = stage0.load(directory / dataset / "merged/evaluation_contract.json")
        if contract["weights_sha256"] != weights:
            raise ValueError(f"Weighted Pilot evaluation used different weights for {dataset}")
    return [name for name, passed in panel_checks(metrics, baseline).items() if not passed]


def screen(args, panel, baseline):
    reports, eligible = {}, {}
    for step in STEPS:
        checkpoint = args.out / f"training/snapshots/step_{step:06d}/checkpoint"
        if stage0.load(checkpoint / "sft_run.json")["step"] != step:
            raise ValueError(f"Unexpected snapshot step in {checkpoint}")
        arm = f"panels/step_{step:06d}"
        metrics = batch.evaluate_snapshot(args, arm, panel, checkpoint)
        weights = stage0.sha256(checkpoint / "model.safetensors")
        navigation = stage0.sha256(checkpoint / "navigation.json")
        for dataset in DATASETS:
            directory = args.out / arm / "dev_exact" / dataset / "merged"
            contract = stage0.load(directory / "evaluation_contract.json")
            if (contract["weights_sha256"], contract["navigation_sha256"]) != (weights, navigation):
                raise ValueError(f"Evaluation checkpoint digest differs in {directory}")
        checks = panel_checks(metrics, baseline)
        reports[step] = dict(checkpoint=str(checkpoint), metrics=metrics, checks=checks, weights_sha256=weights)
        if all(checks.values()):
            eligible[step] = objective(metrics)
    ranking = sorted(eligible, key=lambda step: (*eligible[step], -step), reverse=True)
    selected = ranking[0] if ranking else None
    result = dict(status="candidate" if selected else "no_go", step=selected,
                  checkpoint=reports[selected]["checkpoint"] if selected else None,
                  ranking=ranking, snapshots=reports, baseline=baseline,
                  panel_sha256=stage0.sha256(stage0.OUT / "panel.json"))
    evaluate.write_json(args.out / "selection.json", result)
    print(f"{result['status']} {args.out / 'selection.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=stage0.ROOT / "results/s2_dagger/full")
    parser.add_argument("--gpus", type=collect.gpu_list, default=["0", "1", "2", "3"])
    parser.add_argument("--workers-per-gpu", type=int, default=6, help="Collection workers per GPU")
    parser.add_argument("--allow-pilot-non-go", action="store_true",
                        help="Proceed if weighted Pilot exact is incomplete or misses a performance threshold")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(args.gpus) not in (4, 8) or args.workers_per_gpu < 1:
        parser.error("Use four or eight GPUs and at least one worker per GPU")

    args.out = args.out.resolve()
    pilot = args.out.parent / "pilot"
    pool_path = args.out / "candidates.json"
    pool = stage0.load(pool_path)
    pilot_manifest = pilot / "manifest.json"
    if stage0.sha256(pilot_manifest) != pool["pilot_manifest_sha256"]:
        raise ValueError("Pilot manifest differs from the frozen full candidate pool")
    pilot_rows = collect.manifest_entries(pilot_manifest)
    pilot_collection = pilot / "collection"
    pilot_contract = stage0.load(pilot_collection / "contract.json")
    pilot_summary = stage0.load(pilot_collection / "summary.json")
    accepted, _ = episode_sources(pilot_collection, pilot_rows)
    if (not pilot_summary["complete"] or len(accepted) != pilot_summary["episodes"]
            or len(pilot_rows) != pilot_summary["scheduled_episodes"]
            or pilot_contract["ids"] != collect.group_ids(pilot_rows)
            or pilot_contract["manifest_sha256"] != pool["pilot_manifest_sha256"]):
        raise ValueError("Pilot collection differs from its frozen manifest")
    if (pilot_contract["checkpoint"] != pool["checkpoint"]
            or pilot_contract["weights_sha256"] != pool["checkpoint_weights_sha256"]
            or pilot_contract["index_sha256"] != pool["index_sha256"]
            or any(pilot_contract[key] != value for key, value in pool["collection_parameters"].items())
            or pilot_contract["collection_source_sha256"] != stage0.sha256(collect.SCRIPT)
            or pilot_contract["stream_session_sha256"] != stage0.sha256(stage0.ROOT / "src/qwen_vl/stream/session.py")):
        raise ValueError("The full run and Pilot must use the same collection inputs")

    primaries, reserves = cohort_plan(pool, pilot_rows, {uid(row) for row in accepted})
    initial_counts = Counter(row["dataset"] for row in accepted + primaries)
    if pool["target_by_dataset"] != dict.fromkeys(DATASETS, 7000) or initial_counts != pool["target_by_dataset"]:
        raise ValueError("The full run must target 7,000 per dataset")
    if len({uid(row) for row in pilot_rows + primaries}) != len(pilot_rows) + len(primaries):
        raise ValueError("Repeated Pilot or supplemental UID")
    reserve_budget = math.ceil(.02 * len(primaries))
    collection = args.out / "collection"
    index_cmd = command("build_s2_index.py", "--collection", collection, "--out", args.out / "index",
                        "--count", 14000, "--seed", pool["seed"])
    bucket = args.out.parent / "preflight/bucket_4k/decision.json"
    run_contract = args.out / "run_contract.json"
    mega = 0
    if run_contract.is_file():
        mega = stage0.load(run_contract)["mega_batch_size"]
    elif bucket.is_file() and stage0.load(bucket).get("status") == "go":
        mega = 256
    panel = batch.verify_panel()
    panel_sha = stage0.sha256(stage0.OUT / "panel.json")
    champion_path = args.out.parent / "preflight/stage0c_v4/champion.json"
    champion = stage0.load(champion_path)
    if (stage0.sha256(champion_path) != pool["champion_sha256"] or panel_sha != champion["panel_sha256"]
            or champion["checkpoint"] != pool["checkpoint"]):
        raise ValueError("Champion or exact panel differs from the frozen Pilot inputs")
    train_cmd = training_command(args, pool, mega)
    stage1_dir = (Path(pool["checkpoint"]).parents[2] / "snapshot_screen"
                  / f"full_panel_{champion['step']}" / "dev_exact")
    baseline, baseline_rows = saved_evidence(stage1_dir)
    weighted = args.out.parent / "pilot_diagnostic/turn_weighted"
    failures = weighted_pilot_gate(weighted, pilot, pool, panel, panel_sha, baseline, baseline_rows)
    if failures:
        print(f"Weighted Pilot exact gate: {', '.join(failures)}. "
              f"Override selected: {args.allow_pilot_non_go}", flush=True)
    print(f"Reuse {len(accepted)} Pilot episodes, collect {len(primaries)} new episodes in {SHARDS} shards, "
          f"and allow {reserve_budget} same-stratum replacements.", flush=True)
    if args.dry_run:
        first = args.out / "supplement/round_000"
        print(shlex.join(collect_command(args, first / "manifest.json", first / "collection", pool)))
        print(shlex.join(index_cmd))
        print(shlex.join(train_cmd))
        print(f"Exact 200+200 panel at steps {STEPS}.")
        return

    if "coverage" in failures or (failures and not args.allow_pilot_non_go):
        raise ValueError(f"Weighted Pilot exact gate did not pass: {failures}")

    run_env = os.environ | {"CUDA_VISIBLE_DEVICES": ",".join(args.gpus)}
    count = subprocess.check_output([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
                                    env=run_env, text=True)
    if int(count) != len(args.gpus):
        raise ValueError(f"Requested {len(args.gpus)} GPUs, found {count.strip()}")
    with collect.collection_lock(args.out / ".full.lock"):
        pool_sha = stage0.sha256(pool_path)
        pilot_contract_sha = stage0.sha256(pilot_collection / "contract.json")
        stage0.freeze(run_contract, dict(pool_sha256=pool_sha, pilot_contract_sha256=pilot_contract_sha,
                                         panel_sha256=panel_sha, mega_batch_size=mega, num_shards=SHARDS,
                                         repeated_forward_turn_weight=REPEATED_FORWARD_TURN_WEIGHT,
                                         allow_pilot_non_go=args.allow_pilot_non_go))
        receipt = args.out / "assembly.json"
        if receipt.is_file():
            assembly = stage0.load(receipt)
        else:
            rows = primaries
            number, used_reserves = 0, 0
            while rows:
                directory = collect_round(args, pool, pilot_contract,
                                          args.out / f"supplement/round_{number:03d}", rows)
                successes, failed = episode_sources(directory, rows)
                accepted.extend(successes)
                rows = replacements(failed, reserves, reserve_budget - used_reserves)
                used_reserves += len(rows)
                number += 1
            assembly = dict(episodes=accepted, pool_sha256=pool_sha, pilot_contract_sha256=pilot_contract_sha)
            stage0.freeze(receipt, assembly)

        entries = assembly["episodes"]
        if (assembly["pool_sha256"] != pool_sha or assembly["pilot_contract_sha256"] != pilot_contract_sha
                or len({uid(row) for row in entries}) != 14000
                or Counter(row["dataset"] for row in entries) != pool["target_by_dataset"]):
            raise ValueError("Full assembly is inconsistent with its frozen inputs")
        contract = dict(collection_protocol(pilot_contract), ids=collect.group_ids(entries),
                        assembly_sha256=stage0.sha256(receipt))
        assemble(collection, pilot_collection, entries, contract)
        if not (args.out / "index/manifest.json").is_file():
            run(index_cmd)
        audit = stage0.load(args.out / "index/audit.json")
        if audit["online_counts"] != pool["target_by_dataset"] or sum(audit["s1_counts"].values()) != 7000:
            raise ValueError("Expected the frozen 14,000:7,000 index")
        run(train_cmd, env=run_env)
        args.workers_per_gpu = 4
        args.model_python = Path(sys.executable)
        args.habitat_python = Path(evaluate.default_python("glancenav-habitat"))
        screen(args, panel, baseline)


if __name__ == "__main__":
    main()
