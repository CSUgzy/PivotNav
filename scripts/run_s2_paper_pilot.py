#!/usr/bin/env python3
"""Freeze and run the paper-aligned Stage 2 Pilot with its 512-episode gate."""

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

import audit_s2_paper as audit
import collect_s2_dagger as collect
import evaluate
import run_s2_event_pilot as event
import run_step1_batch as batch
import stage0
from qwen_vl.data.dagger_index import _sample, load_dagger_index
from qwen_vl.data.sft_actions import HABITAT_TO_CLASS
from qwen_vl.data.sft_index import load_index
from run_s2_full import command, panel_checks, run
from run_s2_pilot_diagnostic import rollout_diagnostics
from run_step1_revision import saved_evidence
from stage0_report import compare

PILOT_OUT = stage0.ROOT / "results/s2_dagger/paper_aligned_pilot"
OUT = PILOT_OUT
INITIAL = stage0.ROOT / "results/sft/E1b_full_4gpu_from800/snapshots/step_003400/checkpoint"
SEED = 429


def freeze_manifests():
    index, episodes = load_index(stage0.INDEX)
    universe = index["split"]["train"]
    selected, smoke = [], []
    for dataset in ("r2r", "rxr"):
        candidates = [(uid, episodes[uid]) for uid in universe if episodes[uid].dataset == dataset]
        ids = _sample(candidates, 1152, SEED, "paper-pilot", str)
        selected.extend(ids)
        smoke.extend(_sample([(uid, episodes[uid]) for uid in ids], 256, SEED, "paper-smoke", str))
    smoke_ids = set(smoke)
    groups = dict(manifest=selected, smoke_manifest=smoke, remainder_manifest=[uid for uid in selected if uid not in smoke_ids])
    shared = dict(version=1, seed=SEED, checkpoint=str(INITIAL), index_sha256=stage0.sha256(stage0.INDEX))
    for name, ids in groups.items():
        if len(ids) != len(set(ids)):
            raise ValueError("Repeated paper manifest UID")
        rows = [dict(dataset=episodes[uid].dataset, episode_id=episodes[uid].episode_id, scene=episodes[uid].scene,
                     steps=len(episodes[uid]), source_uid=uid) for uid in ids]
        stage0.freeze(OUT / f"{name}.json", shared | {"episodes": rows})


def collection_fingerprints():
    sources = [collect.SCRIPT, collect.SCRIPT.with_name("paper_aligned_dagger.py")]
    sources.extend(stage0.ROOT / name for name in ("src/qwen_vl/stream/session.py",
                                                   "src/qwen_vl/stream/server.py",
                                                   "src/qwen_vl/eval/habitat_r2r.py"))
    return {str(path.relative_to(stage0.ROOT)): stage0.sha256(path) for path in sources}


def collect_part(name, args, frozen_sources):
    output = OUT / "collection/parts" / name
    manifest = PILOT_OUT / f"{name}_manifest.json"
    if collection_fingerprints() != frozen_sources:
        raise ValueError("Paper collection source changed after the smoke run was frozen")
    if not (output / "summary.json").is_file():
        try:
            run(command("collect_s2_dagger.py", "--checkpoint", INITIAL, "--manifest", manifest, "--out", output,
                        "--takeover-mode", "paper", "--route-expert-version", 4, "--max-steps", 500, "--seed", SEED,
                        "--gpus", ",".join(args.gpus), "--workers-per-gpu", args.workers_per_gpu,
                        "--num-shards", 2 * args.workers_per_gpu))
        except subprocess.CalledProcessError:
            errors = {}
            for log in sorted((output / ".shards").glob("*.log")):
                failures = [line for line in log.read_text(errors="replace").splitlines()
                            if line.startswith(("RuntimeError:", "ValueError:", "Traceback"))]
                if failures:
                    errors[str(log)] = failures[-3:]
            evaluate.write_json(OUT / f"{name}_interruption.json", dict(status="pause", worker_errors=errors))
            raise
    summary = stage0.load(output / "summary.json")
    contract = stage0.load(output / "contract.json")
    if (not summary["complete"] or collection_fingerprints() != frozen_sources or
            contract["manifest_sha256"] != stage0.sha256(manifest) or contract["takeover_mode"] != "paper"):
        raise ValueError(f"Paper collection provenance changed in {output}")
    return output


def merge_parts(smoke, remainder):
    output = OUT / "collection"
    combined = collect.group_ids(collect.manifest_entries(PILOT_OUT / "manifest.json"))
    first = stage0.load(smoke / "contract.json")
    second = stage0.load(remainder / "contract.json")
    shared = {key: value for key, value in first.items() if key not in ("ids", "manifest_sha256", "shards")}
    if any(second.get(key) != value for key, value in shared.items()):
        raise ValueError("The smoke and remainder used different collection contracts")
    parts = {}
    for directory, contract in ((smoke, first), (remainder, second)):
        for dataset, ids in contract["ids"].items():
            for uid in ids:
                key = dataset, uid
                if key in parts:
                    raise ValueError(f"Paper parts overlap at {key}")
                parts[key] = directory / dataset / uid
    if set(parts) != {(dataset, uid) for dataset, ids in combined.items() for uid in ids}:
        raise ValueError("Incomplete paper collection")
    for (dataset, uid), source in parts.items():
        folder = output / dataset
        folder.mkdir(exist_ok=True)
        path = folder / uid
        if not path.is_symlink():
            path.symlink_to(os.path.relpath(source, folder), target_is_directory=True)
        if path.resolve() != source.resolve() or not path.is_dir():
            raise ValueError(f"Broken paper collection reference at {path}")
    stage0.freeze(output / "contract.json", shared | dict(ids=combined,
                  manifest_sha256=stage0.sha256(PILOT_OUT / "manifest.json"),
                  parts={p.name: stage0.sha256(p / "contract.json") for p in (smoke, remainder)}))
    return output


def training_distribution(checkpoint, collection):
    from transformers import AutoProcessor
    from qwen_vl.data.episode_serializer import EpisodeSerializer

    manifest, episodes = load_dagger_index(OUT / "index")
    nav = stage0.load(checkpoint / "navigation.json")
    serializer = EpisodeSerializer(AutoProcessor.from_pretrained(stage0.ROOT / "checkpoints/Qwen3.5-4B",
                                                                  local_files_only=True), nav["config"])
    context = manifest["context"]
    counts = {"s1": Counter(), "s2": Counter()}
    for uid in manifest["split"]["train"]:
        episode = episodes[uid]
        actions, labels = episode.actions, episode.expert_actions
        online = uid.startswith("dagger/")
        bucket = counts["s2" if online else "s1"]
        bucket.update(actions=len(actions), stop=sum(label == 0 for label in labels),
                      turn_to_forward=sum(a in (2, 3) and b == 1 for a, b in zip(labels, labels[1:])),
                      disagreement_steps=sum(a != b for a, b in zip(actions, labels)))
        prefix = serializer.encode_prefix(episode.instruction)["input_ids"].numel()
        bucket["main_tokens"] += prefix + len(actions) * (context["observation_tokens"] + len(context["separator_ids"]))
        bucket["main_tokens"] += sum(len(context["action_token_ids"][HABITAT_TO_CLASS[a]]) for a in actions)
        bucket["expert_branch_response_tokens"] += sum(
            len(context["action_token_ids"][HABITAT_TO_CLASS[b]]) - 1 for a, b in zip(actions, labels) if a != b)
        if online:
            directory = collection / episode.dataset / episode.episode_id
            rows = stage0.load(directory / "episode.json")["actions"][:len(actions)]
            open_blockage, motions = False, 0
            for row, action in zip(rows, actions):
                if action != 1:
                    continue
                if row["displacement_m"] < .10:
                    open_blockage, motions = True, 0
                elif row["displacement_m"] >= .15 and open_blockage:
                    motions += 1
                    if motions == 2:
                        bucket["blocked_recovery_events"] += 1
                        open_blockage = False
    overall = counts["s1"] + counts["s2"]
    result = {"s1": dict(counts["s1"]), "s2": dict(counts["s2"]), "overall": dict(overall)}
    for values in result.values():
        values["total_training_tokens"] = values.get("main_tokens", 0) + values.get("expert_branch_response_tokens", 0)
        values["stop_share"] = values.get("stop", 0) / values["actions"] if values.get("actions") else None
    journal = list(stage0.journal(OUT / "training/training_metrics.jsonl"))
    actual = sum(row["supervised_actions"] for row in journal)
    if len(journal) != 288 or actual != overall["actions"]:
        raise ValueError(f"Expected 288 updates and {overall['actions']} action targets, observed {len(journal)} / {actual}")
    result["actual_supervised_actions"] = actual
    stage0.freeze(OUT / "training_distribution.json", result)
    return result


def report(checkpoint, panel, distribution):
    historic = stage0.load(event.OUT / "summary.json")
    paths = dict(s1_step_003400=INITIAL.parents[2] / "snapshot_screen/full_panel_3400/dev_exact",
                 pilot_step_000288=event.PILOT / "dev_exact",
                 turn_weighted_step_000288=event.DIAGNOSTIC / "turn_weighted/dev_exact",
                 matched_expert_step_000288=event.DIAGNOSTIC / "matched_only/dev_exact",
                 event_expert_step_000288=event.OUT / "dev_exact",
                 paper_aligned_step_000288=OUT / "dev_exact")
    expected = {ds: {row["episode_id"] for row in panel["datasets"][ds]["episodes"]} for ds in ("r2r", "rxr")}
    evidence = {}
    experiments = dict(historic["experiments"])
    for name, path in paths.items():
        metrics, rows = saved_evidence(path)
        if any(set(rows[ds]) != expected[ds] or not metrics[ds]["complete"] for ds in expected):
            raise ValueError(f"Evaluation panel differs in {path}")
        evidence[name] = rows
        if name not in experiments:
            results = {}
            for ds, metric in metrics.items():
                autonomous = sum(row["metrics"].get("success", 0) and not row["failed"] and not row["forced_stop"]
                                 for row in rows[ds].values())
                results[ds] = metric | rollout_diagnostics(rows[ds]) | dict(
                    autonomous_sr=autonomous / 200, os_minus_sr=metric["oracle_success"] - metric["sr"])
            experiments[name] = dict(by_dataset=results,
                                     total_timeouts=sum(metric["forced_stops"] for metric in metrics.values()),
                                     average_sr=sum(metric["sr"] for metric in metrics.values()) / 2,
                                     average_spl=sum(metric["spl"] for metric in metrics.values()) / 2)
    candidate = experiments["paper_aligned_step_000288"]["by_dataset"]
    baseline = experiments["s1_step_003400"]["by_dataset"]
    checks = panel_checks(candidate, baseline)
    checks.update(rxr_ndtw_strict=candidate["rxr"]["ndtw"] > .6116,
                  rxr_timeouts_at_most_32=candidate["rxr"]["forced_stops"] <= 32,
                  total_timeouts_at_most_36=sum(m["forced_stops"] for m in candidate.values()) <= 36)
    current = evidence.pop("paper_aligned_step_000288")
    paired = {name: {ds: compare(rows[ds], current[ds]) for ds in expected} for name, rows in evidence.items()}
    stage0.freeze(OUT / "summary.json", dict(status="go" if all(checks.values()) else "pause", checks=checks,
                  checkpoint=str(checkpoint), panel_sha256=stage0.sha256(stage0.OUT / "panel.json"),
                  experiments=experiments, paired=paired, training_distribution=distribution))


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=collect.gpu_list, default=["0", "1"])
    parser.add_argument("--workers-per-gpu", type=int, default=6)
    parser.add_argument("--run-dir", type=Path, default=PILOT_OUT,
                        help="Use a separate run directory with the original frozen manifests")
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    if len(args.gpus) != 2 or not 4 <= args.workers_per_gpu <= 6:
        parser.error("Expected two GPUs and four to six workers per GPU")
    OUT = args.run_dir.resolve()
    if args.freeze_only and OUT != PILOT_OUT:
        parser.error("The original manifest directory is used when freezing")
    OUT.mkdir(parents=True, exist_ok=True)
    with collect.collection_lock(OUT / ".pipeline.lock"):
        if args.freeze_only:
            freeze_manifests()
            return
        regression = OUT / ("regression/verified/summary.json" if OUT == PILOT_OUT else "regression/summary.json")
        evidence = stage0.load(regression)
        if evidence["status"] != "passed":
            raise ValueError("Directed Habitat regressions failed")
        if OUT != PILOT_OUT:
            sources = collection_fingerprints()
            if (evidence["paper_source_sha256"] != sources["scripts/paper_aligned_dagger.py"]
                    or set(evidence["cases"]) != {"43133", "45630", "11450"}):
                raise ValueError("Habitat regressions differ from the current paper expert")
            stage0.freeze(OUT / "collection_sources.json", sources)
            manifests = [PILOT_OUT / name for name in ("manifest.json", "smoke_manifest.json",
                                                       "remainder_manifest.json")]
            stage0.freeze(OUT / "manifest_sources.json", {str(path): stage0.sha256(path) for path in manifests})
        else:
            sources = stage0.load(OUT / "collection_sources.json")
        if collection_fingerprints() != sources:
            raise ValueError("Frozen collection sources differ")
        rows = collect.manifest_entries(PILOT_OUT / "smoke_manifest.json")
        if OUT == PILOT_OUT:
            precheck = audit.audit_collection(OUT / "collection/parts/smoke", rows, OUT / "smoke_resume_precheck.json",
                                             original_audit=OUT / "smoke_pause_diagnostic.json")
            if precheck["status"] != "go":
                return
        smoke = collect_part("smoke", args, sources)
        decision = audit.audit_collection(smoke, rows, OUT / "smoke_decision.json")
        if decision["status"] != "go":
            return

        remainder = collect_part("remainder", args, sources)
        directory = merge_parts(smoke, remainder)
        rows = collect.manifest_entries(PILOT_OUT / "manifest.json")
        decision = audit.audit_collection(directory, rows, OUT / "collection_audit.json")
        if decision["status"] != "go":
            return
        run(command("build_s2_index.py", "--collection", directory, "--corrections", OUT / "collection_audit.json",
                    "--out", OUT / "index"))
        checkpoint = OUT / "training/snapshots/step_000288/checkpoint"
        verification = OUT / "training/verification.json"
        environment = os.environ | {"CUDA_VISIBLE_DEVICES": ",".join(args.gpus)}
        if not verification.is_file():
            # Reuse the frozen Pilot recipe, changing its input and output paths.
            argv = [arg.replace(str(event.OUT), str(OUT))
                    for arg in event.expert_training_command(INITIAL, checkpoint)]
            run(argv, env=environment)
        exported = stage0.load(checkpoint / "sft_run.json")
        if (not stage0.load(verification)["strict_load"] or exported["step"] != 288
                or exported["args"]["supervision"] != "expert"):
            raise ValueError("Paper Pilot checkpoint failed strict export verification")
        distribution = training_distribution(checkpoint, directory)
        panel = batch.verify_panel()
        args.out = OUT.parent
        args.model_python = Path(sys.executable)
        args.habitat_python = Path(evaluate.default_python("glancenav-habitat"))
        args.evaluator_source = event.frozen_evaluator()
        batch.evaluate_snapshot(args, OUT.name, panel, checkpoint)
        report(checkpoint, panel, distribution)


if __name__ == "__main__":
    main()
