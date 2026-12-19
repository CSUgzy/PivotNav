"""Frozen exact panel evaluation and post-evaluation trajectory diagnostics."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from common import HABITAT_PYTHON, MODEL, MODEL_PYTHON, ROOT
from phase1_inputs import ARMS, PANEL, PANEL_HASH, PILOT_RUN, save_json
from qwen_vl.eval.habitat_r2r import sha256
from qwen_vl.stage3.client import Stage3Process
from qwen_vl.stage3.habitat import environment
from run_s2_pilot_diagnostic import rollout_diagnostics
from run_step1_batch import evaluate_snapshot, verify_panel
from run_step1_revision import saved_evidence


def read(path):
    return json.loads(path.read_text())


def full_panel_evaluation(root, arm, checkpoint):
    if sha256(PANEL) != PANEL_HASH:
        raise ValueError("Frozen panel file hash differs")
    panel = verify_panel()
    args = SimpleNamespace(out=root / "arms", gpus=["0", "1"], workers_per_gpu=4,
                           model_python=MODEL_PYTHON, habitat_python=HABITAT_PYTHON)
    started = time.perf_counter()
    output_directory = f"eval_{checkpoint.parent.name}"
    evaluate_snapshot(args, ARMS[arm], panel, checkpoint, output_directory=output_directory)
    arm_root = root / "arms" / ARMS[arm]
    directory = arm_root / output_directory
    metrics, candidate_rows = saved_evidence(directory)
    _, baseline_rows = saved_evidence(PILOT_RUN / "dev_exact")
    digest = read(checkpoint.parent / "strict_readback.json")["weights_sha256"]
    for dataset, result in metrics.items():
        candidate, baseline = candidate_rows[dataset], baseline_rows[dataset]
        contract = read(directory / dataset / "merged" / "evaluation_contract.json")
        expected_ids = {str(row["episode_id"]) for row in panel["datasets"][dataset]["episodes"]}
        if (len(candidate) != 200 or candidate.keys() != expected_ids or candidate.keys() != baseline.keys()
                or any(candidate[key]["episode_uid"] != baseline[key]["episode_uid"] for key in candidate)
                or result["episodes"] != 200 or not result["complete"]
                or result["failures"] or result["invalid_responses"]
                or contract["weights_sha256"] != digest):
            raise RuntimeError(f"Exact panel safety check failed for {arm} {dataset}")
    eval_meta = dict(panel_sha256=PANEL_HASH, evaluation_seconds=time.perf_counter() - started,
                     datasets=metrics, checkpoint=str(checkpoint), weights_sha256=digest)
    save_json(directory / "summary.json", eval_meta)
    return eval_meta


def test_navigation(checkpoint, manifest, out):
    rows = read(manifest)["rows"]
    evidence = {}
    for dataset in ("r2r", "rxr"):
        spec = next(row for row in rows if row["dataset"] == dataset)
        model = Stage3Process(MODEL_PYTHON, checkpoint, MODEL)
        try:
            with environment(ROOT, dataset, [spec["episode_id"]]) as (env, episodes):
                episode = episodes[spec["episode_id"]]
                env.current_episode = episode
                rgb = env.reset()["rgb"]
                model.reset(spec["uid"], episode.instruction.instruction_text.strip())
                actions = []
                started = time.perf_counter()
                for step in range(500):
                    result = model.action(spec["uid"], step, rgb, cap=step == 499)
                    actions.append(result)
                    rgb = env.step(result["action"])["rgb"]
                    if env.episode_over:
                        break
                if not actions or actions[-1]["action"] != 0:
                    raise RuntimeError(f"Readback navigation failed to terminate {spec['uid']}")
                evidence[dataset] = dict(uid=spec["uid"], actions=actions, metrics=env.get_metrics(),
                                         seconds=time.perf_counter() - started,
                                         memory=model.call(operation="memory"))
        finally:
            model.close()
    save_json(out, evidence)


def offline_dtg(directory, out, dataset):
    _, rows = saved_evidence(directory)
    cohort = rows[dataset]
    with environment(ROOT, dataset, cohort) as (env, episodes):
        stats = {}
        for episode_id, row in sorted(cohort.items(), key=lambda item: item[1]["scene_id"]):
            env.current_episode = episodes[episode_id]
            env.reset()
            goals = [goal.position for goal in env.current_episode.goals]
            distances = [float(env.sim.geodesic_distance(np.asarray(pos, dtype=np.float32), goals))
                         for pos in row["trajectory"][:-1]]
            k_star = None
            triggered_at = None
            best = 0
            for step, distance in enumerate(distances):
                if step and distance >= distances[best] + 1.:
                    k_star, triggered_at = best, step
                    break
                if distance < distances[best]:
                    best = step
            auto = bool(row["metrics"]["success"] and not row["forced_stop"])
            stats[row["episode_uid"]] = dict(
                trigger_step=triggered_at, anchor=k_star, autonomous_success=auto,
                blocked_fwd48=bool(rollout_diagnostics({episode_id: row})["blocked_forward_last_48"]),
            )
    save_json(out, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--offline-directory", type=Path)
    parser.add_argument("--dataset", choices=["r2r", "rxr"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.offline_directory:
        offline_dtg(args.offline_directory, args.out, args.dataset)
    else:
        test_navigation(args.checkpoint, args.manifest, args.out)
