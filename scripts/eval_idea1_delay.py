#!/usr/bin/env python3
"""Evaluate delayed detection on frozen autonomous R2R failures (Habitat environment)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import multiprocessing as mp
import os
from pathlib import Path

from eval_idea1 import ROOT, habitat_env
from qwen_vl.eval.habitat_r2r import ModelProcess, atomic_json, sha256
from qwen_vl.eval.idea1 import rollout_branch
from qwen_vl.eval.idea1_failure import lock_record, passive_stop, read

OLD = ROOT / "results/idea1/natural_failure"
SURVEY = ROOT / "results/idea1/natural_survey"
DATA = ROOT / "data"
CONFIG = ROOT / "configs/eval/vln_r2r.yaml"
INDEX = ROOT / "results/sft/episodes_r2r_v2.json"
WEIGHTS = ROOT / "results/sft/stage1_r2r/checkpoint"
GROUPS = {"A_mask": "full", "M_branch": "anchor"}
DESIGN = dict(primary_delay=20, sensitivity_delays=[15, 25], shallow_delay=0,
              eligibility="base_SR=0, actual anchor DTG>3m, sustained wrong exit, reversible, 9-step correct witness",
              delayed_actions="exact recorded non-STOP actions after first wrong gate; exclude inverse tried or outward correct crossing",
              anchor="fixed original 15; other failed routes: first eligible witnessed anchor covering 20, else 15, else 25",
              depths="one common anchor per route; same-anchor shallow control for every depth",
              policy="common first-crossing bearing, 0.8m disk, 45deg half-angle, only greedy STOP permitted",
              budget="500 total physical actions including prefix and excursion",
              decision="Go if primary @12, SR and SPL improve together in at least two scenes, with positive overall effects and consistent deep sensitivities",
              interaction="for each eligible route subtract its shallow paired difference from its deep paired difference")


def check_contract(root):
    contract = read(OLD / "contract.json")
    if contract != read(SURVEY / "contract.json"):
        raise ValueError("Survey contract mismatch")
    for key, path in (("weights", WEIGHTS / "model.safetensors"), ("navigation", WEIGHTS / "navigation.json"),
                      ("config", CONFIG), ("index", INDEX), ("dataset", DATA / "datasets/r2r/train/train.json.gz")):
        if sha256(path) != contract[key + "_sha256"]:
            raise ValueError(f"Contract mismatch for {path}")
    lock_record(root / "contract.json", contract)
    lock_record(root / "design.json", DESIGN)


def directory(root, case, delay):
    return root / f"delay_{delay:02d}" / case["case_id"]


def prepare_shallow(root):
    cases = read(OLD / "locked_cases.json")
    jobs, reuse = [], []
    for case in cases:
        source = OLD / "cases" / case["case_id"]
        dest = directory(root, case, 0)
        dest.mkdir(parents=True, exist_ok=True)
        baseline = read(source / "baseline.json")
        lock_record(dest / "baseline.json", baseline)
        for group in GROUPS:
            path = source / f"{group}.json"
            row = read(path)
            if row["failed"] or passive_stop(row):
                jobs.append((case, 0, group))
            else:
                # Every changed decision already selected a movement. Removing STOP
                # from alternatives leaves the entire deterministic trajectory identical.
                lock_record(dest / path.name, row)
                reuse.append(dict(case_id=case["case_id"], group=group, source=str(path), sha256=sha256(path)))
    lock_record(root / "shallow_reuse.json", reuse)
    return jobs


def run_batch(root, jobs, python):
    with habitat_env(DATA, CONFIG, [c for c, _, _ in jobs]) as (env, episodes):
        model = ModelProcess(python, WEIGHTS, ROOT / "checkpoints/Qwen3.5-4B")
        try:
            for case, delay, group in jobs:
                dest = directory(root, case, delay)
                trace = read(dest / "baseline.json")["trace"]
                uid = case["case_id"]
                result = rollout_branch(env, episodes[case["episode_id"]], case, trace, model, f"{uid}:{group}",
                                        GROUPS[group], None, suppress_sector=True)
                if result["failed"]:
                    raise RuntimeError(f"{uid}/{delay}/{group}: {result['failure_reason']}")
                atomic_json(dest / f"{group}.json", dict(case_id=uid, scene=case["scene"], cohort="natural",
                                                       group=group, hint=None, **result))
                print(f"completed {uid} delay={delay} {group}", flush=True)
        finally:
            model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["shallow", "screen", "run", "summary"])
    parser.add_argument("--out", type=Path, default=ROOT / "results/idea1/delayed_failure")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--ready-only", action="store_true", help="Run sealed routes while geometry screening continues")
    parser.add_argument("--model-python", default="/dfs/data/GZY/miniconda3/envs/glancenav/bin/python")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    if args.workers < 1:
        parser.error("--workers must be positive")
    os.environ.update(PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT / "third_party"), os.getenv("PYTHONPATH", "")]),
                      LIBGL_ALWAYS_SOFTWARE="1", __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json",
                      LP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", HABITAT_SIM_LOG="quiet", MAGNUM_LOG="quiet")
    with (root / (".screen.lock" if args.phase == "screen" else ".evaluation.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_contract(root)
        if args.phase == "shallow":
            jobs = prepare_shallow(root)
        elif args.phase == "screen":
            from idea1_delay_screen import screen
            screen(root, DATA, CONFIG, INDEX, OLD, SURVEY)
            return
        elif args.phase == "summary":
            from idea1_delay_screen import verify_baselines
            from idea1_delay_summary import summarize
            verify_baselines(root, DATA, CONFIG, OLD, SURVEY)
            summarize(root, OLD)
            return
        else:
            prepare_shallow(root)
            records = ([read(p) for p in sorted((root / "screen_routes").glob("*.json"))] if args.ready_only
                       else read(root / "screen.json")["routes"])
            jobs = [(r["case"], delay, group) for r in records
                    if "case" in r for delay in r["depths"] for group in GROUPS]
        jobs = [(c, d, g) for c, d, g in jobs if not (directory(root, c, d) / f"{g}.json").exists()]
        if not jobs:
            return
        workers = min(args.workers, len(jobs))
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(run_batch, root, jobs[i::workers], args.model_python) for i in range(workers)]
            for future in futures:
                future.result()


if __name__ == "__main__":
    main()
