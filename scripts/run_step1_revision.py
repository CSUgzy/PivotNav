#!/usr/bin/env python3
"""Resume Step 1 from the frozen diagnostics through the full Stage 1 exact evaluation."""
import argparse
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import time

import diagnose_step1_query as query
import evaluate
import run_step1_batch as batch
import stage0
from stage0_report import compare, success

ROOT = evaluate.ROOT
SFT = ROOT / "results/sft"
GEOMETRY = SFT / "step1_geometry"
LATE_STEPS = (3000, 3200, 3400, 3500, 3592)
RECIPES = {
    "E1b": [],
    "E1c": ["--rank", "64", "--alpha", "128"],
    "E2": ["--frame-selector", "query"],
    "E3a_strong": ["--geometry-labels", str(GEOMETRY), "--geometry-loss-weight", "1.34"],
}


def command(argv, path, env=None):
    argv = list(map(str, argv))
    evaluate.log(shlex.join(argv))
    with path.open("a") as log:
        print(shlex.join(argv), file=log, flush=True)
        subprocess.run(argv, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def training(args, name, options, *, updates, stop, steps, train_list=None, dataset="both",
             source=None, dev_limit=0, stress=False):
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ | dict(CUDA_VISIBLE_DEVICES=",".join(args.gpus), TOKENIZERS_PARALLELISM="false",
                            OMP_NUM_THREADS="2", HF_HUB_OFFLINE="1",
                            PYTORCH_ALLOC_CONF="expandable_segments:True")
    argv = [args.model_python, "-u", ROOT / "scripts/train_sft.py", "--out", out,
            "--dataset", dataset, "--require-complete", "--fixed-calibration", batch.CALIBRATION,
            "--native-parameters", "gdn", "--gdn-weight-decay", "0", "--transition-weight", "1",
            "--accumulate", "8", "--rank", "32", "--alpha", "64", "--seed", "429",
            "--lr", "0.0001", "--warmup", ".05", "--weight-decay", ".01",
            "--updates", updates, "--stop-after", stop, "--export-every", "0",
            "--save-every", "64", "--eval-every", "0" if stress else "128",
            "--dev-limit", dev_limit, "--gpus", len(args.gpus), "--snapshot-steps", *steps, *options]
    if train_list is not None:
        argv += ["--train-list", train_list]
    argv += ["--resume-from", source] if source and not (out / "training.pt").exists() else ["--resume"]
    snapshot = out / "snapshots" / f"step_{stop:06d}" / "checkpoint"
    if not (snapshot / "model.safetensors").is_file() or (stop == updates and not (out / "post_training_drift.json").is_file()):
        command(argv, out / "train.log", env)
    if stage0.load(snapshot / "sft_run.json")["step"] != stop:
        raise ValueError(f"Wrong snapshot step in {snapshot}")
    return snapshot


def exact(args, name, panel, checkpoint, override="checkpoint"):
    return batch.evaluate_snapshot(args, name, panel, checkpoint, frame_selector=override)


def evidence(summary, directory):
    rows = {ds: {row["episode_id"]: row for row in stage0.journal(
        directory / ds / "merged/episodes.jsonl")} for ds in ("r2r", "rxr")}
    return summary, rows


def saved_evidence(directory):
    metrics = {ds: stage0.load(directory / ds / "merged/summary.json") for ds in ("r2r", "rxr")}
    return evidence(metrics, directory)


def objective(metrics):
    # Equal success counts on the 400-episode panel should reach the nDTW tiebreaker.
    avg_sr = round((metrics["r2r"]["sr"] + metrics["rxr"]["sr"]) / 2, 12)
    avg_spl = (metrics["r2r"]["spl"] + metrics["rxr"]["spl"]) / 2
    return avg_sr, metrics["rxr"]["ndtw"], avg_spl


def select_late_snapshot(args, panel, snapshots):
    checkpoints = {step: snapshots / f"step_{step:06d}" / "checkpoint" for step in LATE_STEPS}
    for step, checkpoint in checkpoints.items():
        for filename in ("model.safetensors", "navigation.json", "sft_run.json"):
            path = checkpoint / filename
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing snapshot artifact: {path}")
        if stage0.load(checkpoint / "sft_run.json")["step"] != step:
            raise ValueError(f"Wrong snapshot step in {checkpoint}")

    summaries = {}
    for step, checkpoint in checkpoints.items():
        name = f"full_panel_{step}"
        evaluate.log(f"Stage 1 exact panel for step {step}, GPUs {','.join(args.gpus)}")
        metrics = exact(args, name, panel, checkpoint)
        digests = dict(weights_sha256=stage0.sha256(checkpoint / "model.safetensors"),
                       navigation_sha256=stage0.sha256(checkpoint / "navigation.json"))
        for dataset in ("r2r", "rxr"):
            output = args.out / name / "dev_exact" / dataset / "merged"
            contract = stage0.load(output / "evaluation_contract.json")
            if any(contract[key] != digest for key, digest in digests.items()):
                raise ValueError(f"Cached evaluation used a different checkpoint: {output}")
        if metrics["rxr"]["ndtw"] is None:
            raise ValueError(f"RxR nDTW is unavailable for step {step}")
        summaries[step] = metrics

    ordered = sorted(summaries, key=lambda step: (*objective(summaries[step]), -step), reverse=True)
    ranking = []
    for step in ordered:
        avg_sr, rxr_ndtw, avg_spl = objective(summaries[step])
        ranking.append(dict(step=step, average_sr=avg_sr, rxr_ndtw=rxr_ndtw, average_spl=avg_spl))
    selected = ordered[0]
    checkpoint = checkpoints[selected]
    report = args.out / "full_selection.json"
    evaluate.write_json(report, dict(step=selected, checkpoint=str(checkpoint), ranking=ranking, snapshots=summaries))
    for rank, row in enumerate(ranking, 1):
        evaluate.log(f"{rank}. step {row['step']}  mean SR {row['average_sr']:.2%}  "
                     f"RxR nDTW {row['rxr_ndtw']:.2%}  mean SPL {row['average_spl']:.2%}")
    evaluate.log(f"Selected {checkpoint} ({report})")
    return selected, checkpoint


def test_candidate(candidate, baseline):
    metrics, rows = candidate
    old, old_rows = baseline
    paired = {ds: compare(old_rows[ds], rows[ds]) for ds in rows}
    scenes = {}
    for ds, dataset in rows.items():
        for uid, row in dataset.items():
            scene = row["scene_id"]
            scenes[scene] = scenes.get(scene, 0) + success(row) - success(old_rows[ds][uid])
    total = sum(scenes.values())
    main, ndtw, spl = objective(metrics)
    base_main, base_ndtw, base_spl = objective(old)
    checks = dict(coverage=all(x["complete"] and x["episodes"] == 200 and
                               not x["failures"] and not x["invalid_responses"] for x in metrics.values()),
                  average_sr=main - base_main >= .02 - 1e-12,
                  per_dataset=all(metrics[ds]["sr"] >= old[ds]["sr"] - .01 - 1e-12 for ds in rows),
                  rxr_ndtw=ndtw > base_ndtw, average_spl=spl > base_spl,
                  rxr_timeouts=metrics["rxr"]["forced_stops"] <= old["rxr"]["forced_stops"],
                  scenes=sum(delta > 0 for delta in scenes.values()) >= 2,
                  leave_one_scene_out=all(total - delta > 0 for delta in scenes.values()))
    return dict(passed=all(checks.values()), checks=checks, paired=paired, scene_net_wins=scenes,
                summary=metrics)


def stress_recipe(args, arm, options, longest):
    receipt = args.out / "stress" / arm / "summary.json"
    if receipt.exists():
        return
    listing = args.out / "stress" / "longest.json"
    listing.parent.mkdir(parents=True, exist_ok=True)
    stage0.freeze(listing, [longest])
    for step in (1, 2):
        checkpoint = training(args, f"stress/{arm}", options, updates=3, stop=step, steps=(1, 2),
                              train_list=listing, dataset="rxr", dev_limit=1, stress=True)
    command([args.model_python, "-c",
             "import sys; sys.path.insert(0,sys.argv[1]); from qwen_vl.runtime import load_checkpoint; "
             "load_checkpoint(sys.argv[2],sys.argv[3]); print('Strict reload passed')",
             ROOT / "src", checkpoint, batch.BASE], receipt.with_name("reload.log"))
    evaluate.write_json(receipt, dict(updates=2, episode=longest, strict_load=True))


def falling(out):
    losses = [stage0.load(out / f"dev_step_{step:06d}.json")["by_dataset"]["rxr"]["loss"]
              for step in (256, 384, 512)]
    return losses[0] > losses[1] > losses[2]


def experiments(args, panel, frozen, a, b):
    baseline_path = query.CHECKPOINT.parents[2]
    baseline = saved_evidence(baseline_path / "dev_exact")
    outcomes, reports, chosen_steps = {}, {}, {}
    rounds = []
    recipes = {arm: options.copy() for arm, options in RECIPES.items()}

    def run(arm, round_number, *, step=512, source=None):
        stress_recipe(args, arm, recipes[arm], frozen["longest_rxr"]["uid"])
        path = training(args, f"training/{arm}", recipes[arm], updates=1024, stop=step, steps=(512, 1024),
                        train_list=batch.TRAIN_LIST, source=source)
        name = f"panels/{arm}_{step}"
        result = exact(args, name, panel, path)
        outcomes[arm] = evidence(result, args.out / name / "dev_exact")
        chosen_steps[arm] = step
        rounds.append(dict(round=round_number, arm=arm, step=step, checkpoint=str(path)))
        evaluate.write_json(args.out / "rounds.json", rounds)
        return outcomes[arm]

    first = "E3a_strong" if a["passed"] else "E1c"
    run(first, 7)
    if first == "E3a_strong":
        old_e3a = saved_evidence(SFT / "step1_followup/training/E3a/dev_exact")
        evaluate.write_json(args.out / "geometry_pair.json",
                            {ds: compare(old_e3a[1][ds], outcomes[first][1][ds]) for ds in ("r2r", "rxr")})
    continuation = False
    if b["passed"]:
        run("E2", 8)
        exact(args, "panels/E2_512_s8n", panel, Path(rounds[-1]["checkpoint"]), "s8n")
    elif first != "E1c":
        run("E1c", 8)
    else:
        near = all(abs(outcomes["E1c"][0][ds]["sr"] - baseline[0][ds]["sr"]) <= .01 + 1e-12
                   for ds in ("r2r", "rxr"))
        close = near and falling(baseline_path) and falling(args.out / "training/E1c")
        if close and not test_candidate(outcomes["E1c"], baseline)["passed"]:
            baseline = run("E1b", 8, step=1024, source=baseline_path / "snapshots/step_000512/training.pt")
            run("E1c", 9, step=1024)
            continuation = True
    if "E1c" not in outcomes:
        run("E1c", 9)

    for arm in outcomes:
        if arm != "E1b":
            reports[arm] = test_candidate(outcomes[arm], baseline)
    parents = [arm for arm, report in reports.items() if arm != "E1c" and report["passed"]]
    if not continuation and len(rounds) < 3 and reports["E1c"]["passed"] and parents:
        parent = max(parents, key=lambda arm: objective(outcomes[arm][0]))
        combination = f"E1c_{parent}"
        recipes[combination] = recipes["E1c"] + recipes[parent]
        run(combination, 9)
        report = test_candidate(outcomes[combination], baseline)
        new_score = objective(outcomes[combination][0])
        report["checks"]["both_parents"] = all(
            new_score[0] > objective(outcomes[arm][0])[0] and new_score[1] >= objective(outcomes[arm][0])[1]
            for arm in ("E1c", parent))
        report["passed"] = all(report["checks"].values())
        reports[combination] = report
    eligible = [arm for arm in reports if reports[arm]["passed"]]
    selected = max(eligible, key=lambda arm: objective(outcomes[arm][0])) if eligible else "E1b"
    decision = dict(selected=selected, options=recipes[selected], diagnostics=dict(a=a["checks"], b=b["checks"]),
                    rounds=rounds, reports=reports, comparison_step=1024 if continuation else 512)
    evaluate.write_json(args.out / "decision.json", decision)
    return decision


def full_stage(args, decision, panel):
    options = decision["options"].copy()
    if "--geometry-labels" in options:
        archive = args.out / "full_geometry"
        if not (archive / "manifest.json").exists():
            command([args.habitat_python, ROOT / "scripts/export_3a_geometry.py",
                     "--out", archive, "--full-train"], args.out / "full_geometry.log")
        if stage0.load(archive / "manifest.json")["coverage"]["train"]["episodes"] != 28735:
            raise ValueError("Incomplete full training geometry labels")
        options[options.index("--geometry-labels") + 1] = str(archive)
    final = training(args, "full_stage1", options, updates=3592, stop=3592, steps=LATE_STEPS, dev_limit=32)
    selected, checkpoint = select_late_snapshot(args, panel, final.parents[1])
    drift = args.out / "selected_drift.json"
    if not drift.is_file():
        command([args.model_python, ROOT / "scripts/check_step1_snapshot.py", "--checkpoint", checkpoint,
                 "--device", args.gpus[0], "--out", drift], args.out / "selected_reload.log")
    for mode in ("test", "full"):
        command([args.model_python, ROOT / "scripts/evaluate.py", "--checkpoint", checkpoint,
                 "--dataset", "both", "--mode", mode, "--gpus", ",".join(args.gpus),
                 "--workers-per-gpu", args.workers_per_gpu, "--habitat-renderer", "mesa",
                 "--model-python", args.model_python, "--habitat-python", args.habitat_python,
                 "--out", args.out / f"selected_{mode}_exact"], args.out / f"selected_{mode}_exact.log")
    smoke = args.out / "s2_smoke"
    if not (smoke / "summary.json").exists():
        command([args.habitat_python, ROOT / "scripts/collect_s2_dagger.py", "--checkpoint", checkpoint,
                 "--model-python", args.model_python, "--gpu", args.gpus[0], "--out", smoke],
                args.out / "s2_smoke.log")
    report = stage0.load(smoke / "summary.json")
    if report["episodes"] != report["scheduled_episodes"] or report["expert_failures"]:
        raise ValueError("Selected checkpoint did not pass the S2 smoke")
    full = {ds: stage0.load(args.out / "selected_full_exact" / ds / "merged/summary.json")
            for ds in ("r2r", "rxr")}
    evaluate.write_json(args.out / "handoff.json", dict(checkpoint=str(checkpoint), step=selected,
                        recipe=decision["selected"], s2_smoke=report, full_exact=full,
                        research_targets=dict(r2r=full["r2r"]["sr"] >= .56, rxr=full["rxr"]["sr"] >= .58)))
    dagger = args.out / "s2_dagger"
    if not (dagger / "summary.json").is_file():
        command([args.habitat_python, ROOT / "scripts/collect_s2_dagger.py", "--checkpoint", checkpoint,
                 "--model-python", args.model_python, "--gpu", args.gpus[0], "--out", dagger,
                 "--full-train", "--per-dataset", "7000", "--max-steps", "500"], args.out / "s2_dagger.log")


def diagnostics(args):
    geometry = args.out / "diagnostic_a"
    selector = args.out / "diagnostic_b"
    geometry.mkdir(exist_ok=True)
    selector.mkdir(exist_ok=True)
    if not (geometry / "summary.json").exists():
        argv = [args.model_python, "-u", ROOT / "scripts/diagnose_step1_geometry.py", "--out", geometry]
        jobs = []
        try:
            for shard, gpu in enumerate(args.gpus):
                with (geometry / f"shard_{shard}.log").open("a") as log:
                    options = ["--num-shards", len(args.gpus), "--shard-id", shard, "--device", gpu]
                    jobs.append(subprocess.Popen(list(map(str, argv + options)), cwd=ROOT,
                                                 stdout=log, stderr=subprocess.STDOUT))
            codes = [job.wait() for job in jobs]
            if any(codes):
                raise RuntimeError(f"Geometry diagnostic shards failed with exit codes {codes}")
        finally:
            for job in jobs:
                if job.poll() is None:
                    job.terminate()
                    job.wait()
        command(argv + ["--merge-only"], geometry / "merge.log")
    path = selector / "summary.json"
    if not path.exists() or not stage0.load(path)["complete"]:
        command([args.model_python, "-u", ROOT / "scripts/diagnose_step1_query.py", "--out", selector,
                 "--gpus", ",".join(args.gpus), "--workers-per-gpu", args.workers_per_gpu,
                 "--model-python", args.model_python, "--habitat-python", args.habitat_python],
                selector / "run.log")
    return [stage0.load(directory / "summary.json") for directory in (geometry, selector)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--screen-snapshots", type=Path, metavar="SNAPSHOT_DIR",
                        help="Run only the five exact panel evaluations from an existing snapshots directory")
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--wait-for-diagnostic-b", type=int, metavar="PID")
    parser.add_argument("--model-python", type=Path, default=Path(evaluate.default_python("glancenav")))
    parser.add_argument("--habitat-python", type=Path, default=Path(evaluate.default_python("glancenav-habitat")))
    args = parser.parse_args()
    args.gpus = args.gpus.split(",")
    if not all(gpu.isdigit() for gpu in args.gpus) or len(set(args.gpus)) != len(args.gpus):
        parser.error("GPU IDs must be distinct nonnegative integers")
    if args.workers_per_gpu < 1:
        parser.error("--workers-per-gpu must be positive")
    if args.screen_snapshots is not None:
        args.screen_snapshots = args.screen_snapshots.resolve()
        default_out = args.screen_snapshots.parent / "snapshot_screen"
    else:
        default_out = SFT / "step1_revision"
    args.out = (args.out or default_out).resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.screen_snapshots is not None:
            select_late_snapshot(args, batch.verify_panel(), args.screen_snapshots)
            return
        if args.wait_for_diagnostic_b:
            process = Path(f"/proc/{args.wait_for_diagnostic_b}/cmdline")
            evaluate.log(f"Waiting for diagnostic B (PID {args.wait_for_diagnostic_b})")
            while process.is_file() and b"diagnose_step1_query.py" in process.read_bytes():
                time.sleep(5)
        frozen, panel, _, _ = batch.verify_inputs()
        reports = diagnostics(args)
        if not all(report["complete"] for report in reports):
            raise ValueError("Both diagnostic reports must be complete before allocating Step 1 rounds")
        decision_path = args.out / "decision.json"
        decision = stage0.load(decision_path) if decision_path.exists() else experiments(args, panel, frozen, *reports)
        full_stage(args, decision, panel)


if __name__ == "__main__":
    main()
