"""Run ForkPO Phase 1A, then the C/E midpoint experiments if every gate passes."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import traceback

from common import HABITAT_PYTHON, MODEL_PYTHON, OUT, PILOT, ROOT, worker_env
from phase1_collect import collect_batch
from phase1_eval import full_panel_evaluation
from phase1_inputs import ARMS, CONFIG, PHASE, PILOT_ORDER, frozen, prepare, save_json, training_config
from phase1_report import report
from phase1_resources import monitor
from phase1_train import read
from qwen_vl.eval.habitat_r2r import sha256

SCRIPTS = Path(__file__).resolve().parent


def status(out, state, **data):
    save_json(out / "status.json", dict(status=state, pid=os.getpid(), **data))


def env(gpus):
    return os.environ | dict(CUDA_VISIBLE_DEVICES=gpus, OMP_NUM_THREADS="1",
                             TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                             PYTHONPATH=os.pathsep.join(str(ROOT / s) for s in ("src", "third_party", "scripts")),
                             PYTORCH_ALLOC_CONF="expandable_segments:True")


def runtime_flags(root, run, arm, step, smoke):
    options = ["--root", str(root), "--run", str(run), "--arm", arm, "--step", str(step)]
    return [*options, "--smoke"] if smoke else options


def guarded_command(root, label, argv, environment):
    log_path = root / "logs" / f"{label}.log"
    device_path = root / "logs" / f"device_{label}.jsonl"
    with log_path.open("ab") as log, monitor(device_path, label) as guard:
        process = subprocess.Popen([str(a) for a in argv], cwd=ROOT, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                if guard["stop"].wait(.5):
                    raise RuntimeError(str(guard["errors"]))
            if process.returncode:
                last = log_path.read_text(errors="replace")[-10000:]
                failure = next((line.strip() for line in reversed(last.splitlines())
                                if re.search(r"(Error:|Gate [1-4]|CUDA out of memory)", line)), last[-1200:])
                raise RuntimeError(f"{label} exited {process.returncode}: {failure}. Log {log_path}")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    return guard["peak"]


def synchronize_journals(run, next_step):
    steps = [read(run / "resume" / f"step_{i:06d}" / "metrics.json") for i in range(1, next_step + 1)]
    fields = dict(train=lambda row: row, rollout_stats=lambda row: row["rollout"],
                  branch_stats=lambda row: row["branch"], loss_stats=lambda row: row["loss"],
                  resource_stats=lambda row: dict(by_rank=row["resources"], seconds=row["elapsed"]))
    for name, select in fields.items():
        target = run / f"{name}.jsonl"
        pending = target.with_suffix(".tmp")
        with pending.open("w") as stream:
            for item in steps:
                stream.write(json.dumps(select(item) | dict(step=item["step"], version=item["version"]),
                                        allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(target)


def completed(run):
    paths = [(int(path.name.split("_")[1]), path) for path in (run / "resume").glob("step_*") if path.is_dir()]
    indices = sorted(index for index, _ in paths)
    if indices != list(range(1, 1 + len(paths))):
        raise ValueError(f"Nonconsecutive committed snapshots in {run}")
    for index, path in paths:
        if (not (path / "policy.pt").is_file() or not (path / "training.pt").is_file()
                or read(path / "metrics.json")["step"] != index):
            raise ValueError(f"Incomplete committed snapshot in {path}")
    return len(paths)


def stage_inputs(root, run, arm, manifest, smoke):
    run.mkdir(exist_ok=True)
    (run / "logs").mkdir(exist_ok=True)
    contracts = dict(config=training_config(read(root / "config.json")) | dict(arm=arm, smoke=smoke),
                     provenance=read(root / "provenance.json"),
                     manifest_ref=dict(path=str(manifest), sha256=sha256(manifest)))
    for name, content in contracts.items():
        path = run / f"{name}.json"
        if path.exists() and read(path) != content:
            raise ValueError(f"Incompatible resume contract {path}")
        if not path.exists():
            save_json(path, content)
    return read(manifest)["rows"]


def train(root, run, arm, *, smoke, stop_after_updates, deadline=None):
    total = CONFIG["smoke_updates"] if smoke else CONFIG["pilot_updates"]
    target = total if smoke else stop_after_updates
    name = "phase1a" if smoke else ARMS[arm]
    manifest = root / f"manifest_{32 if smoke else 256}.json"
    data = stage_inputs(root, run, arm, manifest, smoke)
    start = completed(run)
    if start > target:
        raise ValueError(f"Unexpected extra committed updates in {run}")
    if start:
        frozen(root, f"{name}_resume_{start:06d}")
        synchronize_journals(run, start)
        for step in range(start):
            receipt = run / "logs" / f"batch_wall_{step:06d}.json"
            if receipt.is_file() and read(receipt)["total_seconds"] > CONFIG["batch_budget_seconds"]:
                raise RuntimeError(f"A committed batch exceeded the authorized budget: {receipt}")
    if not start and (root / "logs" / "phase1a_step_000000.log").is_file() and smoke:
        first_log = root / "logs" / "phase1a_step_000000.log"
        evidence = run / "diagnostics" / "pre_update_000000.json"
        if evidence.is_file() and not read(evidence)["gate"]["passed"]:
            raise RuntimeError(f"Gate 1 failed. See {evidence} and {first_log}")
        if any(gpu["breached"] for gpu in device_peaks(root).values()):
            raise RuntimeError(f"Gate 2 device occupancy exceeded its limit. See {root / 'logs'}")
        if "FloatingPointError:" in first_log.read_text(errors="replace"):
            raise RuntimeError(f"Gate 4 encountered nonfinite training values. See {first_log}")
    for step in range(start, target):
        if deadline is not None and time.time() >= deadline:
            raise RuntimeError("C/E wall time exceeded the authorized experiment budget")
        version = f"{'phase1a' if smoke else arm}:{step}"
        batch = run / f"batch_{step:06d}"
        source = run / "resume" / f"step_{step:06d}" / "policy.pt" if step else None
        status(root, "collecting", stage=name, committed_updates=step, intended_updates=total)
        collection = collect_guarded(root, run, name, step, data[4 * step:4 * step + 4], arm, version, source,
                                     fingerprint=CONFIG["collector"])
        status(root, "backward", stage=name, committed_updates=step, intended_updates=total)
        argv = [MODEL_PYTHON, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                SCRIPTS / "phase1_train.py", *runtime_flags(root, run, arm, step, smoke), "--batch", batch]
        tick = time.perf_counter()
        train_peaks = guarded_command(root, f"{name}_step_{step:06d}", argv, env("0,1"))
        training_wall = time.perf_counter() - tick
        if completed(run) != step + 1:
            raise RuntimeError(f"Optimizer update failed to commit exactly once in {run}")
        total_wall = collection["seconds"] + training_wall
        save_json(run / "logs" / f"batch_wall_{step:06d}.json",
                  dict(update=step + 1, collection_seconds=collection["seconds"], train_seconds=training_wall,
                       total_seconds=total_wall, training_device_peaks=train_peaks,
                       collection_device_peaks=collection.get("device_peaks")))
        synchronize_journals(run, step + 1)
        status(root, "committed", stage=name, committed_updates=step + 1, intended_updates=total)
        if total_wall > CONFIG["batch_budget_seconds"]:
            raise RuntimeError(f"{name} update {step + 1} batch wall {total_wall:.1f}s exceeds budget")
    frozen(root, f"{name}_training_after")
    checkpoint = run / "snapshots" / f"step_{target:06d}" / "checkpoint"
    receipt = checkpoint.parent / "strict_readback.json"
    if not receipt.is_file():
        status(root, "exporting", stage=name, committed_updates=target, intended_updates=total)
        guarded_command(root, f"{name}_export_{target:06d}", [MODEL_PYTHON, "-u", SCRIPTS / "phase1_train.py",
                        *runtime_flags(root, run, arm, target, smoke), "--export"], env("0"))
    readback = read(receipt)
    if (not readback["passed"] or readback["step"] != target or readback["intended_updates"] != total
            or sha256(checkpoint / "model.safetensors") != readback["weights_sha256"]):
        raise RuntimeError(f"Strict readback weight checksum differs in {checkpoint}")
    return checkpoint


def regressions(root, run):
    initial = [read(path) for path in sorted((run / "batch_000000").rglob("rollout.json"))]
    source = run / "resume" / "step_000008" / "policy.pt"
    eligible = [r for r in initial if r["trigger"] is not None]
    result = {}
    for arm in ("B", "D"):
        expected = "resampled" if arm == "B" else "dtg_top2"
        for attempt, record in enumerate(eligible):
            dest = root / "tests" / f"real_{arm}" / f"case_{attempt:02d}"
            spec = dest / "job.json"
            save_json(spec, dict(row=record["row"], rollout_ids=[record["rollout_id"]], arm=arm,
                                 version="phase1a:8", policy=str(source)))
            if not list(dest.rglob("rollout.json")):
                guarded_command(root, f"phase1a_real_{arm}_{attempt:02d}",
                                [HABITAT_PYTHON, "-u", SCRIPTS / "phase1_collect.py", "--job", spec],
                                worker_env(0))
            path, = dest.rglob("rollout.json")
            branch = read(path)["branch"]
            if branch is None or branch["kind"] != expected:
                continue
            if branch["expert_calls"] or branch["actions"][0]["action_source"] != (
                "policy" if arm == "B" else "replacement"
            ):
                raise RuntimeError(f"Gate 3 real {arm} branch regression failed at {path}")
            result[arm] = dict(passed=True, path=str(path), kind=branch["kind"], start=branch["start"])
            break
        if arm not in result:
            raise RuntimeError(f"Gate 3 real {arm} branch regression lacks eligible evidence in {run}")
    save_json(root / "tests" / "real_branches.json", result)
    return result


def device_peaks(root):
    result = {}
    for path in (root / "logs").glob("device_phase1a*.jsonl"):
        with path.open() as stream:
            for line in stream:
                for gpu in json.loads(line)["gpus"]:
                    index = str(gpu["index"])
                    if index not in result or gpu["used_mib"] > result[index]["used_mib"]:
                        result[index] = gpu | {"evidence": str(path)}
    return result


def smoke_gates(root, checkpoint):
    run = root / "phase1a"
    path = root / "preflight.json"
    manifest = root / "manifest_32.json"
    nav = run / "readback_navigation.json"
    if not nav.exists():
        guarded_command(root, "phase1a_strict_navigation", [HABITAT_PYTHON, "-u", SCRIPTS / "phase1_eval.py",
                        "--checkpoint", checkpoint, "--manifest", manifest, "--out", nav], worker_env(0))
    health_path = run / "post_smoke_health.json"
    if not health_path.exists():
        guarded_command(root, "phase1a_post_smoke", [MODEL_PYTHON, "-u", SCRIPTS / "phase1_train.py",
                        *runtime_flags(root, run, "E", 8, True), "--post-smoke"], env("0"))
    regressions_result = regressions(root, run)
    expert_audits = [run / "diagnostics" / f"expert_first_batch_{ds}.json" for ds in ("r2r", "rxr")]
    for dataset, evidence in zip(("r2r", "rxr"), expert_audits, strict=True):
        if not evidence.exists():
            guarded_command(root, f"phase1a_expert_audit_{dataset}", [HABITAT_PYTHON, "-u",
                            SCRIPTS / "phase1_collect.py", "--audit-batch", run / "batch_000000",
                            "--dataset", dataset, "--evidence", evidence], worker_env(0))
    expert_calls = sum(item["calls"] for path in expert_audits for item in read(path)["verified"])
    tests = root / "tests" / "phase1_regression.log"
    guarded_command(root, "phase1a_unit_tests", [MODEL_PYTHON, "-m", "pytest", "-q",
                    SCRIPTS / "test_phase1.py", ROOT / "tests/test_dagger_forward.py"], env("0"))
    tests.write_bytes((root / "logs" / "phase1a_unit_tests.log").read_bytes())
    frozen(root, "phase1a_after")
    updates = [read(run / "resume" / f"step_{i:06d}" / "metrics.json") for i in range(1, 9)]
    first = read(run / "diagnostics" / "pre_update_000000.json")
    health = read(health_path)
    peaks = device_peaks(root)
    total_grad = sum(row["gradient_norm"] for row in updates)
    lengths = [row["length"] for row in first["all_steps"]]
    lo, hi = CONFIG["gate2_device_fraction_lt"], CONFIG["gate2_device_gib_lt"]
    max_steps = max(lengths, default=0)
    covered = {row["dataset"] for row in first["all_steps"]} == {"r2r", "rxr"}
    branch_kinds = {row["trajectory"] for row in first["all_steps"]}
    total_main = sum(row["rollout"]["main_rollouts"] for row in updates)
    actual_groups = {name: sum(value for key, value in health["group_parameter_delta"].items() if key.startswith(name))
                     for name in ("lora", "gdn")}
    reference_max = max((row["loss"]["kl"][kind].get("max", 0.) for row in updates[:1]
                         for kind in ("main", "branch")), default=0.)
    readback = read(checkpoint.parent / "strict_readback.json")
    estimates = {arm: dict(seconds=sum(row["elapsed"] for row in updates) / 8 * CONFIG["stop_after_updates"],
                           method="Smoke trainer wall projection, excluding collection and evaluation")
                 for arm in PILOT_ORDER}
    for cost in estimates.values():
        cost["gpu_hours"] = 2 * cost["seconds"] / 3600
    result = dict(gates={
        "1": dict(actual=first["summary"], checks=first["gate"]["checks"],
                  passed=(first["gate"]["passed"] and covered and branch_kinds == {"main", "branch"}
                          and max_steps >= 450),
                  scope=dict(max_trajectory_length=max_steps, samples=first["sample_scope"]),
                  evidence=str(run / "diagnostics" / "pre_update_000000.json")),
        "2": dict(actual=dict(updates=len(updates), device_peaks=peaks, readback=readback),
                  threshold=dict(updates=8, fraction_lt=lo, gib_lt=hi),
                  passed=(len(updates) == 8 and len(peaks) == 2 and all(not p["breached"] for p in peaks.values())
                          and readback["passed"] and set(read(nav)) == {"r2r", "rxr"}),
                  evidence=[str(nav), str(root / "logs" / "frozen_phase1a_after.json")]),
        "3": dict(passed=(set(regressions_result) == {"B", "D"} and reference_max < .001 and total_main == 128
                          and expert_calls == updates[0]["branch"]["expert_calls"]),
                  actual=dict(real_branches=regressions_result, main_rollouts=total_main,
                              initial_reference_kl_max=reference_max, strict_first_batch_expert_calls=expert_calls),
                  threshold=dict(real_branches=["B", "D"], main_rollouts=128),
                  evidence=[str(tests), *map(str, expert_audits)]),
        "4": dict(passed=(total_grad > 0 and all(math.isfinite(v) and v > 0 for v in actual_groups.values())
                          and all(math.isfinite(dataset["mean"]) and 0 < dataset["mean"]
                                  for dataset in health["kl"].values())),
                  actual=dict(gradient_sum=total_grad, final_group_deltas=actual_groups, health=health),
                  threshold=dict(post_smoke_mean_kl="positive and finite", positive_lora_and_gdn_delta=True),
                  evidence=str(health_path)),
    }, cost_projection=estimates)
    result["status"] = "go" if all(gate["passed"] for gate in result["gates"].values()) else "pause"
    save_json(path, result)
    if result["status"] != "go":
        raise RuntimeError(f"Phase 1A hard gate failed. See {path}")


def audit_release(root, arm):
    frozen(root, f"{ARMS[arm]}_before")
    original = root / "provenance.json"
    for filename, expected in read(original)["checkpoint_sha256"].items():
        if sha256(PILOT / filename) != expected:
            raise RuntimeError(f"Initialization checkpoint changed: {PILOT / filename}")


def collect_guarded(root, run, name, step, rows, arm, version, source, *, fingerprint):
    batch = run / f"batch_{step:06d}"
    receipt = run / "logs" / f"collection_{step:06d}.json"
    if receipt.is_file():
        evidence = read(receipt)
        if not evidence.get("collector") == fingerprint or len(list(batch.rglob("rollout.json"))) != 16:
            raise RuntimeError(f"Collection receipt or trajectory files changed: {batch}")
        return evidence
    tick = time.perf_counter()
    with monitor(root / "logs" / f"device_{name}_collect_{step:06d}.jsonl", f"{name}:collect:{step}") as guard:
        paths = collect_batch(batch, rows, arm, version, source, stop=guard["stop"])
    evidence = dict(seconds=time.perf_counter() - tick, trajectories=len(paths),
                    device_peaks=guard["peak"], collector=fingerprint)
    save_json(receipt, evidence)
    return evidence


def verify_new_collector(root, code):
    run = root / "phase1a"
    arm = CONFIG["smoke_arm"]
    destination = root / "diagnostics" / "collector_release"
    action = read(destination / "action_equivalence.json")
    anchors = read(destination / "anchor_equivalence.json")
    if not action["passed"] or not anchors["passed"]:
        raise RuntimeError(f"Stage 3 collector equivalence failed. See {destination}")
    guarded_files = {name: digest for name, digest in code.items()
                     if name in {"src/qwen_vl/stage3/action_forward.py", "src/qwen_vl/stage3/session.py",
                                 "src/qwen_vl/stage3/server.py", "scripts/stage3_forkpo/phase1_collect.py"}}
    if any(evidence["fingerprints"] != guarded_files for evidence in (action, anchors)):
        raise RuntimeError(f"Collector code differs from equivalence evidence: {destination}")
    evidence_path = destination / "first_batch_preflight.json"
    if evidence_path.exists():
        evidence = read(evidence_path)
        released = evidence["fingerprints"]
        if released != code:
            revision = read(destination / "batch_budget_revision.json")
            revised = {name: dict(previous=released.get(name), current=code.get(name))
                       for name in released.keys() | code.keys() if released.get(name) != code.get(name)}
            allowed = {"scripts/stage3_forkpo/phase1_inputs.py", "scripts/stage3_forkpo/phase1_run.py"}
            if (set(revised) - allowed or revised != revision["code_changes"]
                    or revision["batch_budget_seconds"] != CONFIG["batch_budget_seconds"]):
                raise RuntimeError(f"Collector release fingerprints differ: {evidence_path}")
        if not evidence["passed"]:
            raise RuntimeError(f"First batch preflight has no valid release receipt: {evidence_path}")
        return
    if completed(run):
        raise RuntimeError("First batch preflight must precede the first optimizer update")
    frozen(root, "collector_release_before")
    data = stage_inputs(root, run, arm, root / "manifest_32.json", True)
    status(root, "collecting_preflight", stage="phase1a", committed_updates=0, intended_updates=8)
    collection = collect_guarded(root, run, "phase1a", 0, data[:4], arm, "phase1a:0", None,
                                 fingerprint=CONFIG["collector"])
    status(root, "backward_preflight", stage="phase1a", committed_updates=0, intended_updates=8)
    tick = time.perf_counter()
    peaks = guarded_command(
        root, "phase1a_collector_preflight_000000",
        [MODEL_PYTHON, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         SCRIPTS / "phase1_train.py", *runtime_flags(root, run, arm, 0, True),
         "--batch", run / "batch_000000", "--preflight-only"], env("0,1"),
    )
    train_seconds = time.perf_counter() - tick
    total = collection["seconds"] + train_seconds
    parity = read(run / "diagnostics" / "preflight_000000.json")
    resource_peaks = [collection["device_peaks"], peaks]
    memory_passed = all(len(sample) == 2 and all(not gpu["breached"] for gpu in sample.values())
                        for sample in resource_peaks)
    coverage = (parity["sample_scope"] == parity["gate"]["sample_coverage"]["expected"]
                and {row["dataset"] for row in parity["all_steps"]} == {"r2r", "rxr"}
                and {row["trajectory"] for row in parity["all_steps"]} == {"main", "branch"}
                and max((row["length"] for row in parity["all_steps"]), default=0) >= 450)
    passed = (parity["gate"]["passed"] and coverage and memory_passed
              and completed(run) == 0 and total <= CONFIG["batch_budget_seconds"])
    save_json(evidence_path, dict(passed=passed, fingerprints=code, gate=parity["gate"],
                                 summary=parity["summary"], coverage_passed=coverage,
                                 collection_seconds=collection["seconds"], train_preflight_seconds=train_seconds,
                                 total_seconds=total, budget_seconds=CONFIG["batch_budget_seconds"],
                                 collection_device_peaks=resource_peaks[0], training_device_peaks=resource_peaks[1]))
    frozen(root, "collector_release_after")
    if not passed:
        raise RuntimeError(f"Collector release preflight failed. See {evidence_path}")


def execute(root, approved_batched_restart=False, stop_after_updates=None):
    status_path = root / "status.json"
    if status_path.is_file() and read(status_path).get("reason") == "user_requested_throughput_revision":
        if not approved_batched_restart:
            print(f"Phase 1 remains paused for throughput review. See {status_path}", flush=True)
            return
    prepare(root)
    stop = CONFIG["stop_after_updates"] if stop_after_updates is None else stop_after_updates
    if not 1 <= stop <= CONFIG["pilot_updates"]:
        raise ValueError("stop_after_updates exceeds the 64-step optimizer contract")
    code = sorted((*SCRIPTS.glob("*.py"), *(ROOT / "src/qwen_vl/stage3").glob("*.py"),
                   ROOT / "src/qwen_vl/training/dagger_forward.py", ROOT / "src/qwen_vl/training/dagger_gdn.py"))
    fingerprints = {str(path.relative_to(ROOT)): sha256(path) for path in code}
    save_json(root / "diagnostics" / "code_fingerprint.json", fingerprints)
    verify_new_collector(root, fingerprints)
    preflight = root / "preflight.json"
    if not preflight.is_file() or read(preflight)["status"] != "go":
        frozen(root, "phase1a_before")
        checkpoint = train(root, root / "phase1a", "E", smoke=True, stop_after_updates=stop)
        smoke_gates(root, checkpoint)
    status(root, "go", stage="phase1b")
    timer = root / "logs" / f"core_budget_step_{stop:06d}.json"
    if not timer.exists():
        save_json(timer, dict(started_at=time.time(), budget_seconds=CONFIG["core_budget_seconds"]))
    budget = read(timer)
    deadline = budget["started_at"] + budget["budget_seconds"]
    for arm in PILOT_ORDER:
        name = ARMS[arm]
        audit_release(root, arm)
        run = root / "arms" / name
        directory = run / f"eval_step_{stop:06d}"
        if not (directory / "summary.json").is_file():
            checkpoint = train(root, run, arm, smoke=False, stop_after_updates=stop, deadline=deadline)
            if time.time() >= deadline:
                raise RuntimeError("C/E wall time exceeded the authorized experiment budget before evaluation")
            status(root, "evaluating", stage=name, committed_updates=stop, intended_updates=CONFIG["pilot_updates"])
            with monitor(root / "logs" / f"device_{name}_eval_step_{stop:06d}.jsonl", f"{name}:evaluation"):
                full_panel_evaluation(root, arm, checkpoint)
            frozen(root, f"{name}_evaluation_after")
        for dataset in ("r2r", "rxr"):
            out = directory / f"offline_dtg_{dataset}.json"
            if not out.exists():
                guarded_command(root, f"{name}_{stop:06d}_offline_dtg_{dataset}", [HABITAT_PYTHON, "-u",
                                SCRIPTS / "phase1_eval.py", "--offline-directory", directory,
                                "--dataset", dataset, "--out", out], worker_env(0))
        if time.time() >= deadline:
            raise RuntimeError("C/E wall time exceeded the authorized experiment budget")
        report(root, stop)
        status(root, "evaluated", stage=name, committed_updates=stop, intended_updates=CONFIG["pilot_updates"])
    frozen(root, "final_report_before")
    final = report(root, stop)
    if final["status"] != "complete":
        raise RuntimeError("Incomplete S2/C/E summary")
    status(root, "complete", stage="phase1b", arms=list(PILOT_ORDER), committed_updates_per_arm=stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PHASE)
    parser.add_argument("--wait-for-current", action="store_true")
    parser.add_argument("--approved-batched-restart", action="store_true")
    parser.add_argument("--stop-after-updates", type=int)
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.root != PHASE and PHASE not in args.root.parents:
        raise ValueError("Phase 1 outputs must stay inside the authorized artifact root")
    with (OUT / ".pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if args.wait_for_current else fcntl.LOCK_NB))
        try:
            execute(args.root, args.approved_batched_restart, args.stop_after_updates)
        except Exception as exc:
            previous = read(args.root / "status.json") if (args.root / "status.json").exists() else {}
            previous.pop("status", None)
            previous.pop("pid", None)
            previous.pop("error", None)
            save_json(args.root / "logs" / "pause.json", dict(error=str(exc), trace=traceback.format_exc(), **previous))
            preflight = args.root / "preflight.json"
            if previous.get("stage") == "phase1a":
                evidence = read(preflight) if preflight.exists() else {"gates": {}}
                evidence.update(status="pause", error=str(exc),
                                optimizer_committed_updates=previous.get("committed_updates"))
                save_json(preflight, evidence)
            status(args.root, "pause", error=str(exc), **previous)
            raise


if __name__ == "__main__":
    main()
