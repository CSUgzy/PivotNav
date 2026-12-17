"""Scan the frozen training order and save successful and failed exact rollouts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from common import HABITAT_PYTHON, INDEX, OUT, SEED, rank, verify_frozen, worker_env
from qwen_vl.eval.habitat_r2r import atomic_json, sha256
from qwen_vl.stage3.habitat import environment
from common import ROOT
from rollout import make_model, rollout


SCAN = OUT / "scan"
DATASETS = ("r2r", "rxr")


def freeze_order():
    SCAN.mkdir(parents=True, exist_ok=True)
    index = json.loads(INDEX.read_text())
    train = set(index["split"]["train"])
    heldout = set(index["split"]["dev_scenes"])
    if len(heldout) != 4:
        raise ValueError("Expected exactly four held-out development scenes")
    order = {}
    for dataset in DATASETS:
        rows = []
        for ep in index["episodes"]:
            uid = f"{dataset}:train:{ep['episode_id']}"
            if ep["dataset"] != dataset or uid not in train:
                continue
            scene = ep["scene"]
            if scene in heldout or ep["split"] != "train":
                raise ValueError(f"Development episode leaked into training: {uid}")
            rows.append(dict(uid=uid, episode_id=ep["episode_id"], scene=scene, dataset=dataset))
        rows.sort(key=lambda row: rank("training-order", row["uid"]))
        order[dataset] = rows
    frozen = dict(seed=SEED, index_sha256=sha256(INDEX), held_out_scenes=sorted(heldout), order=order)
    path = SCAN / "order.json"
    if path.is_file() and json.loads(path.read_text()) != frozen:
        raise ValueError("Frozen scan order changed")
    if not path.is_file():
        atomic_json(path, frozen)
    return order


def record_path(row):
    return SCAN / row["dataset"] / f"{row['episode_id']}.json"


def worker(job):
    rows = json.loads(Path(job).read_text())
    model = make_model()
    try:
        dataset = rows[0]["dataset"]
        for row in rows:
            record_path(row).parent.mkdir(parents=True, exist_ok=True)
        with environment(ROOT, dataset, [r["episode_id"] for r in rows]) as (env, episodes):
            for row in sorted(rows, key=lambda value: value["scene"]):
                output = record_path(row)
                if not output.is_file():
                    rec = rollout(env, episodes[row["episode_id"]], model, row, scores=True)
                    atomic_json(output, rec)
                    print(row["uid"], len(rec["actions"]), rec["failure_class"], flush=True)
    finally:
        model.close()


def jobs_for(rows):
    count = min(4, len(rows))
    return [rows[index::count] for index in range(count)] if count else []


def dispatch(plans, *, entry, section):
    logs = OUT / section / "workers"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = str(time.time_ns())

    def launch(job):
        index, (gpu, rows) = job
        job_file = logs / f"{stamp}-{index}.json"
        atomic_json(job_file, rows)
        with job_file.with_suffix(".log").open("w") as log:
            subprocess.run([str(HABITAT_PYTHON), "-u", str(entry), "--worker", str(job_file)], cwd=ROOT,
                           env=worker_env(gpu), stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(max_workers=len(plans)) as pool:
        for _ in pool.map(launch, enumerate(plans)):
            pass


def run_scan(target):
    order = freeze_order()
    while True:
        selected, pending = {}, []
        for gpu, dataset in enumerate(DATASETS):
            failures, successes, missing = [], [], []
            for row in order[dataset]:
                path = record_path(row)
                if not path.is_file():
                    missing.append(row)
                    if len(missing) >= max(8, min(32, 2 * (target - len(failures)))):
                        break
                    continue
                record = json.loads(path.read_text())
                if record["failure_class"] is None:
                    successes.append(row)
                else:
                    failures.append(row)
                if len(failures) == target:
                    break
            if len(failures) != target or missing:
                pending.extend((gpu, part) for part in jobs_for(missing))
            selected[dataset] = dict(failures=failures, successes=successes)
        if not pending:
            if any(len(group["failures"]) != target for group in selected.values()):
                raise ValueError("Exhausted frozen training order")
            atomic_json(SCAN / f"cohort_{target}.json", selected)
            return selected
        dispatch(pending, entry=Path(__file__).resolve(), section="scan")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker")
    parser.add_argument("--failures", type=int, default=10)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        verify_frozen()
        run_scan(args.failures)
