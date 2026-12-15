#!/usr/bin/env python3
"""Freeze the scene- and length-stratified Step 1 training sample on CPU."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from stage0 import INDEX, JOINT, load, sha256, freeze, BUCKETS, SEED

OUT = JOINT.parent / "step1_preflight"
COUNT = 4096


def apportion(available, n):
    total = sum(available.values())
    allocation = {key: count * n // total for key, count in available.items()}
    remainders = sorted(available, key=lambda key: (-(available[key] * n % total), key))
    for key in remainders[:n - sum(allocation.values())]:
        allocation[key] += 1
    return allocation


def order_key(uid):
    return hashlib.sha256(f"{SEED}:step1:{uid}".encode()).digest()


def main():
    run = load(JOINT / "run.json")
    index_hash = sha256(INDEX)
    if index_hash != run["index_sha256"]:
        raise ValueError("Step 1 requires the original Stage 1 index")
    train, dev = set(run["train"]), set(run["dev"])
    if len(train) != len(run["train"]) or train & dev:
        raise ValueError("The original Stage 1 train/dev IDs are inconsistent")
    index = load(INDEX)
    strata = defaultdict(list)
    train_ep = {}
    for ep in index["episodes"]:
        uid = f'{ep["dataset"]}:{ep["split"]}:{ep["episode_id"]}'
        if uid in train:
            steps = len(ep["actions"])
            key = (ep["dataset"], ep["scene"], BUCKETS[min(4, steps // 50)])
            strata[key].append(uid)
            train_ep[uid] = ep
    if train_ep.keys() != train or {k[1] for k in strata} & set(index["split"]["dev_scenes"]):
        raise ValueError("Step 1 source coverage or scene separation failed")
    dataset_counts = Counter(uid.split(":")[0] for uid in train)
    dataset_targets = apportion(dataset_counts, COUNT)
    scene_budget = {}
    for ds, n in dataset_targets.items():
        available = Counter()
        for (dataset, scene, _), values in strata.items():
            if dataset == ds:
                available[scene] += len(values)
        scene_budget.update({(ds, scene): n for scene, n in apportion(available, n).items()})
    chosen, coverage = [], []
    for (ds, scene), n in sorted(scene_budget.items()):
        available = {k: len(v) for k, v in strata.items() if k[:2] == (ds, scene)}
        for key, quota in sorted(apportion(available, n).items()):
            picked = sorted(strata[key], key=order_key)[:quota]
            chosen.extend(picked)
            coverage.append(dict(dataset=ds, scene=scene, length_bucket=key[2],
                                 population=available[key], selected=quota))
    chosen.sort()
    if len(set(chosen)) != COUNT or Counter(uid.split(":")[0] for uid in chosen) != dataset_targets:
        raise ValueError("Step 1 sample does not meet the quotas")
    order = chosen.copy()
    random.Random(SEED).shuffle(order)
    longest = max((ep for ep in train_ep.values() if ep["dataset"] == "rxr"),
                  key=lambda ep: (len(ep["actions"]), ep["logical_token_reservation"]))
    OUT.mkdir(parents=True, exist_ok=True)
    list_path = OUT / "train_4096.json"
    freeze(list_path, chosen)
    permutation_hash = hashlib.sha256(json.dumps(order, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = dict(seed=SEED, count=COUNT, stage1_dataset_counts=dict(dataset_counts),
                    step1_dataset_counts=dataset_targets, strata=coverage,
                    method="Largest remainder by dataset, scene, and GT action length; SHA-256 order within stratum",
                    length_definition="Physical expert action count with RxR 30-degree turns expanded and STOP included",
                    index_sha256=index_hash, official_source_sha256=index["sources"],
                    stage1_run_sha256=sha256(JOINT / "run.json"),
                    fixed_calibration_sha256=run["calibration_sha256"],
                    train_list_sha256=sha256(list_path), epoch_0_permutation_sha256=permutation_hash,
                    batch_size=8, updates_per_epoch=COUNT // 8,
                    longest_rxr=dict(uid=f'rxr:train:{longest["episode_id"]}', steps=len(longest["actions"]),
                                     logical_token_reservation=longest["logical_token_reservation"]))
    freeze(OUT / "manifest.json", manifest)
    print(dataset_targets, manifest["train_list_sha256"], manifest["longest_rxr"])


if __name__ == "__main__":
    main()
