#!/usr/bin/env python3
"""Fit CPU-only step and action-history probes for the 3a labels."""

import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qwen_vl.eval.habitat_r2r import atomic_json, sha256

RESULTS = ROOT / "results/sft/step1_geometry"
SEED = 429
FAMILIES = {
    "waypoints": slice(0, 6), "bearing": slice(6, 12), "dtg": slice(12, 13),
    "progress": slice(13, 14), "travel": slice(14, 20), "blocked": slice(20, 26),
}


def history_features(actions):
    """The feature at step t only sees actions already executed at steps < t."""
    n = len(actions)
    step = np.arange(n, dtype=np.float32)
    step_features = np.stack((step / 100, np.log1p(step) / 5), axis=1)
    if n == 0:
        return step_features, step_features
    past = np.concatenate((np.zeros((1, 3), dtype=np.float32),
                           np.eye(4, dtype=np.float32)[actions[:-1], 1:]))
    if np.any(actions[:-1] == 0):
        raise ValueError("Episode contains a STOP before its final action")
    counts = np.cumsum(past, axis=0)
    yaw = (counts[:, 1] - counts[:, 2]) * (np.pi / 12)
    forward = past[:, 0]
    motion = np.cumsum(np.stack((-np.sin(yaw) * forward, -np.cos(yaw) * forward), axis=1), axis=0) * .25
    padded = np.pad(past, ((15, 0), (0, 0)))
    recent = np.lib.stride_tricks.sliding_window_view(padded, (16, 3)).reshape(n, 48)
    windows = []
    for width in (8, 32, 64):
        previous = np.pad(counts, ((width, 0), (0, 0)))[:n]
        windows.append((counts - previous) / width)
    causal = np.concatenate([step_features, recent, counts / 100,
                             counts / np.maximum(step[:, None], 1), motion / 10,
                             np.sin(yaw[:, None]), np.cos(yaw[:, None]), *windows], axis=1)
    return step_features, causal.astype(np.float32)


def load_problem(out):
    manifest = json.loads((out / "manifest.json").read_text())
    contract = json.loads((out / "contract.json").read_text())
    path = out / "labels.npz"
    if sha256(path) != manifest["labels_sha256"]:
        raise ValueError("Geometry archive does not match the label manifest")
    with np.load(path) as archive:
        arrays = {name: archive[name] for name in archive.files}
    count = len(arrays["actions"])
    groups = defaultdict(list)
    features = []
    cursor = 0
    for entry in manifest["episodes"]:
        start, end = entry["start"], entry["end"]
        if start != cursor or not start < end <= count:
            raise ValueError(f"Invalid frame offsets for {entry['uid']}")
        rows = np.arange(start, end)
        features.append(history_features(arrays["actions"][start:end]))
        partition, dataset = entry["partition"], entry["dataset"]
        groups[partition].append(rows)
        if partition == "dev":
            groups[f"dev/{dataset}"].append(rows)
            groups[f"dev/{dataset}/{entry['scene'].split('/')[-2]}"].append(rows)
            if end - start >= 200:
                groups[f"dev/{dataset}/200+"].append(rows)
        cursor = end
    if cursor != count:
        raise ValueError("Geometry archive has unassigned frames")
    groups = {key: np.concatenate(value) for key, value in groups.items()}

    y, valid = {}, {}
    y["waypoints"] = arrays["waypoint_xz_m"].reshape(count, 6)
    y["bearing"] = arrays["waypoint_sin_cos"].reshape(count, 6)
    y["dtg"] = arrays["dtg_normalized"][:, None]
    y["progress"] = arrays["reference_progress"][:, None]
    y["travel"] = arrays["travel_m"].reshape(count, 6) / contract["step_m"]
    y["blocked"] = arrays["blocked"].reshape(count, 6)
    valid["waypoints"] = np.repeat(arrays["waypoint_valid"], 2, axis=1)
    valid["bearing"] = np.repeat(arrays["bearing_valid"], 2, axis=1)
    valid["dtg"] = arrays["dtg_valid"][:, None]
    valid["progress"] = arrays["progress_valid"][:, None]
    valid["travel"] = arrays["travel_valid"].reshape(count, 6)
    valid["blocked"] = valid["travel"]
    mask = np.concatenate(list(valid.values()), axis=1)
    targets = np.where(mask, np.concatenate(list(y.values()), axis=1), 0).astype(np.float32)
    return ([np.concatenate(parts) for parts in zip(*features)], targets, mask, groups,
            manifest["dtg_scale_m"], contract, manifest["labels_sha256"])


def fit(features, targets, valid, train_indices, epochs, batch_size):
    torch.manual_seed(SEED)
    x, y, mask = map(torch.from_numpy, (features, targets, valid))
    indices = torch.from_numpy(train_indices)
    model = nn.Sequential(nn.Linear(x.shape[-1], 96), nn.GELU(), nn.Linear(96, 96),
                          nn.GELU(), nn.Linear(96, y.shape[-1]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    generator = torch.Generator().manual_seed(SEED)
    history = []
    for epoch in range(1, epochs + 1):
        losses = []
        for batch in indices[torch.randperm(len(indices), generator=generator)].split(batch_size):
            estimate = model(x[batch])
            truth, observed = y[batch], mask[batch]
            components = []
            for name, sl in FAMILIES.items():
                loss = (F.binary_cross_entropy_with_logits(estimate[:, sl], truth[:, sl], reduction="none")
                        if name == "blocked" else F.smooth_l1_loss(estimate[:, sl], truth[:, sl], reduction="none"))
                available = observed[:, sl]
                components.append((loss * available).sum() / available.sum().clamp_min(1))
            total = torch.stack(components).mean()
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            losses.append(total.item())
        history.append(float(np.mean(losses)))
        print(f"{features.shape[-1]} features, epoch {epoch}/{epochs}, loss={history[-1]:.5f}", flush=True)
    with torch.inference_mode():
        predictions = torch.cat([model(batch) for batch in x.split(batch_size * 2)]).numpy()
    return model, predictions, history


def mean(values, mask):
    filtered = values[mask]
    return dict(n=len(filtered), mean=float(filtered.mean()) if len(filtered) else None)


def average_precision(scores, labels):
    positives = int(labels.sum())
    if not positives:
        return None
    order = np.argsort(-scores, kind="stable")
    end = np.r_[np.flatnonzero(np.diff(scores[order])), len(scores) - 1]
    true_positive = np.cumsum(labels[order])[end]
    return float(np.dot(np.diff(np.r_[0, true_positive]), true_positive / (end + 1)) / positives)


def metrics(prediction, target, mask, scale, step_m, horizons):
    result = {"frames": len(target)}
    for name, sl in FAMILIES.items():
        a, b, valid = prediction[:, sl], target[:, sl], mask[:, sl]
        if name == "waypoints":
            distances = np.linalg.norm((a - b).reshape(-1, 3, 2), axis=-1)
            result["waypoints_error_m"] = {
                str(h): mean(distances[:, i], valid[:, 2 * i]) for i, h in enumerate(horizons)}
        elif name == "bearing":
            pred = np.arctan2(a[:, ::2], a[:, 1::2])
            truth = np.arctan2(b[:, ::2], b[:, 1::2])
            error_deg = np.abs(np.rad2deg((pred - truth + np.pi) % (2 * np.pi) - np.pi))
            result["bearing_error_deg"] = {
                str(h): mean(error_deg[:, i], valid[:, 2 * i]) for i, h in enumerate(horizons)}
        elif name == "dtg":
            meters, truth_meters = np.maximum(a, 0) * scale, b * scale
            result["dtg_mae_m"] = mean(np.abs(meters - truth_meters), valid)
            near = valid & (np.abs(truth_meters - 3.0) <= 1.0)
            result["dtg_misclassification_3m"] = mean((meters < 3) != (truth_meters < 3), valid)
            result["dtg_misclassification_3m_near"] = mean((meters < 3) != (truth_meters < 3), near)
        elif name == "progress":
            result["progress_mae"] = mean(np.abs(np.clip(a, 0, 1) - b), valid)
        elif name == "travel":
            errors = np.abs(np.clip(a, 0, 1) - b) * step_m
            result["traversability_mae_m"] = [mean(errors[:, i], valid[:, i]) for i in range(6)]
        else:
            result["blocked"] = []
            for i in range(6):
                label, pred, finite = b[:, i] > 0, a[:, i] >= 0, valid[:, i]
                result["blocked"].append(dict(recall=mean(pred, finite & label),
                                              false_positive_rate=mean(pred, finite & ~label),
                                              average_precision=average_precision(a[finite, i], label[finite]),
                                              prevalence=mean(label, finite)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=RESULTS)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if min(args.threads, args.epochs, args.batch_size) < 1:
        parser.error("Expected positive thread, epoch and batch counts")
    torch.set_num_threads(args.threads)
    with (args.labels / ".shortcut.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        features, targets, valid, groups, scale, contract, digest = load_problem(args.labels)
        report = dict(seed=SEED, epochs=args.epochs, batch_size=args.batch_size,
                      label_sha256=digest, dtg_scale_m=scale,
                      travel_order=[f"{mode}/{direction}" for mode in contract["modes"]
                                    for direction in contract["direction_order"]], probes={})
        weights = {}
        for name, x in zip(("steps_only", "past_actions_and_steps"), features):
            model, pred, losses = fit(x, targets, valid, groups["train"], args.epochs, args.batch_size)
            weights[name] = {"input_features": x.shape[1], "state": model.state_dict()}
            report["probes"][name] = dict(
                train_loss=losses,
                dev={key: metrics(pred[idx], targets[idx], valid[idx], scale, contract["step_m"], contract["horizons"])
                     for key, idx in groups.items() if key.startswith("dev")})
        temporary = args.labels / "shortcut_weights.pt.tmp"
        torch.save(weights, temporary)
        temporary.replace(args.labels / "shortcut_weights.pt")
        atomic_json(args.labels / "shortcut_report.json", report)
        print(json.dumps({k: v["dev"]["dev"] for k, v in report["probes"].items()}), flush=True)


if __name__ == "__main__":
    main()
