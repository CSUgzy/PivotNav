#!/usr/bin/env python3
"""Score the saved E3a head and the action-history probe on identical dev frames."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from probe_3a_action_history import load_problem, metrics
from qwen_vl.data.sft_index import load_index
from qwen_vl.eval.habitat_r2r import atomic_json, sha256
from qwen_vl.runtime import load_checkpoint
from qwen_vl.training.forward import encode_episode, supervised_forward
from qwen_vl.training.geometry import GeometryTask, MAX_REFERENCE_ERROR_M

SFT = ROOT / "results/sft"
SNAPSHOT = SFT / "step1_followup/training/E3a/snapshots/step_000512"


def load_panel(args):
    manifest = json.loads((args.labels / "manifest.json").read_text())
    entries = sorted((entry for entry in manifest["episodes"] if entry["partition"] == "dev"),
                     key=lambda entry: entry["uid"])
    panel = json.loads((SFT / "stage0/panel.json").read_text())
    expected = {f"{dataset}:train:{row['episode_id']}" for dataset, part in panel["datasets"].items()
                for row in part["episodes"]}
    if len(entries) != 400 or {entry["uid"] for entry in entries} != expected:
        raise ValueError("Geometry labels differ from the frozen dev panel")
    shuffled = set()
    for dataset in ("r2r", "rxr"):
        scenes = sorted({entry["scene"] for entry in entries if entry["dataset"] == dataset})
        for scene in scenes:
            cohort = [e["uid"] for e in entries if e["scene"] == scene and e["dataset"] == dataset]
            ordered = sorted(cohort, key=lambda uid: hashlib.sha256(f"429:{uid}".encode()).digest())
            if len(ordered) < 4:
                raise ValueError(f"Insufficient shuffle controls in {scene}")
            shuffled.update(ordered[:4])
    return manifest, entries, shuffled


def infer(args, manifest, entries, shuffled):
    run = json.loads((args.snapshot / "checkpoint/sft_run.json").read_text())
    if run["step"] != 512 or run["geometry"]["labels_sha256"] != manifest["labels_sha256"]:
        raise ValueError("E3a checkpoint and label archive differ")
    if sha256(args.labels / "labels.npz") != manifest["labels_sha256"]:
        raise ValueError("Geometry label archive changed")
    _, episodes = load_index(args.index)
    train_uid = [entry["uid"] for entry in manifest["episodes"] if entry["partition"] == "train"]
    model, serializer = load_checkpoint(args.snapshot / "checkpoint", args.base_model, device=args.device)
    model.eval()
    geometry = GeometryTask(args.labels, train_uid, model.config.text_config.hidden_size,
                            run["geometry"]["layer"], run["args"].get("geometry_recipe", "original")).to(args.device).eval()
    saved = torch.load(args.snapshot / "training.pt", map_location="cpu", weights_only=False)
    geometry.load_state_dict(saved["geometry"])
    del saved
    rows = entries[args.shard_id::args.num_shards]
    with np.load(args.labels / "labels.npz") as labels, torch.inference_mode():
        actions = labels["actions"]
        for i, entry in enumerate(rows, 1):
            uid = entry["uid"]
            episode = episodes[uid]
            start, end = entry["start"], entry["end"]
            if not np.array_equal(actions[start:end], episode.actions):
                raise ValueError(f"Label action alignment differs for {uid}")
            destination = args.out / f"{uid.replace(':', '_')}.npz"
            if destination.exists():
                continue
            order = None
            if uid in shuffled:
                seed = int.from_bytes(hashlib.sha256(f"429:{uid}".encode()).digest()[:8], "big")
                rng = np.random.default_rng(seed)
                order = rng.permutation(len(episode)).tolist()
            predictions = {}
            for key, frame_order in (("original", None), ("shuffled", order)):
                if key == "shuffled" and order is None:
                    continue
                sequence = encode_episode(model, serializer, args.data_root, episode,
                                          frame_workers=args.frame_workers, frame_order=frame_order)
                readout = []
                supervised_forward(model, sequence, recompute=False, return_logits=False,
                                   observation_readout=(geometry.layer, readout))
                prediction = geometry.predict(readout[0]).cpu().numpy()
                prediction[:, :6] *= np.repeat(geometry.waypoint_scale, 2)
                predictions[key] = prediction
                del sequence, readout
            temporary = destination.with_name(f".{destination.name}.{args.shard_id}.tmp")
            with temporary.open("wb") as output:
                np.savez(output, **predictions)
            temporary.replace(destination)
            if i == 1 or i % 10 == 0 or i == len(rows):
                print(f"geometry shard {args.shard_id} {i}/{len(rows)} {uid}", flush=True)


def rgb_dependence(controls):
    values = {}
    for name, scores in controls.items():
        aps = [item["average_precision"] for item in scores["blocked"][:3]]
        values[name] = dict(dtg=scores["dtg_mae_m"]["mean"],
                            waypoint16=scores["waypoints_error_m"]["16"]["mean"],
                            blocked_ap=sum(aps) / 3 if None not in aps else None)
    result = {}
    for metric in values["geometry"]:
        scores = {name: row[metric] for name, row in values.items()}
        fraction = None
        if None not in scores.values():
            gain = scores["geometry"] - scores["shortcut"]
            if (gain if metric == "blocked_ap" else -gain) > 0:
                fraction = (scores["geometry"] - scores["shuffled"]) / gain
        result[metric] = dict(**scores, fraction_lost=fraction)
    return result


def fpr_at_recall(logits, labels, recall):
    positive = np.sort(logits[labels])[::-1]
    if not len(positive) or labels.all() or recall is None:
        return None
    if not recall:
        return 0.
    threshold = positive[min(len(positive), int(np.ceil(recall * len(positive) - 1e-10))) - 1]
    return float((logits[~labels] >= threshold).mean())


def report(args, entries, shuffled):
    features, targets, valid, groups, scale, contract, _ = load_problem(args.labels)
    with np.load(args.labels / "labels.npz") as arrays:
        aligned = np.isfinite(arrays["ref_position_error_m"]) & (
            arrays["ref_position_error_m"] <= MAX_REFERENCE_ERROR_M)
    valid &= aligned[:, None]
    for i, horizon in enumerate(contract["horizons"]):
        for offset in (0, 6):
            columns = slice(offset + 2 * i, offset + 2 * i + 2)
            valid[:-horizon, columns] &= aligned[horizon:, None]
            valid[-horizon:, columns] = False
    valid[:, 17:20] = False
    valid[:, 23:26] = False
    saved = torch.load(args.labels / "shortcut_weights.pt", map_location="cpu", weights_only=True)
    weights = saved["past_actions_and_steps"]
    probe = nn.Sequential(nn.Linear(weights["input_features"], 96), nn.GELU(), nn.Linear(96, 96),
                          nn.GELU(), nn.Linear(96, targets.shape[1])).eval()
    probe.load_state_dict(weights["state"])
    original = np.zeros_like(targets)
    shuffled_predictions = np.zeros_like(targets)
    active = np.r_[0:17, 20:23]
    shuffled_frames = []
    for entry in entries:
        uid = entry["uid"]
        frames = np.arange(entry["start"], entry["end"])
        with np.load((args.prediction_cache or args.out) / f"{uid.replace(':', '_')}.npz") as prediction:
            original[np.ix_(frames, active)] = prediction["original"]
            if uid in shuffled:
                shuffled_predictions[np.ix_(frames, active)] = prediction["shuffled"]
                shuffled_frames.extend(frames)
    indices = groups["dev"]
    shortcut = np.zeros_like(targets)
    with torch.inference_mode():
        shortcut[indices] = probe(torch.from_numpy(features[1][indices])).numpy()

    def score(prediction, idx):
        return metrics(prediction[idx], targets[idx], valid[idx], scale,
                       contract["step_m"], contract["horizons"])

    results = {name: dict(geometry=score(original, idx), shortcut=score(shortcut, idx))
               for name, idx in groups.items() if name.startswith("dev")}
    reference = json.loads(args.recall_reference.read_text())["results"] if args.recall_reference else results
    for name in ("dev", "dev/r2r", "dev/rxr"):
        for i, item in enumerate(results[name]["geometry"]["blocked"][:3]):
            idx = groups[name]
            active_idx = idx[valid[idx, 20 + i]]
            recall = reference[name]["geometry"]["blocked"][i]["recall"]["mean"]
            item.update(reference_recall=recall, fpr_at_reference_recall=fpr_at_recall(
                original[active_idx, 20 + i], targets[active_idx, 20 + i] > 0, recall))
    controls = dict(geometry=score(original, shuffled_frames), shortcut=score(shortcut, shuffled_frames),
                    shuffled=score(shuffled_predictions, shuffled_frames))
    geo, base = (results["dev"][key] for key in ("geometry", "shortcut"))
    dtg = "dtg_mae_m"
    near = "dtg_misclassification_3m_near"
    ap_gains = [g["average_precision"] - b["average_precision"]
                for g, b in zip(geo["blocked"][:3], base["blocked"][:3], strict=True)]
    horizon_gains = {h: 1 - geo["waypoints_error_m"][h]["mean"] / base["waypoints_error_m"][h]["mean"]
                     for h in ("8", "16")}
    rgb_gain = controls["shortcut"][dtg]["mean"] - controls["geometry"][dtg]["mean"]
    shuffle_gain = controls["shortcut"][dtg]["mean"] - controls["shuffled"][dtg]["mean"]
    checks = dict(dtg=geo[dtg]["mean"] <= .9 * base[dtg]["mean"],
                  both_datasets=all(results[f"dev/{ds}"]["geometry"][dtg]["mean"] <
                                    results[f"dev/{ds}"]["shortcut"][dtg]["mean"] for ds in ("r2r", "rxr")),
                  near=base[near]["mean"] - geo[near]["mean"] >= .05,
                  spatial=sum(g >= .03 for g in ap_gains) >= 2 or max(horizon_gains.values()) >= .10,
                  rgb_dependence=rgb_gain > 0 and shuffle_gain <= .5 * rgb_gain)
    summary = dict(complete=True, passed=all(checks.values()), checks=checks, results=results,
                   rgb_dependence=rgb_dependence(controls),
                   shuffle_control=controls, shuffle_uids=sorted(shuffled),
                   ap_gains=ap_gains, horizon_relative_gains=horizon_gains)
    atomic_json(args.out / "summary.json", summary)
    print(json.dumps(dict(passed=summary["passed"], checks=checks)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=SFT / "step1_geometry")
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--index", type=Path, default=SFT / "episodes_v2.json")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--base-model", default=str(ROOT / "checkpoints/Qwen3.5-4B"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--frame-workers", type=int, default=4)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--prediction-cache", type=Path, help="Read existing predictions without modifying the cache")
    parser.add_argument("--recall-reference", type=Path, help="Use each original E3a direction's blocked recall")
    args = parser.parse_args()
    if not 0 <= args.shard_id < args.num_shards or args.frame_workers < 0:
        parser.error("Invalid shard or frame-worker count")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest, entries, shuffled = load_panel(args)
    if args.prediction_cache and not args.merge_only:
        parser.error("--prediction-cache requires --merge-only")
    if args.prediction_cache:
        old = json.loads((args.prediction_cache / "summary.json").read_text())
        if old["shuffle_uids"] != sorted(shuffled):
            raise ValueError("Cached control panel differs")
    if not args.merge_only:
        infer(args, manifest, entries, shuffled)
    if args.merge_only or args.num_shards == 1:
        report(args, entries, shuffled)


if __name__ == "__main__":
    main()
