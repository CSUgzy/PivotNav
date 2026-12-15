#!/usr/bin/env python3
"""Strictly reload a selected Stage 1 snapshot and measure its GDN drift."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qwen_vl.data.sft_index import load_index
from qwen_vl.eval.habitat_r2r import atomic_json
from qwen_vl.runtime import load_checkpoint
from qwen_vl.training.trainer import collect_norms, drift_alerts, summarize_norms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    calibration = json.loads((args.checkpoint / "calibration.json").read_text())
    run = json.loads((args.checkpoint / "sft_run.json").read_text())["args"]
    _, episodes = load_index(Path(run["index"]))
    model, serializer = load_checkpoint(args.checkpoint, run["base_model"], device=args.device)
    selected = [episodes[uid] for uid in calibration["episodes"]]
    encoding = dict(vision_batch=run["vision_batch"], frame_workers=run["frame_workers"])
    samples = collect_norms(model, serializer, Path(run["data_root"]), selected,
                            run["calibration_steps"], encoding, run["drift_batch"])
    distribution = summarize_norms(samples, calibration["floors"])
    atomic_json(args.out, dict(strict_load=True, checkpoint=str(args.checkpoint), distribution=distribution,
                               alerts=drift_alerts(distribution, args.out)))


if __name__ == "__main__":
    main()
