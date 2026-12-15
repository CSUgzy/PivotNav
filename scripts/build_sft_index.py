#!/usr/bin/env python3
"""Audit official SFT episodes and write a portable training/development manifest."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoProcessor
from qwen_vl.data.episode_serializer import EpisodeSerializer
from qwen_vl.data.sft_index import DATASETS, build_index, save_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/sft/episodes_v2.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train/sft.json")
    parser.add_argument("--base-model", type=Path, default=ROOT / "checkpoints/Qwen3.5-4B")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seed", type=int, default=429)
    parser.add_argument("--dev-scenes", type=int, default=4)
    parser.add_argument("--audit-samples", type=int, default=8)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.audit_samples < 0 or args.workers < 1 or len(set(args.datasets)) != len(args.datasets):
        parser.error("Require unique datasets, --workers > 0 and --audit-samples >= 0")
    serializer = EpisodeSerializer(AutoProcessor.from_pretrained(args.base_model),
                                   json.loads(args.config.read_text()))
    manifest = build_index(args.data_root, args.datasets, args.seed, args.dev_scenes, serializer,
                           ROOT / "configs/eval", args.audit_samples, args.workers)
    save_index(args.output, manifest)
    print(json.dumps({
        "output": str(args.output),
        "valid": Counter(row["dataset"] for row in manifest["episodes"]),
        "version": manifest["version"],
        "anomalies": Counter(row["dataset"] for row in manifest["anomalies"]),
        "train": len(manifest["split"]["train"]),
        "dev": len(manifest["split"]["dev"]),
        "decoded_samples": manifest["decoded_samples"],
    }, indent=2))


if __name__ == "__main__":
    main()
