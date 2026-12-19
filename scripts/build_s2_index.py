#!/usr/bin/env python3
"""Validate completed exact DAgger data and freeze a 2:1 mixed training index."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoProcessor
from qwen_vl.data.dagger_index import build_dagger_index
from qwen_vl.data.episode_serializer import EpisodeSerializer
from qwen_vl.eval.habitat_r2r import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s1-index", type=Path, default=ROOT / "results/sft/episodes_v2.json")
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, help="Even number of online episodes to index. Defaults to all valid episodes.")
    parser.add_argument("--corrections", type=Path, help="Use the audited complementary paper mix")
    parser.add_argument("--seed", type=int, default=429)
    parser.add_argument("--workers", type=int, default=1, help="Threads for episode/frame verification")
    parser.add_argument("--base-model", type=Path, default=ROOT / "checkpoints/Qwen3.5-4B")
    args = parser.parse_args()
    contract = json.loads((args.collection / "contract.json").read_text())
    checkpoint = Path(contract["checkpoint"])
    for file, key in (("model.safetensors", "weights_sha256"), ("navigation.json", "navigation_sha256"),
                      ("calibration.json", "calibration_sha256")):
        if sha256(checkpoint / file) != contract[key]:
            raise ValueError(f"Collection checkpoint artifact changed: {checkpoint / file}")
    navigation = json.loads((checkpoint / "navigation.json").read_text())
    serializer = EpisodeSerializer(AutoProcessor.from_pretrained(args.base_model, local_files_only=True),
                                   navigation["config"])
    audit = build_dagger_index(args.s1_index, args.collection, args.count, args.seed, args.out, serializer,
                               corrections=args.corrections, workers=args.workers)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
