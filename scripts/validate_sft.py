#!/usr/bin/env python3
"""Measure training-versus-streaming teacher-forcing agreement."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen_vl.data.sft_index import load_index
from qwen_vl.eval.habitat_r2r import atomic_json
from qwen_vl.runtime import load_checkpoint
from qwen_vl.training.validation import compare_to_stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="The navigation contract and calibrated thresholds are read here")
    parser.add_argument("--base-model", type=Path, default=ROOT / "checkpoints/Qwen3.5-4B")
    parser.add_argument("--index", type=Path, default=ROOT / "results/sft/episodes_v2.json")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--case", nargs=3, action="append", default=[],
                        metavar=("EPISODE_UID", "STEPS", "BACKEND"))
    parser.add_argument("--case-file", type=Path, help="JSON array of [episode UID, steps, backend]")
    parser.add_argument("--diagnostics", action="store_true", help="Compare against per-segment scoring")
    parser.add_argument("--input-check", action="store_true", help="Check cached positions and batched ViT")
    parser.add_argument("--future-check", action="store_true",
                        help="Replace the final RGB on cases with 2 to 32 steps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, episodes = load_index(args.index)
    cases = []
    requested = args.case + (json.loads(args.case_file.read_text()) if args.case_file else [])
    if not requested:
        parser.error("Provide --case or --case-file")
    for uid, raw_steps, backend in requested:
        steps = int(raw_steps)
        if uid not in episodes or not 0 < steps <= len(episodes[uid]):
            parser.error(f"Invalid episode or sequence length for {uid}")
        if backend not in ("dense", "sparse") or (backend == "dense" and steps > 32):
            parser.error("Choose sparse for long episodes or dense for up to 32 steps")
        cases.append((episodes[uid], steps, backend))
    model, serializer = load_checkpoint(args.checkpoint, str(args.base_model))
    reports = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for episode, steps, backend in cases:
        reports.append(compare_to_stream(model, serializer, args.data_root, episode, steps, backend,
                                         future_check=args.future_check and 2 <= steps <= 32,
                                         diagnostics=args.diagnostics, input_check=args.input_check))
        atomic_json(args.output, reports)
        print(json.dumps(reports[-1], indent=2), flush=True)


if __name__ == "__main__":
    main()
