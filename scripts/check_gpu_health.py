#!/usr/bin/env python3
"""Check the GPUs visible to GlanceNav without starting training."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen_vl.training.preflight import DEFAULT_MIN_FREE_GIB, describe_gpu, inspect_gpus, minimum_free_gib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-min-free-gib", type=minimum_free_gib, default=DEFAULT_MIN_FREE_GIB,
                        help="Minimum free VRAM per card in GiB (default: 100)")
    parser.add_argument("--json", action="store_true", help="Print a machine-readable report")
    args = parser.parse_args()
    report = inspect_gpus(args.gpu_min_free_gib)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        for card in report["gpus"]:
            print(describe_gpu(card))
        if report.get("error"):
            print(f"GPU preflight failed: {report['error']}", file=sys.stderr)
        print(f"Healthy GPU UUIDs: {','.join(report['healthy_uuids']) or '(none)'}")
        print(f"Elapsed: {report['elapsed_seconds']:.1f}s")
    if "error" in report:
        return 2
    return 0 if report["gpus"] and all(card["healthy"] for card in report["gpus"]) else 1


if __name__ == "__main__":
    sys.exit(main())
