"""Frozen inputs for local two-GPU ForkPO experiments."""

import hashlib
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/s3_forkpo"
INDEX = ROOT / "results/sft/episodes_v2.json"
PILOT = ROOT / "results/s2_dagger/paper_aligned_pilot/waypoint_sync/training/snapshots/step_000288/checkpoint"
MODEL = ROOT / "checkpoints/Qwen3.5-4B"
CONDA = Path("/dfs/data/GZY/miniconda3/envs")
MODEL_PYTHON = CONDA / "glancenav/bin/python"
HABITAT_PYTHON = CONDA / "glancenav-habitat/bin/python"
SEED = 429
MAX_STEPS = 500

sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party"), str(ROOT / "scripts")]


def worker_env(gpu):
    from evaluate import child_env

    env = child_env(gpu, 4)
    env.update(LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    return env


def rank(*parts):
    return int.from_bytes(hashlib.sha256(repr((SEED,) + parts).encode()).digest()[:8], "big") & (2**63 - 1)


def verify_frozen():
    from qwen_vl.eval.habitat_r2r import sha256

    fingerprints = {}
    for line in (OUT / "stage2_frozen.sha256").read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        actual = sha256(ROOT / relative)
        if actual != expected:
            raise ValueError(f"Frozen Stage 2 source changed: {relative}")
        fingerprints[relative] = actual
    return fingerprints
