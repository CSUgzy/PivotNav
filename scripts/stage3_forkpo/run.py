"""Continue from the local Phase 0A process and run Phase 0B only on a pass."""

import argparse
import fcntl
import json
from pathlib import Path
import time

from common import OUT, verify_frozen
from design import METHODS, plans
from phase0a import stage as phase0a
from phase0b import stage as phase0b
from qwen_vl.eval.habitat_r2r import atomic_json
from scan import record_path


def alive(pid):
    path = Path(f"/proc/{pid}/cmdline")
    try:
        return b"/stage3_forkpo/phase0a.py" in path.read_bytes()
    except FileNotFoundError:
        return False


def estimate(summary):
    cohort = json.loads((OUT / "scan/cohort_10.json").read_text())
    unique = set()
    primary = 0
    prefix = 0
    for group in cohort.values():
        for row in group["failures"]:
            record = json.loads(record_path(row).read_text())
            selection = plans(record)
            keys = {tuple(key) for method in (*METHODS, "RGB-Diff-K", "Action-Transition-K")
                    for key in selection[method] if key[2] != 0 or key[4]}
            unique.update(keys)
            primary += sum(min(key[6], max(1, len(record["actions"]) - key[1])) for key in keys)
            prefix += max((key[1] for key in keys), default=0)
    budget = (primary + prefix) * 5
    throughput = summary["phase0b_projection"]["greedy_steps_per_second_model_only"]
    summary["phase0b_projection"].update(
        observed_phase0a_unique_branches=len(unique),
        projected_primary_and_prefix_steps_if_suffix_matches_main=budget,
        primary_and_prefix_model_hours=budget / throughput / 3600.,
        sample_paired_maximum_steps=20 * 2 * 3 * 500,
        note="Branch lengths are estimated from main trajectories. Includes the model-only lower bound and no scene loads.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-phase0a-pid", type=int)
    args = parser.parse_args()
    with (OUT / ".pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.after_phase0a_pid:
            while alive(args.after_phase0a_pid):
                time.sleep(5)
        path = OUT / "phase0a/summary.json"
        if not path.is_file():
            if args.after_phase0a_pid:
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_json(path, dict(status="pause", error="Phase 0A stopped before writing its gate",
                                       stage2_fingerprints=verify_frozen()))
                return
            phase0a()
        summary = json.loads(path.read_text())
        if summary["status"] == "go":
            atomic_json(path, estimate(summary))
            phase0b()


if __name__ == "__main__":
    main()
