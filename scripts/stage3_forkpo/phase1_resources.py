"""Sample device-wide and per-process GPU occupancy during Phase 1."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from threading import Event, Thread

from phase1_inputs import CONFIG


def field_rows(kind, fields):
    data = subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}=" + ",".join(fields), "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    return [dict(zip(fields, map(str.strip, line.split(",")), strict=True)) for line in data.splitlines() if line]


def sample():
    devices = field_rows("gpu", ("index", "uuid", "memory.total", "memory.used", "utilization.gpu"))
    processes = field_rows("compute-apps", ("gpu_uuid", "pid", "process_name", "used_memory"))
    gpus = []
    for gpu in devices:
        index = int(gpu["index"])
        if index not in CONFIG["gpus"]:
            continue
        occupancy = int(gpu["memory.used"])
        capacity = int(gpu["memory.total"])
        gpus.append(dict(index=index, uuid=gpu["uuid"], capacity_mib=capacity, used_mib=occupancy,
                         utilization=int(gpu["utilization.gpu"]), usage_fraction=occupancy / capacity,
                         breached=(occupancy >= CONFIG["gate2_device_gib_lt"] * 1024 or
                                   occupancy / capacity >= CONFIG["gate2_device_fraction_lt"]),
                         processes=[proc for proc in processes if proc["gpu_uuid"] == gpu["uuid"]]))
    if len(gpus) != len(CONFIG["gpus"]):
        raise RuntimeError("NVML did not report both H200 devices")
    return dict(timestamp=datetime.now(timezone.utc).isoformat(), gpus=gpus)


@contextmanager
def monitor(path, label):
    stop = Event()
    errors = []
    peak = {}
    path.parent.mkdir(parents=True, exist_ok=True)

    def poll():
        with path.open("a", buffering=1) as log:
            while not stop.is_set():
                try:
                    row = sample()
                    row["stage"] = label
                    log.write(json.dumps(row) + "\n")
                    for gpu in row["gpus"]:
                        index = gpu["index"]
                        if index not in peak or gpu["used_mib"] > peak[index]["used_mib"]:
                            peak[index] = gpu
                        if gpu["breached"]:
                            errors.append(f"GPU {index} device peak {gpu['used_mib']} MiB")
                    if errors:
                        stop.set()
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    errors.append(str(exc))
                    stop.set()
                stop.wait(.5)

    initial = sample()
    if any(gpu["breached"] for gpu in initial["gpus"]):
        raise RuntimeError(f"Device memory above threshold at start: {initial}")
    thread = Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield dict(stop=stop, errors=errors, peak=peak)
    finally:
        stop.set()
        thread.join()
    if errors:
        raise RuntimeError(f"Gate 2 device guard: {errors[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    with monitor(args.out, args.label) as live:
        while Path(f"/proc/{args.pid}").is_dir() and not live["stop"].wait(.5):
            pass
