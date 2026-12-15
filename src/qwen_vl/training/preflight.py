"""Probe the CUDA devices available to a Stage 1 launcher."""

import csv
import json
import math
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

DEFAULT_MIN_FREE_GIB = 100.0
SLOW_RATIO = 1.35
MIN_BANDWIDTH_GBPS = 8.0
LOW_POWER_LIMIT_RATIO = 0.8
PROBE_TIMEOUT = 60
COMPUTE_METRICS = ("gemm_ms", "fa2_ms")
BANDWIDTH_METRICS = ("h2d_gbps", "d2h_gbps")
SMI_FIELDS = (
    "uuid", "name", "memory.free", "ecc.errors.uncorrected.volatile.total",
    "power.limit", "power.default_limit", "clocks_throttle_reasons.sw_power_cap",
    "clocks_throttle_reasons.hw_slowdown", "clocks_throttle_reasons.hw_thermal_slowdown",
)


def triton_cache_dir(gpus, override=None):
    """Share training caches across launches with the same CUDA toolchain."""
    if override is not None:
        return override
    import torch
    import triton

    architectures = sorted({torch.cuda.get_device_capability(int(gpu)) for gpu in gpus})
    arch = "_".join(f"sm{major}{minor}" for major, minor in architectures)
    cache = (Path("/dfs/data/GZY/.triton_cache") / arch / f"torch-{torch.__version__}"
             / f"triton-{triton.__version__}" / f"cuda-{torch.version.cuda}")
    cache.mkdir(parents=True, exist_ok=True)
    return str(cache)


def minimum_free_gib(value):
    limit = float(value)
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("--gpu-min-free-gib must be finite and nonnegative")
    return limit


def _run(command, timeout, *, env=None):
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except BaseException:
        process.kill()
        process.stdout.close()
        process.stderr.close()
        # A process stuck in a driver call may take time to respond to SIGKILL.
        try:
            process.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            pass
        raise
    if process.returncode != 0:
        message = stderr.strip() or stdout.strip() or f"exit status {process.returncode}"
        raise RuntimeError(message.splitlines()[-1])
    return stdout


def _cuda_command(*args):
    return [sys.executable, str(Path(__file__).resolve()), *args]


def _visible_uuids():
    return json.loads(_run(_cuda_command("enumerate"), 10))


def _enumerate_cuda():
    from cuda.bindings import driver

    def checked(result, operation):
        code, *values = result
        if code != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"{operation} failed: {code.name}")
        return values

    result = driver.cuInit(0)
    if result[0] == driver.CUresult.CUDA_ERROR_NO_DEVICE:
        return []
    checked(result, "cuInit")
    count, = checked(driver.cuDeviceGetCount(), "cuDeviceGetCount")
    uuids = []
    for index in range(count):
        device, = checked(driver.cuDeviceGet(index), "cuDeviceGet")
        raw, = checked(driver.cuDeviceGetUuid_v2(device), "cuDeviceGetUuid_v2")
        uuids.append(f"GPU-{UUID(bytes=raw.bytes)}")
    return uuids


def _hardware(smi, uuid):
    stdout = _run([smi, "-i", uuid, f"--query-gpu={','.join(SMI_FIELDS)}",
                   "--format=csv,noheader,nounits"], 5)
    row, = csv.reader(stdout.splitlines(), skipinitialspace=True)
    actual, name, memory, ecc, power, default_power, sw_cap, slowdown, thermal = row
    if actual.lower() != uuid.lower():
        raise RuntimeError(f"nvidia-smi returned {actual} for {uuid}")

    def number(value):
        if value in ("N/A", "[N/A]", "[Not Supported]"):
            return None
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None

    free_mib = number(memory)
    return dict(name=name, free_gib=None if free_mib is None else free_mib / 1024,
                ecc_uncorrected=number(ecc), power_limit_w=number(power),
                default_power_limit_w=number(default_power), sw_power_cap=sw_cap,
                hw_slowdown=slowdown, hw_thermal_slowdown=thermal)


def _probe_gpu(uuid, deterministic):
    env = os.environ | {"CUDA_VISIBLE_DEVICES": uuid}
    env.setdefault("OMP_NUM_THREADS", "2")
    started = time.monotonic()
    try:
        metrics = json.loads(_run(_cuda_command("benchmark", uuid, str(int(deterministic))),
                                  PROBE_TIMEOUT, env=env))
        for key in (*COMPUTE_METRICS, *BANDWIDTH_METRICS):
            if not math.isfinite(metrics[key]) or metrics[key] <= 0:
                raise ValueError(f"Invalid {key}: {metrics[key]}")
    except subprocess.TimeoutExpired:
        metrics = dict(error=f"GPU probe timed out after {PROBE_TIMEOUT} seconds", timed_out=True)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        metrics = {"error": str(exc)}
    return metrics | {"elapsed_seconds": time.monotonic() - started}


def _benchmark(uuid, deterministic):
    import torch
    from flash_attn import flash_attn_varlen_func

    torch.cuda.set_device(0)
    actual = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    if actual.lower() != uuid.lower():
        raise RuntimeError(f"CUDA exposed {actual} instead of {uuid}")
    device = torch.device("cuda:0")
    workspace = torch.empty(512 * 2**20, dtype=torch.uint8, device=device)
    workspace.fill_(1)
    torch.cuda.synchronize()
    del workspace

    def latency(operation, repeats, rounds, duration=0.0):
        for _ in range(3):
            operation()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        samples = []
        started = time.monotonic()
        while len(samples) < rounds or time.monotonic() - started < duration:
            start.record()
            for _ in range(repeats):
                operation()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / repeats)
        return statistics.median(samples)

    dtype = torch.bfloat16
    left = torch.randn((2048, 2560), device=device, dtype=dtype)
    right = torch.randn((2560, 9216), device=device, dtype=dtype)
    output = torch.empty((2048, 9216), device=device, dtype=dtype)
    gemm_ms = latency(lambda: torch.mm(left, right, out=output), 16, 7, duration=0.5)

    length = 1024
    query = torch.randn((4 * length, 16, 256), device=device, dtype=dtype, requires_grad=True)
    key = torch.randn((4 * length, 4, 256), device=device, dtype=dtype, requires_grad=True)
    value = torch.randn_like(key, requires_grad=True)
    gradient = torch.randn_like(query)
    lengths = torch.arange(5, device=device, dtype=torch.int32) * length

    def attention():
        result = flash_attn_varlen_func(query, key, value, lengths, lengths, length, length,
                                       dropout_p=0.0, causal=True, deterministic=deterministic)
        result.backward(gradient)
        query.grad = key.grad = value.grad = None

    fa2_ms = latency(attention, 8, 7, duration=0.5)
    size = 32 * 2**20
    host = torch.zeros(size, dtype=torch.uint8, pin_memory=True)
    gpu = torch.empty(size, dtype=torch.uint8, device=device)
    h2d_ms = latency(lambda: gpu.copy_(host, non_blocking=True), 4, 5)
    d2h_ms = latency(lambda: host.copy_(gpu, non_blocking=True), 4, 5)
    return dict(gemm_ms=gemm_ms, fa2_ms=fa2_ms, h2d_gbps=size / (h2d_ms * 1e6),
                d2h_gbps=size / (d2h_ms * 1e6))


def _inspect_card(smi, index, uuid, min_free_gib, deterministic):
    card = dict(logical_index=index, uuid=uuid, reasons=[], warnings=[])
    try:
        card.update(_hardware(smi, uuid))
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        card["reasons"].append(f"nvidia-smi: {exc}")
        return card
    free = card["free_gib"]
    if free is None:
        card["reasons"].append("Free VRAM unavailable")
    elif free < min_free_gib:
        card["reasons"].append(f"Free VRAM {free:.1f} GiB is below {min_free_gib:g} GiB")
    if (card["ecc_uncorrected"] or 0) > 0:
        card["reasons"].append(f"Uncorrected ECC errors: {card['ecc_uncorrected']:g}")
    for field, message in (("hw_slowdown", "Hardware slowdown is active"),
                           ("hw_thermal_slowdown", "Hardware thermal slowdown is active")):
        if card.get(field) == "Active":
            card["warnings"].append(message)
    power, default = card.get("power_limit_w"), card.get("default_power_limit_w")
    if power is not None and default and power < LOW_POWER_LIMIT_RATIO * default:
        card["warnings"].append(f"Power limit {power:g} W is below {LOW_POWER_LIMIT_RATIO:.0%} of default ({default:g} W)")
    if not card["reasons"]:
        card["benchmark"] = _probe_gpu(uuid, deterministic)
    return card


def _recheck(cards, deterministic):
    groups = {}
    for card in cards:
        if card["reasons"]:
            continue
        benchmark = card["benchmark"]
        # Retry after the parallel probes finish to avoid concurrent cold imports from DFS.
        if benchmark.get("timed_out"):
            card["benchmark_timeout"] = benchmark
            benchmark = card["benchmark"] = _probe_gpu(card["uuid"], deterministic)
            if "error" not in benchmark:
                card["warnings"].append("GPU probe passed a serial retry after the initial timeout")
        if "error" in benchmark:
            prefix = "Retry after initial timeout: " if "benchmark_timeout" in card else ""
            card["reasons"].append(prefix + benchmark["error"])
            continue
        groups.setdefault(card["name"], []).append(card)

    def retest(card):
        if "retest" not in card:
            card["retest"] = _probe_gpu(card["uuid"], deterministic)
            if "error" in card["retest"]:
                card["reasons"].append(f"Retest: {card['retest']['error']}")
        return card["retest"]

    for group in groups.values():
        fastest = {metric: sorted(group, key=lambda card: card["benchmark"][metric])
                   for metric in COMPUTE_METRICS}
        reference = {} if len(group) < 2 else {
            metric: statistics.median(card["benchmark"][metric] for card in peers[:len(group) // 2])
            for metric, peers in fastest.items()
        }
        for card in group:
            card["reference_ms"] = reference
            initial = card["benchmark"]
            slow = [metric for metric, value in reference.items() if initial[metric] > SLOW_RATIO * value]
            low_bandwidth = [metric for metric in BANDWIDTH_METRICS if initial[metric] < MIN_BANDWIDTH_GBPS]
            if not (slow or low_bandwidth):
                continue
            measured = retest(card)
            if "error" in measured:
                continue
            for metric in low_bandwidth:
                if measured[metric] < MIN_BANDWIDTH_GBPS:
                    card["reasons"].append(f"{metric} still below {MIN_BANDWIDTH_GBPS:g} GB/s on retest")
            comparison = card.setdefault("retest_comparison", {})
            for metric in slow:
                comparison[metric] = None
                baseline_limit = SLOW_RATIO * reference[metric]
                for control in fastest[metric]:
                    if control["benchmark"][metric] > baseline_limit:
                        break
                    if control["reasons"] or "error" in retest(control):
                        continue
                    control_time = control["retest"][metric]
                    if control_time > baseline_limit:
                        warning = f"{metric} control retest {control_time / reference[metric]:.2f}x slower than the initial baseline"
                        if warning not in control["warnings"]:
                            control["warnings"].append(warning)
                        continue
                    ratio = measured[metric] / control_time
                    comparison[metric] = dict(uuid=control["uuid"], ratio=ratio)
                    if ratio > SLOW_RATIO:
                        card["reasons"].append(f"{metric} {ratio:.2f}x slower than {control['uuid']} on retest")
                    break
                if comparison[metric] is None:
                    card["warnings"].append(f"{metric} retest could not find a stable reference GPU")


def inspect_gpus(min_free_gib=DEFAULT_MIN_FREE_GIB, *, deterministic=True):
    started = time.monotonic()
    report = dict(host=socket.gethostname(), timestamp=datetime.now(timezone.utc).isoformat(),
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  cuda_device_order=os.environ.get("CUDA_DEVICE_ORDER"), gpus=[], healthy_uuids=[],
                  min_free_gib=min_free_gib, slow_ratio=SLOW_RATIO, min_bandwidth_gbps=MIN_BANDWIDTH_GBPS)
    try:
        uuids = _visible_uuids()
        smi = shutil.which("nvidia-smi")
        if uuids and not smi:
            raise RuntimeError("nvidia-smi is required for GPU health checks")
        if uuids:
            with ThreadPoolExecutor(max_workers=len(uuids)) as pool:
                checks = [pool.submit(_inspect_card, smi, index, uuid, min_free_gib, deterministic)
                          for index, uuid in enumerate(uuids)]
                report["gpus"] = [check.result() for check in checks]
            _recheck(report["gpus"], deterministic)
        for card in report["gpus"]:
            card["healthy"] = not card["reasons"]
            if card["healthy"]:
                report["healthy_uuids"].append(card["uuid"])
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        report["error"] = str(exc)
    report["elapsed_seconds"] = time.monotonic() - started
    return report


def select_gpus(report, accumulate, *, requested=None, policy="balanced", min_gpus=None, max_gpus=None):
    if "error" in report:
        raise ValueError(f"GPU preflight failed: {report['error']}")

    def compute_time(card):
        measured = card.get("retest", card["benchmark"])
        return sum(measured[metric] for metric in COMPUTE_METRICS)

    healthy = sorted((card for card in report["gpus"] if card["healthy"]),
                     key=compute_time)
    limit = min(len(healthy), accumulate, max_gpus if max_gpus is not None else accumulate)
    if requested is not None:
        if requested > limit:
            raise ValueError(f"Requested {requested} GPUs, with {len(healthy)} healthy and global batch {accumulate}")
        count = requested
    else:
        minimum = min(2, accumulate) if min_gpus is None else min_gpus
        if limit < minimum:
            raise ValueError(f"Need at least {minimum} GPUs, with {len(healthy)} healthy and an effective limit of {limit}")
        count = limit
        if policy == "balanced":
            efficient = range(min(limit, accumulate // 2), minimum - 1, -1)
            fallback = efficient[0] if efficient else minimum
            count = next((n for n in efficient if accumulate % n == 0), fallback)
    return [card["uuid"] for card in healthy[:count]]


def describe_gpu(card):
    measured = card.get("benchmark", {})
    keys = (*COMPUTE_METRICS, *BANDWIDTH_METRICS)
    metrics = " ".join(f"{key}={measured[key]:.2f}" for key in keys if key in measured) or "benchmark unavailable"
    free = card.get("free_gib")
    memory = f"{free:.1f} GiB free" if free is not None else "VRAM unknown"
    status = "healthy" if card["healthy"] else ", ".join(card["reasons"])
    relative = "" if card.get("reference_ms") != {} else "  relative performance unverified"
    retest = card.get("retest", {})
    retest_metrics = " ".join(f"{key}={retest[key]:.2f}" for key in keys if key in retest)
    if retest_metrics:
        metrics += f"  retest {retest_metrics}"
    warnings = card.get("warnings", ())
    warning_text = "  warnings: " + ", ".join(warnings) if warnings else ""
    return f"{card['logical_index']:>2}  {card['uuid']}  {card.get('name', '')}  {memory}  {metrics}  {status}{relative}{warning_text}"


if __name__ == "__main__":
    # The launcher runs these two operations in fresh interpreters with their own CUDA visibility.
    if sys.argv[1:] == ["enumerate"]:
        print(json.dumps(_enumerate_cuda()))
    elif len(sys.argv) == 4 and sys.argv[1] == "benchmark":
        print(json.dumps(_benchmark(sys.argv[2], sys.argv[3] == "1"), allow_nan=False))
    else:
        sys.exit("Use scripts/check_gpu_health.py to run GPU preflight")
