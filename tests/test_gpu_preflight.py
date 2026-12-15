import builtins
import json
import os
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest

from qwen_vl.training import preflight


TRAIN_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/train_sft.py"


@pytest.fixture
def simulated_gpus(monkeypatch):
    def setup(uuids, *, compute=None, memory=None, bandwidth=None, ecc=None, telemetry=None):
        attempts = Counter()
        monkeypatch.setattr(preflight, "_visible_uuids", lambda: uuids)
        monkeypatch.setattr(preflight.shutil, "which", lambda _: "/test/nvidia-smi")
        monkeypatch.setattr(preflight, "_hardware", lambda _, uuid: dict(
            name="NVIDIA H200", free_gib=(memory or {}).get(uuid, 139.0),
            ecc_uncorrected=(ecc or {}).get(uuid, 0),
        ) | (telemetry or {}).get(uuid, {}))

        def probe(uuid, deterministic):
            attempt = min(1, attempts[uuid])
            attempts[uuid] += 1
            delay = (compute or {}).get(uuid, (1.0, 1.0))[attempt]
            bandwidth_gbps = (bandwidth or {}).get(uuid, (55.0, 55.0))[attempt]
            if isinstance(delay, str):
                return dict(error=delay, timed_out=delay == "timed out")
            return dict(gemm_ms=1.0, fa2_ms=delay, h2d_gbps=bandwidth_gbps, d2h_gbps=55.0)

        monkeypatch.setattr(preflight, "_probe_gpu", probe)
        return attempts

    return setup


def test_probe_respects_cuda_order_and_rechecks_only_suspects_and_control(monkeypatch, simulated_gpus):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,2,5,1,0")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    uuids = [f"GPU-{i}" for i in (6, 2, 5, 1, 0)]
    attempts = simulated_gpus(uuids, compute={"GPU-2": (3.2, 3.2), "GPU-5": (1.8, 1.0)},
                              memory={"GPU-1": 99.9}, ecc={"GPU-0": 1})
    report = preflight.inspect_gpus()
    assert report["cuda_visible_devices"] == "6,2,5,1,0"
    assert report["cuda_device_order"] == "PCI_BUS_ID"
    assert [card["uuid"] for card in report["gpus"]] == uuids
    assert report["healthy_uuids"] == ["GPU-6", "GPU-5"]
    assert attempts == {"GPU-6": 2, "GPU-2": 2, "GPU-5": 2}
    slow, recovered, low_vram, ecc = report["gpus"][1:]
    assert slow["retest_comparison"]["fa2_ms"] == {"uuid": "GPU-6", "ratio": 3.2}
    assert recovered["retest_comparison"]["fa2_ms"]["ratio"] == 1.0
    assert "Free VRAM" in low_vram["reasons"][0]
    assert "Uncorrected ECC" in ecc["reasons"][0]


def test_bandwidth_retest_and_failed_probe(simulated_gpus):
    attempts = simulated_gpus(["GPU-0", "GPU-1", "GPU-2"],
                              compute={"GPU-0": ("CUDA allocation failed", "CUDA allocation failed")},
                              bandwidth={"GPU-1": (4.0, 4.0), "GPU-2": (4.0, 55.0)})
    report = preflight.inspect_gpus()
    failed, slow, recovered = report["gpus"]
    assert failed["reasons"] == ["CUDA allocation failed"]
    assert slow["reasons"] == ["h2d_gbps still below 8 GB/s on retest"]
    assert recovered["healthy"]
    assert attempts == {"GPU-0": 1, "GPU-1": 2, "GPU-2": 2}


def test_timeout_retry_can_recover_before_selection(simulated_gpus):
    attempts = simulated_gpus(["GPU-0", "GPU-1"],
                              compute={"GPU-0": ("timed out", 1.0), "GPU-1": ("timed out", "timed out")})
    report = preflight.inspect_gpus()
    recovered, failed = report["gpus"]
    assert recovered["benchmark_timeout"]["timed_out"]
    assert recovered["benchmark"]["fa2_ms"] == 1.0
    assert recovered["healthy"]
    assert "serial retry" in preflight.describe_gpu(recovered)
    assert failed["reasons"] == ["Retry after initial timeout: timed out"]
    assert preflight.select_gpus(report, 8, min_gpus=1) == ["GPU-0"]
    assert attempts == {"GPU-0": 2, "GPU-1": 2}


@pytest.mark.parametrize("second_control, is_healthy", [(1.1, False), (2.7, True)])
def test_control_retest_must_pass_initial_baseline(simulated_gpus, second_control, is_healthy):
    simulated_gpus(["GPU-0", "GPU-1", "GPU-2"],
                   compute={"GPU-0": (1.0, 2.5), "GPU-1": (1.1, second_control), "GPU-2": (3.2, 3.2)})
    report = preflight.inspect_gpus()
    fastest, fallback, suspect = report["gpus"]
    assert "control retest" in fastest["warnings"][0]
    assert suspect["healthy"] == is_healthy
    comparison = suspect["retest_comparison"]["fa2_ms"]
    if is_healthy:
        assert comparison is None
        assert "stable reference GPU" in suspect["warnings"][0]
    else:
        assert comparison["uuid"] == fallback["uuid"]
        assert comparison["ratio"] == pytest.approx(3.2 / 1.1)


def test_power_and_hardware_warnings_even_when_gpus_run_at_same_speed(simulated_gpus):
    uuids = ["GPU-0", "GPU-1"]
    telemetry = dict(power_limit_w=300.0, default_power_limit_w=700.0, hw_slowdown="Active",
                     hw_thermal_slowdown="Active", sw_power_cap="Active")
    simulated_gpus(uuids, telemetry=dict.fromkeys(uuids, telemetry))
    report = preflight.inspect_gpus()
    assert report["healthy_uuids"] == uuids
    for card in report["gpus"]:
        assert card["warnings"] == ["Hardware slowdown is active", "Hardware thermal slowdown is active",
                                    "Power limit 300 W is below 80% of default (700 W)"]
        assert "below 80% of default" in preflight.describe_gpu(card)


def test_benchmark_child_has_only_one_uuid_and_times_out(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,0")

    def run(command, timeout, *, env):
        assert command[-3:] == ["benchmark", "GPU-7", "1"]
        assert timeout == 60
        assert env["CUDA_VISIBLE_DEVICES"] == "GPU-7"
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(preflight, "_run", run)
    result = preflight._probe_gpu("GPU-7", deterministic=True)
    assert result["timed_out"]
    assert "timed out after 60 seconds" in result["error"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7,0"


def test_selection_handles_fixed_minimum_and_partial_batch(simulated_gpus):
    simulated_gpus([f"GPU-{i}" for i in range(8)], memory={"GPU-0": 90.0})
    report = preflight.inspect_gpus()
    assert len(preflight.select_gpus(report, 8)) == 4
    assert len(preflight.select_gpus(report, 8, max_gpus=3)) == 2
    assert len(preflight.select_gpus(report, 5, max_gpus=3)) == 2
    assert len(preflight.select_gpus(report, 8, policy="max")) == 7
    assert len(preflight.select_gpus(report, 1)) == 1
    with pytest.raises(ValueError, match="Need at least 8 GPUs"):
        preflight.select_gpus(report, 8, min_gpus=8)
    with pytest.raises(ValueError, match="Requested 8 GPUs, with 7 healthy"):
        preflight.select_gpus(report, 8, requested=8)


@pytest.mark.parametrize("env", [{}, {"OMP_NUM_THREADS": "6", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"}])
def test_fixed_gpu_cli_sets_missing_environment_defaults_before_torch_import(monkeypatch, env):
    import_module = builtins.__import__

    def verify_environment(name, *args, **kwargs):
        if name == "torch":
            assert os.environ["OMP_NUM_THREADS"] == env.get("OMP_NUM_THREADS", "2")
            assert os.environ["TOKENIZERS_PARALLELISM"] == "false"
            legacy = env.get("PYTORCH_CUDA_ALLOC_CONF")
            assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == legacy
            assert os.environ.get("PYTORCH_ALLOC_CONF") == (None if legacy else "expandable_segments:True")
            raise SystemExit(0)
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", verify_environment)
    monkeypatch.setattr(sys, "argv", [str(TRAIN_SCRIPT), "--gpus", "4"])
    with patch.dict(os.environ), pytest.raises(SystemExit) as exit_info:
        for key in ("OMP_NUM_THREADS", "TOKENIZERS_PARALLELISM", "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
            os.environ.pop(key, None)
        os.environ.update(env)
        runpy.run_path(str(TRAIN_SCRIPT), run_name="__main__")
    assert exit_info.value.code == 0


@pytest.mark.parametrize("launcher_options, count", [
    (["--gpus=auto", "--gpu-policy", "max", "--max-gpus", "8"], 7),
    (["--gpus", "auto", "--max-g", "1", "--min-gpus=1"], 1),
    (["--gpus=8", "--health-check"], 0),
])
def test_launcher_excludes_slow_card(monkeypatch, tmp_path, simulated_gpus, launcher_options, count):
    simulated_gpus([f"GPU-{i}" for i in range(8)], compute={"GPU-0": (3.2, 3.2)})
    import_module = builtins.__import__

    def import_before_selection(name, *args, **kwargs):
        assert name != "qwen_vl.runtime", "The model import can initialize CUDA before GPU selection"
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_before_selection)
    train = runpy.run_path(str(TRAIN_SCRIPT))
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    argv = ["--out", str(tmp_path), "--resume", *launcher_options]
    monkeypatch.setattr(sys, "argv", [str(TRAIN_SCRIPT), *argv])
    args = train["arguments"]()
    if not count:
        with pytest.raises(ValueError, match="Requested 8 GPUs, with 7 healthy"):
            train["preflight_launch"](args, argv, tmp_path)
        report = json.loads((tmp_path / "gpu_preflight.jsonl").read_text())
        assert report["selection_error"]
        assert report["selected_uuids"] == []
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
        return

    worker_argv = train["preflight_launch"](args, argv, tmp_path)
    report = json.loads((tmp_path / "gpu_preflight.jsonl").read_text())
    assert report["selected_uuids"] == [f"GPU-{i}" for i in range(1, count + 1)]
    assert worker_argv == ["--out", str(tmp_path), "--resume", "--gpus", str(count)]
    assert os.environ["OMP_NUM_THREADS"] == "3"
    assert os.environ["PYTORCH_ALLOC_CONF"] == "expandable_segments:False"

    calls = []
    monkeypatch.setattr(train["torch"].cuda, "device_count", lambda: count)
    monkeypatch.setattr(os, "execv", lambda executable, full_argv: calls.append(full_argv))
    train["launch_workers"](args.gpus, TRAIN_SCRIPT, worker_argv)
    if count > 1:
        command, = calls
        assert f"--nproc-per-node={count}" in command
        assert command[-len(worker_argv):] == worker_argv
    else:
        assert not calls
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ",".join(report["selected_uuids"])

    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(sys, "argv", [str(TRAIN_SCRIPT), *worker_argv])
    worker_args = train["arguments"]()
    assert train["preflight_launch"](worker_args, worker_argv, tmp_path) == worker_argv
    assert len((tmp_path / "gpu_preflight.jsonl").read_text().splitlines()) == 1
