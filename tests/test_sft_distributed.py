"""Exercise the real optimizer and checkpoint loop with Gloo and small CPU episodes."""

import json
import os
import random
import runpy
import signal
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_vl.memory.contract import canonical_sha256
from qwen_vl.training import trainer
from qwen_vl.training.distributed import (
    TrainingProcess, launch_workers, local_episodes, parameter_buckets,
)
from qwen_vl.training.resume import import_state, validate_state_contract


class Episode:
    def __init__(self, uid, n):
        self.uid = uid
        self.groups = range(n)
        self.x = torch.tensor([[n / 4.0]])

    def __len__(self):
        return len(self.groups)


def _read_state(path):
    return torch.load(path / "training.pt", map_location="cpu", weights_only=True)


def _train_cpu(out, process, run, limit, resume, signal_rank=None):
    torch.manual_seed(123 + process.rank)
    model = torch.nn.Linear(1, 1)
    episodes = [Episode(uid, n) for uid, n in (("a", 1), ("b", 3), ("c", 5))]
    sampler = trainer.EpisodeSampler(episodes, seed=42, batch_size=2,
                                     mega_batch_size=run["args"].get("mega_batch_size", 0))
    args = SimpleNamespace(out=out, resume=resume, lr=0.1, weight_decay=0.01, warmup=0.25,
                           updates=4, stop_after=limit if signal_rank is None else None,
                           attention="dense", drift_batch=1,
                           deterministic=True, save_every=1, export_every=0, eval_every=1,
                           profile=True)

    def report_dev(step):
        ranks = process.gather(process.rank)
        if process.primary:
            assert ranks == list(range(process.world_size))
            (out / f"dev_step_{step:06d}.json").write_text("{}")

    # Consume all three CPU RNGs without introducing noise into the gradient.
    def get_sequence(episode):
        if process.rank == signal_rank:
            os.kill(os.getpid(), signal.SIGTERM)
        random.random()
        np.random.rand()
        torch.rand(())
        return episode

    with (patch.object(trainer, "supervised_forward", lambda model, ep, *a, **kw: model(ep.x)),
          patch.object(trainer, "action_losses", lambda logits, ep: logits.square()),
          patch.object(trainer, "adapter_state", lambda model: model.state_dict()),
          patch.object(trainer, "restore_adapters", lambda model, state: model.load_state_dict(state)),
          patch.object(trainer, "gradient_groups", lambda model: {"all": list(model.parameters())})):
        step = trainer.train(model, model, list(model.parameters()), sampler, run, args,
                             get_sequence, lambda *_: None, report_dev, process, distributed_dev=True)
    assert step == limit
    return model


def _two_ranks(rank, rendezvous, branch, fresh, run):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=Path(rendezvous).as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    process = TrainingProcess("cpu", rank, world_size=2)
    try:
        _train_cpu(fresh, process, run, limit=1, resume=False, signal_rank=1)
        _train_cpu(branch, process, run, limit=2, resume=True)
        # Check same-topology resume restores this rank's RNG before the next update.
        saved = _read_state(branch)["rng_by_rank"][rank]
        cpu_generator = torch.Generator().set_state(saved["torch"])
        expected = torch.rand((), generator=cpu_generator)
        episodes = [Episode(uid, n) for uid, n in (("a", 1), ("b", 3), ("c", 5))]
        sampler = trainer.EpisodeSampler(episodes, seed=42, batch_size=2,
                                         mega_batch_size=run["args"].get("mega_batch_size", 0))
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        with patch.object(trainer, "restore_adapters", lambda model, state: model.load_state_dict(state)):
            trainer.load_training_state(branch / "training.pt", run, model, optimizer,
                                        scheduler, sampler, process)
        assert torch.equal(torch.rand(()), expected)

        model = _train_cpu(branch, process, run, limit=3, resume=True)
        replicas = process.gather([parameter.detach().tolist() for parameter in model.parameters()])
        if process.primary:
            assert replicas[0] == replicas[1]

        def broken_write():
            raise OSError("snapshot write failed")

        with pytest.raises((OSError, RuntimeError), match="snapshot write failed"):
            process.primary_call(broken_write)
    finally:
        process.close()
    assert not dist.is_initialized()


def test_lpt_assigns_long_tracks_first_with_stable_ties():
    batch = [Episode(uid, n) for uid, n in (("d", 2), ("c", 8), ("b", 5), ("a", 8))]
    assert [[ep.uid for ep in local_episodes(batch, rank, 2)] for rank in range(2)] == [
        ["b", "a"], ["d", "c"],
    ]
    assert local_episodes(batch[:1], 1, 2) == []
    assert local_episodes(batch, 0, 1) == batch
    params = [torch.nn.Parameter(torch.ones(n)) for n in (2, 3, 1)]
    assert parameter_buckets(params, capacity=4) == [params[:1], params[1:]]


def _evaluation_ranks(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=Path(rendezvous).as_uri(), rank=rank, world_size=4,
                            timeout=timedelta(seconds=45))
    process = TrainingProcess("cpu", rank, world_size=4)
    episodes = [Episode(uid, steps) for uid, steps in (("a", 1), ("b", 5), ("c", 2))]
    for i, episode in enumerate(episodes):
        episode.dataset = ("r2r", "rxr")[i % 2]
        episode.actions = [i % 2] * len(episode)
        episode.expert_actions = [1] * len(episode)
        episode.scores = torch.nn.functional.one_hot(torch.arange(len(episode)) % 2, 2).float() * (i + 1)
        episode.targets = torch.tensor(episode.actions)
    model = torch.nn.Identity()
    model.memory_spec = SimpleNamespace(scoring_pairs=[(2, 3)])

    def forward(model, episode, *args, norms=None, **kwargs):
        if norms is not None:
            norms[2] = episode.scores[:, 0].tolist()
        return episode.scores

    try:
        with (patch.object(trainer, "supervised_forward", forward),
              patch.object(trainer, "action_losses", lambda logits, ep:
                           torch.nn.functional.cross_entropy(logits, ep.targets, reduction="none")),
              patch.object(trainer, "exact_actions", lambda logits, ep: logits.argmax(-1).eq(ep.targets).tolist()),
              patch.object(trainer, "encode_episode", lambda model, serializer, root, ep, **kwargs: ep)):
            expected, expected_tokens = trainer.accuracy(
                model, ((ep, ep) for ep in episodes), "sparse", supervision="executed")
            seen = []

            def encode(episode):
                seen.append(episode.uid)
                return episode

            actual, tokens = trainer.evaluate_accuracy(
                process, model, episodes, encode, "sparse", 16,
                supervision="executed", return_predictions=True)
            assert actual == expected
            assert torch.equal(tokens, expected_tokens)
            shards = process.gather(seen)
            if process.primary:
                assert shards == [["b"], ["c"], ["a"], []]
            accuracy, tokens = trainer.evaluate_accuracy(
                process, model, episodes, encode, "sparse", 16, supervision="executed")
            assert accuracy == expected and tokens is None

            serial = trainer.calibrate(model, None, None, episodes, "index", 128, {}, 16)
            sharded = trainer.calibrate(model, None, None, episodes, "index", 128, {}, 16, process=process)
            assert sharded == serial
    finally:
        process.close()


def test_four_ranks_preserve_dev_metrics_token_order_and_calibration(tmp_path):
    mp.spawn(_evaluation_ranks, args=(tmp_path / "eval_rendezvous",), nprocs=4)


@pytest.mark.parametrize("resume_args", [
    ["--resume"],
    ["--resume-from", "/tmp/checkpoint with spaces/training.pt"],
])
def test_python_launcher_forwards_resume_and_does_not_relaunch_workers(monkeypatch, resume_args):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    calls = []
    monkeypatch.setattr("os.execv", lambda executable, argv: calls.append((executable, argv)))
    script = Path("/tmp/project with spaces/scripts/train_sft.py")
    arguments = ["--gpus", "4", "--out", "/tmp/run with spaces", *resume_args]
    launch_workers(4, script, arguments)
    executable, argv = calls.pop()
    assert argv == [executable, "-m", "torch.distributed.run", "--standalone",
                    "--nproc-per-node=4", str(script), *arguments]

    log_dir = Path("/tmp/run with spaces/logs/torchrun")
    launch_workers(4, script, arguments, log_dir=log_dir)
    assert calls.pop()[1] == [*argv[:5], "--log-dir", str(log_dir),
                              "--tee", "3", str(script), *arguments]

    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "4")
    launch_workers(4, script, arguments)
    launch_workers(None, script, [])
    assert not calls
    with pytest.raises(ValueError, match="existing launcher"):
        launch_workers(2, script, [])

    monkeypatch.delenv("LOCAL_RANK")
    launch_workers(1, script, [])
    with pytest.raises(ValueError, match="only 4 CUDA devices"):
        launch_workers(5, script, [])
    assert not calls


@pytest.mark.parametrize("mega_batch_size", [0, 4])
def test_gloo_matches_serial_with_empty_rank_and_resumes_in_both_directions(tmp_path, mega_batch_size):
    run = {"version": 2, "gpu": "NVIDIA H200", "args": {"frame_workers": 4, "accumulate": 2}}
    if mega_batch_size:
        run["args"]["mega_batch_size"] = mega_batch_size
    baseline, legacy, branch, fresh = [tmp_path / s for s in ("baseline", "legacy", "branch", "fresh")]
    for out in (baseline, legacy, branch, fresh):
        out.mkdir()
    cpu = TrainingProcess("cpu")
    _train_cpu(baseline, cpu, run, limit=4, resume=False)
    _train_cpu(legacy, cpu, run, limit=1, resume=False)
    (legacy / "run.json").write_text(json.dumps(run))
    (legacy / "calibration.json").write_text("{}")
    old = _read_state(legacy)
    old.update(version=2, run_sha256=canonical_sha256(run), rng=old.pop("rng_by_rank")[0])
    del old["world_size"], old["gpu_models"]
    torch.save(old, legacy / "training.pt")
    adjusted = run | {"gpu": "NVIDIA H100", "args": run["args"] | {"frame_workers": 1}}
    with pytest.raises(ValueError, match="configuration"):
        validate_state_contract(old, adjusted)
    import_state(legacy / "training.pt", legacy, branch, adjusted, 4)
    assert json.loads((branch / "run.json").read_text()) == run

    mp.spawn(_two_ranks, args=(tmp_path / "rendezvous", branch, fresh, run), nprocs=2)

    reference = _read_state(baseline)
    different = _read_state(branch)
    assert different["world_size"] == 2
    assert len(different["rng_by_rank"]) == 2
    assert not torch.equal(different["rng_by_rank"][0]["torch"], different["rng_by_rank"][1]["torch"])
    assert (branch / "dev_step_000002.json").is_file()
    _train_cpu(branch, cpu, run, limit=4, resume=True)
    migrated = _read_state(branch)
    assert migrated["world_size"] == 1
    for name in ("adapters", "optimizer", "scheduler"):
        torch.testing.assert_close(migrated[name], reference[name], atol=1e-7, rtol=1e-6)
    assert migrated["sampler"] == reference["sampler"]
    torch.testing.assert_close(_read_state(fresh)["adapters"], old["adapters"], atol=1e-7, rtol=1e-6)

    def trace(out):
        return [json.loads(line) for line in (out / "training_metrics.jsonl").read_text().splitlines()]

    expected, actual = trace(baseline), trace(branch)
    assert [r["world_size"] for r in actual] == [1, 2, 2, 1]
    assert len(actual[1]["episodes"]) == 1
    ranks = actual[1]["rank_metrics"]
    assert [r["rank"] for r in ranks] == [0, 1]
    assert [r["episodes"] for r in ranks] == [actual[1]["episodes"], []]
    assert sum(r["supervised_actions"] for r in ranks) == actual[1]["supervised_actions"]
    assert actual[1]["seconds"] == max(r["seconds"] for r in ranks)
    assert all("gradient_sync" in r["component_seconds"] for r in ranks)
    for a, b in zip(actual, expected, strict=True):
        for field in ("step", "episodes", "sampler", "lr", "supervised_actions"):
            assert a[field] == b[field]
        assert a["loss"] == pytest.approx(b["loss"], abs=1e-7)
        assert a["gradient_norm"] == pytest.approx(b["gradient_norm"], abs=1e-7)


def test_missing_training_index_logs_traceback_before_worker_launch(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/train_sft.py"
    result = subprocess.run(
        [sys.executable, str(script), "--gpus", "4", "--index", str(tmp_path / "missing.json"),
         "--out", str(tmp_path / "run")],
        capture_output=True, text=True, timeout=40,
    )
    assert result.returncode != 0
    logs = list((tmp_path / "run/logs").glob("*-launcher-*.log"))
    assert len(logs) == 1
    text = logs[0].read_text()
    assert "Traceback" in text
    assert "FileNotFoundError: SFT index is missing" in text
    assert str(tmp_path / "missing.json") in text
    assert not (tmp_path / "run/.lock").exists()


def test_resume_starts_from_zero_only_without_saved_progress(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/train_sft.py"
    read_origin = runpy.run_path(str(script))["read_origin"]
    args = SimpleNamespace(out=tmp_path, export=tmp_path / "checkpoint", resume=True, resume_from=None)
    (tmp_path / "logs").mkdir()
    assert read_origin(args) == (tmp_path, None, False)

    run = {"version": 2}
    (tmp_path / "run.json").write_text(json.dumps(run))
    journal = tmp_path / "training_metrics.jsonl"
    journal.touch()
    assert read_origin(args) == (tmp_path, run, False)

    journal.write_text('{"step": 1}\n')
    with pytest.raises(FileNotFoundError, match="existing training artifacts"):
        read_origin(args)
    assert journal.read_text() == '{"step": 1}\n'

    (tmp_path / "training.pt").touch()
    assert read_origin(args) == (tmp_path, run, True)
