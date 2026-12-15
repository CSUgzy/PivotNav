"""Regression coverage for grouped resume and the bounded training input pipeline."""

from collections import Counter
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from qwen_vl.training import prefetch
from qwen_vl.training.distributed import local_episodes
from qwen_vl.training.forward import checkpoint_layers
from qwen_vl.training.resume import checkpoint_digest, training_contract
from qwen_vl.training.trainer import EpisodeSampler


class Episode:
    def __init__(self, uid, length):
        self.uid, self.length = uid, length

    def __len__(self):
        return self.length


def test_grouped_batches_resume_across_epoch_and_rank_counts():
    episodes = [Episode(f"ep_{i:02d}", i + 1) for i in range(19)]
    sampler = EpisodeSampler(episodes, 429, 4, mega_batch_size=8)
    epoch = list(sampler.peek_batches(5))
    assert [len(batch) for batch in epoch] == [4, 4, 4, 4, 3]
    assert Counter(ep.uid for batch in epoch for ep in batch) == Counter(ep.uid for ep in episodes)
    assert all(sorted(batch, key=len, reverse=True) == batch for batch in epoch[:-1])
    for _ in range(4):
        sampler.next_batch()
    saved = sampler.state()
    ahead = list(sampler.peek_batches(3))
    assert sampler.state() == saved
    restored = EpisodeSampler(episodes[::-1], 429, 4, mega_batch_size=8)
    restored.restore(saved)
    for batch in ahead:
        assert sampler.next_batch() == restored.next_batch() == batch
        for ranks in (4, 8):
            assert Counter(ep.uid for rank in range(ranks) for ep in local_episodes(batch, rank, ranks)) == Counter(
                ep.uid for ep in batch
            )
    with pytest.raises(ValueError, match="permutation"):
        EpisodeSampler(episodes, 429, 4).restore(saved)


def test_preheat_consumes_its_fixed_batches_then_measures_same_cohort():
    timed = [Episode(f"timed_{i}", i) for i in range(8)]
    warm = [Episode(f"warm_{i}", i) for i in range(4)]
    for window in (0, 4):
        sampler = EpisodeSampler(timed, 429, 2, mega_batch_size=window, warmup_episodes=warm)
        assert list(sampler.next_batch()) == warm[:2]
        state = sampler.state()
        assert state["epoch"] == -1
        restored = EpisodeSampler(timed, 429, 2, mega_batch_size=window, warmup_episodes=warm)
        restored.restore(state)
        assert list(restored.next_batch()) == warm[2:]
        assert restored.epoch == 0
        assert {ep.uid for _ in range(4) for ep in restored.next_batch()} == {ep.uid for ep in timed}


def test_benchmark_replays_exact_rank_batches_in_a_fresh_trial(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_sft as benchmark

    monkeypatch.setattr(benchmark, "WARMUP_STEPS", 1)
    args = SimpleNamespace(out=tmp_path, gpus=["0", "1", "2", "3"])
    warm = [Episode(f"warm_{i}", i + 1) for i in range(8)]
    measured = [Episode(f"timed_{i}", i + 1) for i in range(16)]
    episodes = {ep.uid: ep for ep in warm + measured}
    listing = tmp_path / "timed.json"
    listing.write_text(json.dumps([ep.uid for ep in measured]))
    (tmp_path / "trial").mkdir()
    (tmp_path / "trial" / "training_metrics.jsonl").write_text('{"step":')
    launches = []

    def run_training(args, trial, options):
        launches.append(trial)
        assert trial == "trial_retry1"
        assert options[options.index("--stop-after") + 1] == "5"
        preheat = json.loads(Path(options[options.index("--benchmark-warmup-list") + 1]).read_text())
        assert preheat[:8] == [ep.uid for ep in warm]
        sampler = EpisodeSampler(measured, benchmark.SEED, 8, mega_batch_size=16,
                                 warmup_episodes=[episodes[uid] for uid in preheat])
        directory = args.out / trial
        directory.mkdir()
        with (directory / "training_metrics.jsonl").open("w") as handle:
            for step in range(1, 6):
                group = sampler.next_batch()
                row = {"step": step, "world_size": 4, "episodes": [ep.uid for ep in group],
                       "rank_metrics": [{"episodes": [ep.uid for ep in local_episodes(group, rank, 4)]}
                                        for rank in range(4)]}
                handle.write(json.dumps(row) + "\n")

    monkeypatch.setattr(benchmark, "run_training", run_training)
    for _ in range(2):
        timed = benchmark.measured_replay(args, "trial", [], listing, episodes, [ep.uid for ep in warm], 16)
        assert [row["step"] for row in timed] == [4, 5]
    assert launches == ["trial_retry1"]


def test_performance_controls_leave_legacy_resume_digest_intact():
    legacy = {"args": {"accumulate": 8, "frame_workers": 4}, "gpu": "old GPU"}
    runtime = {"args": legacy["args"] | {
        "frame_workers": 2, "prefetch_steps": 1, "prefetch_host_mib": 2048,
        "activation_checkpoint": "adaptive",
    }, "gpu": "new GPU"}
    assert checkpoint_digest(legacy) == checkpoint_digest(runtime)
    assert training_contract(legacy) != training_contract({"args": runtime["args"] | {"mega_batch_size": 256}})


def test_prefetch_matches_inline_order_with_one_block_capacity(monkeypatch, tmp_path):
    a, b = Episode("a", 5), Episode("b", 3)
    ids = {"a": 10, "b": 100}
    read = lambda _root, ep, i: ids[ep.uid] + i
    monkeypatch.setattr(prefetch, "open_frame", read)
    serializer = SimpleNamespace(encode_observations=lambda frames, _: {"pixel_values": torch.tensor(frames)})
    with prefetch.ObservationPrefetch(serializer, tmp_path, 2, 2, 16, 8) as worker:
        worker.schedule(1, [])
        worker.schedule(2, [a])
        worker.schedule(3, [b])
        for step, ep in ((2, a), (3, b)):
            for i, prepared in enumerate(worker.batches(step, ep)):
                plain = prefetch.prepare_observation_block(
                    serializer, lambda frame: read(tmp_path, ep, frame), 2 * i, min(2 * i + 2, len(ep)))
                torch.testing.assert_close(prepared.tensors, plain.tensors, atol=0, rtol=0)
        assert worker.peak_bytes == 16
        assert worker.reserved_bytes == 0


def test_prefetch_can_close_when_full_and_rejects_oversized_episode(monkeypatch, tmp_path):
    ready = Event()
    monkeypatch.setattr(prefetch, "open_frame", lambda _root, _ep, index: index)

    def processor(frames, _):
        ready.set()
        return {"pixel_values": torch.tensor(frames)}

    serializer = SimpleNamespace(encode_observations=processor)
    episode = Episode("sample", 6)
    with prefetch.ObservationPrefetch(serializer, tmp_path, 2, 0, 16, 8) as worker:
        worker.schedule(1, [episode])
        assert ready.wait(5)
    assert not worker.worker.is_alive()
    with prefetch.ObservationPrefetch(serializer, tmp_path, 2, 0, 8, 8) as worker:
        assert not worker.fits(episode)
        assert worker.fits(Episode("tail", 1))


def test_prefetch_error_surfaces_at_its_episode_and_frame(monkeypatch, tmp_path):
    def read(_root, episode, index):
        if index == 2:
            raise OSError("PNG decode failed")
        return index

    monkeypatch.setattr(prefetch, "open_frame", read)
    episode = Episode("broken", 6)
    serializer = SimpleNamespace(encode_observations=lambda frames, _: {"pixel_values": torch.tensor(frames)})
    with prefetch.ObservationPrefetch(serializer, tmp_path, 2, 2, 16, 8) as worker:
        worker.schedule(1, [episode])
        batches = worker.batches(1, episode)
        assert next(batches).tensors["pixel_values"].tolist() == [0, 1]
        with pytest.raises(OSError, match="PNG decode failed") as error:
            next(batches)
        assert "broken frame 2" in error.value.__notes__
        assert any("Prefetch step 1" in note for note in error.value.__notes__)


def test_decoder_recompute_policy_boundaries():
    attention = tuple(range(3, 32, 4))
    assert tuple(checkpoint_layers(120, 32, attention, "adaptive")) == ()
    assert tuple(checkpoint_layers(120, 32, attention, "adaptive-attention")) == attention
    assert tuple(checkpoint_layers(121, 32, attention, "adaptive")) == tuple(range(1, 32, 2))
    assert tuple(checkpoint_layers(240, 32, attention, "adaptive")) == tuple(range(1, 32, 2))
    assert tuple(checkpoint_layers(241, 32, attention, "adaptive")) == tuple(range(32))
    assert tuple(checkpoint_layers(16, 32, attention, "full")) == tuple(range(32))
