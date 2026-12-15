"""Exercise mixed supervision and restart semantics without a production data set."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from qwen_vl.data.dagger_index import DaggerEpisode
from qwen_vl.data.sft_index import Episode
from qwen_vl.training import dagger_forward, trainer
from qwen_vl.training.adapters import optimizer_groups
from qwen_vl.training.distributed import TrainingProcess
from qwen_vl.training.resume import checkpoint_digest


def test_expert_and_executed_supervision_select_the_correct_tokens(monkeypatch):
    model, serializer, sequence = object(), object(), object()
    calls = []
    monkeypatch.setattr(trainer, "supervised_forward", lambda *a, **k: calls.append("executed") or 1)
    monkeypatch.setattr(trainer, "action_losses", lambda logits, seq: ("ce", logits, seq))

    def prepare(m, s, seq, executed, expert):
        assert (m, s, seq, executed, expert) == (model, serializer, sequence, (2, 0), (1, 3))
        calls.append("expert")
        return 2

    monkeypatch.setattr(dagger_forward, "prepare_dagger", prepare)
    monkeypatch.setattr(dagger_forward, "dagger_forward", lambda m, seq, *_a, **_kw: seq)
    monkeypatch.setattr(dagger_forward, "dagger_losses", lambda logits, seq: ("ce", logits, seq))
    episode = DaggerEpisode("rxr", "train", "5", "scene", "Walk.", "folder", ("0", "1"), (2, 0), labels=(1, 3))
    args = SimpleNamespace(attention="dense", deterministic=True, supervision="expert")
    assert trainer.episode_supervision(model, serializer, episode, sequence, args)[1] == ("ce", 2, 2)
    args.supervision = "executed"
    assert trainer.episode_supervision(model, serializer, episode, sequence, args)[1] == ("ce", 1, sequence)
    args.supervision = "expert"
    demo = Episode("rxr", "train", "5", "scene", "Walk.", "folder", ("0", "1"), (1, 0))
    assert trainer.episode_supervision(model, serializer, demo, sequence, args)[1] == ("ce", 1, sequence)
    assert calls == ["expert", "executed", "executed"]


def test_native_gdn_peak_lr_is_parameterized():
    first, second = [torch.nn.Parameter(torch.ones(1)) for _ in range(2)]
    native = {"decayed": ("gdn", first, True), "bias": ("gdn", second, False)}
    groups = optimizer_groups({}, native, 3e-5, .01, gdn_weight_decay=0, gdn_lr=3e-6)
    assert [(group["lr"], group["weight_decay"]) for group in groups[1:]] == [(3e-6, 0), (3e-6, 0)]
    legacy = optimizer_groups({}, native, 1e-4, .01)
    assert [group["lr"] for group in legacy[1:]] == [1e-5, 1e-5]


def test_arguments_and_explicit_final_dev_schedule(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_sft

    argv = ["train_sft.py", "--out", str(tmp_path), "--dataset", "both", "--s2-index", str(tmp_path),
            "--supervision", "executed", "--gdn-lr", "3e-6", "--updates", "3", "--eval-every", "0",
            "--dev-steps", "3", "2", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    args = train_sft.arguments()
    assert args.supervision == "executed" and args.lr == 3e-5 and args.gdn_lr == 3e-6
    assert args.dev_steps == [2, 3]
    assert [step for step in range(4) if trainer.should_run_dev(step, 3, 0, args.dev_steps)] == [2, 3]
    assert not trainer.should_run_dev(3, 3, 1)
    with pytest.raises(SystemExit):
        monkeypatch.setattr(sys, "argv", [*argv, "--gdn-lr", "nan"])
        train_sft.arguments()


def test_mixed_resume_and_final_probe_match_continuous_training(tmp_path, monkeypatch):
    continuous, interrupted = tmp_path / "continuous", tmp_path / "interrupted"
    for path in (continuous, interrupted):
        path.mkdir()
    demo = Episode("r2r", "train", "1", "s", "Walk.", "s1", ("0", "1"), (1, 0))
    online = DaggerEpisode("r2r", "train", "1", "s", "Walk.", "s2", ("0", "1"), (2, 0), frame_root="/s2",
                           source_uid=demo.uid, labels=(1, 3))
    manifest = {"episodes_sha256": "frozen", "mix_sha256": "order"}
    run = {"args": {"s2_index": "fixture", "supervision": "expert"}, "dagger_index": manifest}
    assert checkpoint_digest(run) != checkpoint_digest(run | {"dagger_index": manifest | {"mix_sha256": "changed"}})

    monkeypatch.setattr(trainer, "adapter_state", lambda model: model.state_dict())
    monkeypatch.setattr(trainer, "restore_adapters", lambda model, state: model.load_state_dict(state))
    monkeypatch.setattr(trainer, "gradient_groups", lambda model: {"lora": list(model.parameters())})

    def supervised(model, serializer, episode, sequence, args, **kwargs):
        logits = model(torch.tensor([[.7], [.8]]))
        label = logits.new_tensor(episode.expert_actions)
        return logits, (logits.flatten() - label).square()

    monkeypatch.setattr(trainer, "episode_supervision", supervised)

    def train(path, stop, resume):
        torch.manual_seed(429)
        model = torch.nn.Linear(1, 1)
        sampler = trainer.EpisodeSampler([demo, online], 429, 2, mega_batch_size=2)
        args = SimpleNamespace(out=path, s2_index="fixture", supervision="expert", profile=False,
                               updates=3, stop_after=stop, resume=resume, lr=.01, weight_decay=.01, warmup=.05,
                               attention="dense", deterministic=True, drift_batch=1,
                               save_every=2, eval_every=0, export_every=0, dev_steps=[3])
        probe = lambda step: (path / f"dev_step_{step:06d}.json").write_text("{}")
        step = trainer.train(model, model, list(model.parameters()), sampler, run, args,
                             lambda ep: SimpleNamespace(groups=range(len(ep))), lambda *_: None, probe,
                             TrainingProcess("cpu"))
        assert step == stop
        return model.state_dict()

    expected = train(continuous, 3, False)
    train(interrupted, 1, False)
    actual = train(interrupted, 3, True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert (interrupted / "dev_step_000003.json").is_file()
    for name in ("continuous", "interrupted"):
        rows = [json.loads(line) for line in (tmp_path / name / "training_metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [1, 2, 3]
        for row in rows:
            assert set(row["episodes"]) == {demo.uid, online.uid}
            assert row["supervision_by_source"]["s2"]["differing_actions"] == 2
            assert row["supervision_by_source"]["s1"]["differing_actions"] == 0
