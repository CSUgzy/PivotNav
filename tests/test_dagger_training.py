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


def test_repeat_weight_keeps_direction_changes_interventions_and_stop():
    episode = SimpleNamespace(
        actions=(1, 1, 1, 1, 1, 1, 1, 1, 1, 0),
        expert_actions=(2, 2, 3, 3, 3, 3, 3, 3, 0, 0),
        interventions=("policy", "policy", "policy", "policy", "policy", "policy", "policy",
                       {"near_goal_stop": True}, "policy", "policy"),
        takeover_ids=(None, None, None, None, 1, None, None, None, None, None),
    )
    mask = [False, True, False, True, False, False, True, False, False, False]
    assert trainer.repeated_forward_turns(episode) == mask
    for weight in (0., .25):
        losses = torch.arange(10, dtype=torch.float32, requires_grad=True)
        loss, repeated = trainer.repeated_turn_loss(losses, episode, weight)
        weights = torch.tensor([weight if selected else 1. for selected in mask])
        torch.testing.assert_close(loss, (losses * weights).sum() / weights.sum())
        assert repeated == 3
        loss.backward()
        torch.testing.assert_close(losses.grad, weights / weights.sum())


def test_matched_expert_uses_main_history_and_selected_exact_ce(monkeypatch):
    actions = (1, 2, 1, 0)
    episode = DaggerEpisode("rxr", "train", "5", "scene", "Walk.", "folder",
                           ("0", "1", "2", "3"), actions, frame_root="/s2",
                           labels=(1, 2, 3, 0), takeover_ids=(None, 7, None, None),
                           interventions=("policy", "expert", "policy", "near_goal_stop"))
    sequence = SimpleNamespace(actions=actions)
    args = SimpleNamespace(supervision="matched_expert", attention="dense")
    monkeypatch.setattr(dagger_forward, "dagger_forward", lambda *a, **k: pytest.fail("Unexpected branch"))

    def main_forward(logits, seq, *a, **kw):
        assert seq.actions == episode.actions
        return logits

    monkeypatch.setattr(trainer, "supervised_forward", main_forward)
    monkeypatch.setattr(trainer, "action_losses", lambda logits, seq: torch.nn.functional.cross_entropy(
        logits, torch.tensor(seq.actions), reduction="none"))
    logits = torch.nn.Parameter(torch.arange(16, dtype=torch.float64).reshape(4, 4) / 7)
    selected = [0, 1, 3]
    expected = torch.nn.functional.cross_entropy(logits[selected], torch.tensor(actions)[selected], reduction="none")
    expected_gradient, = torch.autograd.grad(expected.mean(), logits)

    for new_label in (3, 2, 0):
        from dataclasses import replace

        candidate = replace(episode, labels=(1, 2, new_label, 0))
        _, per_action = trainer.episode_supervision(logits, None, candidate, sequence, args)
        assert trainer.matched_expert_mask(candidate) == (True, True, False, True)
        loss, supervised = trainer.matched_expert_loss(per_action, trainer.matched_expert_mask(candidate))
        gradient, = torch.autograd.grad(loss, logits)
        assert supervised == 3
        torch.testing.assert_close(per_action[selected], expected, atol=0, rtol=0)
        torch.testing.assert_close(loss, expected.mean(), atol=0, rtol=0)
        torch.testing.assert_close(gradient, expected_gradient, atol=0, rtol=0)
        assert torch.count_nonzero(gradient[2]) == 0

    s1 = Episode("rxr", "train", "6", "scene", "Walk.", "folder", ("0", "1", "2", "3"), actions)
    _, per_action = trainer.episode_supervision(logits, None, s1, sequence, args)
    loss, supervised = trainer.matched_expert_loss(per_action, trainer.matched_expert_mask(s1))
    assert supervised == 4
    expected = per_action.mean()
    torch.testing.assert_close(loss, expected, atol=0, rtol=0)
    expected_gradient, = torch.autograd.grad(expected, logits, retain_graph=True)
    gradient, = torch.autograd.grad(loss, logits, retain_graph=True)
    torch.testing.assert_close(gradient, expected_gradient, atol=0, rtol=0)
    empty, supervised = trainer.matched_expert_loss(per_action, (False,) * 4)
    assert empty.item() == 0 and supervised == 0
    gradient, = torch.autograd.grad(empty, logits)
    assert torch.count_nonzero(gradient) == 0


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
    monkeypatch.setattr(sys, "argv", [*argv, "--supervision", "matched_expert", "--skip-post-training-dev"])
    args = train_sft.arguments()
    assert args.supervision == "matched_expert" and args.skip_post_training_dev
    with pytest.raises(SystemExit):
        monkeypatch.setattr(sys, "argv", [*sys.argv, "--repeated-forward-turn-weight", "0"])
        train_sft.arguments()


@pytest.mark.parametrize("supervision", ("expert", "matched_expert"))
def test_mixed_resume_and_final_probe_match_continuous_training(tmp_path, monkeypatch, supervision):
    continuous, interrupted = tmp_path / "continuous", tmp_path / "interrupted"
    for path in (continuous, interrupted):
        path.mkdir()
    demo = Episode("r2r", "train", "1", "s", "Walk.", "s1", ("0", "1"), (1, 0))
    online = DaggerEpisode("r2r", "train", "1", "s", "Walk.", "s2", ("0", "1"), (2, 0), frame_root="/s2",
                           source_uid=demo.uid, labels=(1, 0))
    manifest = {"episodes_sha256": "frozen", "mix_sha256": "order"}
    run = {"args": {"s2_index": "fixture", "supervision": supervision}, "dagger_index": manifest}
    assert checkpoint_digest(run) != checkpoint_digest(run | {"args": run["args"] | {"supervision": "executed"}})
    assert checkpoint_digest(run) != checkpoint_digest(run | {"dagger_index": manifest | {"mix_sha256": "changed"}})

    monkeypatch.setattr(trainer, "adapter_state", lambda model: model.state_dict())
    monkeypatch.setattr(trainer, "restore_adapters", lambda model, state: model.load_state_dict(state))
    monkeypatch.setattr(trainer, "gradient_groups", lambda model: {"lora": list(model.parameters())})

    def supervised(model, serializer, episode, sequence, args, **kwargs):
        logits = model(torch.tensor([[.7], [.8]]))
        label = logits.new_tensor(episode.actions if args.supervision == "matched_expert" else episode.expert_actions)
        return logits, (logits.flatten() - label).square()

    monkeypatch.setattr(trainer, "episode_supervision", supervised)

    def train(path, stop, resume):
        torch.manual_seed(429)
        model = torch.nn.Linear(1, 1)
        sampler = trainer.EpisodeSampler([demo, online], 429, 2, mega_batch_size=2)
        args = SimpleNamespace(out=path, s2_index="fixture", supervision=supervision, profile=False,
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
    from qwen_vl.training.resume import validate_state_contract

    state = torch.load(interrupted / "training.pt", weights_only=True)
    with pytest.raises(ValueError, match="configuration differ"):
        validate_state_contract(state, run | {"args": run["args"] | {"supervision": "executed"}})
    actual = train(interrupted, 3, True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert (interrupted / "dev_step_000003.json").is_file()
    for name in ("continuous", "interrupted"):
        rows = [json.loads(line) for line in (tmp_path / name / "training_metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [1, 2, 3]
        for row in rows:
            assert set(row["episodes"]) == {demo.uid, online.uid}
            assert row["supervision_by_source"]["s2"]["differing_actions"] == 1
            assert row["supervision_by_source"]["s1"]["differing_actions"] == 0
            if supervision == "matched_expert":
                assert row["supervised_steps"] == 3
                assert row["masked_disagreement_steps"] == 1
                assert row["supervision_by_source"]["s1"]["supervised_steps"] == 2
                assert row["supervision_by_source"]["s2"]["supervised_steps"] == 1
