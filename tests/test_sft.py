from types import SimpleNamespace

import pytest
import torch

from qwen_vl.data.sft_index import _audit_episode, logical_reservation
from qwen_vl.data.sft_actions import replay_geometry, rxr_15_degree_actions
from qwen_vl.training.adapters import add_adapters, merged_state_dict
from qwen_vl.training.forward import Group, action_losses, build_windows, dense_mask, transition_weighted_mean
from qwen_vl.training.trainer import EpisodeSampler, calibration_episodes, learning_rate_factor


def test_transition_loss_normalizes_within_episode_and_counts_terminal_stop():
    losses = torch.tensor([1., 2., 3., 4.], requires_grad=True)
    actions = [1, 1, 2, 0]
    transition_weighted_mean(losses, actions, 2.).backward()
    torch.testing.assert_close(losses.grad, torch.tensor([1., 1., 2., 2.]) / 6)
    torch.testing.assert_close(transition_weighted_mean(losses, actions, 1.), losses.mean())
    torch.testing.assert_close(transition_weighted_mean(losses[:1], [0], 2.), losses[0])


def test_index_rejects_action_shift_and_duplicate_steps(tmp_path):
    annotation = {"episode_id": 1, "scene_id": "scene", "instruction": {"instruction_text": "turn"}}
    gt = {"1": {"actions": [2, 1, 0]}}
    frames = tmp_path / "trajectory_data/R2R-CE-640x480/train/1"
    frames.mkdir(parents=True)
    for name in ("step_02_STOP.png", "step_0_TURN_LEFT.png", "step_1_MOVE_FORWARD.png"):
        (frames / name).touch()
    episode = _audit_episode(tmp_path, "r2r", annotation, gt)
    assert episode.frames == ("step_0_TURN_LEFT.png", "step_1_MOVE_FORWARD.png", "step_02_STOP.png")
    assert episode.actions == (2, 1, 0)
    (frames / "step_1_MOVE_FORWARD.png").rename(frames / "step_1_TURN_LEFT.png")
    with pytest.raises(ValueError, match="differs from GT"):
        _audit_episode(tmp_path, "r2r", annotation, gt)
    (frames / "step_01_MOVE_FORWARD.png").touch()
    with pytest.raises(ValueError, match="duplicate frame step 1"):
        _audit_episode(tmp_path, "r2r", annotation, gt)


def test_attention_eviction_preserves_prefix_and_only_old_visual_rows():
    groups = tuple(Group(start, start + 1, start + 301, start + 304, 2)
                   for start in range(2, 2 + 304 * 10, 304))
    spec = SimpleNamespace(frame_budget=4, recent_groups=4)
    scores = [0., 1., 1., 1., 1., 1., 0., 0., 0., 0.]
    windows = build_windows(groups, spec, scores)
    # At step 8 the newly expired group 4 displaces group 0. At step 9,
    # the equally scored group 5 loses the tie to earlier frame IDs.
    assert windows[9].frames == tuple(range(1, 9))
    assert windows[10].frames == (1, 2, 3, 4, 6, 7, 8, 9)
    mask = dense_mask(windows, "cpu")
    last = groups[-1].start
    assert mask[last, :2].all()
    assert not mask[last, groups[0].start:groups[0].end].any()
    assert not mask[last, groups[1].start]
    assert mask[last, groups[1].visual_start:groups[1].response_start].all()
    assert not mask[last, groups[1].response_start:groups[1].end].any()
    assert mask[last, last]
    assert not mask[last, last + 1:].any()


def test_loss_weights_actions_equally_regardless_of_response_length():
    logits = torch.tensor([[2., 0.], [0., 2.], [1., 2.], [0., 0.], [2., 1.]],
                          requires_grad=True)
    sequence = SimpleNamespace(targets=torch.tensor([0, 0, 1, 0, 1]),
                               groups=[SimpleNamespace(target_count=n) for n in (2, 3)])
    expected = torch.nn.functional.cross_entropy(logits, sequence.targets, reduction="none")
    loss = action_losses(logits, sequence).mean()
    torch.testing.assert_close(loss, (expected[:2].mean() + expected[2:].mean()) / 2)
    loss.backward()
    assert logits.grad is not None


def test_rxr_replay_expands_turns_and_keeps_one_stop():
    assert rxr_15_degree_actions([2, 1, 3, 1, 0]) == (2, 2, 1, 3, 3, 1, 0)
    with pytest.raises(ValueError, match="terminal STOP"):
        rxr_15_degree_actions([2, 0, 1, 0])


def test_replay_configs_and_exact_context_reservation():
    r2r, rxr = replay_geometry("r2r"), replay_geometry("rxr")
    assert (r2r["hfov"], rxr["hfov"]) == (79, 79)
    assert (r2r["agent_height"], rxr["agent_height"]) == (1.5, 0.88)
    context = dict(observation_tokens=314, separator_ids=[198], max_response_tokens=16,
                   action_token_ids=[[1, 1, 1], [2, 2, 2], [3, 3, 3], [0, 0]])
    assert logical_reservation(90, [2, 1, 0], context) == 90 + 2 * 318 + 331


def test_sampler_keeps_epoch_tail_separate_and_verifies_permutation():
    episodes = [SimpleNamespace(uid=str(i)) for i in range(5)]
    sampler = EpisodeSampler(episodes, seed=429, batch_size=3)
    first = sampler.next_batch()
    state = sampler.state()
    restored = EpisodeSampler(episodes[::-1], seed=429, batch_size=3)
    restored.restore(state)
    tail = sampler.next_batch()
    assert restored.next_batch() == tail
    assert len(first) == 3 and len(tail) == 2
    assert {ep.uid for ep in first + tail} == {ep.uid for ep in episodes}
    assert sampler.state()["epoch"] == 1
    with pytest.raises(ValueError, match="permutation"):
        restored.restore(state | {"permutation_sha256": ""})
    assert learning_rate_factor(0, 40, 2) == 0.5
    assert learning_rate_factor(1, 40, 2) == 1


class CalibrationEpisode:
    def __init__(self, uid, length, dataset="r2r"):
        self.uid, self.length, self.dataset = uid, length, dataset

    def __len__(self):
        return self.length


def test_calibration_fills_missing_long_quota():
    episodes = [CalibrationEpisode(str(i), n) for i, n in enumerate([12, 51, 48, 64, 85, 94])]
    chosen = calibration_episodes(episodes, count=4, seed=429)
    assert sorted(map(len, chosen)) == [51, 64, 85, 94]
    assert chosen == calibration_episodes(list(reversed(episodes)), count=4, seed=429)


def test_expanded_lora_caps_small_gates_and_snapshots_without_mutation():
    nn = torch.nn
    wrapper = nn.Module()
    wrapper.backbone = nn.Module()
    wrapper.backbone.config = SimpleNamespace(tie_word_embeddings=True)
    wrapper.backbone.model = nn.Module()
    language = wrapper.backbone.model.language_model = nn.Module()
    decoder = nn.Module()
    decoder.layer_type = "linear_attention"
    decoder.linear_attn = nn.Module()
    decoder.mlp = nn.Module()
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
        setattr(decoder.linear_attn, name, nn.Linear(48, 32, bias=False))
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(decoder.mlp, name, nn.Linear(48, 48, bias=False))
    language.layers = nn.ModuleList([decoder])
    language.embed_tokens = nn.Embedding(8, 48)
    wrapper.backbone.lm_head = nn.Linear(48, 8, bias=False)
    wrapper.backbone.lm_head.weight = language.embed_tokens.weight
    adapters = add_adapters(wrapper, 64, 128)
    gate = decoder.linear_attn.in_proj_a
    assert gate.a.shape == (16, 48) and gate.scale == 2
    with torch.no_grad():
        gate.b.fill_(0.1)
    original = gate.base.weight.clone()
    snapshots = [merged_state_dict(wrapper, adapters) for _ in range(2)]
    weights, aliases, tied = snapshots[0]
    key = "backbone.model.language_model.layers.0.linear_attn.in_proj_a.weight"
    assert tied and aliases == {"backbone.model.language_model.embed_tokens.weight": "backbone.lm_head.weight"}
    torch.testing.assert_close(weights[key], snapshots[1][0][key], atol=0, rtol=0)
    torch.testing.assert_close(gate.base.weight, original, atol=0, rtol=0)
    assert decoder.linear_attn.in_proj_a is gate
    assert not torch.equal(weights[key], original)
