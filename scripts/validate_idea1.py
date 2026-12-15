#!/usr/bin/env python3
"""Verify Idea 1 state copies and action writeback against the frozen R2R model."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen_vl.data.sft_index import load_index, open_frame
from qwen_vl.eval.habitat_r2r import atomic_json
from qwen_vl.eval.idea1 import notes
from qwen_vl.runtime import load_checkpoint
from qwen_vl.stream.session import StreamSession


def same_snapshot(expected, actual):
    assert expected.memory_step == actual.memory_step
    assert expected.positions == actual.positions
    for original, restored in zip(expected.cache.layers, actual.cache.layers, strict=True):
        assert original.__dict__.keys() == restored.__dict__.keys()
        for key, value in vars(original).items():
            matched = getattr(restored, key)
            if torch.is_tensor(value):
                assert torch.equal(value, matched)
                assert value.data_ptr() != matched.data_ptr()
            else:
                assert value == matched
    first, second = expected.memory, actual.memory
    assert first.groups == second.groups and first.promotions == second.promotions
    assert first.prefix_length == second.prefix_length and first.segment_kind == second.segment_kind
    for key, scorer in first.scorers.items():
        clone = second.scorers[key]
        assert scorer.layer is clone.layer and not scorer.pending and not clone.pending
        for field in ("state", "conv_tail"):
            a, b = getattr(scorer, field), getattr(clone, field)
            assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    for key, bank in first.running.items():
        for field, value in vars(bank).items():
            other = getattr(second.running[key], field)
            if isinstance(value, np.ndarray):
                assert np.array_equal(value, other) and not np.shares_memory(value, other)
            else:
                assert value == other
        assert np.array_equal(first.resident[key], second.resident[key])


def verify(session, uid, instruction, frames, actions):
    session.reset(uid, instruction)
    n = 9
    for step in range(n):
        session.advance(uid, step, frames[step], actions[step])
    session.snapshot(uid, "anchor")
    expected = session.snapshots["anchor"][1]
    first = session.probe(uid, n, frames[n], include_logits=True)
    assert all(len(ids) == 4 for ids in first["retained_frames"].values())
    preview = session.probe(uid, n, frames[n], include_greedy=True)
    greedy = session.observe(uid, n, frames[n])
    assert preview["greedy_action"] == greedy["habitat_action_id"]
    assert preview["probabilities"] == first["probabilities"]
    following = session.probe(uid, n + 1, frames[n + 1], include_logits=True)
    session.restore(uid, n + 1, "anchor")
    same_snapshot(expected, session._state())
    replayed = session.probe(uid, n + 1, frames[n], include_logits=True)
    assert replayed == first

    action = greedy["habitat_action_id"]
    forced = session.advance(uid, n + 1, frames[n], action)
    assert forced["response_token_ids"] == greedy["response_token_ids"]
    assert session.probe(uid, n + 2, frames[n + 1], include_logits=True) == following
    assert session.advance(uid, n + 1, frames[n], action) == forced
    overridden = 2 if action != 2 else 3
    for rgb, wrong_action, note in ((frames[n], overridden, None), (frames[n + 1], action, None),
                                    (frames[n], action, "A different note.")):
        try:
            session.advance(uid, n + 1, rgb, wrong_action, note=note)
        except ValueError as exc:
            assert "Conflicting retry" in str(exc)
        else:
            raise AssertionError("A conflicting retry silently reused the result")
    session.restore(uid, n + 2, "anchor")
    changed = session.advance(uid, n + 2, frames[n], overridden)
    assert changed["habitat_action_id"] == overridden
    changed_next = session.probe(uid, n + 3, frames[n + 1], include_logits=True)
    assert changed_next["logits"] != following["logits"]
    session.restore(uid, n + 3, "anchor")
    same_snapshot(expected, session._state())
    assert session.probe(uid, n + 3, frames[n], include_logits=True) == first
    baseline = session.serializer.encode_observation(frames[n])["input_ids"][0]
    vision_end = session.serializer.ids("<|vision_end|>")[0]
    insertion = baseline.tolist().index(vision_end) + 1
    prompt_tokens = {}
    for variant in ("experience", "short"):
        prompt_tokens[variant] = {}
        for direction in ("left", "right", "straight"):
            counts = []
            for note in notes(direction, variant):
                tokens = session.serializer.encode_observation(frames[n], note=note)["input_ids"][0]
                added = len(tokens) - len(baseline)
                assert 0 < added <= 50
                assert torch.equal(tokens[:insertion], baseline[:insertion])
                assert torch.equal(tokens[insertion + added:], baseline[insertion:])
                counts.append(added)
            assert counts[0] == counts[1]
            prompt_tokens[variant][direction] = counts[0]
    return dict(episode=uid, anchor_memory_step=n, final_external_step=session.next_step,
                first_token_logit_max_error=0., greedy_action=action,
                overridden_action=overridden, retained_frames=first["retained_frames"],
                prompt_tokens=prompt_tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "results/sft/stage1_r2r/checkpoint")
    parser.add_argument("--index", type=Path, default=ROOT / "results/sft/episodes_r2r_v2.json")
    parser.add_argument("--episode", default="r2r:train:2269")
    parser.add_argument("--output", type=Path, default=ROOT / "results/idea1/r2r_pilot/reproduction.json")
    args = parser.parse_args()
    _, episodes = load_index(args.index)
    episode = episodes[args.episode]
    frames = [open_frame(ROOT / "data", episode, step) for step in range(11)]
    model, serializer = load_checkpoint(args.checkpoint, str(ROOT / "checkpoints/Qwen3.5-4B"))
    session = StreamSession(model, serializer)
    report = verify(session, episode.uid, episode.instruction, frames, episode.actions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, report)
    print(f"Verified exact snapshots and action writeback in {args.output}")


if __name__ == "__main__":
    main()
