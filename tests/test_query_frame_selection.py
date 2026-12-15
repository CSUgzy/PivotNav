from types import SimpleNamespace

import numpy as np
import torch

from qwen_vl.memory.query import QueryMemory, competition_scores, frame_similarity, query_weights
from qwen_vl.memory.state import RunningTopFrames
from qwen_vl.training.forward import Group, build_windows


def test_continuous_relevance_can_evict_highest_s8n():
    drift = [1, .75, .50, 0, .25]
    relevance = [0, .7, .8, .9, 1]
    bank = RunningTopFrames(4)
    for source, priority in enumerate(drift):
        scores = competition_scores(drift, relevance, 1.5) if source == 4 else None
        bank.admit(np.arange(source * 300, (source + 1) * 300), priority, source, scores=scores)
    assert bank.frame_sources.tolist() == [1, 2, 3, 4]
    assert bank.frame_priorities.tolist() == [.75, .5, 0, .25]


def test_query_weights_follow_native_gqa_head_order():
    query = torch.tensor([[[1., 0.]], [[1., 1.]], [[1., 0.]], [[0., 1.]]])
    rotated = torch.tensor([[[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]]])
    expected = (query @ rotated.repeat_interleave(2, dim=0).transpose(1, 2)).softmax(-1).mean(0)
    torch.testing.assert_close(query_weights(query, rotated, 1.), expected)


def test_training_and_streaming_selection_share_pre_rope_keys_and_previous_query():
    generator = torch.Generator().manual_seed(12)
    frames = 15
    spec = SimpleNamespace(frame_budget=4, recent_groups=4)
    module = SimpleNamespace(layer_idx=3, scaling=.5)
    groups = tuple(Group(3 + i * 302, 3 + i * 302, 304 + i * 302, 305 + i * 302, 1)
                   for i in range(frames))
    priorities = np.linspace(0, 1, frames)
    pre_prefix = torch.randn(2, 3, 4, generator=generator)
    post_prefix = torch.randn(2, 3, 4, generator=generator)
    queries = torch.randn(4, frames, 4, generator=generator)
    keys = torch.randn(2, frames, 300, 4, generator=generator)
    weights = query_weights(queries, post_prefix, .5)
    similarity = frame_similarity(keys.mean(2), pre_prefix)
    relevance = (weights @ similarity.T).numpy()
    expected = build_windows(groups, spec, priorities, relevance=relevance, gamma=1.5)
    control = QueryMemory(dict(mode="query", gamma=1.5), (0, 1, 2), "test", 429)
    control.record(module, None, post_prefix, pre_prefix, "prefix", None)
    bank = RunningTopFrames(4)
    evicted = set()
    for t, group in enumerate(groups):
        expired = t - spec.recent_groups
        if expired >= 0:
            start = groups[expired].visual_start
            candidates = [*bank.frame_sources, expired]
            scores = control.scores(3, bank, expired, priorities[expired]) if len(candidates) > 4 else None
            duplicate = control.clone()
            if scores is not None:
                np.testing.assert_array_equal(scores, duplicate.scores(3, bank, expired, priorities[expired]))
            bank.admit(np.arange(start, start + 300), priorities[expired], expired, scores=scores)
            evicted.update(set(candidates) - set(bank.frame_sources))
            assert evicted.isdisjoint(bank.frame_sources)
            control.prune(3, candidates, bank.frame_sources)
            assert tuple(bank.frame_sources) == expected[t + 1].frames[:-spec.recent_groups]
        # Rotated visual keys are irrelevant to frame similarity.
        observation = SimpleNamespace(start=group.start, visual_start=group.visual_start, step_id=t)
        control.record(module, queries[:, t:t + 1], torch.zeros_like(keys[:, t]), keys[:, t],
                       "observation", observation)
        torch.testing.assert_close(control.similarity[3][t], similarity[t])
    future = relevance.copy()
    future[9:] = 1 - future[9:]
    assert build_windows(groups, spec, priorities, relevance=future, gamma=1.5)[:11] == expected[:11]
