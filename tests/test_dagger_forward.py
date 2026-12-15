from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as native

from qwen_vl.data.sft_actions import HABITAT_TO_CLASS
from qwen_vl.memory.state import RunningTopFrames
from qwen_vl.stream.window_attention import ATTENTION_NAME, register_window_attention
from qwen_vl.training import forward
from qwen_vl.training.dagger_forward import dagger_forward, dagger_losses, prefix_reference, prepare_dagger

ACTIONS = ((4, 5, 3), (6, 7, 3), (6, 8, 3), (9, 3))
SERIALIZER = SimpleNamespace(action_ids=ACTIONS, eos=3, separator=[10])


@pytest.fixture
def tiny(monkeypatch):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(native, "FusedRMSNormGated", None)
    monkeypatch.setattr(native, "chunk_gated_delta_rule", native.torch_chunk_gated_delta_rule)
    monkeypatch.setattr(native, "causal_conv1d_fn", None)
    monkeypatch.setattr(forward, "VISUAL_TOKENS_PER_GROUP", 2)
    monkeypatch.setattr(forward, "RunningTopFrames",
                        lambda frames: RunningTopFrames(frames, tokens_per_frame=2))
    register_window_attention()
    torch.manual_seed(429)
    config = Qwen3_5TextConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                              num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
                              num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                              linear_num_key_heads=1, linear_num_value_heads=2,
                              linear_key_head_dim=8, linear_value_head_dim=8)
    config._attn_implementation = ATTENTION_NAME
    text = native.Qwen3_5TextModel(config)
    model = SimpleNamespace(
        embed=text.embed_tokens, backbone=SimpleNamespace(model=SimpleNamespace(language_model=text),
                                                          lm_head=nn.Linear(16, 32, bias=False)),
        memory_spec=SimpleNamespace(recent_groups=2, frame_budget=1, attention_layers=(1,),
                                    scoring_pairs=((0, 1),), statistic="net_state_drift", floor=lambda _: .001),
        navigation_config={"memory": {}},
    )
    yield model
    torch.set_num_threads(previous_threads)


def episode(model, executed):
    ids, groups, rows, targets = [11, 12, 13], [], [], []
    for step, action in enumerate(executed):
        start = len(ids)
        ids.extend([14 + step, 21, 22, 23, 24, 25, 26, 27, 28, 29])
        response = len(ids)
        code = ACTIONS[HABITAT_TO_CLASS[action]]
        ids.extend([*code, 10])
        groups.append(forward.Group(start, start + 1, response, len(ids), len(code)))
        rows.extend(range(response - 1, response + len(code) - 1))
        targets.extend(code)
    positions = torch.arange(len(ids)).repeat(4, 1, 1)
    positions[1:] += 5
    return forward.Sequence(model.embed(torch.tensor([ids])), positions, tuple(groups),
                            torch.tensor(rows), torch.tensor(targets))


@pytest.mark.parametrize("action", range(4))
@pytest.mark.parametrize("expert", range(4))
def test_all_action_pairs(tiny, action, expert):
    main = episode(tiny, [action])
    seq = prepare_dagger(tiny, SERIALIZER, main, [action], [expert])
    expected = ACTIONS[HABITAT_TO_CLASS[expert]]
    assert tuple(seq.targets.tolist()) == expected
    assert seq.target_counts == (len(expected),)
    assert bool(seq.branches) == (action != expert)
    if action != expert:
        branch = seq.branches[0]
        assert branch.expert_prefix_ids == expected[:-1]
        assert (seq.positions[..., 0] == main.positions[..., branch.response_start]).all()
    actual = dagger_forward(tiny, seq, backend="dense", recompute=False)
    reference = prefix_reference(tiny, seq)
    torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
    if action == expert:
        assert torch.equal(actual, forward.supervised_forward(tiny, main, backend="dense", recompute=False))


def test_branch_gradients_and_executed_history(tiny):
    executed = [2, 2, 1, 3, 1, 0]
    labels = [1, 0, 1, 2, 1, 1]
    main = episode(tiny, executed)
    seq = prepare_dagger(tiny, SERIALIZER, main, executed, labels)
    trace = {}
    actual = dagger_forward(tiny, seq, backend="dense", trace=trace)
    reference = prefix_reference(tiny, seq)
    assert seq.branches[-1].response_start > 64
    with torch.no_grad():
        padded = prefix_reference(tiny, seq, match_shape=True)
    torch.testing.assert_close(padded, reference, atol=1e-5, rtol=1e-5)
    loss = dagger_losses(actual, seq)
    ref_loss = dagger_losses(reference, seq)
    torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=0)

    text = tiny.backbone.model.language_model
    params = [main.embeddings, *text.parameters(), *tiny.backbone.lm_head.parameters()]
    actual_grads = torch.autograd.grad(loss.mean(), params, retain_graph=True, allow_unused=True)
    expected_grads = torch.autograd.grad(ref_loss.mean(), params, retain_graph=True, allow_unused=True)
    for lhs, rhs in zip(actual_grads, expected_grads, strict=True):
        if rhs is None:
            assert lhs is None
        elif rhs.norm() > 1e-8:
            assert (lhs - rhs).norm() / rhs.norm() <= 1e-4

    first_branch = seq.branches[0]
    second_token_ce = F.cross_entropy(actual[first_branch.target_slice][1:2],
                                      seq.targets[first_branch.target_slice][1:2])
    grad, = torch.autograd.grad(second_token_ce, main.embeddings)
    assert grad[:, :main.groups[0].start].norm() > 0
    assert grad[:, first_branch.response_start:].count_nonzero() == 0

    other = prepare_dagger(tiny, SERIALIZER, main, executed, [3, 1, 1, 1, 1, 2])
    other_trace = {}
    dagger_forward(tiny, other, backend="dense", recompute=False, trace=other_trace)
    assert trace[1] == other_trace[1]
    for key in ("executed_hidden", ("scoring_state", 0)):
        assert torch.equal(trace[key], other_trace[key])
    assert len(trace[1][-1].frames) == 3

    changed_actions = [*executed[:4], 2, executed[5]]
    other_main = episode(tiny, changed_actions)
    changed = prepare_dagger(tiny, SERIALIZER, other_main, changed_actions, labels)
    changed_trace = {}
    dagger_forward(tiny, changed, backend="dense", recompute=False, trace=changed_trace)
    end = main.groups[-1].response_start
    assert not torch.allclose(trace["executed_hidden"][:, end - 1], changed_trace["executed_hidden"][:, end - 1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FLA kernels required")
def test_gdn_scan_boundary_gradients_match_segmented_fla():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from qwen_vl.training.dagger_gdn import scan_with_boundaries

    generator = torch.Generator(device="cuda").manual_seed(429)
    shape = (1, 209, 4, 128)
    q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
               for _ in range(3)]
    decay = -torch.rand(shape[:3], device="cuda", generator=generator).requires_grad_()
    beta = torch.rand(shape[:3], device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
    projections = q, k, v, decay, beta
    outputs, states = scan_with_boundaries(projections, torch.tensor([-1, 0, -1, 1], device="cuda",
                                                                    dtype=torch.int32), 2)
    state = None
    core, boundaries = [], []
    for start, end in ((0, 64), (64, 192), (192, shape[1])):
        q_part, k_part, v_part, g_part, beta_part = [x[:, start:end].contiguous() for x in projections]
        branch, state = chunk_gated_delta_rule(q_part, k_part, v_part, g=g_part, beta=beta_part,
                                              initial_state=state, output_final_state=end < shape[1],
                                              use_qk_l2norm_in_kernel=True)
        core.append(branch)
        if state is not None:
            boundaries.append(state)
    expected_output, expected_states = torch.cat(core, dim=1), torch.cat(boundaries)
    torch.testing.assert_close(outputs, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(states, expected_states, rtol=1e-5, atol=1e-6)
    out_grad = torch.randn_like(outputs)
    state_grad = torch.randn_like(states)
    for result, reference, grad_outputs in (
        ((outputs, states), (expected_output, expected_states), (out_grad, state_grad)),
        ((outputs,), (expected_output,), (out_grad,)),
        ((states,), (expected_states,), (state_grad,)),
    ):
        actual = torch.autograd.grad(result, projections, grad_outputs, retain_graph=True)
        expected = torch.autograd.grad(reference, projections, grad_outputs, retain_graph=True)
        for grad, ref in zip(actual, expected, strict=True):
            error = (grad.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-8)
            assert error < 0.02
    assert actual[1][:, :64].count_nonzero() > 0
    assert actual[1][:, 192:].count_nonzero() == 0
