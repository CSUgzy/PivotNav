"""Differentiable replay with the exact native append shapes and kernel choices."""

from bisect import bisect_left, bisect_right
from functools import partial

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from qwen_vl.memory.drift import DriftScorer, drift_priority
from qwen_vl.stage3.recurrent_adjoint import recurrent_adjoint
from qwen_vl.stream.window_attention import _flash
from qwen_vl.training.dagger_forward import (
    _attention_projections,
    _gdn_inputs,
    _gdn_output,
    _native_attention_output,
)
from qwen_vl.training.forward import build_windows


class _RecurrentStep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, decay, beta, state, kernel):
        ctx.save_for_backward(q, k, v, decay, beta, state)
        return kernel(q, k, v, g=decay, beta=beta, initial_state=state, output_final_state=True,
                      use_qk_l2norm_in_kernel=True)

    @staticmethod
    def backward(ctx, output_grad, state_grad):
        return (*recurrent_adjoint(*ctx.saved_tensors, output_grad, state_grad), None)


def _single_inputs(mixer, rows, conv_tail):
    if mixer.causal_conv1d_fn is not None:
        raise RuntimeError("Verify a differentiable causal_conv1d update for the installed native extension")
    raw = mixer.in_proj_qkv(rows).transpose(1, 2)
    context = torch.cat((conv_tail, raw), dim=-1)
    mixed = F.conv1d(context.to(mixer.conv1d.weight.dtype), mixer.conv1d.weight,
                     mixer.conv1d.bias, groups=mixer.conv_dim)
    mixed = F.silu(mixed[..., -1:]).to(raw.dtype)
    return _gdn_inputs(mixer, rows, mixed.transpose(1, 2)), context[..., -mixer.conv_kernel_size:]


def _gdn_append(mixer, rows, conv_tail, state):
    length = rows.size(1)
    if length == 1 and state is not None:
        inputs, next_tail = _single_inputs(mixer, rows, conv_tail)
        core, state = _RecurrentStep.apply(*inputs, state, mixer.recurrent_gated_delta_rule)
        return _gdn_output(mixer, rows, core), next_tail, state

    raw = mixer.in_proj_qkv(rows).transpose(1, 2)
    context = raw if conv_tail is None else torch.cat((conv_tail, raw), dim=-1)
    next_tail = F.pad(context, (mixer.conv_kernel_size - context.size(-1), 0))
    if mixer.causal_conv1d_fn is None:
        mixed = F.silu(mixer.conv1d(context)[..., :context.size(-1)])
    else:
        mixed = mixer.causal_conv1d_fn(x=context, weight=mixer.conv1d.weight.squeeze(1),
                                      bias=mixer.conv1d.bias, activation=mixer.activation)
    q, k, v, decay, beta = _gdn_inputs(mixer, rows, mixed[..., -length:].transpose(1, 2))
    core, state = mixer.chunk_gated_delta_rule(
        q, k, v, g=decay, beta=beta, initial_state=state, output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    return _gdn_output(mixer, rows, core), next_tail, state


def _segment_slices(group):
    yield slice(group.start, group.response_start)
    for row in range(group.response_start, group.response_start + group.target_count - 1):
        yield slice(row, row + 1)
    yield slice(group.response_start + group.target_count - 1, group.end)


def _segments(groups):
    yield slice(0, groups[0].start), "prefix"
    for group in groups:
        pieces = tuple(_segment_slices(group))
        yield pieces[0], "observation"
        for part in pieces[1:-1]:
            yield part, "response_token"
        yield pieces[-1], "response_close"


@torch.no_grad()
def _priorities(hidden, layer, groups, spec, index):
    scorer = DriftScorer(layer, hidden.device)
    values = []
    for span, kind in _segments(groups):
        stats = scorer.append(hidden[0, span], kind)
        if kind == "observation":
            values.append(drift_priority(stats, spec.statistic, spec.floor(index)))
    return torch.cat(values).cpu().numpy()


def _residual(layer, rows, mixed):
    residual = rows + mixed
    return residual + layer.mlp(layer.post_attention_layernorm(residual))


def _packed_private_gdn(side, forks, roots, append, batch_size):
    by_depth = []
    paths = {}
    outputs = {}
    order = []
    for step, branches in enumerate(forks):
        for branch in branches:
            for depth, row in enumerate(range(branch.input_slice.start, branch.input_slice.stop)):
                tokens = branch.expert_prefix_ids[:depth + 1]
                key = (step, tokens)
                if key not in paths:
                    if depth == len(by_depth):
                        by_depth.append([])
                    by_depth[depth].append(key)
                    paths[key] = row
                order.append(key)
    for depth in by_depth:
        for start in range(0, len(depth), batch_size):
            keys = depth[start:start + batch_size]
            rows = [side[:, paths[key]:paths[key] + 1] for key in keys]
            parents = [roots[step] if len(tokens) == 1 else outputs[step, tokens[:-1]][1:]
                       for step, tokens in keys]
            tail, state = (torch.cat(values, dim=0) for values in zip(*parents, strict=True))
            result = append(torch.cat(rows, dim=0), tail, state)
            outputs.update(zip(keys, zip(*(value.split(1, dim=0) for value in result), strict=True), strict=True))
    return torch.cat([outputs[key][0] for key in order], dim=1)


def _gdn_decoder(layer, hidden, side, groups, forks, pack_size):
    mixer = layer.linear_attn
    main_results, side_results = [], []

    def append(rows, tail, state):
        mixed, tail, state = _gdn_append(mixer, layer.input_layernorm(rows), tail, state)
        return _residual(layer, rows, mixed), tail, state

    def append_private(rows, tail, state):
        originals = rows.split(1)
        normalized = tuple(map(layer.input_layernorm, originals))
        inputs, tails = zip(*(_single_inputs(mixer, row, prior) for row, prior in
                              zip(normalized, tail.split(1), strict=True)), strict=True)
        packed = [torch.cat(value, dim=0) for value in zip(*inputs, strict=True)]
        core, state = _RecurrentStep.apply(*packed, state, mixer.recurrent_gated_delta_rule)
        mixed = [_residual(layer, residual, _gdn_output(mixer, row, recurrent))
                 for residual, row, recurrent in zip(originals, normalized, core.split(1), strict=True)]
        return torch.cat(mixed, dim=0), torch.cat(tails, dim=0), state

    append = partial(_remat, append)
    tail = state = None
    roots = []
    for step, group in enumerate(groups):
        if step == 0:
            primary, tail, state = append(hidden[:, :group.start], tail, state)
            main_results.append(primary)
        for span in _segment_slices(group):
            primary, tail, state = append(hidden[:, span], tail, state)
            main_results.append(primary)
            if span.stop != group.response_start:
                continue
            if pack_size:
                roots.append((tail, state))
                continue
            prefixes = {}
            for branch in forks[step]:
                fork_tail, fork_state = tail, state
                for depth, row in enumerate(range(branch.input_slice.start, branch.input_slice.stop), start=1):
                    tokens = branch.expert_prefix_ids[:depth]
                    if tokens not in prefixes:
                        prefixes[tokens] = append(side[:, row:row + 1], fork_tail, fork_state)
                    scored, fork_tail, fork_state = prefixes[tokens]
                    side_results.append(scored)
    side_output = (_packed_private_gdn(side, forks, roots, partial(_remat, append_private), pack_size) if pack_size
                   else torch.cat(side_results, dim=1))
    return torch.cat(main_results, dim=1), side_output


def _remat(function, *args):
    return checkpoint(function, *args, use_reentrant=False) if torch.is_grad_enabled() else function(*args)


def _attention_decoder(layer, hidden, side, groups, forks, rotary, side_rotary, windows):
    attn = layer.self_attn
    main_results, side_results = [], []
    main_k, main_v = [], []
    ends = []

    def segment(rows, cos, sin, key, value):
        q, k, v, gate = _attention_projections(attn, layer.input_layernorm(rows), (cos, sin))
        if key is not None:
            key, value = torch.cat((key, k), dim=2), torch.cat((value, v), dim=2)
        else:
            key, value = k, v
        attended = _flash(q, key, value, attn.scaling)
        mixed = _native_attention_output(attn, attended, gate)
        return _residual(layer, rows, mixed), k, v

    def append(rows, rope, span, key, value):
        cos, sin = (field[:, span] for field in rope)
        return _remat(segment, rows[:, span], cos, sin, key, value)

    def kv(parts, start, stop):
        first = bisect_right(ends, start)
        last = bisect_left(ends, stop)
        low = ends[first - 1] if first else 0
        high = ends[last - 1] if last else 0
        if first == last:
            return [parts[first][:, :, start - low:stop - low]]
        return [parts[first][:, :, start - low:], *parts[first + 1:last], parts[last][:, :, :stop - high]]

    primary, k, v = append(hidden, rotary, slice(0, groups[0].start), None, None)
    main_results.append(primary)
    main_k.append(k)
    main_v.append(v)
    ends.append(groups[0].start)
    for step, group in enumerate(groups):
        prefix = windows[step + 1].key_ranges
        key, value = (torch.cat([segment for left, right in prefix if left < group.start
                                 for segment in kv(parts, left, min(right, group.start))], dim=2)
                      for parts in (main_k, main_v))
        for span in _segment_slices(group):
            primary, k, v = append(hidden, rotary, span, key, value)
            main_results.append(primary)
            main_k.append(k)
            main_v.append(v)
            ends.append(span.stop)
            key, value = torch.cat((key, k), dim=2), torch.cat((value, v), dim=2)
            if span.stop != group.response_start:
                continue
            prefixes = {}
            for branch in forks[step]:
                fork_k, fork_v = key, value
                for depth, row in enumerate(range(branch.input_slice.start, branch.input_slice.stop), start=1):
                    tokens = branch.expert_prefix_ids[:depth]
                    if tokens not in prefixes:
                        scored, k, v = append(side, side_rotary, slice(row, row + 1), fork_k, fork_v)
                        prefixes[tokens] = scored, torch.cat((fork_k, k), dim=2), torch.cat((fork_v, v), dim=2)
                    scored, fork_k, fork_v = prefixes[tokens]
                    side_results.append(scored)
    return torch.cat(main_results, dim=1), torch.cat(side_results, dim=1)


def native_hidden(model, main, layout, trace, pack_size=0):
    """Match native observation, individual response token and EOS/closing appends."""
    text = model.backbone.model.language_model
    spec = model.memory_spec
    forks = [[] for _ in main.groups]
    for branch in layout.branches:
        forks[branch.step].append(branch)
    hidden, side = main.embeddings, layout.embeddings
    rematerialize = torch.is_grad_enabled()
    if rematerialize and not hidden.requires_grad:
        hidden = hidden.detach().requires_grad_(True)
    rotary = text.rotary_emb(hidden, main.positions[1:])
    side_rotary = text.rotary_emb(side, layout.positions[1:])
    scoring = dict(spec.scoring_pairs)
    windows = None
    for index, layer in enumerate(text.layers):
        if index in scoring:
            priorities = _priorities(hidden.detach(), layer, main.groups, spec, index)
            windows = build_windows(main.groups, spec, priorities)
            if trace is not None:
                trace[str(scoring[index])] = [
                    [frame for frame in window.frames if frame <= step - spec.recent_groups]
                    for step, window in enumerate(windows[1:])
                ]
        if layer.layer_type == "linear_attention":
            decoder = partial(_gdn_decoder, layer, groups=main.groups, forks=forks, pack_size=pack_size)
        else:
            decoder = partial(_attention_decoder, layer, groups=main.groups, forks=forks, rotary=rotary,
                              side_rotary=side_rotary, windows=windows)
        if rematerialize:
            hidden, side = checkpoint(decoder, hidden, side, use_reentrant=True)
        else:
            hidden, side = decoder(hidden, side)
    return torch.cat((hidden[0], side[0]))


def native_token_scores(model, hidden, layout):
    """Use the same vector LM head as the online canonical-action trie."""
    text = model.backbone.model.language_model
    head = model.backbone.lm_head
    unique, reverse = torch.unique(layout.predictors, sorted=True, return_inverse=True)
    score = [None] * layout.predictors.numel()
    uses = [[] for _ in range(unique.numel())]
    for index, predictor in enumerate(reverse.cpu().tolist()):
        uses[predictor].append(index)
    normalized = text.norm(hidden.index_select(0, unique))

    def read(one, labels):
        logits = head(one).float().log_softmax(-1)
        return logits.index_select(0, labels)

    for row, indices in zip(normalized.unbind(0), uses, strict=True):
        labels = layout.targets[indices]
        for index, value in zip(indices, _remat(read, row, labels).unbind(), strict=True):
            score[index] = value
    return torch.stack(score)
