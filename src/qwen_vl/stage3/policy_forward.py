"""Differentiate all canonical actions against one executed episodic history."""

from dataclasses import dataclass
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint

from qwen_vl.contracts import HABITAT_IDS
from qwen_vl.memory.drift import drift_priority
from qwen_vl.memory.contract import VISUAL_TOKENS_PER_GROUP
from qwen_vl.memory.query import frame_selection
from qwen_vl.training.dagger_forward import (
    BranchSpec,
    _attention_layer,
    _branch_batches,
    _decoder_layer,
    _gdn_layer,
    _gdn_layout,
)
from qwen_vl.training.forward import Window, build_windows, layer_drift, sparse_batches


@dataclass(frozen=True)
class CandidateLayout:
    branches: tuple
    embeddings: torch.Tensor
    positions: torch.Tensor
    predictors: torch.Tensor
    targets: torch.Tensor
    score_indices: torch.Tensor


def candidates(model, serializer, main, executed, score_begin=0):
    codes = tuple(tuple(code) for code in serializer.action_ids)
    if (len(codes) != len(HABITAT_IDS) or any(len(code) < 2 or code[-1] != serializer.eos
                                              or serializer.eos in code[:-1] for code in codes)):
        raise ValueError("Expected four complete canonical action sequences")
    device = main.embeddings.device
    main_size = main.embeddings.size(1)
    branches, prefixes, positions, predictors, targets, score_indices = [], [], [], [], [], []
    width = max(map(len, codes))
    for step, (group, action) in enumerate(zip(main.groups, executed, strict=True)):
        response = group.response_start
        execution = codes[HABITAT_IDS.index(action)]
        if len(execution) != group.target_count or response + len(execution) + len(serializer.separator) != group.end:
            raise ValueError(f"Step {step} does not match canonical execution")
        if step < score_begin:
            continue
        private = {}
        known_predictors = {}
        for code in codes:
            start = len(targets)
            targets.extend(code)
            predictors.append(response - 1)
            score_indices.append([*range(start, len(targets)), *([-1] * (width - len(code)))])
            prefix = code[:-1]
            if execution[:len(prefix)] == prefix:
                offset = response
            else:
                offset = private.get(prefix)
                if offset is None:
                    offset = len(prefixes)
                    prefix_rows = slice(offset, offset + len(prefix))
                    branches.append(BranchSpec(step, response, prefix, slice(start, len(targets)), response,
                                               prefix_rows))
                    private[prefix] = offset
                    prefixes.extend(prefix)
                    positions.append(main.positions[..., response:response + 1] +
                                     torch.arange(len(prefix), device=device))
                offset += main_size
            for depth in range(1, len(code)):
                context = code[:depth]
                row = response + depth - 1 if execution[:depth] == context else offset + depth - 1
                predictors.append(known_predictors.setdefault(context, row))

    def tensor(items):
        return torch.tensor(items, dtype=torch.long, device=device)

    return CandidateLayout(tuple(branches), model.embed(tensor(prefixes).unsqueeze(0)),
                           torch.cat(positions, dim=-1), tensor(predictors), tensor(targets),
                           tensor(score_indices).reshape(len(main.groups) - score_begin, len(codes), width))


def rollout_windows(groups, spec, frames):
    """Rebuild the causal visibility of a recorded sequence of frame admissions."""
    if len(groups) != len(frames):
        raise ValueError("Recorded frame admissions must cover every observation")
    prefix_end = groups[0].start
    windows = [Window(0, prefix_end, ((0, prefix_end),), ())]
    retained = set()
    for step, (group, old) in enumerate(zip(groups, frames, strict=True)):
        expired = step - spec.recent_groups
        if (len(old) != min(spec.frame_budget, max(0, expired + 1))
                or any(type(frame) is not int or not 0 <= frame <= expired for frame in old)
                or list(old) != sorted(set(old)) or set(old) - retained - {expired}):
            raise ValueError(f"Invalid recorded frame admissions at decision {step}: {old}")
        retained = set(old)
        recent = max(0, expired + 1)
        visual = tuple((groups[index].visual_start, groups[index].visual_start + VISUAL_TOKENS_PER_GROUP)
                       for index in old)
        windows.append(Window(group.start, group.end,
                              ((0, prefix_end), *visual, (groups[recent].start, group.end)),
                              (*old, *range(recent, step + 1))))
    return windows


def retained_frames(windows, recent_groups):
    return [[frame for frame in window.frames if frame <= step - recent_groups]
            for step, window in enumerate(windows[1:])]


def action_scores(model, serializer, main, executed, *, backend="sparse", trace=None,
                  recompute=True, branch_block=16, logit_block=128, native=False, native_pack=0, score_begin=0,
                  recorded_frames=None):
    """Return [physical decision, Habitat-ordered action] log-probability tensors."""
    if frame_selection(model.navigation_config)["gamma"]:
        raise ValueError("ForkPO requires checkpoint-native drift-only frame selection")
    if backend not in ("sparse", "dense") or min(branch_block, logit_block) < 1:
        raise ValueError("Invalid four-action evaluator configuration")
    if not 0 <= score_begin < len(main.groups):
        raise ValueError("Invalid first scored decision")
    layout = candidates(model, serializer, main, executed, score_begin)
    if native:
        if recorded_frames is not None:
            raise ValueError("Native replay recomputes frame admissions")
        from qwen_vl.stage3.native_policy_forward import native_hidden, native_token_scores

        selected = native_hidden(model, main, layout, trace, pack_size=native_pack)
        token_logs = native_token_scores(model, selected, layout)
    else:
        token_logs = _batched_token_scores(model, main, layout, backend, trace, recompute, branch_block, logit_block,
                                           recorded_frames)
    token_logs = torch.cat((token_logs, token_logs.new_zeros(1)))
    scores = token_logs[layout.score_indices]
    raw = scores[..., 0]
    for column in scores.unbind(-1)[1:]:
        raw = raw + column
    logs = raw.log_softmax(-1)
    if score_begin:
        # Branch-prefix history remains live in the decoder. No loss consumes these rows.
        prefix = raw.new_zeros((score_begin, raw.size(-1)))
        raw, logs = torch.cat((prefix, raw)), torch.cat((prefix, logs))
    return raw, logs


def _batched_hidden(model, main, layout, backend, trace, recompute, branch_block, recorded_frames=None,
                    layer_hook=None):
    text = model.backbone.model.language_model
    spec = model.memory_spec
    hidden, side = main.embeddings, layout.embeddings
    rotary = text.rotary_emb(hidden, main.positions[1:])
    side_rotary = text.rotary_emb(side, layout.positions[1:])
    scoring = dict(spec.scoring_pairs)
    if recorded_frames is not None and set(recorded_frames) != {str(index) for index in scoring.values()}:
        raise ValueError("Expected frame admissions for all attention layers")
    gdn_layout = _gdn_layout(layout.branches, hidden.size(1), hidden.device)
    checkpointed = recompute and torch.is_grad_enabled()
    windows = None
    for i, layer in enumerate(text.layers):
        if i in scoring:
            attention = str(scoring[i])
            if recorded_frames is None:
                stats, state = layer_drift(hidden.detach(), layer, main.groups)
                priorities = drift_priority(stats, spec.statistic, spec.floor(i)).cpu().numpy()
                windows = build_windows(main.groups, spec, priorities)
                del stats, state
            else:
                windows = rollout_windows(main.groups, spec, recorded_frames[attention])
            if trace is not None:
                trace[attention] = retained_frames(windows, spec.recent_groups)
        if layer.layer_type == "linear_attention":
            mixer = partial(_gdn_layer, layer.linear_attn, layout=gdn_layout)
        else:
            primary = sparse_batches(windows, hidden.device) if backend == "sparse" else windows
            private = (_branch_batches(layout.branches, windows, hidden.size(1), hidden.device, branch_block)
                       if backend == "sparse" else None)
            mixer = partial(_attention_layer, layer.self_attn, specs=layout.branches, rotary=rotary,
                            side_rotary=side_rotary, windows=windows, main_layout=primary,
                            branch_layout=private, backend=backend, deterministic=True)
        layer_forward = partial(_decoder_layer, layer, mixer=mixer)
        if checkpointed:
            hidden, side = checkpoint(layer_forward, hidden, side, use_reentrant=False)
        else:
            hidden, side = layer_forward(hidden, side)
        if layer_hook is not None:
            layer_hook(i, hidden, side)
    return torch.cat((hidden[0], side[0]))


def batched_token_logs(model, hidden, layout, logit_block, checkpointed):
    text = model.backbone.model.language_model
    unique, inverse = torch.unique(layout.predictors, sorted=True, return_inverse=True)
    selected = text.norm(hidden.index_select(0, unique))
    # Reuse each vocabulary denominator for all canonical tokens sharing a prefix.
    by_position = inverse.argsort(stable=True)
    positions = inverse[by_position]
    labels = layout.targets[by_position]
    target_counts = torch.bincount(positions, minlength=len(unique)).cpu().tolist()
    cumulative = [0]
    for count in target_counts:
        cumulative.append(cumulative[-1] + count)

    def read(head, rows, destinations, targets):
        logits = head(rows).float()
        return logits[destinations, targets] - logits.logsumexp(dim=-1)[destinations]

    token_forward = partial(read, model.backbone.lm_head)
    parts = []
    for start in range(0, len(unique), logit_block):
        stop = min(start + logit_block, len(unique))
        first, end = cumulative[start], cumulative[stop]
        args = selected[start:stop], positions[first:end] - start, labels[first:end]
        parts.append(checkpoint(token_forward, *args, use_reentrant=False)
                     if checkpointed else token_forward(*args))
    return torch.cat(parts)[by_position.argsort()]


def _batched_token_scores(model, main, layout, backend, trace, recompute, branch_block, logit_block,
                          recorded_frames=None):
    hidden = _batched_hidden(model, main, layout, backend, trace, recompute, branch_block, recorded_frames)
    return batched_token_logs(model, hidden, layout, logit_block, recompute and torch.is_grad_enabled())
