"""Differentiable expert responses branching from the executed S1 history."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from qwen_vl.data.sft_actions import HABITAT_TO_CLASS
from qwen_vl.memory.drift import drift_priority
from qwen_vl.memory.query import frame_selection
from qwen_vl.training.forward import (
    Sequence, action_losses, build_windows, checkpoint_layers, layer_drift, sft_attention,
    sparse_batches, supervised_forward,
)


@dataclass(frozen=True)
class BranchSpec:
    step: int
    response_start: int
    expert_prefix_ids: tuple[int, ...]
    target_slice: slice
    position_start: int
    input_slice: slice


@dataclass(frozen=True)
class DaggerSequence:
    main: Sequence
    branches: tuple[BranchSpec, ...]
    embeddings: torch.Tensor
    positions: torch.Tensor
    prediction_rows: torch.Tensor
    targets: torch.Tensor
    target_counts: tuple[int, ...]


def prepare_dagger(model, serializer, main, executed, expert):
    """Build expert targets and private branch positions on a serialized execution."""
    if len(main.groups) != len(executed) or len(executed) != len(expert):
        raise ValueError("Expected one executed action and one expert action per observation")
    codes = serializer.action_ids
    if any(len(code) < 2 or code[-1] != serializer.eos for code in codes):
        raise ValueError("Expected multi-token action codes ending in EOS")

    device = main.embeddings.device
    main_size = main.embeddings.shape[1]
    branches, prefixes, positions, rows, targets, counts, executed_tokens = [], [], [], [], [], [], []
    for step, (group, action, label) in enumerate(zip(main.groups, executed, expert, strict=True)):
        execution = codes[HABITAT_TO_CLASS[action]]
        target = codes[HABITAT_TO_CLASS[label]]
        response = group.response_start
        if len(execution) != group.target_count or response + len(execution) + len(serializer.separator) != group.end:
            raise ValueError(f"Step {step}: executed action does not match the serialized group")
        executed_tokens.extend(execution)
        counts.append(len(target))
        target_slice = slice(len(targets), len(targets) + len(target))
        targets.extend(target)
        rows.append(response - 1)
        if action == label:
            rows.extend(range(response, response + len(target) - 1))
            continue
        prefix = tuple(target[:-1])
        start = len(prefixes)
        input_slice = slice(start, start + len(prefix))
        branches.append(BranchSpec(step, response, prefix, target_slice, response, input_slice))
        prefixes.extend(prefix)
        positions.append(main.positions[..., response:response + 1] + torch.arange(len(prefix), device=device))
        rows.extend(range(main_size + input_slice.start, main_size + input_slice.stop))
    if not torch.equal(torch.tensor(executed_tokens, device=device), main.targets):
        raise ValueError("Executed actions do not match the serialized tokens")
    if prefixes:
        embeddings = model.embed(torch.tensor(prefixes, device=device).unsqueeze(0))
        branch_positions = torch.cat(positions, dim=-1)
    else:
        embeddings = main.embeddings[:, :0]
        branch_positions = main.positions[..., :0]
    return DaggerSequence(main, tuple(branches), embeddings, branch_positions,
                          torch.tensor(rows, device=device), torch.tensor(targets, device=device), tuple(counts))


def dagger_losses(logits, sequence):
    """Return one expert-token mean (including EOS) per physical step."""
    if not sequence.branches:
        return action_losses(logits, sequence.main)
    losses = F.cross_entropy(logits.float(), sequence.targets, reduction="none")
    return torch.stack([part.mean() for part in losses.split(sequence.target_counts)])


@dataclass(frozen=True)
class GDNBranchLayout:
    boundaries: tuple[int, ...]
    slots: torch.Tensor
    initial_slots: torch.Tensor
    history_rows: torch.Tensor
    convolution: tuple
    replay_rows: torch.Tensor
    replay_destinations: torch.Tensor
    expert_destinations: torch.Tensor
    cu_seqlens: torch.Tensor
    cu_seqlens_cpu: torch.Tensor
    lengths: tuple[int, ...]


def _gdn_layout(specs, length, device):
    chunk_size = 64
    starts = [spec.response_start // chunk_size * chunk_size for spec in specs]
    boundaries = tuple(sorted(set(starts)))
    by_boundary = {start: index for index, start in enumerate(boundaries)}
    slots = np.full((length + chunk_size - 1) // chunk_size, -1, dtype=np.int32)
    for start, index in by_boundary.items():
        slots[start // chunk_size] = index
    by_length = defaultdict(list)
    replay_rows, replay_destinations, expert_destinations, lengths = [], [], [], []
    base = 0
    for i, (spec, start) in enumerate(zip(specs, starts, strict=True)):
        prefix = spec.input_slice.stop - spec.input_slice.start
        replay = spec.response_start - start
        by_length[prefix].append((i, range(spec.input_slice.start, spec.input_slice.stop)))
        replay_rows.extend(range(start, spec.response_start))
        replay_destinations.extend(range(base, base + replay))
        expert_destinations.extend(range(base + replay, base + replay + prefix))
        base += replay + prefix
        lengths.append(replay + prefix)

    def indices(values):
        return torch.as_tensor(values, device=device, dtype=torch.long)

    convolution = tuple((indices([i for i, _ in group]), indices([list(rows) for _, rows in group]))
                        for group in by_length.values())
    cu_cpu = torch.from_numpy(np.cumsum([0, *lengths], dtype=np.int64))
    return GDNBranchLayout(
        boundaries, torch.from_numpy(slots).to(device), indices([by_boundary[start] for start in starts]),
        indices([spec.response_start for spec in specs]), convolution, indices(replay_rows),
        indices(replay_destinations), indices(expert_destinations), cu_cpu.to(device), cu_cpu, tuple(lengths),
    )


def _gdn_inputs(mixer, hidden, convolved):
    batch, length, _ = convolved.shape
    q, k, v = convolved.split((mixer.key_dim, mixer.key_dim, mixer.value_dim), dim=-1)
    repeat = mixer.num_v_heads // mixer.num_k_heads
    q = q.reshape(batch, length, -1, mixer.head_k_dim).repeat_interleave(repeat, dim=2)
    k = k.reshape(batch, length, -1, mixer.head_k_dim).repeat_interleave(repeat, dim=2)
    v = v.reshape(batch, length, -1, mixer.head_v_dim)
    beta = mixer.in_proj_b(hidden).sigmoid()
    decay = -mixer.A_log.float().exp() * F.softplus(mixer.in_proj_a(hidden).float() + mixer.dt_bias)
    return q, k, v, decay, beta


def _gdn_output(mixer, hidden, core):
    width = mixer.head_v_dim
    gate = mixer.in_proj_z(hidden).reshape(-1, width)
    return mixer.out_proj(mixer.norm(core.reshape(-1, width), gate).reshape(*hidden.shape[:2], -1))


def _branch_convolution(mixer, raw, side, layout):
    history = mixer.conv_kernel_size - 1
    history_rows = layout.history_rows[:, None] + torch.arange(-history, 0, device=raw.device)
    history_tokens = raw[0][history_rows.clamp_min(0)].masked_fill(history_rows[..., None] < 0, 0)
    projected = mixer.in_proj_qkv(side)[0]
    output = torch.empty_like(projected)
    for group, prefix in layout.convolution:
        warm = torch.cat((history_tokens.index_select(0, group), projected[prefix]), dim=1)
        conv = F.conv1d(warm.transpose(1, 2), mixer.conv1d.weight, mixer.conv1d.bias, groups=mixer.conv_dim)
        output.index_copy_(0, prefix.flatten(), F.silu(conv).transpose(1, 2).reshape(-1, mixer.conv_dim))
    return output.unsqueeze(0)


def _reference_gdn_scan(mixer, projections, layout):
    """Native segmented fallback for the small CPU reference."""
    length = projections[0].size(1)
    chunks, boundaries = [], []
    state = None
    start = 0
    for end in (*layout.boundaries, length):
        if end == 0:
            boundaries.append(projections[0].new_zeros((1, mixer.num_v_heads, mixer.head_k_dim, mixer.head_v_dim),
                                                       dtype=torch.float32))
            continue
        q, k, v, decay, beta = (x[:, start:end].contiguous() for x in projections)
        out, state = mixer.chunk_gated_delta_rule(q, k, v, g=decay, beta=beta, initial_state=state,
                                                  output_final_state=end < length, use_qk_l2norm_in_kernel=True)
        chunks.append(out)
        if end < length:
            boundaries.append(state)
        start = end
    return torch.cat(chunks, dim=1), torch.cat(boundaries)


def _gdn_layer(mixer, main, side, layout):
    raw = mixer.in_proj_qkv(main)
    length = raw.shape[1]
    channels = raw.transpose(1, 2)
    if mixer.causal_conv1d_fn is None:
        convolved = F.silu(mixer.conv1d(channels)[..., :length])
    else:
        convolved = mixer.causal_conv1d_fn(
            x=channels, weight=mixer.conv1d.weight.squeeze(1), bias=mixer.conv1d.bias,
            activation=mixer.activation,
        )
    projections = _gdn_inputs(mixer, main, convolved.transpose(1, 2))
    with torch.profiler.record_function("dagger.gdn.main_scan"):
        if raw.is_cuda:
            from qwen_vl.training.dagger_gdn import scan_with_boundaries

            main_core, boundaries = scan_with_boundaries(projections, layout.slots, len(layout.boundaries))
        else:
            main_core, boundaries = _reference_gdn_scan(mixer, projections, layout)
    main_output = _gdn_output(mixer, main, main_core)
    side_projections = _gdn_inputs(mixer, side, _branch_convolution(mixer, raw, side, layout))
    packed = []
    for full, expert in zip(projections, side_projections, strict=True):
        field = full.new_empty((sum(layout.lengths), *full.shape[2:]))
        field.index_copy_(0, layout.replay_destinations, full[0].index_select(0, layout.replay_rows))
        field.index_copy_(0, layout.expert_destinations, expert[0])
        packed.append(field.unsqueeze(0))
    q, k, v, decay, beta = packed
    initial = boundaries.index_select(0, layout.initial_slots)
    with torch.profiler.record_function("dagger.gdn.expert_prefixes"):
        if raw.is_cuda:
            core, _ = mixer.chunk_gated_delta_rule(
                q, k, v, g=decay, beta=beta, initial_state=initial, use_qk_l2norm_in_kernel=True,
                cu_seqlens=layout.cu_seqlens, cu_seqlens_cpu=layout.cu_seqlens_cpu,
            )
        else:
            results = []
            for state, q_i, k_i, v_i, g_i, beta_i in zip(initial.split(1), *(x.split(layout.lengths, dim=1) for x in packed),
                                                         strict=True):
                out, _ = mixer.chunk_gated_delta_rule(q_i, k_i, v_i, g=g_i, beta=beta_i, initial_state=state,
                                                      use_qk_l2norm_in_kernel=True)
                results.append(out)
            core = torch.cat(results, dim=1)
    return main_output, _gdn_output(mixer, side, core.index_select(1, layout.expert_destinations))


@dataclass(frozen=True)
class BranchBatch:
    start: int
    end: int
    indices: torch.Tensor
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    max_q: int
    max_k: int


def _branch_batches(specs, windows, main_size, device, capacity):
    batches = []
    for offset in range(0, len(specs), capacity):
        block = specs[offset:offset + capacity]
        indices, query_lengths, key_lengths = [], [], []
        for spec in block:
            ranges = windows[spec.step + 1].key_ranges
            main = [np.arange(left, min(right, spec.response_start), dtype=np.int32) for left, right in ranges]
            private = np.arange(main_size + spec.input_slice.start, main_size + spec.input_slice.stop, dtype=np.int32)
            indices.extend((*main, private))
            query_lengths.append(len(private))
            key_lengths.append(sum(map(len, main)) + len(private))
        cu_q = torch.from_numpy(np.cumsum([0, *query_lengths], dtype=np.int32)).to(device)
        cu_k = torch.from_numpy(np.cumsum([0, *key_lengths], dtype=np.int32)).to(device)
        batches.append(BranchBatch(block[0].input_slice.start, block[-1].input_slice.stop,
                                   torch.from_numpy(np.concatenate(indices)).to(device), cu_q, cu_k,
                                   max(query_lengths), max(key_lengths)))
    return batches


def _attention_projections(module, hidden, rotary):
    shape = (*hidden.shape[:2], -1, module.head_dim)
    q, gate = module.q_proj(hidden).view(*shape[:-1], 2 * module.head_dim).chunk(2, dim=-1)
    q = module.q_norm(q).transpose(1, 2)
    k = module.k_norm(module.k_proj(hidden).view(shape)).transpose(1, 2)
    v = module.v_proj(hidden).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *rotary)
    return q, k, v, gate.reshape(*hidden.shape[:2], -1)


def _native_attention_output(module, output, gate):
    return module.o_proj(output.reshape(gate.shape).contiguous() * gate.sigmoid())


def _flash_branch(query, key, value, batch, scaling, deterministic):
    from flash_attn import flash_attn_varlen_func

    with torch.profiler.record_function("dagger.attention.expert_block"):
        return flash_attn_varlen_func(
            query[batch.start:batch.end].contiguous(),
            key.index_select(0, batch.indices),
            value.index_select(0, batch.indices),
            batch.cu_q, batch.cu_k, batch.max_q, batch.max_k,
            dropout_p=0.0, softmax_scale=scaling, causal=True, deterministic=deterministic,
        )


def _attention_layer(module, main, side, specs, rotary, side_rotary, windows, main_layout,
                     branch_layout, backend, deterministic):
    q, k, v, gate = _attention_projections(module, main, rotary)
    primary = sft_attention(q, k, v, module.scaling, main_layout, backend, deterministic)
    bq, bk, bv, bgate = _attention_projections(module, side, side_rotary)
    if backend == "sparse":
        # Each block rematerializes its gathered BF16 keys and values in backward.
        key = torch.cat((k, bk), dim=2)[0].transpose(0, 1)
        value = torch.cat((v, bv), dim=2)[0].transpose(0, 1)
        query = bq[0].transpose(0, 1)
        outputs = []
        for batch in branch_layout:
            fn = partial(_flash_branch, batch=batch, scaling=module.scaling, deterministic=deterministic)
            output = checkpoint(fn, query, key, value, use_reentrant=False) if torch.is_grad_enabled() else fn(query, key, value)
            outputs.append(output)
        branches = torch.cat(outputs).unsqueeze(0)
    else:
        outputs = []
        for spec in specs:
            ranges = windows[spec.step + 1].key_ranges
            keys, values = [
                torch.cat([*(main_kv[:, :, left:min(right, spec.response_start)] for left, right in ranges),
                           side_kv[:, :, spec.input_slice]], dim=2)
                for main_kv, side_kv in ((k, bk), (v, bv))
            ]
            query = bq[:, :, spec.input_slice]
            positions = torch.arange(keys.size(2), device=query.device)
            mask = positions[None, :] <= positions[-query.size(2):, None]
            repeat = q.size(1) // k.size(1)
            output = F.scaled_dot_product_attention(query, keys.repeat_interleave(repeat, dim=1),
                                                    values.repeat_interleave(repeat, dim=1),
                                                    attn_mask=mask, scale=module.scaling)
            outputs.append(output.transpose(1, 2))
        branches = torch.cat(outputs, dim=1)
    return _native_attention_output(module, primary, gate), _native_attention_output(module, branches, bgate)


def _decoder_layer(layer, main, side, mixer):
    main_out, side_out = mixer(layer.input_layernorm(main), layer.input_layernorm(side))
    main, side = main + main_out, side + side_out
    return (main + layer.mlp(layer.post_attention_layernorm(main)),
            side + layer.mlp(layer.post_attention_layernorm(side)))


def dagger_forward(model, sequence, backend="sparse", *, recompute=True, deterministic=True,
                   branch_block=16, trace=None):
    """Mix expert prefixes at every decoder layer and gather each expert CE predictor."""
    main = sequence.main
    if not sequence.branches:
        return supervised_forward(model, main, backend=backend, recompute=recompute,
                                  deterministic=deterministic, trace=trace)
    if frame_selection(model.navigation_config)["gamma"]:
        raise ValueError("DAgger branch training requires the S8N frame selector")
    if branch_block < 1 or backend not in ("dense", "sparse"):
        raise ValueError("Invalid branch attention configuration")

    text = model.backbone.model.language_model
    spec = model.memory_spec
    hidden, side = main.embeddings, sequence.embeddings
    rotary = text.rotary_emb(hidden, main.positions[1:])
    side_rotary = text.rotary_emb(side, sequence.positions[1:])
    scoring = dict(spec.scoring_pairs)
    recomputed = checkpoint_layers(len(main.groups), len(text.layers), spec.attention_layers, "full")
    windows = None
    gdn_layout = _gdn_layout(sequence.branches, hidden.size(1), hidden.device)
    for i, layer in enumerate(text.layers):
        if i in scoring:
            stats, state = layer_drift(hidden.detach(), layer, main.groups)
            priorities = drift_priority(stats, spec.statistic, spec.floor(i)).cpu().numpy()
            windows = build_windows(main.groups, spec, priorities)
            if trace is not None:
                trace[scoring[i]] = windows
                trace["scoring_state", i] = state.detach().clone()
            del stats, state
        if layer.layer_type == "linear_attention":
            mixer = partial(_gdn_layer, layer.linear_attn, layout=gdn_layout)
        else:
            main_layout = sparse_batches(windows, hidden.device) if backend == "sparse" else windows
            branch_layout = (_branch_batches(sequence.branches, windows, hidden.size(1), hidden.device, branch_block)
                             if backend == "sparse" else None)
            mixer = partial(_attention_layer, layer.self_attn, specs=sequence.branches,
                            rotary=rotary, side_rotary=side_rotary, windows=windows,
                            main_layout=main_layout, branch_layout=branch_layout, backend=backend,
                            deterministic=deterministic)
        fn = partial(_decoder_layer, layer, mixer=mixer)
        if recompute and torch.is_grad_enabled() and i in recomputed:
            hidden, side = checkpoint(fn, hidden, side, use_reentrant=False)
        else:
            hidden, side = fn(hidden, side)
    if trace is not None:
        trace["executed_hidden"] = hidden.detach().clone()
    selected = torch.cat((hidden[0], side[0])).index_select(0, sequence.prediction_rows)
    return model.backbone.lm_head(text.norm(selected))


def prefix_reference(model, sequence, backend="dense", *, recompute=False, match_shape=False):
    """Slow differentiable oracle that replays at most 16 executed prefixes.

    Optionally append zero padding to match the native CUDA GEMM and convolution
    shapes. The causal mask and causal recurrence keep padding outside all CE rows.
    """
    main = sequence.main
    if len(main.groups) > 16:
        raise ValueError("The prefix reference is restricted to 16 physical steps")
    branch_by_step = {branch.step: branch for branch in sequence.branches}
    outputs = []
    target_start = 0
    for i, (group, count) in enumerate(zip(main.groups, sequence.target_counts, strict=True)):
        start = group.response_start
        branch = branch_by_step.get(i)
        if branch is None:
            embedded = main.embeddings[:, :start + count - 1]
            positions = main.positions[..., :start + count - 1]
        else:
            embedded = torch.cat((main.embeddings[:, :start], sequence.embeddings[:, branch.input_slice]), dim=1)
            positions = torch.cat((main.positions[..., :start], sequence.positions[..., branch.input_slice]), dim=-1)
        groups = (*main.groups[:i], replace(group, end=embedded.size(1), target_count=count))
        if match_shape:
            # An expert input prefix is at most as long as the executed
            # response plus its EOS, including when execution was STOP.
            end = embedded.size(1)
            embedded = F.pad(embedded, (0, 0, 0, main.embeddings.size(1) - end))
            positions = torch.cat((positions, main.positions[..., end:]), dim=-1)
            groups = main.groups
        truncated = replace(main, embeddings=embedded, positions=positions, groups=groups,
                            prediction_rows=torch.arange(start - 1, start + count - 1, device=embedded.device),
                            targets=sequence.targets[target_start:target_start + count])
        target_start += count
        outputs.append(supervised_forward(model, truncated, backend=backend, recompute=recompute,
                                          return_predictor_hidden=True))
    return model.backbone.lm_head(torch.cat(outputs))
