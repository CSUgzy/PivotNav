"""Compare the segmented and batched ForkPO forwards on identical layer inputs."""

import argparse
from dataclasses import replace
from functools import partial
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from common import MODEL, PILOT
from phase1_inputs import CONFIG, save_json
from phase1_parity import recorded_frame_map, replay
from qwen_vl.runtime import load_checkpoint
from qwen_vl.stream.window_attention import _flash
from qwen_vl.stage3.native_policy_forward import (
    _attention_decoder, _gdn_decoder, _segments, _single_inputs, native_token_scores,
)
from qwen_vl.stage3.policy_forward import (
    _batched_hidden, batched_token_logs, candidates, rollout_windows,
)
from qwen_vl.training.adapters import add_adapters, configure_native
from qwen_vl.training.dagger_forward import (
    _attention_layer, _branch_batches, _branch_convolution, _decoder_layer, _gdn_inputs, _gdn_layer, _gdn_layout,
    _gdn_output, _attention_projections,
)
from qwen_vl.training.dagger_gdn import scan_with_boundaries
from qwen_vl.training.forward import Window, sft_attention, sparse_batches


def delta(a, b):
    diff = a.float() - b.float()
    return dict(rmse=float(diff.square().mean().sqrt()), max=float(diff.abs().max()),
                equal_fraction=float((a == b).float().mean()))


def sequence_scores(tokens, layout):
    expanded = torch.cat((tokens, tokens.new_zeros(1)))[layout.score_indices[:3]]
    raw = expanded[..., 0]
    for column in expanded.unbind(-1)[1:]:
        raw = raw + column
    return dict(raw=raw.tolist(), normalized=raw.log_softmax(-1).tolist(),
                token_logs=expanded.tolist())


def aligned_probe(layer, hidden, side, main, layout, physical_layout):
    """Test chunk alignment alone with zero-write padding at physical append boundaries."""
    padded_rows, next_row, new_indices = [], 0, {}
    for span, kind in _segments(main.groups):
        length = span.stop - span.start
        new_indices[span.start] = next_row
        padded_rows.extend(range(next_row, next_row + length))
        next_row += ((length + 63) // 64) * 64
    branches = tuple(replace(branch, response_start=new_indices[branch.response_start])
                     for branch in layout.branches)
    aligned = _gdn_layout(branches, next_row, hidden.device)
    rows = torch.tensor(padded_rows, device=hidden.device)
    mixer = layer.linear_attn

    def mix(primary, private):
        raw = mixer.in_proj_qkv(primary)
        conv = F.silu(mixer.conv1d(raw.transpose(1, 2))[..., :raw.size(1)]).transpose(1, 2)
        inputs = _gdn_inputs(mixer, primary, conv)
        side_inputs = _gdn_inputs(mixer, private, _branch_convolution(mixer, raw, private, physical_layout))
        padded = tuple(value.new_zeros((1, next_row, *value.shape[2:])).index_copy(1, rows, value)
                       for value in inputs)
        core, boundaries = scan_with_boundaries(padded, aligned.slots, len(aligned.boundaries))
        # Private branches now start at the end of a native observation segment.
        packed = tuple(value.new_zeros((1, sum(aligned.lengths), *value.shape[2:]))
                       .index_copy(1, aligned.expert_destinations, value) for value in side_inputs)
        q, k, v, g, beta = packed
        private_core, _ = mixer.chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=boundaries.index_select(0, aligned.initial_slots),
            use_qk_l2norm_in_kernel=True, cu_seqlens=aligned.cu_seqlens, cu_seqlens_cpu=aligned.cu_seqlens_cpu,
        )
        return _gdn_output(mixer, primary, core.index_select(1, rows)), _gdn_output(mixer, private, private_core)

    return _decoder_layer(layer, hidden, side, mix)


def core_trace(layer, hidden, side, main, layout, gdn_layout, forks):
    mixer = layer.linear_attn
    spans = list(_segments(main.groups))
    obs = [group.response_start - 1 for group in main.groups]
    base = layer.input_layernorm(hidden)
    raw = mixer.in_proj_qkv(base)
    conv = F.silu(mixer.conv1d(raw.transpose(1, 2))[..., :raw.size(1)]).transpose(1, 2)
    batch_inputs = _gdn_inputs(mixer, base, conv)
    side_base = layer.input_layernorm(side)
    sconv = _branch_convolution(mixer, raw, side_base, gdn_layout)
    side_inputs = _gdn_inputs(mixer, side_base, sconv)
    reference_raw = []
    reference_inputs = []
    native_with_reference_inputs = []
    native_with_shared_inputs = []
    single_step_kernel = []
    side_reference = {}
    tail = native_state = shared_state = None

    def run(inputs, prior, single):
        q, k, v, g, beta = inputs
        kernel = mixer.recurrent_gated_delta_rule if single else mixer.chunk_gated_delta_rule
        return kernel(q, k, v, g=g, beta=beta, initial_state=prior, output_final_state=True,
                      use_qk_l2norm_in_kernel=True)

    def main_convolution(local, tail):
        joined = local if tail is None else torch.cat((tail, local), dim=-1)
        width = mixer.conv_kernel_size
        updated = F.pad(joined, (width - joined.size(-1), 0))
        result = F.silu(mixer.conv1d(joined)[..., :joined.size(-1)])
        return result[..., -local.size(-1):].transpose(1, 2), updated

    for span, kind in spans:
        rows = layer.input_layernorm(hidden[:, span])
        local = mixer.in_proj_qkv(rows).transpose(1, 2)
        reference_raw.append(local.transpose(1, 2))
        single = span.stop - span.start == 1 and native_state is not None
        if single:
            inputs, tail = _single_inputs(mixer, rows, tail)
        else:
            convolved, tail = main_convolution(local, tail)
            inputs = _gdn_inputs(mixer, rows, convolved)
        reference_inputs.append(inputs)
        out, native_state = run(inputs, native_state, single)
        shared_inputs = [part[:, span].contiguous() for part in batch_inputs]
        prior = shared_state
        shared, shared_state = run(shared_inputs, prior, single)
        if single:
            chunk, chunk_state = run(shared_inputs, prior, False)
            single_step_kernel.append(dict(logical_row=span.start, output=delta(chunk, shared),
                                           state=delta(chunk_state, shared_state)))
        native_with_reference_inputs.append(out)
        native_with_shared_inputs.append(shared)
        if kind == "observation":
            for branch in forks[obs.index(span.stop - 1)]:
                state, prior = native_state, tail
                for row in range(branch.input_slice.start, branch.input_slice.stop):
                    prepared, prior = _single_inputs(mixer, layer.input_layernorm(side[:, row:row + 1]), prior)
                    private_out, state = run(prepared, state, True)
                    side_reference[row] = prepared, private_out
    batch_core, bounds = scan_with_boundaries(batch_inputs, gdn_layout.slots, len(gdn_layout.boundaries))
    packed = []
    for traced, other in zip(batch_inputs, side_inputs, strict=True):
        field = traced.new_empty((sum(gdn_layout.lengths), *traced.shape[2:]))
        field.index_copy_(0, gdn_layout.replay_destinations, traced[0].index_select(0, gdn_layout.replay_rows))
        field.index_copy_(0, gdn_layout.expert_destinations, other[0])
        packed.append(field.unsqueeze(0))
    q, k, v, g, beta = packed
    private_batch, _ = mixer.chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=bounds.index_select(0, gdn_layout.initial_slots),
        use_qk_l2norm_in_kernel=True, cu_seqlens=gdn_layout.cu_seqlens, cu_seqlens_cpu=gdn_layout.cu_seqlens_cpu,
    )
    reference = [torch.cat(field, dim=1) for field in zip(*reference_inputs, strict=True)]
    native_reference = torch.cat(native_with_reference_inputs, dim=1)
    native_shared = torch.cat(native_with_shared_inputs, dim=1)
    private_reference = [torch.cat(fields, dim=1) for fields in
                         zip(*(side_reference[row][0] for row in range(side.size(1))), strict=True)]
    private_core = torch.cat([side_reference[row][1] for row in range(side.size(1))], dim=1)

    def breakdown(first, second, indices):
        return [delta(first[:, index], second[:, index]) for index in indices]

    fields = ("q_after_conv", "k_after_conv", "v_after_conv", "decay", "beta")
    return dict(
        qkv_before_conv=delta(raw, torch.cat(reference_raw, dim=1)),
        after_conv_and_gates={name: delta(x, y) for name, x, y in zip(fields, batch_inputs, reference)},
        private_inputs={name: delta(x, y) for name, x, y in zip(fields, side_inputs, private_reference)},
        observation_core_same_inputs=breakdown(batch_core, native_shared, obs),
        observation_core_projection_only=breakdown(native_shared, native_reference, obs),
        private_core_total=delta(private_batch.index_select(1, gdn_layout.expert_destinations), private_core),
        single_token_chunk_vs_recurrent=single_step_kernel,
    )


def attention_trace(layer, hidden, side, main, layout, rotary, side_rotary, windows):
    mixer = layer.self_attn
    base = layer.input_layernorm(hidden)
    q, k, v, gate = _attention_projections(mixer, base, rotary)
    parts = [_attention_projections(mixer, layer.input_layernorm(hidden[:, span]),
                                    tuple(field[:, span] for field in rotary))
             for span, _ in _segments(main.groups)]
    exact = [torch.cat(fields, dim=2 if i < 3 else 1)
             for i, fields in enumerate(zip(*parts, strict=True))]
    batch_attended = sft_attention(q, k, v, mixer.scaling, sparse_batches(windows, hidden.device), "sparse")
    pieces = []
    append_windows = []
    for span, _ in _segments(main.groups):
        window = next(w for w in windows if w.query_start <= span.start < w.query_end)
        visible = tuple((left, min(right, span.stop)) for left, right in window.key_ranges if left < span.stop)
        append_windows.append(Window(span.start, span.stop, visible, window.frames))
        keys = [torch.cat([values[:, :, left:right] for left, right in visible], dim=2)
                for values in (k, v)]
        pieces.append(_flash(q[:, :, span], *keys, mixer.scaling))
    exact_attended = torch.cat(pieces, dim=1)
    packed_appends = sft_attention(q, k, v, mixer.scaling, sparse_batches(append_windows, hidden.device), "sparse")
    private_batches = _branch_batches(layout.branches, windows, hidden.size(1), hidden.device, 16)
    packed_keys = torch.cat([b.indices for b in private_batches]).cpu().tolist()
    # Construct the expected online residency directly from logical positions.
    expected_keys = []
    for branch in layout.branches:
        window = windows[branch.step + 1]
        expected_keys.extend(row for left, right in window.key_ranges
                             for row in range(left, min(right, branch.response_start)))
        expected_keys.extend(range(hidden.size(1) + branch.input_slice.start,
                                   hidden.size(1) + branch.input_slice.stop))
    private_rope = all(torch.equal(
        layout.positions[..., branch.input_slice],
        main.positions[..., branch.response_start:branch.response_start + 1] +
        torch.arange(branch.input_slice.stop - branch.input_slice.start, device=hidden.device),
    ) for branch in layout.branches)
    private_fields = _attention_projections(mixer, layer.input_layernorm(side), side_rotary)
    private_segments = [_attention_projections(mixer, layer.input_layernorm(side[:, i:i + 1]),
                                               tuple(field[:, i:i + 1] for field in side_rotary))
                        for i in range(side.size(1))]
    private_exact = [torch.cat(fields, dim=2 if i < 3 else 1)
                     for i, fields in enumerate(zip(*private_segments, strict=True))]
    fields = ("q_rope", "k_rope", "v", "gate")
    return dict(
        attention_projected={name: delta(a, b) for name, a, b in zip(fields, (q, k, v, gate), exact)},
        private_attention_projected={name: delta(a, b) for name, a, b in zip(fields, private_fields, private_exact)},
        attention_core_same_projected=[delta(batch_attended[:, g.response_start - 1],
                                             exact_attended[:, g.response_start - 1]) for g in main.groups],
        attention_core_same_append_shape=[delta(packed_appends[:, g.response_start - 1],
                                                exact_attended[:, g.response_start - 1]) for g in main.groups],
        private_key_indices_match=packed_keys == expected_keys, private_mrope_match=private_rope,
    )


@torch.no_grad()
def compare(model, serializer, record):
    main, executed, actions, _ = replay(record, "main", model, serializer, 1, diagnostic_limit=3)
    layout = candidates(model, serializer, main, executed)
    retained = recorded_frame_map(actions)
    text = model.backbone.model.language_model
    spec = model.memory_spec
    forks = [[] for _ in main.groups]
    for branch in layout.branches:
        forks[branch.step].append(branch)
    original, alt = main.embeddings, layout.embeddings
    native_main, native_side = original, alt
    batch_main, batch_side = original, alt
    rotary = text.rotary_emb(original, main.positions[1:])
    side_rotary = text.rotary_emb(alt, layout.positions[1:])
    gdn = _gdn_layout(layout.branches, original.size(1), original.device)
    layer_data = []
    hybrids = {name: (original, alt) for name in ("packed_gdn_only", "packed_attention_only", "aligned_gdn")}
    frame_structure = {}
    rows = layout.predictors[layout.score_indices[:, :, 0]]
    for index, layer in enumerate(text.layers):
        kind = layer.layer_type
        local = {}
        if kind == "linear_attention":
            native = partial(_gdn_decoder, layer, groups=main.groups, forks=forks, pack_size=0)
            batch = partial(_decoder_layer, layer, mixer=partial(_gdn_layer, layer.linear_attn, layout=gdn))
            local = core_trace(layer, native_main, native_side, main, layout, gdn, forks)
        else:
            windows = rollout_windows(main.groups, spec, retained[str(index)])
            native = partial(_attention_decoder, layer, groups=main.groups, forks=forks, rotary=rotary,
                             side_rotary=side_rotary, windows=windows)
            batch = partial(_decoder_layer, layer, mixer=partial(
                _attention_layer, layer.self_attn, specs=layout.branches, rotary=rotary, side_rotary=side_rotary,
                windows=windows, main_layout=sparse_batches(windows, original.device),
                branch_layout=_branch_batches(layout.branches, windows, original.size(1), original.device, 16),
                backend="sparse", deterministic=True,
            ))
            local = attention_trace(layer, native_main, native_side, main, layout, rotary, side_rotary, windows)
            frame_structure[str(index)] = [dict(frames=window.frames, key_ranges=window.key_ranges)
                                           for window in windows]
        local_main, local_side = batch(native_main, native_side)
        if kind == "linear_attention":
            aligned_main, aligned_side = aligned_probe(layer, native_main, native_side, main, layout, gdn)
        native_main, native_side = native(native_main, native_side)
        batch_main, batch_side = batch(batch_main, batch_side)
        if kind == "linear_attention":
            local["aligned_chunk_same_input_main"] = [
                delta(native_main[0, row[0]], aligned_main[0, row[0]]) for row in rows]
            local["aligned_chunk_same_input_private"] = delta(native_side, aligned_side)
        hybrids["packed_gdn_only"] = (batch if kind == "linear_attention" else native)(*hybrids["packed_gdn_only"])
        hybrids["packed_attention_only"] = (native if kind == "linear_attention" else batch)(
            *hybrids["packed_attention_only"])
        hybrids["aligned_gdn"] = (
            aligned_probe(layer, *hybrids["aligned_gdn"], main, layout, gdn) if kind == "linear_attention"
            else batch(*hybrids["aligned_gdn"]))
        layer_data.append(dict(
            index=index, kind=kind, **local,
            same_input_main=[delta(native_main[0, row[0]], local_main[0, row[0]]) for row in rows],
            accumulated_main=[delta(native_main[0, row[0]], batch_main[0, row[0]]) for row in rows],
            same_input_private=delta(native_side, local_side),
            accumulated_private=delta(native_side, batch_side),
        ))
    exact = torch.cat((native_main[0], native_side[0]))
    fast = torch.cat((batch_main[0], batch_side[0]))
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        high = _batched_hidden(model, main, layout, "sparse", None, False, 16, retained)
        high_scores = sequence_scores(batched_token_logs(model, high, layout, 128, False), layout)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous
    return dict(
        uid=record["row"]["uid"], observed=[a["raw_sequence_log_probs"] for a in actions],
        codes=serializer.action_ids, executed=executed,
        predictors=layout.predictors.tolist(), targets=layout.targets.tolist(),
        score_indices=layout.score_indices.tolist(), side_positions=layout.positions.tolist(),
        attention_windows=frame_structure, layers=layer_data,
        native=sequence_scores(native_token_scores(model, exact, layout), layout),
        native_hidden_batched_head=sequence_scores(batched_token_logs(model, exact, layout, 128, False), layout),
        batched_hidden_native_head=sequence_scores(native_token_scores(model, fast, layout), layout),
        batched=sequence_scores(batched_token_logs(model, fast, layout, 128, False), layout),
        batched_no_reduced_precision_reduction=high_scores,
        **{name: sequence_scores(batched_token_logs(model, torch.cat((primary[0], private[0])),
                                                    layout, 128, False), layout)
           for name, (primary, private) in hybrids.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(CONFIG["seed"])
    model, serializer = load_checkpoint(PILOT, MODEL)
    model.eval()
    add_adapters(model, CONFIG["lora_rank"], CONFIG["lora_alpha"])
    configure_native(model, "gdn")
    result = compare(model, serializer, json.loads(args.record.read_text()))
    save_json(args.out, result)
    print({name: value["raw"] for name, value in result.items() if isinstance(value, dict) and "raw" in value})


if __name__ == "__main__":
    main()
