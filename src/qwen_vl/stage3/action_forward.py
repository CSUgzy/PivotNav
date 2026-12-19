"""Batched one-token response depths over a shared Stage 3 observation."""

from functools import lru_cache
from math import ceil

import torch

from qwen_vl.stream.cache import assert_state_dtypes, kv_length
from qwen_vl.stage3.native_policy_forward import _single_inputs
from qwen_vl.training.dagger_forward import _attention_projections, _gdn_output, _native_attention_output


@lru_cache(maxsize=512)
def native_attention_splits(rows, width, heads, sm_count):
    """FlashAttention 2.8.3 split-KV decision for one cached query in batch 1."""
    block = 256 if width <= 64 else 128 if width <= 128 else 64
    blocks = ceil(rows / block)
    slots = sm_count * 2
    if heads >= .8 * slots:
        return 1
    efficiencies = {}
    for splits in range(1, min(128, slots, blocks) + 1):
        if splits == 1 or ceil(blocks / splits) != ceil(blocks / (splits - 1)):
            waves = heads * splits / slots
            efficiencies[splits] = waves / ceil(waves)
    best = max(efficiencies.values())
    return next(splits for splits, efficiency in efficiencies.items() if efficiency >= .85 * best)


def _flash(q, k, v, scaling):
    from flash_attn import flash_attn_with_kvcache

    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    splits = native_attention_splits(k.shape[-2], q.shape[-1], k.shape[1], sm_count)
    return flash_attn_with_kvcache(
        q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous(),
        softmax_scale=scaling, causal=True, num_splits=splits,
    )


def response_depth(session, tokens, parent=None, parents=None):
    """Return hidden states and private response cache rows for one trie depth."""
    model = session.model.backbone.model.language_model
    device = next(model.parameters()).device
    ids = torch.tensor(tokens, device=device).unsqueeze(1)
    hidden = model.embed_tokens(ids)
    offset = int(parent is not None)
    mrope = torch.full((3, len(tokens), 1), session.positions.mrope_cursor + offset,
                       dtype=torch.long, device=device)
    rotary = model.rotary_emb(hidden, mrope)
    private, scorer_inputs = [], {}
    for index, layer in enumerate(model.layers[:model.config.num_hidden_layers]):
        entry = session.cache.layers[index]
        if index in session.memory.scorers:
            scorer_inputs[index] = hidden
        normalized = [layer.input_layernorm(row) for row in hidden.split(1)]
        if layer.layer_type == "linear_attention":
            if parent is None:
                conv = entry.conv_states.expand(len(tokens), -1, -1)
                recurrent = entry.recurrent_states.expand(len(tokens), -1, -1, -1).contiguous()
            else:
                conv, recurrent = parent[1][index]
                conv = conv.index_select(0, parents)
                recurrent = recurrent.index_select(0, parents)
            mixer = layer.linear_attn
            rows = normalized
            # Native BF16 one-row projections can round differently from a
            # three-row GEMM. Keep their shape and batch the recurrence itself.
            inputs, tails = zip(*(_single_inputs(mixer, row, tail) for row, tail in zip(rows, conv.split(1))))
            q, k, v, decay, beta = (torch.cat(parts, dim=0) for parts in zip(*inputs))
            core, state = mixer.recurrent_gated_delta_rule(q, k, v, g=decay, beta=beta, initial_state=recurrent,
                                                           output_final_state=True, use_qk_l2norm_in_kernel=True)
            mixed = torch.cat([_gdn_output(mixer, row, out) for row, out in zip(rows, core.split(1))])
            private.append((torch.cat(tails), state))
        else:
            attention = layer.self_attn
            projected = [_attention_projections(attention, row, (rotary[0][i:i + 1], rotary[1][i:i + 1]))
                         for i, row in enumerate(normalized)]
            q, k, v, gate = (torch.cat(parts, dim=0) for parts in zip(*projected))
            if parent is not None:
                previous_k, previous_v = parent[1][index]
                k = torch.cat((previous_k.index_select(0, parents), k), dim=-2)
                v = torch.cat((previous_v.index_select(0, parents), v), dim=-2)
            private.append((k, v))
            keys = torch.cat((entry.keys.expand(len(tokens), -1, -1, -1), k), dim=-2)
            values = torch.cat((entry.values.expand(len(tokens), -1, -1, -1), v), dim=-2)
            output = _flash(q, keys, values, attention.scaling)
            mixed = torch.cat([_native_attention_output(attention, row, g)
                               for row, g in zip(output.split(1), gate.split(1))])
        hidden = hidden + mixed
        hidden = torch.cat([row + layer.mlp(layer.post_attention_layernorm(row)) for row in hidden.split(1)])
    return torch.cat([model.norm(row) for row in hidden.split(1)]), private, scorer_inputs


def commit_leaf(session, depths, slots):
    """Install only the selected response rows, then leave EOS to native append."""
    length = len(slots)
    memory = session.memory
    start = session.positions.logical_token_count
    memory.begin_append("response_token", start, length)
    for depth, slot in zip(depths, slots):
        for index, hidden in depth[2].items():
            memory.scorers[index].append(hidden[slot], "response_token")
    for index, entry in enumerate(session.cache.layers):
        first, second = depths[-1][1][index]
        slot = slots[-1]
        if index in memory.attention_layers:
            entry.keys = torch.cat((entry.keys, first[slot:slot + 1]), dim=-2)
            entry.values = torch.cat((entry.values, second[slot:slot + 1]), dim=-2)
        else:
            entry.conv_states.copy_(first[slot:slot + 1])
            entry.recurrent_states.copy_(second[slot:slot + 1])
    session.positions.logical_token_count += length
    session.positions.mrope_cursor += length
    memory.end_append(session.cache)
    assert_state_dtypes(session.cache)
    if kv_length(session.cache) > session.cfg["memory"]["kv_guard_tokens"]:
        raise ValueError("Resident KV exceeds declared guard")


def forced_response(session, tokens):
    """Write a known response in one layer traversal with native segment boundaries."""
    model = session.model.backbone.model.language_model
    memory, cache = session.memory, session.cache
    device = next(model.parameters()).device
    segments = [[token] for token in tokens[:-1]] + [[tokens[-1], *session.serializer.separator]]
    start = session.positions.logical_token_count
    length = sum(map(len, segments))
    embeds = model.embed_tokens(torch.tensor([sum(segments, [])], device=device))
    coords = session.positions.append_local(
        torch.arange(length, device=device).view(1, 1, -1).expand(3, 1, -1),
        local_max=length - 1,
    )
    blocks = list(embeds.split(list(map(len, segments)), dim=1))
    positions = coords.split(list(map(len, segments)), dim=-1)
    rotary = [model.rotary_emb(block, pos[1:]) for block, pos in zip(blocks, positions)]
    kinds = ["response_token"] * (len(segments) - 1) + ["response_close"]
    for index, layer in enumerate(model.layers[:model.config.num_hidden_layers]):
        for j, (block, pos, rotation, kind) in enumerate(zip(blocks, positions, rotary, kinds)):
            if index in memory.scorers:
                memory.scorers[index].append(block[0], kind)
            blocks[j] = layer(block, position_embeddings=rotation, attention_mask=None, position_ids=pos[0],
                              past_key_values=cache, use_cache=True, stream_append=True)
    memory.begin_append("response_close", start, length)
    memory.end_append(cache)
    assert_state_dtypes(cache)
    if kv_length(cache) > session.cfg["memory"]["kv_guard_tokens"]:
        raise ValueError("Resident KV exceeds declared guard")
