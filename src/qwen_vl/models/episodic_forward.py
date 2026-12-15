"""Streaming language forward for the GlanceNav memory (same native parameters).

It reproduces ``Qwen3_5TextModel.forward`` of the pinned Transformers 5.11.0
for one unpadded cached append: identical embeddings, 3-axis MRoPE handling,
causal/linear masks, decoder-layer calls and final norm.  The only addition:
before each scoring GDN layer ``l-1``, a pure ``torch.no_grad`` side pass
(``memory/drift.py``) reads that layer's input to compute the frame priority
used later by attention layer ``l``.  The memory state then decides which
old K/V rows stay resident (``memory/state.py``).

``NATIVE_FORWARD_SHA256`` pins the native forward this mirrors.
"""
import hashlib
import inspect
from qwen_vl.memory.query import decoder_with_frame_keys
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5 import modeling_qwen3_5 as native

NATIVE_FORWARD_SHA256 = 'e56d7184954e7b1fc7f3bcc0120b38ea684c620e0b568fd687f41e1bcf9816db'


def native_forward_fingerprint():
    source = inspect.getsource(native.Qwen3_5TextModel.forward)
    source += inspect.getsource(native.Qwen3_5DecoderLayer.forward)
    source += inspect.getsource(native.Qwen3_5GatedDeltaNet.forward)
    return hashlib.sha256(source.encode()).hexdigest()


def check_native_source(expected=None):
    actual = native_forward_fingerprint()
    if expected is not None and actual != expected:
        raise RuntimeError(f'Native Qwen3.5 forward changed: {actual} != {expected}')
    return actual


def episodic_text_forward(text_model, inputs_embeds, position_ids, spec, *, past_key_values,
                          memory):
    """Append one block to the cache; return its last hidden state [1, T, width]."""
    config = text_model.config
    if inputs_embeds.shape[0] != 1:
        raise ValueError('Episodic forward requires one unpadded episode')
    if position_ids.ndim != 3 or position_ids.shape[0] != 4:
        raise ValueError('Expected logical + 3-axis multimodal positions')
    if memory is None or past_key_values is None:
        raise ValueError('Streaming append needs the session memory state and cache')
    text_position_ids, mrope_position_ids = position_ids[0], position_ids[1:]

    causal_mask = create_causal_mask(
        config=config, inputs_embeds=inputs_embeds, attention_mask=None,
        past_key_values=past_key_values, position_ids=text_position_ids)
    linear_mask = text_model._update_linear_attn_mask(None, past_key_values)
    hidden = inputs_embeds
    position_embeddings = text_model.rotary_emb(hidden, mrope_position_ids)

    scorer_layers = {gdn: attention for gdn, attention in spec.scoring_pairs}
    short_response = (memory.fast and memory.segment_kind == 'response_close'
                      and inputs_embeds.is_cuda and 1 < inputs_embeds.shape[1] <= 4)
    for index, decoder_layer in enumerate(text_model.layers[:config.num_hidden_layers]):
        kind = config.layer_types[index]
        if index in scorer_layers:
            memory.score_append(index, scorer_layers[index], hidden.detach()[0])
        layer_kwargs = dict(
            position_embeddings=position_embeddings,
            attention_mask=linear_mask if kind == 'linear_attention' else causal_mask,
            position_ids=text_position_ids,
            past_key_values=past_key_values,
            use_cache=True,
            stream_append=True,
        )
        if short_response and kind == 'linear_attention' and native.fused_recurrent_gated_delta_rule is not None:
            mixer = decoder_layer.linear_attn
            chunk = mixer.chunk_gated_delta_rule
            mixer.chunk_gated_delta_rule = native.fused_recurrent_gated_delta_rule
            try:
                hidden = decoder_layer(hidden, **layer_kwargs)
            finally:
                mixer.chunk_gated_delta_rule = chunk
        elif (kind == 'full_attention' and memory.query is not None
              and memory.segment_kind in ('prefix', 'observation')):
            group = memory.groups[-1] if memory.segment_kind == 'observation' else None

            def record(module, query, key, pre_rotary):
                memory.query.record(module, query, key, pre_rotary, memory.segment_kind, group)

            hidden = decoder_with_frame_keys(decoder_layer, hidden, callback=record, **layer_kwargs)
        else:
            hidden = decoder_layer(hidden, **layer_kwargs)
    return text_model.norm(hidden)
