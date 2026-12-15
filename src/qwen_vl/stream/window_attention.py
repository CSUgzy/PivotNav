"""Attention dispatch for the memory-managed streaming cache and SFT.

The session evicts expired rows before every new step, so each append attends
causally to every resident key (bottom-right causal alignment).
"""
from transformers import AttentionInterface

# Attention implementation name stored in every checkpoint's navigation.json.
ATTENTION_NAME = "glancenav_step_attention"


def _flash(q, k, v, scaling):
    from flash_attn import flash_attn_func
    return flash_attn_func(
        q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(), dropout_p=0.0,
        softmax_scale=scaling, causal=True,
    )


def step_flash_attention(
    module,
    query,
    key,
    value,
    attention_mask,
    scaling=None,
    dropout=0.0,
    stream_append=False,
    sft_windows=None,
    sft_backend=None,
    sft_deterministic=True,
    frame_keys=None,
    **kwargs
):
    if attention_mask is not None or query.shape[0] != 1 or dropout:
        raise ValueError("Episodic attention requires unpadded batch 1 and dropout=0")
    if frame_keys is not None:
        dynamic_windows = frame_keys(module, query, key)
        if not stream_append:
            sft_windows = dynamic_windows
    if sft_windows is not None and not stream_append:
        from qwen_vl.training.forward import sft_attention

        return sft_attention(query, key, value, scaling, sft_windows, sft_backend,
                             sft_deterministic), None
    if not stream_append:
        raise ValueError("This release implements cached streaming appends only")
    return _flash(query, key, value, scaling), None


def register_window_attention():
    # HF 5.11 interprets any name containing "flash" as an external FA loader.
    AttentionInterface.register(ATTENTION_NAME, step_flash_attention)
