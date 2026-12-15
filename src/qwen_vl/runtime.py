"""Validated model and checkpoint loading for streaming evaluation."""

import json
from pathlib import Path
import torch
import transformers
from qwen_vl.data.episode_serializer import EpisodeSerializer
from qwen_vl.models.nav_model import GlanceNavForNavigation
from qwen_vl.stream.window_attention import register_window_attention


def load_model(cfg, model_path=None, *, device=0):
    """Base Qwen3.5-4B (``model_path`` or the pinned Hub revision) wrapped for navigation."""
    if transformers.__version__ != "5.11.0":
        raise RuntimeError("GlanceNav evaluation requires the verified Transformers 5.11.0")
    torch.cuda.set_device(device)
    register_window_attention()
    source = model_path or cfg["model"]["backbone"]
    revision = None if Path(source).exists() else cfg["model"]["revision"]
    backbone = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        source,
        revision=revision,
        dtype=torch.bfloat16,
        attn_implementation={
            "text_config": cfg["runtime"]["text_attention"],
            "vision_config": cfg["runtime"]["vision_attention"],
        },
        device_map={"": f"cuda:{device}"},
    )
    for layer in backbone.model.language_model.layers:
        if hasattr(layer, "linear_attn"):
            for name in ("chunk_gated_delta_rule", "recurrent_gated_delta_rule"):
                fn = getattr(layer.linear_attn, name)
                if not fn.__module__.startswith("fla."):
                    raise RuntimeError(f"Unapproved GDN fallback: {name} {fn}")
    processor = transformers.AutoProcessor.from_pretrained(source, revision=revision)
    serializer = EpisodeSerializer(processor, cfg)
    return GlanceNavForNavigation(backbone, cfg), serializer


def load_checkpoint(path, model_path=None, *, device=0):
    """Load a GlanceNav checkpoint directory and verify its contract."""
    from safetensors.torch import load_model as load_safetensors

    metadata = json.loads((Path(path) / "navigation.json").read_text())
    model, serializer = load_model(metadata["config"], model_path, device=device)
    if serializer.metadata() != metadata:
        raise ValueError("Checkpoint tokenizer/serializer/codec contract differs")
    weights = Path(path) / "model.safetensors"
    if weights.exists():
        load_safetensors(model, str(weights), strict=True)
    else:
        model.load_state_dict(
            torch.load(
                Path(path) / "pytorch_model.bin", map_location="cpu", weights_only=True
            ),
            strict=True,
        )
    return model, serializer
