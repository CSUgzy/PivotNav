"""Thin native Qwen3.5 bridge for streaming navigation inference."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from qwen_vl.memory.contract import parse_memory_spec
from qwen_vl.models.episodic_forward import (
    NATIVE_FORWARD_SHA256, check_native_source, episodic_text_forward)
from qwen_vl.stream.timing import timed


class GlanceNavForNavigation(nn.Module):
    def _apply(self, fn, recurse=True):
        # Module-wide casts (e.g. ``.bfloat16()``) would also round the
        # non-persistent rotary frequencies; the checkpoints were trained and
        # evaluated with them in FP32, so keep them in FP32.
        preserved = [
            (module, name, value)
            for module in self.modules()
            for name, value in module._buffers.items()
            if name in ("inv_freq", "original_inv_freq") and value is not None
        ]
        result = super()._apply(fn, recurse=recurse)
        for module, name, value in preserved:
            module._buffers[name] = value.to(
                device=module._buffers[name].device, dtype=torch.float32
            )
        return result

    def __init__(self, backbone, navigation_config):
        super().__init__()
        self.backbone = backbone
        self.config = backbone.config
        self.navigation_config = navigation_config
        self.output_mode = navigation_config["model"]["output_mode"]
        if self.output_mode != "qwen_text":
            raise ValueError(f"Unsupported output mode {self.output_mode!r}")
        self.backbone.model.visual.requires_grad_(False)
        self.backbone.model.visual.eval()
        self.memory_spec = parse_memory_spec(navigation_config, backbone.config.text_config)
        check_native_source(NATIVE_FORWARD_SHA256)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.model.visual.eval()
        return self

    def embed(self, input_ids, pixel_values=None, image_grid_thw=None, *, vision_microbatch=None):
        embeddings = self.backbone.model.language_model.embed_tokens(input_ids)
        if pixel_values is not None:
            features = []
            offset = 0
            count = vision_microbatch or self.navigation_config["runtime"]["vision_microbatch_images"]
            with timed(self, "vision_encoder"):
                for start in range(0, len(image_grid_thw), count):
                    grid = image_grid_thw[start : start + count]
                    patches = int(grid.prod(-1).sum())
                    pixels = pixel_values[offset : offset + patches]
                    features.extend(self._image_features(pixels, grid))
                    offset += patches
            features = torch.cat(features, dim=0).to(embeddings)
            mask = (
                input_ids.eq(self.config.image_token_id)
                .unsqueeze(-1)
                .expand_as(embeddings)
            )
            if int(mask.sum()) != features.numel():
                raise ValueError("Image feature/token count mismatch")
            embeddings = embeddings.masked_scatter(mask, features)
        return embeddings

    def _image_features(self, pixels, grid):
        native = self.backbone.model
        merger = native.visual.merger
        if not torch.is_grad_enabled() or not any(p.requires_grad for p in merger.parameters()):
            with torch.no_grad():
                return native.get_image_features(pixels, grid).pooler_output
        features = _frozen_vision_features(native.visual, pixels, grid)
        merged = checkpoint(merger, features, use_reentrant=False, preserve_rng_state=False)
        return (merged,)

    def append(self, input_ids, mm_token_type_ids, position_ids, cache, memory,
               pixel_values=None, image_grid_thw=None):
        """Append one block to the streaming cache; return its last hidden state."""
        embeddings = self.embed(input_ids, pixel_values, image_grid_thw)
        stage = (
            "streaming_language_model_append"
            if pixel_values is not None
            else "feedback_language_model_append"
        )
        with timed(self, stage):
            return episodic_text_forward(
                self.backbone.model.language_model, embeddings, position_ids,
                self.memory_spec, past_key_values=cache, memory=memory)


@torch.no_grad()
def _frozen_vision_features(visual, pixels, grid):
    """Qwen3.5-ViT 5.11.0 forward up to its patch merger."""
    from transformers.vision_utils import (
        get_vision_bilinear_indices_and_weights, get_vision_cu_seqlens, get_vision_position_ids,
    )

    indices, weights = get_vision_bilinear_indices_and_weights(
        grid, num_grid_per_side=visual.num_grid_per_side,
        spatial_merge_size=visual.spatial_merge_size)
    positions = get_vision_position_ids(grid, visual.spatial_merge_size)
    lengths = get_vision_cu_seqlens(grid)
    hidden = visual.patch_embed(pixels.to(visual.dtype))
    hidden = hidden + (visual.pos_embed(indices) * weights[:, :, None]).sum(0).to(hidden.dtype)
    rotary = visual.rotary_pos_emb(positions).reshape(len(hidden), -1)
    embedding = torch.cat((rotary, rotary), dim=-1)
    embedding = (embedding.cos(), embedding.sin())
    for block in visual.blocks:
        hidden = block(hidden, cu_seqlens=lengths, position_embeddings=embedding)
    return hidden
