"""Causal, query-conditioned frame selection shared by SFT and streaming."""
from copy import copy
import hashlib

import numpy as np
import torch
from torch.nn.functional import normalize

from qwen_vl.memory.contract import QUERY_GAMMA, VISUAL_TOKENS_PER_GROUP
SELECTOR_MODES = ("s8n", "query", "shuffled")


def frame_selection(config, override="checkpoint"):
    if override == "checkpoint":
        return config["memory"].get("frame_selection", {"mode": "s8n", "gamma": 0.0})
    if override not in SELECTOR_MODES:
        raise ValueError(f"Unknown frame selector {override}")
    return {"mode": override, "gamma": 0.0 if override == "s8n" else QUERY_GAMMA}


def query_weights(query, rotated_prefix, scale):
    """Use native post-RoPE Q/K with each query head assigned to its KV head."""
    heads, tokens, width = rotated_prefix.shape
    groups = query.shape[0] // heads
    query = query.float().reshape(heads, groups, -1, width)
    logits = torch.einsum("hgtd,hpd->hgtp", query, rotated_prefix.float()) * scale
    return logits.softmax(dim=-1).mean(dim=(0, 1))


def frame_similarity(frame_keys, prefix_keys):
    """Compare pre-RoPE mean visual keys with instruction keys within each KV head."""
    frames = normalize(frame_keys.float(), dim=-1)
    prefix = normalize(prefix_keys.float(), dim=-1)
    return torch.einsum("hfd,hpd->fp", frames, prefix) / frames.shape[0]


def competition_scores(drift, relevance, gamma):
    def minmax(values):
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite query selector inputs")
        spread = np.ptp(values)
        return (values - values.min()) / spread if spread > 1e-6 else np.zeros_like(values)

    return minmax(drift) + gamma * minmax(relevance)


def decoder_with_frame_keys(decoder, hidden, *, callback, **kwargs):
    """Expose native K after k_norm and before the rotary transform to the selector."""
    pre_rotary = []

    def capture(_norm, _input, key):
        pre_rotary.append(key.detach()[0].transpose(0, 1))

    def select(module, query, key):
        return callback(module, query[0].detach(), key[0].detach(), pre_rotary[0])

    with decoder.self_attn.k_norm.register_forward_hook(capture):
        return decoder(hidden, frame_keys=select, **kwargs)


class QueryMemory:
    """Selector state. Stored tensors are immutable and safe to share across clones."""

    def __init__(self, selector, prefix_rows, uid, seed):
        self.selector = selector
        self.prefix_rows = prefix_rows
        self.uid = uid
        self.seed = seed
        self.prefix = {}
        self.weights = {}
        self.similarity = {}

    def clone(self):
        result = copy(self)
        result.prefix = self.prefix.copy()
        result.weights = self.weights.copy()
        result.similarity = {layer: frames.copy() for layer, frames in self.similarity.items()}
        return result

    def record(self, module, query, key, pre_rotary, segment, group):
        layer = module.layer_idx
        if segment == "prefix":
            self.prefix[layer] = (pre_rotary[:, self.prefix_rows], key[:, self.prefix_rows])
            self.similarity[layer] = {}
        else:
            unrotated, rotated = self.prefix[layer]
            weights = query_weights(query[:, -1:], rotated, module.scaling)[0]
            if self.selector["mode"] == "shuffled":
                digest = hashlib.sha256(f"{self.seed}:{self.uid}:{layer}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
                weights = weights[rng.permutation(weights.shape[-1])]
            self.weights[layer] = weights
            start = group.visual_start - group.start
            frame = pre_rotary[:, start:start + VISUAL_TOKENS_PER_GROUP].float().mean(dim=1, keepdim=True)
            self.similarity[layer][group.step_id] = frame_similarity(frame, unrotated)[0]

    def scores(self, layer, bank, source, priority):
        candidates = [*map(int, bank.frame_sources), source]
        similarity = self.similarity[layer]
        relevance = torch.stack([similarity[frame] for frame in candidates]) @ self.weights[layer]
        return competition_scores([*bank.frame_priorities, priority], relevance.cpu().numpy(),
                                  self.selector["gamma"])

    def prune(self, layer, candidates, kept):
        for source in set(candidates) - set(kept):
            del self.similarity[layer][source]
