"""Differentiable episodic attention with the native full-sequence GDN layers."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from functools import partial
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from qwen_vl.data.episode_serializer import MAX_RESPONSE_TOKENS
from qwen_vl.data.sft_actions import HABITAT_TO_CLASS
from qwen_vl.data.sft_index import open_frame
from qwen_vl.memory.contract import VISUAL_TOKENS_PER_GROUP
from qwen_vl.memory.drift import DriftScorer, drift_priority
from qwen_vl.memory.query import competition_scores, decoder_with_frame_keys, frame_selection, frame_similarity, query_weights
from qwen_vl.memory.state import RunningTopFrames
from qwen_vl.stream.positions import PositionLedger
from qwen_vl.stream.timing import timed
from qwen_vl.training.prefetch import prepare_observation_block


@dataclass(frozen=True)
class Group:
    start: int
    visual_start: int
    response_start: int
    end: int
    target_count: int


@dataclass(frozen=True)
class Sequence:
    embeddings: torch.Tensor
    positions: torch.Tensor
    groups: tuple[Group, ...]
    prediction_rows: torch.Tensor
    targets: torch.Tensor
    instruction_rows: tuple[int, ...] = ()
    input_timings: dict = field(default_factory=dict)


def _observation_batches(serializer, root, episode, count, batch_size, workers, replacement, frame_order):
    def read(step):
        if replacement is not None and step == replacement[0]:
            return replacement[1]
        return open_frame(root, episode, step if frame_order is None else frame_order[step])

    starts = range(0, count, batch_size)
    if workers == 0:
        for start in starts:
            yield prepare_observation_block(serializer, read, start, min(start + batch_size, count))
        return

    with ThreadPoolExecutor(max_workers=workers) as readers, ThreadPoolExecutor(1) as processor:
        def prepare(start):
            return prepare_observation_block(serializer, read, start, min(start + batch_size, count), readers)

        starts = iter(starts)
        pending = deque(processor.submit(prepare, start)
                        for _, start in zip(range(2), starts))
        while pending:
            block = pending.popleft().result()
            next_start = next(starts, None)
            if next_start is not None:
                pending.append(processor.submit(prepare, next_start))
            yield block


def encode_episode(model, serializer, data_root, episode, steps=None, replacement=None,
                   vision_batch=32, frame_workers=4, check_positions=False, *, frame_order=None,
                   prepared_blocks=None):
    """Serialize one unpadded episode with bounded CPU prefetch and batched ViT."""
    native = model.backbone.model
    device = native.language_model.embed_tokens.weight.device
    ledger = PositionLedger()
    embeddings, positions, groups, targets, rows = [], [], [], [], []
    query = frame_selection(model.navigation_config)["gamma"] > 0
    prefix = (serializer.encode_prefix(episode.instruction, instruction_rows=True) if query
              else serializer.encode_prefix(episode.instruction))
    positions.append(ledger.append(native, prefix["input_ids"], prefix["mm_token_type_ids"]))
    embeddings.append(model.embed(prefix["input_ids"].to(device)))
    count = len(episode) if steps is None else min(len(episode), steps)
    if count < 1:
        raise ValueError("SFT requires at least one supervised action")
    action_blocks = [serializer.text_block(ids + serializer.separator) for ids in serializer.action_ids]
    action_embeddings = [model.embed(block["input_ids"].to(device)) for block in action_blocks]
    action_positions = [torch.arange(block["input_ids"].shape[-1]).view(1, 1, -1).expand(3, 1, -1)
                        for block in action_blocks]
    observation_ids = None
    if prepared_blocks is not None and (steps is not None or replacement is not None or frame_order is not None):
        raise ValueError("Prefetched observations require a complete, unmodified episode")
    batches = (prepared_blocks if prepared_blocks is not None else
               _observation_batches(serializer, data_root, episode, count, vision_batch,
                                    frame_workers, replacement, frame_order))
    input_timings = dict(read_decode_seconds=0., processor_seconds=0., wait_seconds=0.)
    with closing(batches):
        for batch_start in range(0, count, vision_batch):
            with timed(model, "frame_preprocessing_wait"):
                waited = perf_counter()
                prepared = next(batches)
                input_timings["wait_seconds"] += perf_counter() - waited
            block = prepared.tensors
            input_timings["read_decode_seconds"] += prepared.read_seconds
            input_timings["processor_seconds"] += prepared.processor_seconds
            input_ids = block["input_ids"]
            observation_size = input_ids.shape[-1]
            if observation_ids is None:
                observation_ids = input_ids[:1]
                types = block["mm_token_type_ids"][:1]
                visual = types[0].nonzero().flatten()
                expected = visual[0] + torch.arange(VISUAL_TOKENS_PER_GROUP)
                if not torch.equal(visual, expected):
                    raise ValueError(f"{episode.uid}: expected contiguous visual rows")
                visual_start = int(visual[0])
                observation_positions, _ = native.get_rope_index(
                    input_ids=observation_ids, mm_token_type_ids=types,
                    image_grid_thw=block["image_grid_thw"][:1])
            if not torch.equal(input_ids, observation_ids.expand_as(input_ids)):
                raise ValueError(f"{episode.uid}: observation tokens changed within the trajectory")
            with timed(model, "vision_batch"):
                obs_embeddings = model.embed(input_ids.to(device), block["pixel_values"].to(device),
                                             block["image_grid_thw"].to(device),
                                             vision_microbatch=vision_batch)
            for offset, obs_emb in enumerate(obs_embeddings):
                step = batch_start + offset
                start = ledger.logical_token_count
                reserve = observation_size + MAX_RESPONSE_TOKENS + len(serializer.separator)
                if start + reserve > model.navigation_config["runtime"]["max_logical_context_tokens"]:
                    raise ValueError(f"{episode.uid} step {step}: complete step cannot fit serving context")
                if check_positions:
                    local, _ = native.get_rope_index(
                        input_ids=input_ids[offset:offset + 1],
                        mm_token_type_ids=block["mm_token_type_ids"][offset:offset + 1],
                        image_grid_thw=block["image_grid_thw"][offset:offset + 1])
                    torch.testing.assert_close(local, observation_positions, atol=0, rtol=0)
                positions.append(ledger.append_local(observation_positions))
                embeddings.append(obs_emb.unsqueeze(0))
                response = ledger.logical_token_count
                action_class = HABITAT_TO_CLASS[episode.actions[step]]
                action = serializer.action_ids[action_class]
                positions.append(ledger.append_local(action_positions[action_class]))
                embeddings.append(action_embeddings[action_class])
                rows.extend(range(response - 1, response + len(action) - 1))
                targets.extend(action)
                groups.append(Group(start, start + visual_start, response, ledger.logical_token_count,
                                    len(action)))
            del block, prepared
    return Sequence(torch.cat(embeddings, dim=1), torch.cat(positions, dim=-1).to(device),
                    tuple(groups), torch.tensor(rows, device=device),
                    torch.tensor(targets, device=device), prefix.get("instruction_rows", ()), input_timings)


@dataclass(frozen=True)
class Window:
    query_start: int
    query_end: int
    key_ranges: tuple[tuple[int, int], ...]
    frames: tuple[int, ...]


def build_windows(groups, spec, priorities, *, relevance=None, gamma=0.):
    prefix = groups[0].start
    windows = [Window(0, prefix, ((0, prefix),), ())]
    running = RunningTopFrames(spec.frame_budget)
    visual_width = VISUAL_TOKENS_PER_GROUP
    for step, group in enumerate(groups):
        expired = step - spec.recent_groups
        if expired >= 0:
            start = groups[expired].visual_start
            candidates = [*running.frame_sources, expired]
            scores = (competition_scores(priorities[candidates], relevance[step - 1, candidates], gamma)
                      if gamma and len(candidates) > running.frames else None)
            running.admit(np.arange(start, start + visual_width, dtype=np.int64),
                          priorities[expired], expired, scores=scores)
        past_frames = tuple(map(int, running.frame_sources))
        old_ranges = tuple((groups[i].visual_start, groups[i].visual_start + visual_width)
                           for i in past_frames)
        recent_start = groups[max(0, expired + 1)].start
        recent_frames = tuple(range(max(0, expired + 1), step + 1))
        windows.append(Window(group.start, group.end,
                              ((0, prefix), *old_ranges, (recent_start, group.end)),
                              past_frames + recent_frames))
    return windows


@torch.no_grad()
def layer_drift(hidden, decoder, groups, batch_groups=16):
    scorer = DriftScorer(decoder, hidden.device)
    stats = []
    if batch_groups == 1:
        scorer.append(hidden[0, :groups[0].start], "prefix")
        for group in groups:
            stats.append(scorer.append(hidden[0, group.start:group.response_start], "observation"))
            scorer.append(hidden[0, group.response_start:group.end], "response_close")
    else:
        for offset in range(0, len(groups), batch_groups):
            batch = groups[offset:offset + batch_groups]
            start = batch[0].start if offset else 0
            segments = [] if offset else [(0, batch[0].start, False)]
            for group in batch:
                segments.extend(((group.start - start, group.response_start - start, True),
                                 (group.response_start - start, group.end - start, False)))
            stats.append(scorer.append_segments(hidden[0, start:batch[-1].end], segments))
    return torch.cat(stats), scorer.state


def dense_mask(windows, device):
    """Boolean causal visibility for the short-sequence reference."""
    length = windows[-1].query_end
    # Aligned strides let CUDA SDPA use a memory-efficient masked kernel.
    aligned = (length + 7) // 8 * 8
    mask = torch.zeros((length, aligned), dtype=torch.bool, device=device)
    for window in windows:
        start, end = window.query_start, window.query_end
        for left, right in window.key_ranges:
            mask[start:end, left:min(start, right)] = True
        mask[start:end, start:end] = torch.ones((end - start, end - start),
                                               dtype=torch.bool, device=device).tril()
    return mask[:, :length]


def _dense_attention(query, key, value, windows, scaling):
    key = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
    value = value.repeat_interleave(query.shape[1] // value.shape[1], dim=1)
    output = F.scaled_dot_product_attention(query, key, value,
                                            attn_mask=dense_mask(windows, query.device),
                                            scale=scaling)
    return output.transpose(1, 2)


@dataclass(frozen=True)
class SparseBatch:
    start: int
    end: int
    indices: torch.Tensor
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    max_q: int
    max_k: int


def sparse_batches(windows, device):
    batches = []
    for offset in range(0, len(windows), 32):
        batch = windows[offset:offset + 32]
        q_lengths = [w.query_end - w.query_start for w in batch]
        k_lengths = [sum(right - left for left, right in w.key_ranges) for w in batch]
        ids = np.concatenate([np.arange(left, right, dtype=np.int32)
                              for w in batch for left, right in w.key_ranges])
        indices = torch.from_numpy(ids).to(device)
        cu_q = torch.from_numpy(np.cumsum([0, *q_lengths], dtype=np.int32)).to(device)
        cu_k = torch.from_numpy(np.cumsum([0, *k_lengths], dtype=np.int32)).to(device)
        batches.append(SparseBatch(batch[0].query_start, batch[-1].query_end, indices,
                                   cu_q, cu_k, max(q_lengths), max(k_lengths)))
    return batches


def _sparse_attention(query, key, value, batches, scaling, deterministic):
    from flash_attn import flash_attn_varlen_func

    # Each query block ends at the same position as its gathered K/V block.
    # FlashAttention uses bottom-right causal alignment for the current group.
    query = query[0].transpose(0, 1).contiguous()
    key = key[0].transpose(0, 1).contiguous()
    value = value[0].transpose(0, 1).contiguous()
    outputs = []
    for batch in batches:
        outputs.append(flash_attn_varlen_func(
            query[batch.start:batch.end], key.index_select(0, batch.indices),
            value.index_select(0, batch.indices), batch.cu_q, batch.cu_k, batch.max_q,
            batch.max_k, dropout_p=0.0, softmax_scale=scaling, causal=True,
            deterministic=deterministic))
    return torch.cat(outputs).unsqueeze(0)


def sft_attention(query, key, value, scaling, windows, backend, deterministic=True):
    if backend == "dense":
        return _dense_attention(query, key, value, windows, scaling)
    if backend == "sparse":
        return _sparse_attention(query, key, value, windows, scaling, deterministic)
    raise ValueError(f"Unsupported SFT attention backend {backend!r}")


@torch.no_grad()
def query_windows(module, query, key, pre_rotary, *, sequence, spec, priorities, gamma, backend, trace):
    rows = list(sequence.instruction_rows)
    if not rows:
        raise ValueError("Query frame selection requires instruction rows")
    groups = sequence.groups
    observations = [group.response_start - 1 for group in groups]
    visual = torch.tensor([group.visual_start for group in groups], device=query.device)[:, None]
    visual = visual + torch.arange(VISUAL_TOKENS_PER_GROUP, device=query.device)
    frames = pre_rotary[:, visual].float().mean(dim=2)
    similarity = frame_similarity(frames, pre_rotary[:, rows])
    weights = query_weights(query[:, observations], key[:, rows], module.scaling)
    relevance = (weights @ similarity.T).cpu().numpy()
    windows = build_windows(groups, spec, priorities, relevance=relevance, gamma=gamma)
    if trace is not None:
        trace[module.layer_idx] = windows
    return sparse_batches(windows, query.device) if backend == "sparse" else windows


def checkpoint_layers(size, layer_count, attention_layers, policy):
    if policy not in ("full", "adaptive", "adaptive-attention"):
        raise ValueError(f"Unknown activation checkpoint policy {policy!r}")
    if policy == "full" or size > 240:
        return range(layer_count)
    if size > 120:
        return range(1, layer_count, 2)
    return attention_layers if policy == "adaptive-attention" else ()


def supervised_forward(model, sequence, backend="sparse", recompute=True, trace=None, norms=None,
                       drift_batch=16, deterministic=True, diagnostics=None, return_logits=True,
                       observation_readout=None, activation_checkpoint="full", return_predictor_hidden=False):
    """Return vocabulary logits at causal predictors of action tokens and EOS."""
    text = model.backbone.model.language_model
    spec = model.memory_spec
    gamma = frame_selection(model.navigation_config)["gamma"]
    hidden = sequence.embeddings
    position_ids = sequence.positions[0]
    rotary = text.rotary_emb(hidden, sequence.positions[1:])
    scoring = dict(spec.scoring_pairs)
    recomputed = (checkpoint_layers(len(sequence.groups), len(text.layers), spec.attention_layers,
                                    activation_checkpoint) if recompute and torch.is_grad_enabled() else ())
    windows = None
    for index, decoder in enumerate(text.layers):
        if index in scoring:
            with timed(model, "drift_scoring"):
                stats, state = layer_drift(hidden.detach(), decoder, sequence.groups, drift_batch)
                priorities = drift_priority(stats, spec.statistic, spec.floor(index)).cpu().numpy()
                if not gamma:
                    windows = build_windows(sequence.groups, spec, priorities)
            if trace is not None and not gamma:
                trace[scoring[index]] = windows
            if norms is not None:
                norms[index] = stats[:, 2].cpu().tolist()
            if diagnostics is not None:
                reference_stats, reference_state = layer_drift(hidden.detach(), decoder,
                                                               sequence.groups, 1)
                reference = drift_priority(reference_stats, spec.statistic, spec.floor(index))
                diagnostics[scoring[index]] = dict(
                    same_hidden_stats_rmse=float((stats - reference_stats).square().mean().sqrt()),
                    same_hidden_state_rmse=float((state - reference_state).square().mean().sqrt()),
                    priorities=priorities.tolist(), reference_priorities=reference.cpu().tolist(),
                    after_state_norms=stats[:, -1].cpu().tolist())
        kwargs = dict(position_embeddings=rotary, position_ids=position_ids,
                      attention_mask=None, past_key_values=None, use_cache=False)
        forward = decoder
        if index in spec.attention_layers:
            kwargs.update(sft_backend=backend, sft_deterministic=deterministic)
            if gamma:
                callback = partial(query_windows, sequence=sequence, spec=spec, priorities=priorities,
                                   gamma=gamma, backend=backend, trace=trace)
                forward = partial(decoder_with_frame_keys, decoder, callback=callback)
            else:
                with timed(model, "sparse_indices"):
                    kwargs["sft_windows"] = sparse_batches(windows, hidden.device) if backend == "sparse" else windows
        with timed(model, "decoder_forward"):
            if index in recomputed:
                hidden = checkpoint(forward, hidden, use_reentrant=False, **kwargs)
            else:
                hidden = forward(hidden, **kwargs)
        if observation_readout is not None and index == observation_readout[0]:
            rows = torch.tensor([group.response_start - 1 for group in sequence.groups], device=hidden.device)
            observation_readout[1].append(hidden[0].index_select(0, rows))
    if not return_logits:
        return None
    selected = hidden[0].index_select(0, sequence.prediction_rows)
    normalized = text.norm(selected)
    return normalized if return_predictor_hidden else model.backbone.lm_head(normalized)


def action_losses(logits, sequence):
    losses = F.cross_entropy(logits.float(), sequence.targets, reduction="none")
    return torch.stack([part.mean() for part in losses.split([g.target_count for g in sequence.groups])])


def transition_weighted_mean(losses, actions, weight):
    """Give expert action changes extra supervision without changing the episode's total weight."""
    weights = losses.new_tensor([1.] + [weight if prev != cur else 1.
                                        for prev, cur in zip(actions, actions[1:])])
    return (losses * weights).sum() / weights.sum()


def exact_actions(logits, sequence):
    matches = logits.argmax(dim=-1).eq(sequence.targets)
    return [bool(part.all()) for part in matches.split([g.target_count for g in sequence.groups])]
