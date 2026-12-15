"""Per-episode memory state and atomic full-attention KV promotion.

Physical K/V rows of every full-attention layer are
``[prefix | retained old frames sorted by original ID | contiguous recent groups]``.
Keys keep their native rotary transform and are only selected, never
re-encoded.  No full-history K/V backup exists, so a frame that leaves the
recent window is either admitted to the frame bank while still resident or
discarded forever.  Native GDN/conv states are untouched.

Before group ``t`` the group ``t - R`` leaves the recent window and its 300
visual rows become a candidate frame.  The bank keeps the top ``B / 300``
frames by fixed priority (descending, ties to the older frame); every
retained frame keeps all of its 300 original rows.
"""
from collections import deque
from copy import copy, deepcopy
from dataclasses import dataclass, field
import hashlib
import numpy as np
import torch
from qwen_vl.memory.contract import VISUAL_TOKENS_PER_GROUP
from qwen_vl.memory.drift import DriftScorer, drift_priority


def admission_order(priorities, sources):
    """Indices sorted by (priority desc, source asc)."""
    if priorities.dtype != np.float64:
        raise TypeError('Frame priorities must be float64')
    return np.lexsort((sources, -priorities))


def _frame_priority(value):
    priority = np.float64(value)
    if not np.isfinite(priority):
        raise ValueError('Nonfinite frame priority')
    return priority


class RunningTopFrames:
    """Exact running top-F frames for fixed scalar frame priorities.

    Admitting sources one at a time keeps the same set as a batch top-F over
    all eligible frames.  ``ids``/``sources``/``priorities`` expose the
    retained rows in original-ID order.
    """

    def __init__(self, frames, tokens_per_frame=VISUAL_TOKENS_PER_GROUP):
        if frames < 1:
            raise ValueError('Frame selection needs at least one frame')
        self.frames, self.tokens_per_frame = frames, tokens_per_frame
        self.frame_sources = np.empty(0, dtype=np.int64)
        self.frame_starts = np.empty(0, dtype=np.int64)
        self.frame_priorities = np.empty(0, dtype=np.float64)
        self._expand()

    def _expand(self):
        width = self.tokens_per_frame
        self.ids = (self.frame_starts[:, None] + np.arange(width, dtype=np.int64)).reshape(-1)
        self.sources = np.repeat(self.frame_sources, width)
        self.priorities = np.repeat(self.frame_priorities, width)

    def admit(self, ids, priority, source, *, scores=None):
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if ids.size != self.tokens_per_frame or not np.array_equal(
                ids, ids[0] + np.arange(self.tokens_per_frame)):
            raise ValueError('A frame candidate is exactly its contiguous visual rows')
        if self.ids.size and int(ids[0]) <= int(self.ids.max()):
            raise ValueError('Expired frame must follow every resident episodic row')
        if self.frame_sources.size and int(source) <= int(self.frame_sources.max()):
            raise ValueError('Frame sources must be admitted in chronological order')
        starts = np.append(self.frame_starts, ids[0])
        sources = np.append(self.frame_sources, np.int64(source))
        priorities = np.append(self.frame_priorities, _frame_priority(priority))
        order = admission_order(priorities if scores is None else scores, sources)
        keep = np.sort(order[:self.frames])               # chronological == original-ID order
        self.frame_starts, self.frame_sources = starts[keep], sources[keep]
        self.frame_priorities = priorities[keep]
        self._expand()
        return self.ids


@dataclass
class _Group:
    step_id: int
    start: int
    end: int | None = None
    visual_start: int | None = None
    scores: dict = field(default_factory=dict)   # attention layer -> float64 frame priority


class MemoryState:
    """Session-owned memory metadata for one streaming episode."""

    def __init__(self, spec, model, device, *, fast=False):
        self.spec = spec
        self.fast = fast
        layers = model.backbone.model.language_model.layers
        self.attention_layers = spec.attention_layers
        self.scorers = {gdn: DriftScorer(layers[gdn], device, recurrent_response=fast)
                        for gdn, _ in spec.scoring_pairs}
        self.running = {layer: RunningTopFrames(spec.frame_budget) for layer in self.attention_layers}
        self.resident = {layer: np.empty(0, np.int64) for layer in self.attention_layers}
        self.groups = deque()
        self.prefix_length = None
        self.segment_kind = None
        self.promotions = []
        self.pending_scores = {}
        self.query = None

    def clone(self):
        result = copy(self)
        result.scorers = {}
        for key, scorer in self.scorers.items():
            cloned = copy(scorer)
            cloned.conv_tail = scorer.conv_tail.clone()
            cloned.state = scorer.state.clone()
            cloned.pending = deepcopy(scorer.pending)
            result.scorers[key] = cloned
        result.running = deepcopy(self.running)
        result.resident = {key: ids.copy() for key, ids in self.resident.items()}
        result.groups = deepcopy(self.groups)
        result.promotions = deepcopy(self.promotions)
        result.pending_scores = deepcopy(self.pending_scores)
        if self.query is not None:
            result.query = self.query.clone()
        return result

    def fork_response(self):
        """Share observation metadata and fork the mutable response state."""
        result = copy(self)
        result.scorers = {key: copy(scorer) for key, scorer in self.scorers.items()}
        for scorer in result.scorers.values():
            scorer.pending = scorer.pending.copy()
        result.resident = self.resident.copy()
        return result

    # ---- score routing (called from the text forward) -------------------
    def score_append(self, gdn_layer, attention_layer, hidden):
        stats = self.scorers[gdn_layer].append(hidden, self.segment_kind)
        if self.segment_kind != 'observation':
            return
        group = self.groups[-1]
        if attention_layer in group.scores or attention_layer in self.pending_scores:
            raise RuntimeError('Source scores are written exactly once')
        deferred = self.fast
        priority = drift_priority(stats, self.spec.statistic, self.spec.floor(gdn_layer),
                                  check_finite=not deferred)
        if priority.numel() != 1:
            raise ValueError('One drift priority per observation')
        if deferred:
            self.pending_scores[attention_layer] = (priority[0], torch.isfinite(stats).all())
        else:
            group.scores[attention_layer] = np.float64(float(priority.cpu()[0]))

    def begin_append(self, kind, logical_start, length):
        if kind not in ('prefix', 'observation', 'response_token', 'response_close'):
            raise ValueError(kind)
        self.segment_kind = kind
        self._pending = (logical_start, length)

    def end_append(self, cache):
        start, length = self._pending
        if self.pending_scores:
            scores, finite = map(torch.stack, zip(*self.pending_scores.values()))
            values = torch.cat((scores, finite.all().reshape(1))).tolist()
            if not values[-1]:
                raise ValueError('Nonfinite drift statistics')
            self.groups[-1].scores.update(zip(self.pending_scores, map(np.float64, values[:-1])))
            self.pending_scores.clear()
        for layer in self.attention_layers:
            self.resident[layer] = np.concatenate(
                (self.resident[layer], np.arange(start, start + length, dtype=np.int64)))
        if self.segment_kind == 'prefix':
            self.prefix_length = start + length
        self.segment_kind = None
        self.assert_invariants(cache)

    def open_group(self, step_id, logical_start, visual_start):
        self.groups.append(_Group(step_id, logical_start, visual_start=visual_start))

    def close_group(self, logical_end):
        group = self.groups[-1]
        if group.end is not None:
            raise RuntimeError('Group closed twice')
        group.end = logical_end
        if set(group.scores) != set(self.attention_layers):
            raise RuntimeError('Observation scores missing for some attention layer')

    # ---- promotion at a logical group boundary --------------------------
    def promote(self, cache, step_id):
        """Admit/evict every group older than the recent window, atomically."""
        recent = self.spec.recent_groups
        rebuilt, expired = {}, False
        while self.groups and self.groups[0].step_id <= step_id - recent:
            expired = True
            group = self.groups[0]
            if group.end is None:
                raise RuntimeError('Cannot promote an unclosed group')
            visual = np.arange(group.visual_start, group.visual_start + VISUAL_TOKENS_PER_GROUP,
                               dtype=np.int64)
            for layer in self.attention_layers:
                bank, priority = self.running[layer], group.scores[layer]
                if self.query is None:
                    bank.admit(visual, priority, group.step_id)
                else:
                    candidates = [*map(int, bank.frame_sources), group.step_id]
                    scores = (self.query.scores(layer, bank, group.step_id, priority)
                              if len(candidates) > bank.frames else None)
                    bank.admit(visual, priority, group.step_id, scores=scores)
                    self.query.prune(layer, candidates, bank.frame_sources)
            self.groups.popleft()
        if not expired:
            return
        recent_ids = (np.arange(self.groups[0].start, self.groups[-1].end, dtype=np.int64)
                      if self.groups else np.empty(0, np.int64))
        prefix = np.arange(self.prefix_length, dtype=np.int64)
        for layer in self.attention_layers:
            keep = np.concatenate((prefix, self.running[layer].ids, recent_ids))
            resident = self.resident[layer]
            if keep.size == resident.size and np.array_equal(keep, resident):
                continue
            rows = np.searchsorted(resident, keep)
            if rows.max(initial=-1) >= resident.size or not np.array_equal(resident[rows], keep):
                raise RuntimeError('Promotion needs a row that is no longer resident')
            rebuilt[layer] = (torch.from_numpy(rows), keep)
        for layer, (rows, keep) in rebuilt.items():
            entry = cache.layers[layer]
            index = rows.to(entry.keys.device)
            entry.keys = entry.keys.index_select(-2, index)
            entry.values = entry.values.index_select(-2, index)
            self.resident[layer] = keep
        if rebuilt:
            digest = hashlib.sha256()
            for layer in self.attention_layers:
                digest.update(self.running[layer].ids.tobytes())
            self.promotions.append(dict(step_id=step_id, digest=digest.hexdigest(),
                                        episodic_rows={l: int(self.running[l].ids.size)
                                                       for l in self.attention_layers}))
        self.assert_invariants(cache)

    def assert_invariants(self, cache):
        counts = set()
        for layer in self.attention_layers:
            ids = self.resident[layer]
            entry = cache.layers[layer]
            rows = 0 if getattr(entry, 'keys', None) is None else entry.keys.shape[-2]
            if rows != ids.size:
                raise RuntimeError(f'Layer {layer}: {rows} KV rows but {ids.size} recorded IDs')
            if ids.size and not np.all(np.diff(ids) > 0):
                raise RuntimeError('Resident IDs must be unique and in original order')
            if self.prefix_length is not None:
                if not np.array_equal(ids[:self.prefix_length], np.arange(self.prefix_length)):
                    raise RuntimeError('Prefix rows lost')
                old = self.running[layer].ids
                if old.size:
                    first_recent = self.groups[0].start if self.groups else np.inf
                    if old.max() >= first_recent or old.min() < self.prefix_length:
                        raise RuntimeError('Episodic rows overlap prefix or recent window')
            counts.add(ids.size)
        if len(counts) > 1:
            raise RuntimeError(f'Inconsistent resident row counts {counts}')

    def summary(self):
        return {layer: dict(episodic_rows=int(self.running[layer].ids.size),
                            source_groups=int(np.unique(self.running[layer].sources).size),
                            resident_rows=int(self.resident[layer].size))
                for layer in self.attention_layers}
