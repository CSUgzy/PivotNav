"""Exact physical-time rollback and multi-action scores for ForkPO."""

import hashlib
import time
from copy import copy

import numpy as np
import torch

from qwen_vl.contracts import HABITAT_IDS, parse_action
from qwen_vl.stream.cache import assert_state_dtypes, fork_stream_cache
from qwen_vl.stream.session import SessionState, StreamSession
from qwen_vl.stage3.action_forward import commit_leaf, forced_response, response_depth


GDN_LAYERS = (2, 6, 10, 14, 18, 22, 26, 30)


class Stage3Session(StreamSession):
    @torch.inference_mode()
    def reset(self, episode_uid, instruction, seed=429):
        self.anchors = {}
        super().reset(episode_uid, instruction)
        if tuple(self.memory.scorers) != GDN_LAYERS or self.memory.spec.statistic != "net_state_drift":
            raise ValueError("ForkPO requires the eight frozen net_state_drift scoring layers")
        self.rng = torch.Generator(device="cpu").manual_seed(seed)

    @torch.inference_mode()
    def save_anchor(self, uid, name="default"):
        self._check_session(uid)
        if self.memory.segment_kind is not None or any(group.end is None for group in self.memory.groups):
            raise ValueError("Anchor requires a closed response group")
        if any(scorer.pending for scorer in self.memory.scorers.values()):
            raise ValueError("Anchor requires flushed response scorers")
        start = time.perf_counter()
        state = self._state()
        # Native attention appends and promotions replace K/V tensors. Only GDN
        # updates cache tensors in place, so fork those and share immutable K/V.
        saved = SessionState(fork_stream_cache(state.cache), state.memory.clone(),
                             copy(state.positions), state.memory_step)
        self.anchors[name] = (self.next_step, saved, self.rope(), self.rng.get_state())
        return dict(seconds=time.perf_counter() - start, step=self.next_step)

    def rope(self):
        rope = self.model.backbone.model.rope_deltas
        return None if rope is None else rope.clone()

    @torch.inference_mode()
    def rewind(self, uid, seed=None, name="default"):
        self._check_session(uid, allow_proposal=True)
        if name not in self.anchors:
            raise ValueError("No saved anchor")
        start = time.perf_counter()
        step, state, rope, rng = self.anchors[name]
        self._load_state(SessionState(fork_stream_cache(state.cache), state.memory.clone(),
                                      copy(state.positions), state.memory_step))
        self.model.backbone.model.rope_deltas = None if rope is None else rope.clone()
        self.next_step = step
        self.last_request = self.last_result = self.pending_proposal = None
        self.rng.set_state(rng)
        if seed is not None:
            self.rng.manual_seed(seed)
        self.memory.assert_invariants(self.cache)
        assert_state_dtypes(self.cache)
        torch.cuda.synchronize()
        return dict(seconds=time.perf_counter() - start, step=step)

    def score_actions(self, hidden):
        """Score each canonical sequence, including EOS, with shared token prefixes."""
        root = self._state()
        scores = [None] * len(HABITAT_IDS)
        codes = [tuple(tokens) for tokens in self.serializer.action_ids]

        def visit(current, indices, offset, total):
            logits = self.model.backbone.lm_head(current[0, -1]).float().log_softmax(-1)
            groups = {}
            for index in indices:
                token = codes[index][offset]
                groups.setdefault(token, []).append(index)
            state = self._state()
            for token, group in groups.items():
                score = total + logits[token]
                tail = []
                for index in group:
                    if len(codes[index]) == offset + 1:
                        scores[index] = score
                    else:
                        tail.append(index)
                if tail:
                    self._load_state(state.fork_response())
                    visit(self._write_response_token(token), tail, offset + 1, score)
        try:
            visit(hidden, range(len(codes)), 0, 0.)
        finally:
            self._load_state(root)
        return self._score_signals(torch.stack(scores))

    def _score_signals(self, scores):
        probabilities = scores.softmax(0)
        values = probabilities.tolist()
        logs = scores.tolist()
        indices = sorted(range(len(HABITAT_IDS)), key=lambda index: (-logs[index], index))
        return dict(log_probs=dict(zip(HABITAT_IDS, logs)), probabilities=dict(zip(HABITAT_IDS, values)),
                    ranked=[HABITAT_IDS[i] for i in indices], margin=values[indices[0]] - values[indices[1]])

    def _batched_actions(self, hidden):
        eos = self.serializer.eos
        codes = ((28164, 61846, eos), (15834, 18440, eos), (15834, 20549, eos), (48964, eos))
        if tuple(map(tuple, self.serializer.action_ids)) != codes:
            raise ValueError("Canonical Stage 3 action tokenization changed")
        first, second = (48964, 28164, 15834), (61846, 18440, 20549)
        head = self.model.backbone.lm_head
        root = head(hidden[0, -1]).float().log_softmax(-1)
        depth1 = response_depth(self, first)
        parents = torch.tensor((1, 2, 2), device=hidden.device)
        depth2 = response_depth(self, second, depth1, parents)
        # Keep the native LM-head shape when scoring each private predictor.
        first_logp = [head(row[0]).float().log_softmax(-1) for row in depth1[0]]
        second_logp = [head(row[0]).float().log_softmax(-1) for row in depth2[0]]
        scores = [root[code[0]] + first_logp[parent][code[1]] + logp[eos]
                  for code, parent, logp in zip(codes, (1, 2, 2), second_logp)]
        scores.append(root[first[0]] + first_logp[0][eos])
        return self._score_signals(torch.stack(scores)), (depth1, depth2)

    @torch.inference_mode()
    def action(self, uid, step, rgb, *, action=None, replay_tokens=None, score=False, sample=False,
               cap=False, policy_trace=False, batched=False):
        self._check_session(uid)
        if step != self.next_step or step != self.memory_step:
            raise ValueError("Physical and model steps differ")
        if action is not None and (type(action) is not int or action not in HABITAT_IDS):
            raise ValueError("Invalid forced action")
        if replay_tokens is not None and action is None:
            raise ValueError("Token replay requires an executed action")
        started = time.perf_counter()
        hidden = self._read_observation(rgb, None)
        observations = time.perf_counter() - started
        observed = self._state()
        scoring = 0.
        signals = {}
        depths = None
        if score or sample:
            tick = time.perf_counter()
            if batched and (sample or (action is not None and replay_tokens is None)):
                signals, depths = self._batched_actions(hidden)
            else:
                signals = self.score_actions(hidden)
            scoring = time.perf_counter() - tick
        if score:
            signals["gdn"] = {gdn: float(self.memory.groups[-1].scores[attention])
                              for gdn, attention in self.memory.spec.scoring_pairs}

        forced_stop = False
        sampled_action = None
        if action is None and not sample:
            if cap:
                self._load_state(observed.fork_response())
            cls, tokens, _ = self._decode_action(hidden)
            action = HABITAT_IDS[cls]
            if cap and action != 0:
                self._load_state(observed)
                forced_stop, action = True, 0
                tokens = self.serializer.action_ids[HABITAT_IDS.index(action)]
                for token in tokens:
                    self._write_response_token(token)
        else:
            if action is None:
                probabilities = torch.tensor([signals["probabilities"][a] for a in HABITAT_IDS])
                action = HABITAT_IDS[int(torch.multinomial(probabilities, 1, generator=self.rng))]
                sampled_action = action
                if cap and action != 0:
                    forced_stop, action = True, 0
            tokens = self.serializer.action_ids[HABITAT_IDS.index(action)] if replay_tokens is None else replay_tokens
            if replay_tokens is not None:
                if tokens[-1] != self.serializer.eos or self.serializer.eos in tokens[:-1]:
                    raise ValueError("Invalid replay response boundary")
                response = self.serializer.tokenizer.decode(tokens[:-1], skip_special_tokens=False,
                                                            clean_up_tokenization_spaces=False)
                if HABITAT_IDS[parse_action(response)] != action:
                    raise ValueError("Replayed response differs from executed action")
            if depths is not None:
                index = HABITAT_IDS.index(action)
                slots = (0,) if action == 0 else ((1 if index == 0 else 2), index)
                commit_leaf(self, depths[:len(slots)], slots)
                self._write_response_token(self.serializer.eos)
            elif batched and replay_tokens is None:
                forced_response(self, tokens)
            else:
                for token in tokens:
                    self._write_response_token(token)
        self.memory.close_group(self.positions.logical_token_count)
        self.next_step += 1
        self.memory_step += 1
        if policy_trace:
            signals["sampled_action"] = sampled_action
            signals["retained_frames"] = {
                str(layer): bank.frame_sources.tolist() for layer, bank in self.memory.running.items()
            }
        torch.cuda.synchronize()
        return dict(action=action, tokens=tokens, forced_stop=forced_stop, observation_seconds=observations,
                    scoring_seconds=scoring, seconds=time.perf_counter() - started, **signals)

    @torch.inference_mode()
    def state_digest(self, uid):
        self._check_session(uid)
        digest = hashlib.sha256()

        def add(value):
            if torch.is_tensor(value):
                digest.update(str((tuple(value.shape), value.dtype)).encode())
                digest.update(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            elif isinstance(value, np.ndarray):
                digest.update(str((value.shape, value.dtype)).encode())
                digest.update(value.tobytes())
            elif isinstance(value, dict):
                for key in sorted(value):
                    add(key)
                    add(value[key])
            elif isinstance(value, (tuple, list)):
                add(len(value))
                for child in value:
                    add(child)
            else:
                digest.update(repr(value).encode())
        for layer in self.cache.layers:
            add(vars(layer))
        memory = self.memory
        add((self.next_step, self.memory_step, vars(self.positions), self.rope(), self.rng.get_state()))
        add((memory.prefix_length, memory.segment_kind, memory.promotions, memory.resident,
             memory.pending_scores, [vars(group) for group in memory.groups]))
        for scorer in memory.scorers.values():
            add((scorer.state, scorer.conv_tail, scorer.pending))
        for bank in memory.running.values():
            add(vars(bank))
        return digest.hexdigest()
