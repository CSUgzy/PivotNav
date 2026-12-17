"""Single-episode, idempotent streaming policy with strict failure semantics."""

from copy import copy, deepcopy
from dataclasses import dataclass
import hashlib
import time
import torch
from qwen_vl.contracts import ACTIONS, HABITAT_IDS, action_result, invalid_policy_response, parse_action
from qwen_vl.memory.query import QueryMemory, frame_selection
from qwen_vl.data.episode_serializer import MAX_RESPONSE_TOKENS
from qwen_vl.memory.state import MemoryState
from qwen_vl.stream.cache import assert_state_dtypes, fork_stream_cache, kv_length, make_stream_cache_fp32
from qwen_vl.stream.positions import PositionLedger
from qwen_vl.stream.timing import StageTimer, timed


@dataclass
class SessionState:
    cache: object
    memory: MemoryState
    positions: PositionLedger
    memory_step: int

    def clone(self):
        return SessionState(deepcopy(self.cache), self.memory.clone(),
                            copy(self.positions), self.memory_step)

    def fork_response(self):
        return SessionState(fork_stream_cache(self.cache), self.memory.fork_response(),
                            copy(self.positions), self.memory_step)


@dataclass
class DaggerProposal:
    request: tuple
    observed: SessionState
    decoded: SessionState | None
    result: dict


class StreamSession:
    memory = None
    position_ledger = PositionLedger

    def __init__(self, model, serializer, *, fast=False, frame_selector="checkpoint", report_frames=False):
        self.model, self.serializer = model.eval(), serializer
        self.cfg = model.navigation_config
        self.episode_uid = None
        self.valid = False
        self.busy = False
        self.fast = fast
        self.frame_selection = frame_selection(self.cfg, frame_selector)
        self.report_frames = report_frames
        self.observation_positions = None
        self.pending_proposal = None

    @torch.inference_mode()
    def reset(self, episode_uid, instruction):
        self.valid = False
        self.episode_uid = episode_uid
        self.cache = make_stream_cache_fp32(self.model.config.text_config)
        self.positions = self.position_ledger()
        self.next_step = 0
        self.memory_step = 0
        self.last_result = None
        self.last_request = None
        self.pending_proposal = None
        self.snapshots = {}
        self.model.backbone.model.rope_deltas = None
        self.busy = False
        self.memory = MemoryState(
            self.model.memory_spec, self.model, device=next(self.model.parameters()).device,
            fast=self.fast)
        if self.frame_selection["gamma"]:
            prefix = self.serializer.encode_prefix(instruction, instruction_rows=True)
            self.memory.query = QueryMemory(self.frame_selection, prefix.pop("instruction_rows"),
                                            episode_uid, self.model.memory_spec.selector_seed)
        else:
            prefix = self.serializer.encode_prefix(instruction)
        self._append_segment(prefix, "prefix")
        self.prefix_length = self.positions.logical_token_count
        self.valid = True

    def _append_segment(self, block, kind):
        self.memory.begin_append(kind, self.positions.logical_token_count,
                                 block["input_ids"].numel())
        hidden = self._append(block, kind)
        self.memory.end_append(self.cache)
        return hidden

    def _append(self, block, kind=None):
        device = next(self.model.parameters()).device
        length = block["input_ids"].numel()
        if (
            self.positions.logical_token_count + length
            > self.cfg["runtime"]["max_logical_context_tokens"]
        ):
            raise ValueError("Logical serving context exhausted")
        template = None
        if self.fast and kind == "observation" and "image_grid_thw" in block:
            template = block["mm_token_type_ids"], block["image_grid_thw"]
        block = {k: v.to(device) if torch.is_tensor(v) else v for k, v in block.items()}
        positions = self._fast_positions(block, template) if self.fast else None
        if positions is None:
            positions = self.positions.append(
                self.model.backbone.model, block["input_ids"], block["mm_token_type_ids"],
                block.get("image_grid_thw"))
        hidden = self.model.append(
            **block, position_ids=positions, cache=self.cache, memory=self.memory,
        )
        assert_state_dtypes(self.cache)
        if kv_length(self.cache) > self.cfg["memory"]["kv_guard_tokens"]:
            raise ValueError("Resident KV exceeds declared guard")
        return hidden

    def _fast_positions(self, block, template):
        if "image_grid_thw" not in block:
            length = block["input_ids"].numel()
            local = torch.arange(length, device=block["input_ids"].device).view(1, 1, -1).expand(3, 1, -1)
            return self.positions.append_local(local, local_max=length - 1)
        if template is None:
            return None
        cached = self.observation_positions
        if cached is None or any(not torch.equal(a, b) for a, b in zip(template, cached[0])):
            local, _ = self.model.backbone.model.get_rope_index(
                input_ids=block["input_ids"], mm_token_type_ids=block["mm_token_type_ids"],
                image_grid_thw=block["image_grid_thw"])
            cached = template, local, int(local.max())
            self.observation_positions = cached
        return self.positions.append_local(cached[1], local_max=cached[2])

    def _begin_step(self, step_id, block):
        reserve = block["input_ids"].numel() + MAX_RESPONSE_TOKENS + len(self.serializer.separator)
        if (
            self.positions.logical_token_count + reserve
            > self.cfg["runtime"]["max_logical_context_tokens"]
        ):
            raise ValueError("Complete step cannot fit serving context")
        # Freeze the committed cache, admit/evict expired groups, then fix the
        # visible memory for every token of this group (observation, response,
        # EOS/separator).
        self.memory.promote(self.cache, step_id)

    def _check_session(self, episode_uid, *, allow_proposal=False):
        if not self.valid or self.busy or episode_uid != self.episode_uid:
            raise ValueError("Invalid, busy, or mismatched session")
        if self.pending_proposal is not None and not allow_proposal:
            raise ValueError("A DAgger proposal is awaiting commit")

    def _state(self):
        return SessionState(self.cache, self.memory, self.positions, self.memory_step)

    def _load_state(self, state):
        self.cache, self.memory, self.positions = state.cache, state.memory, state.positions
        self.memory_step = state.memory_step

    @torch.inference_mode()
    def snapshot(self, episode_uid, name):
        self._check_session(episode_uid)
        if (self.memory.segment_kind is not None
                or any(group.end is None for group in self.memory.groups)
                or any(scorer.pending for scorer in self.memory.scorers.values())):
            raise ValueError("Snapshot requires a closed action group")
        if not isinstance(name, str) or not name:
            raise ValueError("Snapshot name must be a nonempty string")
        if name in self.snapshots:
            saved_step, _ = self.snapshots[name]
            if saved_step != self.next_step:
                raise ValueError("Snapshot name is already in use")
            return
        self.snapshots[name] = self.next_step, self._state().clone()

    @torch.inference_mode()
    def restore(self, episode_uid, step_id, name):
        self._check_session(episode_uid)
        if step_id != self.next_step or name not in self.snapshots:
            raise ValueError("Unknown snapshot or out-of-order restore")
        self._load_state(self.snapshots[name][1].clone())
        self.memory.assert_invariants(self.cache)
        assert_state_dtypes(self.cache)

    def _read_observation(self, rgb, note):
        with timed(self.model, "image_preprocessing"):
            block = (self.serializer.encode_observation(rgb, self.memory_step)
                     if note is None else
                     self.serializer.encode_observation(rgb, self.memory_step, note=note))
        self._begin_step(self.memory_step, block)
        start = self.positions.logical_token_count
        image = block["input_ids"][0].eq(self.serializer.image_id).nonzero().reshape(-1)
        self.memory.open_group(self.memory_step, start, start + int(image[0]))
        return self._append_segment(block, "observation")

    def _write_response_token(self, token):
        if token == self.serializer.eos:
            return self._close_response([token])
        return self._append_segment(self.serializer.text_block([token]), "response_token")

    def _close_response(self, tokens):
        return self._append_segment(
            self.serializer.text_block(tokens + self.serializer.separator), "response_close")

    def _decode_action(self, hidden, prefix=()):
        response = list(prefix)
        forbidden = set(self.serializer.tokenizer.all_special_ids) - {self.serializer.eos}
        for _ in range(MAX_RESPONSE_TOKENS - len(response)):
            token = int(self.model.backbone.lm_head(hidden[0, -1]).argmax())
            if token == self.serializer.eos:
                self._write_response_token(token)
                text = self.serializer.tokenizer.decode(
                    response, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                return parse_action(text), response + [token], text
            if token in forbidden:
                raise ValueError(f"Forbidden structural token {token}")
            response.append(token)
            hidden = self._write_response_token(token)
        raise ValueError("Response limit reached without assistant terminator")

    def _decode_fast(self, hidden):
        head = self.model.backbone.lm_head
        first = int(head(hidden[0, -1]).argmax())
        candidates = [(index, tokens) for index, tokens in enumerate(self.serializer.action_ids)
                      if tokens[0] == first]
        prefix = ()
        if len(candidates) > 1:
            prefix = (first,)
            hidden = self._write_response_token(first)
            second = int(head(hidden[0, -1]).argmax())
            candidates = [(index, tokens) for index, tokens in candidates if tokens[1] == second]
        if len(candidates) != 1:
            return self._decode_action(hidden, prefix)
        index, tokens = candidates[0]
        suffix = tokens[len(prefix):]
        if len(suffix) == 1:
            self._write_response_token(suffix[0])
            return index, tokens, ACTIONS[index]
        committed = self._state()
        with timed(self.model, "response_cache_fork"):
            self._load_state(committed.fork_response())
        prediction = self._close_response(suffix)
        proposed = head(prediction[0, :len(suffix) - 1]).argmax(-1).tolist()
        if proposed == suffix[1:]:
            return index, tokens, ACTIONS[index]
        self._load_state(committed)
        return self._decode_action(hidden, prefix)

    @torch.inference_mode()
    def probe(self, episode_uid, step_id, rgb, *, note=None, include_logits=False, include_greedy=False):
        """Score canonical actions at the supplied view without changing committed history."""
        self._check_session(episode_uid)
        if step_id != self.next_step:
            raise ValueError("Out-of-order probe")
        committed = self._state()
        try:
            self._load_state(committed.clone())
            hidden = self._read_observation(rgb, note)
            observed = self._state()
            logits = self.model.backbone.lm_head(hidden[0, -1]).float()
            if include_greedy:
                self._load_state(observed.clone())
                decode = self._decode_fast if self.fast else self._decode_action
                greedy, _, _ = decode(hidden)
            scores = []
            for tokens in self.serializer.action_ids:
                self._load_state(observed.clone())
                current, score = logits, logits.new_zeros(())
                for token in tokens:
                    score += current.log_softmax(dim=-1)[token]
                    hidden = self._write_response_token(token)
                    if token != self.serializer.eos:
                        current = self.model.backbone.lm_head(hidden[0, -1]).float()
                scores.append(score)
            scores = torch.stack(scores)
            result = {
                "log_probs": dict(zip(ACTIONS, scores.tolist())),
                "probabilities": dict(zip(ACTIONS, scores.softmax(dim=0).tolist())),
                "first_token": int(logits.argmax()),
                "memory_step": self.memory_step,
                "logical_tokens": observed.positions.logical_token_count,
                "mrope_cursor": observed.positions.mrope_cursor,
                "retained_frames": {str(k): bank.frame_sources.tolist()
                                    for k, bank in observed.memory.running.items()},
            }
            if include_greedy:
                result["greedy_action"] = HABITAT_IDS[greedy]
            if include_logits:
                result["logits"] = logits.tolist()
            return result
        finally:
            self._load_state(committed)

    @torch.inference_mode()
    def observe(self, episode_uid, step_id, rgb, *, note=None):
        return self._step(episode_uid, step_id, rgb, note, None)

    @torch.inference_mode()
    def advance(self, episode_uid, step_id, rgb, executed_action, *, note=None):
        if type(executed_action) is not int or executed_action not in HABITAT_IDS:
            raise ValueError("Invalid executed Habitat action")
        return self._step(episode_uid, step_id, rgb, note, executed_action)

    @torch.inference_mode()
    def dagger_step(self, episode_uid, step_id, rgb, expert_action, takeover_active):
        """Propose and commit one exact DAgger step with a single observation append."""
        if self.fast:
            raise ValueError("DAgger step requires exact streaming")
        if type(expert_action) is not int or expert_action not in HABITAT_IDS:
            raise ValueError("Invalid expert Habitat action")
        if type(takeover_active) is not bool:
            raise ValueError("DAgger takeover flag must be boolean")
        return self._step(episode_uid, step_id, rgb, None, None, dagger=(expert_action, takeover_active))

    @torch.inference_mode()
    def dagger_propose(self, episode_uid, step_id, rgb):
        self._check_session(episode_uid, allow_proposal=True)
        if self.fast or type(step_id) is not int or step_id != self.next_step:
            raise ValueError("DAgger proposal requires the next exact streaming step")
        request = step_id, hashlib.sha256(rgb.tobytes()).digest()
        if self.pending_proposal is not None:
            if request != self.pending_proposal.request:
                raise ValueError("Conflicting retry for pending proposal")
            return self.pending_proposal.result
        committed = self._state()
        self.busy = True
        try:
            self._load_state(SessionState(fork_stream_cache(self.cache), self.memory.clone(),
                                          copy(self.positions), self.memory_step))
            hidden = self._read_observation(rgb, None)
            observed = self._state()
            proposed, decoded, error = None, None, None
            try:
                self._load_state(observed.fork_response())
                cls, tokens, _ = self._decode_action(hidden)
                proposed = HABITAT_IDS[cls]
                if tokens == self.serializer.action_ids[cls]:
                    decoded = self._state()
            except ValueError as exc:
                if not invalid_policy_response(exc):
                    raise
                error = str(exc)
            result = dict(status="ok", episode_uid=episode_uid, step_id=step_id,
                          proposed_action=proposed, model_error=error, rgb_sha256=request[1].hex())
            self.pending_proposal = DaggerProposal(request, observed, decoded, result)
            return result
        finally:
            self._load_state(committed)
            self.busy = False

    @torch.inference_mode()
    def dagger_commit(self, episode_uid, step_id, executed_action):
        self._check_session(episode_uid, allow_proposal=True)
        if type(executed_action) is not int or executed_action not in HABITAT_IDS:
            raise ValueError("Invalid executed Habitat action")
        request = ("dagger_commit", step_id, executed_action)
        if type(step_id) is not int:
            raise ValueError("Invalid DAgger commit step")
        if step_id == self.next_step - 1 and request == self.last_request:
            return self.last_result
        proposal = self.pending_proposal
        if proposal is None or step_id != self.next_step:
            raise ValueError("No pending DAgger proposal for this step")
        committed = self._state()
        self.busy = True
        try:
            cls = HABITAT_IDS.index(executed_action)
            tokens = self.serializer.action_ids[cls]
            reuse = executed_action == proposal.result["proposed_action"] and proposal.decoded is not None
            state = proposal.decoded if reuse else proposal.observed
            self._load_state(state.fork_response())
            if not reuse:
                for token in tokens:
                    self._write_response_token(token)
            self.memory.close_group(self.positions.logical_token_count)
            torch.cuda.synchronize()
            result = action_result(cls, status="ok", episode_uid=episode_uid, step_id=step_id,
                                   response_token_ids=tokens, response_text=ACTIONS[cls],
                                   reused_proposal=reuse, rgb_sha256=proposal.result["rgb_sha256"],
                                   logical_tokens=self.positions.logical_token_count,
                                   mrope_cursor=self.positions.mrope_cursor,
                                   retained_kv_tokens=kv_length(self.cache))
            if self.report_frames:
                result["retained_frames"] = {str(layer): bank.frame_sources.tolist()
                                             for layer, bank in self.memory.running.items()}
            self.last_request, self.last_result = request, result
            self.next_step += 1
            self.memory_step += 1
            self.pending_proposal = None
            return result
        except Exception:
            self._load_state(committed)
            raise
        finally:
            self.busy = False

    def _dagger_action(self, hidden, expert, takeover):
        observed = self._state()
        proposed, policy_error = None, None
        try:
            self._load_state(observed.fork_response())
            cls, proposed_tokens, _ = self._decode_action(hidden)
            proposed = HABITAT_IDS[cls]
        except ValueError as exc:
            if not invalid_policy_response(exc):
                raise
            policy_error = str(exc)
        invalid = proposed is None
        near_goal = expert == 0 and proposed != 0
        flags = dict(invalid_policy=invalid, near_goal_stop=near_goal, expert=takeover)
        executed = expert if any(flags.values()) else proposed
        # Parsing accepts text variants. Only an exact canonical token match
        # has the same KV/GDN history as advance(), including EOS and separator.
        reuse_response = not invalid and executed == proposed and proposed_tokens == self.serializer.action_ids[cls]
        if not reuse_response:
            self._load_state(observed)
        intervention = next((name for name, active in flags.items() if active), "policy")
        return executed, reuse_response, dict(proposed_action=proposed, expert_action=expert, executed_action=executed,
                                              intervention=intervention, interventions=flags, model_error=policy_error)

    def _step(self, episode_uid, step_id, rgb, note, executed_action, *, dagger=None):
        self._check_session(episode_uid)
        request = hashlib.sha256(rgb.tobytes()).digest(), note, executed_action, dagger
        if self.last_result is not None and step_id == self.next_step - 1:
            if request != self.last_request:
                raise ValueError("Conflicting retry for committed step")
            return self.last_result
        if step_id != self.next_step:
            raise ValueError("Out-of-order observation")
        self.busy = True
        if not self.fast or self.cfg["runtime"].get("profile_components", False):
            torch.cuda.synchronize()
        started = time.perf_counter()
        timer = (
            StageTimer()
            if self.cfg["runtime"].get("profile_components", False)
            else None
        )
        self.model._stage_timer = timer
        committed = None
        try:
            if dagger is not None:
                committed = self._state()
                # Appending uses copy-on-write KV and mutable GDN state. Clone
                # the observation metadata because promotion mutates groups.
                self._load_state(SessionState(fork_stream_cache(self.cache), self.memory.clone(),
                                              copy(self.positions), self.memory_step))
            hidden = self._read_observation(rgb, note)
            extra = {}
            reuse_response = False
            with timed(self.model, "text_autoregressive_decode"):
                if dagger is not None:
                    executed_action, reuse_response, extra = self._dagger_action(hidden, *dagger)
                if executed_action is None:
                    decode = self._decode_fast if self.fast else self._decode_action
                    cls, response, text = decode(hidden)
                else:
                    cls = HABITAT_IDS.index(executed_action)
                    text, response = ACTIONS[cls], self.serializer.action_ids[cls]
                    if self.fast:
                        self._close_response(response)
                    elif not reuse_response:
                        for token in response:
                            self._write_response_token(token)
            extra.update(response_token_ids=response, response_text=text, decode_tokens=len(response))
            if dagger is not None:
                extra.update(logical_tokens=self.positions.logical_token_count,
                             mrope_cursor=self.positions.mrope_cursor)
            self.memory.close_group(self.positions.logical_token_count)
            if self.cfg["runtime"].get("action_diagnostics", False):
                extra["episodic"] = {str(k): v for k, v in self.memory.summary().items()}
            if self.report_frames:
                extra["retained_frames"] = {str(layer): bank.frame_sources.tolist()
                                            for layer, bank in self.memory.running.items()}
            torch.cuda.synchronize()
            if timer is not None:
                extra["component_seconds"] = dict(timer.seconds)
            self.last_result = action_result(
                cls,
                episode_uid=episode_uid,
                step_id=step_id,
                model_seconds=time.perf_counter() - started,
                retained_kv_tokens=kv_length(self.cache),
                status="ok",
                **extra,
            )
            self.next_step += 1
            self.memory_step += 1
            self.last_request = request
            return self.last_result
        except Exception as exc:
            if committed is not None:
                self._load_state(committed)
            if committed is None or not isinstance(exc, ValueError):
                self.valid = False
            raise
        finally:
            self.model._stage_timer = None
            self.busy = False
