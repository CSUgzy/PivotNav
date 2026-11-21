"""Single-episode, idempotent streaming policy with strict failure semantics."""

import time
import torch
from qwen_vl.contracts import action_result, parse_action
from qwen_vl.data.episode_serializer import MAX_RESPONSE_TOKENS
from qwen_vl.memory.state import MemoryState
from qwen_vl.stream.cache import make_stream_cache_fp32, kv_length, assert_state_dtypes
from qwen_vl.stream.positions import PositionLedger
from qwen_vl.stream.timing import StageTimer, timed


class StreamSession:
    memory = None

    def __init__(self, model, serializer):
        self.model, self.serializer = model.eval(), serializer
        self.cfg = model.navigation_config
        self.episode_uid = None
        self.valid = False
        self.busy = False

    @torch.inference_mode()
    def reset(self, episode_uid, instruction):
        self.valid = False
        self.episode_uid = episode_uid
        self.cache = make_stream_cache_fp32(self.model.config.text_config)
        self.positions = PositionLedger()
        self.next_step = 0
        self.last_result = None
        self.model.backbone.model.rope_deltas = None
        self.busy = False
        self.memory = MemoryState(
            self.model.memory_spec, self.model, device=next(self.model.parameters()).device)
        self._append_segment(self.serializer.encode_prefix(instruction), "prefix")
        self.prefix_length = self.positions.logical_token_count
        self.valid = True

    def _append_segment(self, block, kind):
        self.memory.begin_append(kind, self.positions.logical_token_count,
                                 block["input_ids"].numel())
        hidden = self._append(block)
        self.memory.end_append(self.cache)
        return hidden

    def _append(self, block):
        device = next(self.model.parameters()).device
        block = {k: v.to(device) if torch.is_tensor(v) else v for k, v in block.items()}
        length = block["input_ids"].numel()
        if (
            self.positions.logical_token_count + length
            > self.cfg["runtime"]["max_logical_context_tokens"]
        ):
            raise ValueError("Logical serving context exhausted")
        positions = self.positions.append(
            self.model.backbone.model,
            block["input_ids"],
            block["mm_token_type_ids"],
            block.get("image_grid_thw"),
        )
        hidden = self.model.append(
            **block, position_ids=positions, cache=self.cache, memory=self.memory,
        )
        assert_state_dtypes(self.cache)
        if kv_length(self.cache) > self.cfg["memory"]["kv_guard_tokens"]:
            raise ValueError("Resident KV exceeds declared guard")
        return hidden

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

    @torch.inference_mode()
    def observe(self, episode_uid, step_id, rgb):
        if not self.valid or self.busy or episode_uid != self.episode_uid:
            raise ValueError("Invalid, busy, or mismatched session")
        if self.last_result is not None and step_id == self.next_step - 1:
            return self.last_result
        if step_id != self.next_step:
            raise ValueError("Out-of-order observation")
        self.busy = True
        torch.cuda.synchronize()
        started = time.perf_counter()
        timer = (
            StageTimer()
            if self.cfg["runtime"].get("profile_components", False)
            else None
        )
        self.model._stage_timer = timer
        try:
            with timed(self.model, "image_preprocessing"):
                block = self.serializer.encode_observation(rgb, step_id)
            self._begin_step(step_id, block)
            start = self.positions.logical_token_count
            image = block["input_ids"][0].eq(self.serializer.image_id).nonzero().reshape(-1)
            self.memory.open_group(step_id, start, start + int(image[0]))
            hidden = self._append_segment(block, "observation")
            extra = {}
            response = []
            if timer is not None:
                torch.cuda.synchronize()
                decode_started = time.perf_counter()
            forbidden = set(self.serializer.tokenizer.all_special_ids) - {
                self.serializer.eos
            }
            # Greedy decoding of the canonical action text, closed by <|im_end|>.
            for _ in range(MAX_RESPONSE_TOKENS):
                token = int(self.model.backbone.lm_head(hidden[0, -1]).argmax())
                if token == self.serializer.eos:
                    self._append_segment(
                        self.serializer.text_block([token] + self.serializer.separator),
                        "response_close",
                    )
                    text = self.serializer.tokenizer.decode(
                        response,
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    cls = parse_action(text)
                    extra.update(
                        response_token_ids=response + [token],
                        response_text=text,
                        decode_tokens=len(response) + 1,
                    )
                    break
                if token in forbidden:
                    raise ValueError(f"Forbidden structural token {token}")
                response.append(token)
                hidden = self._append_segment(self.serializer.text_block([token]),
                                              "response_token")
            else:
                raise ValueError(
                    "Response limit reached without assistant terminator"
                )
            if timer is not None:
                torch.cuda.synchronize()
                timer.seconds["text_autoregressive_decode"] = (
                    time.perf_counter() - decode_started
                )
            self.memory.close_group(self.positions.logical_token_count)
            if self.cfg["runtime"].get("action_diagnostics", False):
                extra["episodic"] = {str(k): v for k, v in self.memory.summary().items()}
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
            return self.last_result
        except Exception:
            self.valid = False
            raise
        finally:
            self.model._stage_timer = None
            self.busy = False
