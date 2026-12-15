"""Compare SFT token predictions and visibility to online teacher forcing."""

from collections import defaultdict

import numpy as np
import torch
from PIL import Image

from qwen_vl.data.sft_actions import HABITAT_TO_CLASS
from qwen_vl.data.sft_index import open_frame
from qwen_vl.stream.positions import PositionLedger
from qwen_vl.stream.session import StreamSession
from qwen_vl.training.forward import encode_episode, supervised_forward


class RecordingLedger(PositionLedger):
    def __init__(self):
        super().__init__()
        self.blocks = []

    def append(self, *args, **kwargs):
        result = super().append(*args, **kwargs)
        self.blocks.append(result.cpu())
        return result


class TeacherForcingSession(StreamSession):
    position_ledger = RecordingLedger

    @torch.inference_mode()
    def replay(self, data_root, episode, steps, diagnostics=False):
        self.reset(episode.uid, episode.instruction)
        logits, rows = [], []
        visible = defaultdict(list)
        scores = defaultdict(list)
        scorers = {attention: self.memory.scorers[gdn]
                   for gdn, attention in self.model.memory_spec.scoring_pairs}
        for step in range(steps):
            block = self.serializer.encode_observation(open_frame(data_root, episode, step), step)
            self._begin_step(step, block)
            start = self.positions.logical_token_count
            visual_start = start + int(block["mm_token_type_ids"][0].nonzero()[0, 0])
            self.memory.open_group(step, start, visual_start)
            hidden = self._append_segment(block, "observation")
            if diagnostics:
                for layer, scorer in scorers.items():
                    scores[layer].append((float(self.memory.groups[-1].scores[layer]),
                                          float(scorer.state.norm())))
            action = self.serializer.action_ids[HABITAT_TO_CLASS[episode.actions[step]]]
            for token in action:
                rows.append(self.positions.logical_token_count - 1)
                logits.append(self.model.backbone.lm_head(hidden[0, -1]).float().cpu())
                if token != self.serializer.eos:
                    hidden = self._append_segment(self.serializer.text_block([token]),
                                                  "response_token")
                else:
                    self._append_segment(self.serializer.text_block([token] + self.serializer.separator),
                                         "response_close")
            self.memory.close_group(self.positions.logical_token_count)
            for layer in self.memory.attention_layers:
                recent = tuple(group.step_id for group in self.memory.groups)
                old = tuple(map(int, self.memory.running[layer].frame_sources))
                visible[layer].append((old + recent, self.memory.resident[layer].copy()))
        return (torch.stack(logits), torch.cat(self.positions.blocks, dim=-1), rows,
                dict(visible), dict(scores))


@torch.inference_mode()
def compare_to_stream(model, serializer, root, episode, steps, backend, future_check=False,
                      diagnostics=False, input_check=False):
    model.eval()
    sequence = encode_episode(model, serializer, root, episode, steps=steps,
                              check_positions=input_check)
    trace = {}
    score_details = {} if diagnostics else None
    actual = supervised_forward(model, sequence, backend, trace=trace,
                                diagnostics=score_details).float().cpu()
    expected, positions, rows, visible, stream_scores = TeacherForcingSession(model, serializer).replay(
        root, episode, len(sequence.groups), diagnostics)
    if not torch.equal(positions, sequence.positions.cpu()) or rows != sequence.prediction_rows.tolist():
        raise RuntimeError("Training and stream logical/mRoPE positions or predictor rows differ")
    equal_tokens = actual.argmax(-1).eq(expected.argmax(-1))
    first_token_difference = None
    cursor = 0
    for step, group in enumerate(sequence.groups):
        if not bool(equal_tokens[cursor:cursor + group.target_count].all()):
            first_token_difference = step
            break
        cursor += group.target_count
    frame_matches = frame_rows = visibility_matches = 0
    first_visibility_difference = None
    per_layer = {}
    first_layer_difference = {}
    for layer, windows in trace.items():
        layer_matches = 0
        for step, (window, (frames, expected_rows)) in enumerate(
                zip(windows[1:], visible[layer], strict=True)):
            ids = np.concatenate([np.arange(start, end) for start, end in window.key_ranges])
            matches = window.frames == frames and np.array_equal(ids, expected_rows)
            layer_matches += matches
            expired = step - model.memory_spec.recent_groups
            old_frames = {frame for frame in frames if frame <= expired}
            frame_matches += len(old_frames.intersection(window.frames))
            frame_rows += len(old_frames)
            if not matches:
                first_layer_difference.setdefault(layer, step)
                first_visibility_difference = min(first_visibility_difference, step) if (
                    first_visibility_difference is not None) else step
        visibility_matches += layer_matches
        per_layer[str(layer)] = layer_matches / len(sequence.groups)
    report = dict(episode=episode.uid, steps=len(sequence.groups), backend=backend,
                  logical_positions_equal=True, mrope_equal=True,
                  top_token_agreement=float(equal_tokens.float().mean()),
                  logits_rmse=float((actual - expected).square().mean().sqrt()),
                  frame_row_agreement=frame_matches / frame_rows if frame_rows else None,
                  exact_visibility_agreement=visibility_matches / (len(sequence.groups) * len(trace)),
                  exact_visibility_by_layer=per_layer, first_token_difference=first_token_difference,
                  first_visibility_difference=first_visibility_difference)
    if diagnostics or input_check:
        reference_sequence = encode_episode(model, serializer, root, episode, steps=steps,
                                            vision_batch=1, frame_workers=0)
        if not torch.equal(reference_sequence.positions, sequence.positions):
            raise RuntimeError("Cached and single-frame positions differ")
        if input_check:
            delta = (sequence.embeddings.float() - reference_sequence.embeddings.float())
            report["vision_features"] = dict(rmse=float(delta.square().mean().sqrt()),
                                             max_absolute_error=float(delta.abs().max()))
            torch.testing.assert_close(sequence.embeddings, reference_sequence.embeddings,
                                       atol=0.05, rtol=0.02)
        if diagnostics:
            reference_trace = {}
            baseline = supervised_forward(model, reference_sequence, backend, trace=reference_trace,
                                          drift_batch=1).float().cpu()
            report["per_segment_reference"] = dict(
                online_top_token_agreement=float(baseline.argmax(-1).eq(expected.argmax(-1)).float().mean()),
                online_logits_rmse=float((baseline - expected).square().mean().sqrt()),
                optimized_top_token_agreement=float(baseline.argmax(-1).eq(actual.argmax(-1)).float().mean()),
                optimized_logits_rmse=float((baseline - actual).square().mean().sqrt()),
                exact_windows_equal=reference_trace == trace)
            for layer, details in score_details.items():
                step = first_layer_difference.get(layer)
                details["first_divergent_step"] = step
                if step is not None:
                    frames = set(visible[layer][step][0]) ^ set(trace[layer][step + 1].frames)
                    details["divergent_candidates"] = [
                        dict(frame=frame, training_priority=details["priorities"][frame],
                             per_segment_priority=details["reference_priorities"][frame],
                             online_priority=stream_scores[layer][frame][0],
                             training_after_state_norm=details["after_state_norms"][frame],
                             online_after_state_norm=stream_scores[layer][frame][1])
                        for frame in sorted(frames)]
                del details["priorities"], details["reference_priorities"], details["after_state_norms"]
            report["drift_diagnostics"] = score_details
    if future_check:
        if len(sequence.groups) < 2:
            raise ValueError("Future-frame test needs at least two steps")
        future = len(sequence.groups) - 1
        altered = encode_episode(model, serializer, root, episode, steps=steps,
                                 replacement=(future, Image.new("RGB", (640, 480), (119, 37, 239))))
        altered_trace = {}
        altered_logits = supervised_forward(model, altered, backend, trace=altered_trace).float().cpu()
        earlier = sum(group.target_count for group in sequence.groups[:future])
        if any(trace[layer][:future + 1] != altered_trace[layer][:future + 1] for layer in trace):
            raise RuntimeError("Future frame changed earlier visibility")
        torch.testing.assert_close(actual[:earlier], altered_logits[:earlier], atol=0, rtol=0)
        report["future_frame_invariance"] = True
    return report
