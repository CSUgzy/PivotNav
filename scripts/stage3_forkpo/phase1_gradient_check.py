"""Compare packed policy gradients to independent same-kernel candidate replays."""

import argparse
import json
from pathlib import Path
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint

from common import MODEL, PILOT
from phase1_inputs import CONFIG, save_json
from phase1_parity import recorded_frame_map, replay
from phase1_speedcheck import compare_gradients, gradient_groups, snapshot_gradients
from qwen_vl.contracts import HABITAT_IDS
from qwen_vl.runtime import load_checkpoint
from qwen_vl.stage3.policy_forward import action_scores, rollout_windows
from qwen_vl.training.adapters import add_adapters, configure_native
from qwen_vl.training.forward import sparse_batches


def independent_score(model, main, step, code, windows, recompute):
    """Execute one candidate after its actual prefix without any private layout."""
    text = model.backbone.model.language_model
    start = main.groups[step].response_start
    prefix = model.embed(torch.tensor([code[:-1]], device=main.embeddings.device))
    end = start + prefix.size(1)
    hidden = torch.cat((main.embeddings[:, :start], prefix, main.embeddings[:, end:]), dim=1)
    rotary = text.rotary_emb(hidden, main.positions[1:])
    for index, layer in enumerate(text.layers):
        args = dict(position_embeddings=rotary, position_ids=main.positions[0],
                    attention_mask=None, past_key_values=None, use_cache=False)
        if layer.layer_type == "full_attention":
            args.update(sft_windows=windows[str(index)], sft_backend="sparse", sft_deterministic=True)
        if recompute:
            hidden = checkpoint(partial(layer, **args), hidden, use_reentrant=False)
        else:
            hidden = layer(hidden, **args)
    predictors = text.norm(hidden[0, start - 1:end])
    logits = model.backbone.lm_head(predictors).float()
    labels = torch.tensor(code, device=hidden.device)
    return (logits.gather(1, labels[:, None]).flatten() - logits.logsumexp(-1)).sum()


def check(model, serializer, record, length, begin):
    main, executed, actions, _ = replay(record, "main", model, serializer, 1, diagnostic_limit=length)
    if len(executed) != length or not 0 < begin < length:
        raise ValueError("The check requires scored decisions and a live, unscored prefix")
    frames = recorded_frame_map(actions)
    windows = {i: sparse_batches(rollout_windows(main.groups, model.memory_spec, retained), main.embeddings.device)
               for i, retained in frames.items()}
    selected = torch.tensor([HABITAT_IDS.index(a) for a in executed[begin:]], device="cuda")
    weights = torch.arange(1, length - begin + 1, device="cuda", dtype=torch.float32)

    def objective(logs):
        return -(logs.gather(1, selected[:, None]).flatten() * weights).sum() / weights.sum()

    groups = gradient_groups(model)
    model.zero_grad(set_to_none=True)
    raw_fast, logs_fast = action_scores(model, serializer, main, executed, score_begin=begin, recorded_frames=frames)
    objective(logs_fast[begin:]).backward()
    fast = snapshot_gradients(groups)
    scores_fast = raw_fast[begin:].detach()
    del raw_fast, logs_fast
    model.zero_grad(set_to_none=True)

    cases = [(step, tuple(code)) for step in range(begin, length) for code in serializer.action_ids]
    with torch.no_grad():
        values = torch.stack([independent_score(model, main, step, code, windows, False)
                              for step, code in cases]).reshape(length - begin, -1)
    leaves = values.detach().requires_grad_(True)
    upstream, = torch.autograd.grad(objective(leaves.log_softmax(-1)), leaves)
    for (step, code), derivative in zip(cases, upstream.flatten(), strict=True):
        independent_score(model, main, step, code, windows, True).backward(derivative)
    reference = snapshot_gradients(groups)
    gradient = compare_gradients(reference, fast)
    for group in gradient.values():
        group["norm_ratio_fast_over_reference"] = group["fast_l2"] / group["native_l2"]
        group["reference_l2"] = group.pop("native_l2")
        group["passed"] = (group["cosine"] >= .999 and group["relative_l2"] <= .02
                           and not group["missing_gradient_disagreements"])
    diff = scores_fast - values
    return dict(
        passed=all(group["passed"] for group in gradient.values()),
        uid=record["row"]["uid"], rollout_id=record["rollout_id"], trajectory_length=length,
        score_begin=begin, independent_candidates=len(cases), backend="FLA chunk + FlashAttention sparse",
        gradient=gradient, max_raw_sequence_difference=float(diff.abs().max()),
        reference_scores=values.cpu().tolist(), packed_scores=scores_fast.cpu().tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--begin", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(CONFIG["seed"])
    model, serializer = load_checkpoint(PILOT, MODEL)
    model.eval()
    add_adapters(model, CONFIG["lora_rank"], CONFIG["lora_alpha"])
    configure_native(model, "gdn")
    result = check(model, serializer, json.loads(args.record.read_text()), args.length, args.begin)
    save_json(args.out, result)
    print(result["gradient"], flush=True)


if __name__ == "__main__":
    main()
