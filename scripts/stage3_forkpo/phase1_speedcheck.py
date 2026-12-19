"""Time a real ForkPO batch item and compare short native and packed gradients."""

import argparse
import json
from pathlib import Path
import time

import torch

from common import MODEL, PILOT
from phase1_inputs import CONFIG, save_json
from phase1_parity import recorded_frame_map, replay
from phase1_train import grouped_batch, work_order
from qwen_vl.contracts import HABITAT_IDS
from qwen_vl.runtime import load_checkpoint
from qwen_vl.stage3.policy_forward import action_scores
from qwen_vl.stage3.policy_loss import credit, trajectory_loss
from qwen_vl.training.adapters import add_adapters, configure_native


def timed(function):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = function()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def gradient_groups(model):
    groups = {"lora": {}, "gdn": {}}
    for name, param in model.named_parameters():
        if param.requires_grad:
            groups["lora" if name.endswith((".a", ".b")) else "gdn"][name] = param
    return groups


def snapshot_gradients(groups):
    return {group: {name: param.grad.detach().cpu().clone() if param.grad is not None else None
                    for name, param in tensors.items()} for group, tensors in groups.items()}


def compare_gradients(reference, candidate):
    result = {}
    for group, values in reference.items():
        dot = reference_sq = candidate_sq = delta_sq = 0.
        missing = []
        for name, value in values.items():
            actual = candidate[group][name]
            if value is None or actual is None:
                if value is not actual:
                    missing.append(name)
                continue
            value, actual = value.double().flatten(), actual.double().flatten()
            dot += float(torch.dot(value, actual))
            reference_sq += float(torch.dot(value, value))
            candidate_sq += float(torch.dot(actual, actual))
            diff = actual - value
            delta_sq += float(torch.dot(diff, diff))
        result[group] = dict(cosine=dot / (reference_sq * candidate_sq) ** .5,
                             relative_l2=(delta_sq / reference_sq) ** .5,
                             native_l2=reference_sq ** .5, fast_l2=candidate_sq ** .5,
                             missing_gradient_disagreements=missing)
    return result


def short_check(model, serializer, record, length):
    (sequence, executed, actions, _), _ = timed(
        lambda: replay(record, "main", model, serializer, 1, diagnostic_limit=length))
    groups = gradient_groups(model)
    weights = torch.arange(1, length + 1, device="cuda", dtype=torch.float32)
    indices = torch.tensor([HABITAT_IDS.index(a) for a in executed], device="cuda")
    snapshots, seconds, scores = [], {}, {}
    for name in ("native", "packed"):
        model.zero_grad(set_to_none=True)
        def run():
            native = name == "native"
            _, logs = action_scores(model, serializer, sequence, executed, native=native,
                                    recorded_frames=None if native else recorded_frame_map(actions))
            loss = -(logs.gather(1, indices[:, None]).flatten() * weights).sum() / weights.sum()
            loss.backward()
            return logs.detach().cpu().tolist()
        scores[name], seconds[name] = timed(run)
        snapshots.append(snapshot_gradients(groups))
    return dict(length=length, seconds=seconds, scores=scores,
                gradient=compare_gradients(*snapshots))


def long_check(model, serializer, reference, record, vision_batch, reuse_frames):
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    (sequence, executed, actions, _), encode = timed(
        lambda: replay(record, "main", model, serializer, vision_batch))
    frames = recorded_frame_map(actions) if reuse_frames else None
    if len(executed) != 500:
        raise ValueError("Benchmark item must contain all 500 physical decisions")
    with torch.no_grad():
        (_, ref_logp), ref_time = timed(
            lambda: action_scores(reference, serializer, sequence, executed, recorded_frames=frames))
    (_, logs), forward_time = timed(
        lambda: action_scores(model, serializer, sequence, executed, recorded_frames=frames))
    weights = credit(actions, record["version"], .7)
    loss, _ = trajectory_loss(logs, ref_logp, weights, sum(weights.sampled), CONFIG["beta_kl"])
    _, backward_time = timed(loss.backward)
    return dict(uid=record["row"]["uid"], rollout_id=record["rollout_id"], length=len(executed),
                loss=float(loss.detach()), forward_backward_seconds=ref_time + forward_time + backward_time,
                end_to_end_seconds=encode + ref_time + forward_time + backward_time,
                encode_seconds=encode, ref_forward_seconds=ref_time, train_forward_seconds=forward_time,
                train_backward_seconds=backward_time, reused_frames=reuse_frames, vision_batch=vision_batch,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def batch_check(model, serializer, reference, source, rank, vision_batch):
    paths = sorted(source.rglob("rollout.json"))
    records = [json.loads(path.read_text()) for path in paths]
    instructions = {r["row"]["uid"]: r["row"] for r in records}
    batch = sorted(instructions.values(), key=lambda row: row["order"])
    weighted, normalizer, _, _ = grouped_batch(batch, paths, "E", "phase1a:0")
    items = work_order(weighted, 2)[rank]
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    results = []
    started = time.perf_counter()
    for record, key, weights, _ in items:
        path_start = time.perf_counter()
        sequence, executed, actions, start = replay(record, key, model, serializer, vision_batch)
        frames = recorded_frame_map(actions)
        if any(weights.sampled):
            with torch.no_grad():
                _, ref_logp = action_scores(reference, serializer, sequence, executed, recorded_frames=frames,
                                           score_begin=start)
        else:
            ref_logp = torch.zeros((len(actions), 4), device="cuda")
        _, logs = action_scores(model, serializer, sequence, executed, recorded_frames=frames, score_begin=start)
        loss, _ = trajectory_loss(logs, ref_logp, weights, normalizer, CONFIG["beta_kl"])
        loss.backward()
        torch.cuda.synchronize()
        results.append(dict(uid=record["row"]["uid"], rollout_id=record["rollout_id"], trajectory=key,
                            length=len(actions), seconds=time.perf_counter() - path_start,
                            loss=float(loss.detach())))
        print(results[-1], flush=True)
        del sequence, logs, ref_logp, loss
    return dict(rank=rank, global_main_decisions=normalizer, work=results,
                seconds=time.perf_counter() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--record", type=Path)
    source.add_argument("--batch", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--short-length", type=int)
    parser.add_argument("--vision-batch", type=int, default=1)
    parser.add_argument("--recompute-frames", action="store_true")
    parser.add_argument("--rank", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(CONFIG["seed"])
    model, serializer = load_checkpoint(PILOT, MODEL)
    model.eval()
    add_adapters(model, CONFIG["lora_rank"], CONFIG["lora_alpha"])
    configure_native(model, "gdn")
    if args.short_length:
        record = json.loads(args.record.read_text())
        result = short_check(model, serializer, record, args.short_length)
    else:
        reference, _ = load_checkpoint(PILOT, MODEL)
        reference.eval().requires_grad_(False)
        if args.batch:
            result = batch_check(model, serializer, reference, args.batch, args.rank, args.vision_batch)
        else:
            record = json.loads(args.record.read_text())
            result = long_check(model, serializer, reference, record, args.vision_batch, not args.recompute_frames)
    save_json(args.out, result)
    print({key: value for key, value in result.items() if key != "scores"}, flush=True)


if __name__ == "__main__":
    main()
