"""Measure native behavior agreement using the actual differentiable RL forward."""

import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from common import MODEL, PILOT
from phase1_inputs import CONFIG, PHASE, save_json
from qwen_vl.contracts import HABITAT_IDS
from qwen_vl.runtime import load_checkpoint
from qwen_vl.stage3.habitat import frame_digest
from qwen_vl.stage3.policy_forward import action_scores
from qwen_vl.training.adapters import add_adapters, configure_native
from qwen_vl.training.forward import encode_episode
from qwen_vl.training.prefetch import prepare_observation_block


def observations(path, count):
    with Path(path).open("rb") as stream:
        for _ in range(count):
            yield np.load(stream, allow_pickle=False)


def replay(record, key, model, serializer, batch, *, diagnostic_limit=None):
    main = record["main"]
    path = record[key]
    start = path.get("start", 0)
    actions = main["actions"][:start] + path["actions"]
    images = itertools.chain(observations(main["image_file"], start),
                             observations(path["image_file"], len(path["actions"])))
    if diagnostic_limit is not None:
        actions = actions[:diagnostic_limit]
    metadata = record["row"]

    if not actions or len(actions) > CONFIG["max_steps"]:
        raise ValueError(f"Invalid physical trajectory length at {metadata['uid']}")
    for step, action in enumerate(actions):
        expected = serializer.action_ids[HABITAT_IDS.index(action["executed_action"])]
        if action["step"] != step or tuple(action["tokens"]) != tuple(expected):
            raise ValueError(f"Noncanonical history at {metadata['uid']}:{step}")

    def read(step):
        rgb = next(images)
        if frame_digest(rgb) != actions[step]["rgb_sha256"]:
            raise ValueError(f"Replay RGB checksum differs at {metadata['uid']}:{step}")
        return Image.fromarray(rgb)

    blocks = (prepare_observation_block(serializer, read, i, min(i + batch, len(actions)))
              for i in range(0, len(actions), batch))
    class Episode:
        def __init__(self):
            self.uid = metadata["uid"]
            self.instruction = metadata["instruction"].strip()
            self.actions = [action["executed_action"] for action in actions]

        def __len__(self):
            return len(self.actions)

    episode = Episode()
    with torch.no_grad():
        sequence = encode_episode(model, serializer, None, episode, vision_batch=batch,
                                  prepared_blocks=blocks)
    return sequence, episode.actions, actions, start


def quantiles(values):
    if not values:
        return None
    return dict(zip(("p50", "p95", "p99", "max"), map(float, np.quantile(values, [0.5, .95, .99, 1.]))))


def recorded_frame_map(actions):
    layers = actions[0]["retained_frames"]
    if any(step["retained_frames"].keys() != layers.keys() for step in actions):
        raise ValueError("Rollout changes its attention-layer set")
    return {layer: [step["retained_frames"][layer] for step in actions] for layer in layers}


def summarize(rows):
    errors = [row["ratio_error"] for row in rows]
    return dict(
        count=len(rows), ratio_mae=float(np.mean(errors)) if errors else None,
        ratio_error=quantiles(errors), four_action_kl=quantiles([row["kl"] for row in rows]),
        four_action_kl_mean=float(np.mean([row["kl"] for row in rows])) if rows else None,
        max_log_prob_error=max((row["max_log_error"] for row in rows), default=None),
        top1_matches=sum(row["top1_match"] for row in rows),
        retained_frame_mismatch_steps=sum(bool(row["frame_mismatch"]) for row in rows),
        first_anomaly=next((row for row in rows if row["ratio_error"] >= CONFIG["gate1"]["ratio_mae_lt"]), None),
    )


def measure(model, serializer, record, key, batch, *, grad, native=False, native_pack=0,
            backward=False, diagnostic_limit=None, reuse_frames=False):
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    sequence, executed, actions, start = replay(record, key, model, serializer, batch, diagnostic_limit=diagnostic_limit)
    trace = {}
    with torch.set_grad_enabled(grad):
        raw, logs = action_scores(model, serializer, sequence, executed, trace=trace, native=native,
                                  native_pack=native_pack,
                                  recorded_frames=recorded_frame_map(actions) if reuse_frames else None)
    tracked = logs.requires_grad
    gradient = None
    if backward:
        tick_backward = time.perf_counter()
        model.zero_grad(set_to_none=True)
        (-logs[:, 0].mean()).backward()
        gradient = dict(seconds=time.perf_counter() - tick_backward)
        for name in ("lora", "gdn"):
            parameters = [p for key, p in model.named_parameters() if p.requires_grad
                          and ((name == "lora") == key.endswith((".a", ".b")))]
            norms = [p.grad.float().norm() for p in parameters if p.grad is not None]
            gradient[name] = float(torch.linalg.vector_norm(torch.stack(norms))) if norms else 0.
        if not all(np.isfinite(gradient[key]) and gradient[key] > 0 for key in ("lora", "gdn")):
            raise RuntimeError(f"Missing finite gradient in a trainable group: {gradient}")
        model.zero_grad(set_to_none=True)

    if grad and not tracked:
        raise RuntimeError("Gate forward is missing autograd")
    train = logs.detach().cpu().double().numpy()
    train_raw = raw.detach().cpu().double().numpy()
    del raw, logs, sequence
    rows = []
    version = record["version"]
    for i, step in enumerate(actions):
        if step["policy_version"] != version:
            raise ValueError(f"Mixed versions at {record['row']['uid']}:{i}")
        if i < start or step["action_source"] != "policy":
            continue
        sampled = step["sampled_action"]
        if sampled != step["executed_action"]:
            raise ValueError("An effective policy action differs from its sample")
        old = np.array(step["normalized_action_log_probs"], dtype=np.float64)
        action = HABITAT_IDS.index(sampled)
        difference = train[i, action] - step["behavior_log_prob"]
        if set(trace) != set(step["retained_frames"]):
            raise ValueError("Training and behavior report different attention layers")
        mismatch = {layer: dict(train=frames[i], behavior=step["retained_frames"][layer])
                    for layer, frames in trace.items() if frames[i] != step["retained_frames"][layer]}
        rows.append(dict(uid=record["row"]["uid"], dataset=record["row"]["dataset"], rollout_id=record["rollout_id"],
                         trajectory=key, length=len(actions), step=i, sampled_action=sampled, version=version,
                         behavior_log_prob=step["behavior_log_prob"], train_log_prob=float(train[i, action]),
                         behavior_sequence=step["raw_sequence_log_probs"], train_sequence=train_raw[i].tolist(),
                         behavior_action_logs=old.tolist(), train_action_logs=train[i].tolist(),
                         ratio_error=float(abs(np.expm1(difference))),
                         max_log_error=float(np.max(np.abs(train[i] - old))),
                         kl=float(np.sum(np.exp(train[i]) * (train[i] - old))),
                         frame_mismatch=mismatch, top1_match=bool(train[i].argmax() == old.argmax())))
    memory = dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    return dict(rows=rows, requires_grad=tracked, memory=memory, gradient=gradient, seconds=time.perf_counter() - tick)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=PHASE / "phase1a" / "batch_000000")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--vision-batch", type=int, default=1)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--native-pack", type=int, default=0)
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--diagnostic-limit", type=int)
    parser.add_argument("--reuse-frames", action="store_true")
    args = parser.parse_args()
    records = sorted(args.records.rglob("rollout.json"))[args.index::args.shards][:args.limit]
    if not records:
        raise ValueError("No collected rollouts found")
    torch.manual_seed(CONFIG["seed"])
    torch.set_num_threads(1)
    model, serializer = load_checkpoint(PILOT, MODEL)
    adapters = add_adapters(model, CONFIG["lora_rank"], CONFIG["lora_alpha"])
    configure_native(model, "gdn")
    assert adapters
    results = []
    for file in records:
        record = json.loads(file.read_text())
        for key in ("main", "branch"):
            if record[key] is not None:
                result = measure(model, serializer, record, key, args.vision_batch, grad=True, native=args.native,
                                 native_pack=args.native_pack,
                                 backward=args.backward, diagnostic_limit=args.diagnostic_limit,
                                 reuse_frames=args.reuse_frames)
                results.append(dict(file=str(file), key=key, **result))
                rows = [row for item in results for row in item["rows"]]
                save_json(args.out, dict(complete=False, summary=summarize(rows), results=results))
                print(file, key, summarize(result["rows"]) | {"first_anomaly": None}, flush=True)
    save_json(args.out, dict(complete=True, summary=summarize(rows), results=results))


if __name__ == "__main__":
    main()
