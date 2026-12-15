#!/usr/bin/env python3
"""Replay frozen training batches on unmerged step-512 weights, without optimizer updates."""
import argparse
from pathlib import Path
import time

import torch

import run_step1_batch as batch
from stage0 import load
from qwen_vl.data.sft_index import load_index
from qwen_vl.eval.habitat_r2r import atomic_json, sha256
from qwen_vl.runtime import load_model
from qwen_vl.training.adapters import add_adapters, configure_native, restore_adapters, restore_native
from qwen_vl.training.forward import action_losses, encode_episode, supervised_forward
from qwen_vl.training.geometry import GeometryGradients, GeometryTask
from qwen_vl.training.resume import validate_state_contract
from qwen_vl.training.trainer import memory_artifacts, seed_everything

STEPS = (128, 256, 512)


def replay(args):
    frozen, _, train, order = batch.verify_inputs()
    run = load(args.run / "run.json")
    cfg = run["args"]
    calibration = load(batch.CALIBRATION)
    if (run["train"] != train or run["calibration_sha256"] != frozen["fixed_calibration_sha256"]
            or run["index_sha256"] != frozen["index_sha256"] or run["geometry"]["layer"] != 18):
        raise ValueError("Unexpected replay training contract")
    source = args.run / "snapshots/step_000512/training.pt"
    state = torch.load(source, map_location="cpu", weights_only=True)
    validate_state_contract(state, run)
    if state["step"] != 512:
        raise ValueError("Expected a step-512 snapshot")
    _, episodes = load_index(batch.stage0.INDEX)
    seed_everything(429)
    config = load(batch.CONFIG)
    config["memory"]["artifacts"] = memory_artifacts(calibration["floors"], calibration)
    model, serializer = load_model(config, str(batch.BASE), device=args.device)
    adapters = add_adapters(model, cfg["rank"], cfg["alpha"])
    native = configure_native(model, "gdn")
    restore_adapters(adapters, state["adapters"])
    restore_native(native, state["native"])
    param = adapters["layers.18.linear_attn.out_proj"][2].b
    recipe = cfg.get("geometry_recipe", "original")
    task = GeometryTask(Path(cfg["geometry_labels"]), train, model.config.text_config.hidden_size, 18, recipe)
    if task.digest != run["geometry"]["labels_sha256"] or task.blocked_weight != run["geometry"]["blocked_pos_weight"]:
        raise ValueError("Geometry archive or recipe mismatch")
    task.load_state_dict(state["geometry"])
    task.to(param.device)
    del state
    model.train()
    weight = cfg["geometry_loss_weight"]
    results = []
    for step in STEPS:
        begin = time.monotonic()
        uids = order[(step - 1) * 8:step * 8]
        gradients = GeometryGradients(param, task.slices)
        action = torch.zeros_like(param)
        direct = torch.zeros_like(param)
        for uid in uids:
            episode = episodes[uid]
            sequence = encode_episode(model, serializer, batch.stage0.DATA, episode, vision_batch=32, frame_workers=4)
            readout = []
            print("Replaying", uid, len(episode), flush=True)
            with gradients.capture(model, 18, sequence):
                logits = supervised_forward(model, sequence, observation_readout=(18, readout))
            auxiliary, components = task.loss(episode, readout[0])
            gradients.add_local(task, episode, readout.pop(), weight / len(uids))
            direct.add_(torch.autograd.grad(auxiliary * (weight / len(uids)), param, retain_graph=True)[0])
            action.add_(torch.autograd.grad(action_losses(logits, sequence).mean() / len(uids), param)[0])
            del logits, sequence, auxiliary, components
        summed = gradients.buffer.sum(0)
        error = float((direct - summed).norm() / direct.norm())
        # LoRA uses BF16 projections. Individual VJPs round differently from a single VJP.
        if not 0 <= error < .05:
            raise ValueError(f"Component gradient relative error {error}")
        report = gradients.measure(action + summed)
        results.append(dict(batch=step, episodes=uids, relative_l2=error, seconds=time.monotonic()-begin, **report))
        print(step, results[-1], flush=True)
    atomic_json(args.out, dict(step=512, recipe=recipe, weight=weight, training_sha256=sha256(source),
                               labels_sha256=task.digest, batches=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    options.out.parent.mkdir(parents=True, exist_ok=True)
    replay(options)
