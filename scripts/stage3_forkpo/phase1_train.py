"""One globally normalized, atomic on-policy update per frozen instruction batch."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from common import MODEL, PILOT
from phase1_inputs import CONFIG, GRADIENT_EVIDENCE, gate1_checks, save_json, training_config
from phase1_parity import recorded_frame_map, replay, summarize
from qwen_vl.contracts import HABITAT_IDS
from qwen_vl.eval.habitat_r2r import sha256
from qwen_vl.runtime import load_checkpoint
from qwen_vl.stage3.policy_forward import action_scores
from qwen_vl.stage3.policy_loss import credit, global_advantages, trajectory_loss
from qwen_vl.training.adapters import (
    adapter_state, add_adapters, configure_native, export_merged_checkpoint, merged_state_dict,
    optimizer_groups, restore_adapters, restore_native,
)
from qwen_vl.training.distributed import TrainingProcess, parameter_buckets, synchronize_parameters


def read(path):
    return json.loads(path.read_text())


def atomic_torch(path, value):
    with path.open("xb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())


def parameter_state(adapters, native, version):
    def host(parameter):
        return parameter.detach().to(device="cpu", copy=True)
    return dict(version=version,
                adapters={key: {name: host(param) for name, param in entry.items()}
                          for key, entry in adapter_state(adapters).items()},
                native={key: host(param) for key, (_, param, _) in native.items()})


def grouped_batch(batch, files, arm, version):
    expected = {row["uid"]: row for row in batch}
    records = {}
    for path in files:
        record = read(path)
        uid = record["row"]["uid"]
        index = record["rollout_id"]
        key = (uid, index)
        if (key in records or uid not in expected or record["row"] != expected[uid]
                or record["version"] != version or record["arm"] != arm
                or index not in range(4) or record["main_seed"] != expected[uid]["main_seeds"][index]):
            raise ValueError(f"Unexpected rollout: {path}")
        records[key] = record
    ordered = [[records[row["uid"], r] for r in range(4)] for row in batch]
    returns = [[rec["main"]["metrics"]["paper"] for rec in group] for group in ordered]
    advantages, std, scale = global_advantages(returns, CONFIG["advantage_epsilon"], CONFIG["branch_std_floor"])
    weighted = []
    normalizer = 0
    for group, group_credit in zip(ordered, advantages, strict=True):
        for record, advantage in zip(group, group_credit, strict=True):
            main = record["main"]
            weights = credit(main["actions"], version, advantage)
            normalizer += sum(weights.sampled)
            weighted.append((record, "main", weights, advantage))
            branch = record["branch"]
            if branch is not None:
                difference = (branch["metrics"]["paper"] - main["metrics"]["paper"]) / scale
                start = branch["start"]
                branch_weights = credit(main["actions"][:start] + branch["actions"], version, difference,
                                        branch_start=start)
                weighted.append((record, "branch", branch_weights, difference))
    if not normalizer:
        raise RuntimeError("No valid sampled main actions in the global batch")
    return weighted, normalizer, std, scale


def work_order(weighted, ranks):
    assignments = [[] for _ in range(ranks)]
    loads = [0] * ranks
    for item in sorted(weighted, key=lambda item: -len(item[2].sampled)):
        rank = min(range(ranks), key=lambda rank: loads[rank])
        assignments[rank].append(item)
        loads[rank] += len(item[2].sampled)
    return assignments


def measured_rows(record, kind, actions, trace, weights, logp, raw):
    logs = logp.detach().cpu().double().numpy()
    sequences = raw.detach().cpu().tolist()
    rows = []
    for index, (step, active) in enumerate(zip(actions, weights.sampled, strict=True)):
        if not active:
            continue
        if trace.keys() != step["retained_frames"].keys():
            raise ValueError(f"Missing attention-layer trace at {record['row']['uid']}:{index}")
        train = logs[index]
        old = np.asarray(step["normalized_action_log_probs"], dtype=np.float64)
        observed = step["behavior_log_prob"]
        action = HABITAT_IDS.index(step["sampled_action"])
        frames = {layer: dict(train=values[index], behavior=step["retained_frames"][layer])
                  for layer, values in trace.items() if values[index] != step["retained_frames"][layer]}
        rows.append(dict(uid=record["row"]["uid"], dataset=record["row"]["dataset"],
                         rollout_id=record["rollout_id"], trajectory=kind, length=len(actions), step=index,
                         version=record["version"], sampled_action=step["sampled_action"],
                         behavior_log_prob=observed, train_log_prob=float(train[action]),
                         ratio_error=float(abs(np.expm1(train[action] - observed))),
                         max_log_error=float(np.max(np.abs(train - old))),
                         behavior_sequence=step["raw_sequence_log_probs"], train_sequence=sequences[index],
                         kl=float(np.sum(np.exp(train) * (train - old))), frame_mismatch=frames,
                         top1_match=bool(train.argmax() == old.argmax())))
    return rows


def distribution(values):
    return (dict(count=len(values), min=min(values), max=max(values), mean=float(np.mean(values)),
                 p50=float(np.median(values)), p95=float(np.quantile(values, .95)))
            if values else dict(count=0, reason="no observations"))


def aggregate(weighted, outputs, std, scale, normalizer):
    main = [item for item in weighted if item[1] == "main"]
    branches = [item for item in weighted if item[1] == "branch"]
    primary = [item[0]["main"] for item in main]
    groups = [primary[i:i + 4] for i in range(0, len(primary), 4)]
    main_weights = [w for _, _, w, _ in main]
    branch_weights = [w for _, _, w, _ in branches]
    grouped_records = [main[i:i + 4] for i in range(0, len(main), 4)]
    by_instruction = {}
    for record, name, weights, advantage in branches:
        by_instruction.setdefault(record["row"]["uid"], []).append((record, name, weights, advantage))
    terminal = Counter()
    terminal_success = Counter()
    for record, name, _, _ in weighted:
        row = record[name]
        terminal[row["terminal"]] += 1
        terminal_success[row["terminal"]] += row["metrics"]["success"]
    categories = Counter(
        ("triggered" if rec["trigger"] is not None else "untriggered")
        + ("_success" if rec["main"]["metrics"]["s_auto"] else "_failure") for rec, _, _, _ in main
    )
    moments = dict(main_rollouts=len(main), instruction_groups=len(groups),
                   official_success=sum(item["metrics"]["success"] for item in primary),
                   autonomous_success=sum(item["metrics"]["s_auto"] for item in primary),
                   paper_reward=distribution([item["metrics"]["paper"] for item in primary]),
                   main_success_groups=dict(Counter(sum(item["metrics"]["success"] for item in group)
                                                    for group in groups)),
                   distinct_actions_per_group=[len({tuple(a["action"] for a in r["actions"]) for r in group})
                                               for group in groups],
                   triggers=dict(categories))
    effective = Counter()
    for group in grouped_records:
        uid = group[0][0]["row"]["uid"]
        related = by_instruction.get(uid, [])
        successes = {record["main"]["metrics"]["success"] for record, _, _, _ in group}
        main_signal = any(any(weights.main) for _, _, weights, _ in group)
        branch_signal = any(any(weights.branch) or any(weights.expert) for _, _, weights, _ in related)
        branch_contrast = any(advantage for _, _, _, advantage in related)
        effective["mixed_success_groups"] += len(successes) > 1
        effective["contrast_groups"] += len(successes) > 1 or branch_contrast
        effective["main_advantage_groups"] += main_signal
        effective["effective_weight_groups"] += main_signal or branch_signal
        effective["all_fail_groups"] += successes == {0}
        effective["all_success_groups"] += successes == {1}
        effective["all_fail_groups_rescued"] += successes == {0} and any(
            record["branch"]["metrics"]["success"] for record, _, _, _ in related)
    moments.update(effective)
    alternatives = []
    for rec, _, _, _ in branches:
        branch = rec["branch"]
        if branch["replacement"] is None:
            continue
        original = rec["main"]["actions"][branch["start"]]
        raw = original["action_probabilities"]
        alternatives.append(dict(
            uid=rec["row"]["uid"], rollout_id=rec["rollout_id"], kind=branch["kind"], step=branch["start"],
            original=original["executed_action"], alternative=branch["replacement"],
            original_probability=raw[HABITAT_IDS.index(original["executed_action"])],
            alternative_probability=raw[HABITAT_IDS.index(branch["replacement"])],
        ))
    branch_stats = dict(
        branches=len(branches), kinds=dict(Counter(record["branch"]["kind"] for record, _, _, _ in branches)),
        successful=sum(rec["branch"]["metrics"]["success"] for rec, _, _, _ in branches),
        rescued_autonomous_failures=sum(not rec["main"]["metrics"]["s_auto"] and rec["branch"]["metrics"]["s_auto"]
                                        for rec, _, _, _ in branches),
        attempted_autonomous_failures=sum(not rec["main"]["metrics"]["s_auto"] for rec, _, _, _ in branches),
        branch_advantage=distribution([delta for _, _, _, delta in branches]),
        branch_signs=dict(Counter("positive" if d > 0 else "negative" if d < 0 else "zero" for _, _, _, d in branches)),
        std_main=std, branch_scale=scale, std_floor_active=std < scale,
        main_nonzero_decisions=sum(sum(value != 0. for value in w.main) for w in main_weights),
        branch_nonzero_decisions=sum(sum(value != 0. for value in w.branch) for w in branch_weights),
        negative_branch_decisions=sum(sum(value < 0. for value in w.branch) for w in branch_weights),
        expert_nonzero_decisions=sum(sum(value > 0. for value in w.expert) for w in branch_weights),
        branch_suffix_lengths=distribution([sum(w.sampled) for w in branch_weights]),
        zero_suffix_successes=sum(rec["branch"]["metrics"]["success"] and not any(weights.branch)
                                  for rec, _, weights, _ in branches),
        alternatives=alternatives,
        step0_actions=dict(Counter(str(value["alternative"]) for value in alternatives
                                   if value["kind"] == "step0")),
        prefix_masked_steps=sum(rec["branch"]["start"] for rec, _, _, _ in branches),
        replacement_masked_steps=sum(a["action_source"] == "replacement" for rec, _, _, _ in branches
                                     for a in rec["branch"]["actions"]),
        terminal=dict(terminal), terminal_success=dict(terminal_success),
        positive_reward_forced_stops=sum(rec[key]["actions"][-1]["forced_stop"] and rec[key]["metrics"]["paper"] > 0
                                         for rec, key, _, _ in weighted),
        expert_calls=sum(rec["branch"]["expert_calls"] for rec, _, _, _ in branches),
        expert_executed_steps=sum(rec["branch"]["expert_executed_steps"] for rec, _, _, _ in branches),
        blindspot_expert_steps=sum(rec["branch"]["expert_executed_steps"] for rec, _, _, _ in branches
                                  if rec["branch"]["kind"] in ("step0", "stall_turn")),
        main_env_steps=sum(len(rec["main"]["actions"]) for rec, _, _, _ in main),
        branch_env_steps=sum(len(rec["branch"]["actions"]) for rec, _, _, _ in branches),
        prefix_replay_env_steps=sum(rec["branch"].get("replayed_steps", rec["branch"]["start"])
                                    for rec, _, _, _ in branches),
        collection_worker_seconds=sum(rec[key]["seconds"] + rec[key].get("replay_seconds", 0.)
                                      for rec, key, _, _ in weighted),
    )
    branch_stats["suffix_by_type"] = {}
    for label in ("all", "step0", "stall_turn"):
        selected = [(rec, weights, delta) for rec, _, weights, delta in branches
                    if label == "all"
                    or (label == "step0" and rec["branch"]["kind"] in ("step0", "stall_turn"))
                    or rec["branch"]["kind"] == label]
        branch_stats["suffix_by_type"][label] = dict(
            branches=len(selected),
            instructions=sorted({rec["row"]["uid"] for rec, _, _ in selected}),
            failed_mains=sum(not rec["main"]["metrics"]["s_auto"] for rec, _, _ in selected),
            rescues=sum(not rec["main"]["metrics"]["s_auto"] and rec["branch"]["metrics"]["s_auto"]
                        for rec, _, _ in selected),
            positive_return_branches=sum(delta > 0 for _, _, delta in selected),
            effective_suffix_actions=sum(sum(value != 0. for value in weights.branch)
                                         for _, weights, _ in selected),
            effective_suffix_absolute_weight=math.fsum(abs(value) for _, w, _ in selected for value in w.branch),
            effective_suffix_signed_weight=math.fsum(value for _, w, _ in selected for value in w.branch),
            zero_effective_suffix_branches=sum(not any(weights.branch) for _, weights, _ in selected),
            interaction_steps=sum(len(rec["branch"]["actions"]) + rec["branch"].get("replayed_steps", 0)
                                  for rec, _, _ in selected),
            expert_steps=sum(rec["branch"]["expert_executed_steps"] for rec, _, _ in selected),
        )
    parity = [row for row in outputs if "ratio_error" in row]
    results = [row for row in outputs if "kl_values" in row]
    losses = dict(
        normalization_main_decisions=normalizer,
        parity=summarize(parity),
        parts={key: sum(row[key] for row in results) for key in ("main", "branch", "expert")},
        kl={kind: distribution([value for row in results if row["kind"] == kind for value in row["kl_values"]])
            for kind in ("main", "branch")},
        replay_seconds=sum(row["replay_seconds"] for row in results),
        forward_backward_worker_seconds=sum(row["compute_seconds"] for row in results),
    )
    return moments, branch_stats, losses, parity


def initialize(model):
    adapters = add_adapters(model, CONFIG["lora_rank"], CONFIG["lora_alpha"])
    native = configure_native(model, "gdn")
    groups = optimizer_groups(adapters, native, CONFIG["lora_lr"], CONFIG["weight_decay"], model,
                              gdn_weight_decay=CONFIG["weight_decay"], gdn_lr=CONFIG["gdn_lr"])
    optimizer = torch.optim.AdamW(groups, betas=tuple(CONFIG["adamw_betas"]), fused=True)
    parameters = list(name for name, value in model.named_parameters() if value.requires_grad)
    audit = {name: dict(shape=list(p.shape), parameters=p.numel(), dtype=str(p.dtype))
             for name, p in model.named_parameters() if p.requires_grad}
    if any("visual" in name for name in parameters):
        raise ValueError("Frozen vision encoder is trainable")
    return adapters, native, optimizer, groups, audit


def checkpoint_contract(root, arm, manifest, total):
    canonical = json.dumps(training_config(read(root / "config.json")), sort_keys=True, separators=(",", ":"))
    sha = {"config.json": hashlib.sha256(canonical.encode()).hexdigest(),
           "provenance.json": sha256(root / "provenance.json")}
    sha["manifest"] = sha256(manifest)
    sha["gradient_equivalence"] = sha256(root / GRADIENT_EVIDENCE)
    return dict(arm=arm, intended_updates=total, fingerprints=sha, scoring=CONFIG["scoring"]["active"])


def lr_for(step, total):
    warmup = math.ceil(total * CONFIG["lr_schedule"]["warmup_fraction"])
    return min(1., (step + 1) / max(warmup, 1))


def restore(path, contract, step, adapters, native, optimizer):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["contract"] != contract or state["step"] != step or state["cursor"] != step * 4:
        raise RuntimeError("Resume contract, optimizer counter or instruction cursor differs")
    restore_adapters(adapters, state["policy"]["adapters"])
    restore_native(native, state["policy"]["native"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    return state["policy"]["version"]


def sync_runtime_config(root):
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        CONFIG.update(read(cfg_path))


def trainer(args, process):
    sync_runtime_config(args.root)
    torch.manual_seed(CONFIG["seed"])
    torch.set_num_threads(1)
    index = process.rank
    root, run, step = args.root, args.run, args.step
    manifest = root / f"manifest_{32 if args.smoke else 256}.json"
    total = CONFIG["smoke_updates"] if args.smoke else CONFIG["pilot_updates"]
    contract = checkpoint_contract(root, args.arm, manifest, total)
    name = "phase1a" if args.smoke else args.arm
    version = f"{name}:{step}"
    model, serializer = load_checkpoint(PILOT, MODEL, device=index)
    model.eval()
    adapters, native, optimizer, groups, audit = initialize(model)
    if step and restore(run / "resume" / f"step_{step:06d}" / "training.pt", contract, step, adapters, native,
                        optimizer) != version:
        raise RuntimeError("Resumed policy version differs")
    train_resident = torch.cuda.memory_allocated()
    ref_model, _ = load_checkpoint(PILOT, MODEL, device=index)
    ref_model.eval().requires_grad_(False)
    reference_resident = torch.cuda.memory_allocated() - train_resident
    params = [p for group in groups for p in group["params"]]
    base_rates = [CONFIG["lora_lr"] if group["name"] == "lora" else CONFIG["gdn_lr"] for group in groups]
    for group, rate in zip(groups, base_rates, strict=True):
        group["lr"] = rate * lr_for(step, total)
    process.primary_call(save_json, run / "trainable_parameters.json", audit)
    rows = read(manifest)["rows"][step * 4:step * 4 + 4]
    weighted, normalizer, std, scale = grouped_batch(rows, sorted(args.batch.rglob("rollout.json")), args.arm, version)
    loss_norm = CONFIG.get("loss_normalization", "global_decisions")
    n_mains = sum(1 for item in weighted if item[1] == "main")
    loss_denom = n_mains if loss_norm == "per_trajectory" else normalizer
    floor_mode = CONFIG.get("branch_length_floor", "none")
    if floor_mode == "mean_main_len":
        branch_floor = max(1., normalizer / max(1, n_mains))
    elif isinstance(floor_mode, (int, float)):
        branch_floor = max(1., float(floor_mode))
    else:
        branch_floor = 1.
    work = work_order(weighted, process.world_size)[process.rank]
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    local = []
    optimizer.zero_grad(set_to_none=True)
    for record, kind, weights, advantage in work:
        tick = time.perf_counter()
        print(f"step={step} rank={index} replay {record['row']['uid']}/{record['rollout_id']} {kind}", flush=True)
        sequence, executed, actions, score_begin = replay(record, kind, model, serializer, 1)
        frames = recorded_frame_map(actions)
        replay_seconds = time.perf_counter() - tick
        if any(weights.sampled):
            with torch.no_grad():
                _, ref_logp = action_scores(ref_model, serializer, sequence, executed, recorded_frames=frames,
                                           score_begin=score_begin)
        else:
            ref_logp = torch.zeros((len(actions), len(HABITAT_IDS)), device=process.device)
        trace = {}
        raw, logp = action_scores(model, serializer, sequence, executed, recorded_frames=frames,
                                  trace=trace, score_begin=score_begin)
        local.extend(measured_rows(record, kind, actions, trace, weights, logp, raw))
        loss, pieces = trajectory_loss(logp, ref_logp, weights, loss_denom, CONFIG["beta_kl"],
                                       normalization=loss_norm, branch_length_floor=branch_floor)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {kind} loss at {record['row']['uid']}/{record['rollout_id']}")
        loss.backward()
        local.append(dict(kind=kind, main=float(pieces["main"]), branch=float(pieces["branch"]),
                          expert=float(pieces["expert"]), kl_values=pieces["kl"].cpu().tolist(),
                          advantage=advantage, replay_seconds=replay_seconds,
                          compute_seconds=time.perf_counter() - tick - replay_seconds))
        print(f"step={step} rank={index} {record['row']['uid']}/{record['rollout_id']} {kind} "
              f"L={len(actions)} seconds={time.perf_counter() - tick:.2f}", flush=True)
        del sequence, logp, raw, loss, ref_logp, pieces
    gathered = process.gather(dict(
        output=local, elapsed=time.perf_counter() - started,
        allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
        train_policy_resident=train_resident, reference_policy_resident=reference_resident,
        total=torch.cuda.get_device_properties(index).total_memory,
    ))

    def validate_before_update():
        outputs = [item for rank in gathered for item in rank["output"]]
        moments, branch_stats, losses, parity = aggregate(weighted, outputs, std, scale, normalizer)
        outcome = losses["parity"]
        label = "preflight" if args.preflight_only else "pre_update"
        evidence = run / "diagnostics" / f"{label}_{step:06d}.json"
        buckets = {}
        for row in parity:
            length = row["length"]
            span = "<128" if length < 128 else "128–449" if length < 450 else "450–500"
            buckets.setdefault((row["dataset"], row["trajectory"], span), []).append(row)
        expected_decisions = sum(sum(weights.sampled) for _, _, weights, _ in weighted)
        gate = gate1_checks(outcome, read(root / GRADIENT_EVIDENCE))
        gate["sample_coverage"] = dict(actual=outcome["count"], expected=expected_decisions,
                                       passed=outcome["count"] == expected_decisions)
        gate["passed"] = gate["passed"] and gate["sample_coverage"]["passed"]
        save_json(evidence, dict(sample_scope=outcome["count"], gate=gate,
                                 summary=outcome, buckets={" / ".join(k): summarize(v) for k, v in buckets.items()},
                                 all_steps=parity))
        if not gate["passed"]:
            raise RuntimeError(f"Gate 1 failed before optimizer step {step}. See {evidence}")
        return dict(rollout=moments, branch=branch_stats, loss=losses,
                    resources=[{k: v for k, v in rank.items() if k != "output"} for rank in gathered])

    snapshot_metrics = process.primary_call(validate_before_update)
    if process.world_size > 1:
        synchronize_parameters(parameter_buckets(params), gradients=True)
    groups_norm = {group["name"]: float(torch.linalg.vector_norm(
        torch.stack([p.grad.detach().norm() for p in group["params"] if p.grad is not None])))
        for group in groups if any(p.grad is not None for p in group["params"])}
    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, CONFIG["grad_clip"], error_if_nonfinite=True))
    if args.preflight_only:
        process.primary_call(save_json, run / "diagnostics" / f"preflight_metrics_{step:06d}.json",
                             dict(step=step, gradient_norm=grad_norm, group_gradient_norm=groups_norm,
                                  elapsed=time.perf_counter() - started, **snapshot_metrics))
        return
    deltas_before = [[p.detach().clone() for p in group["params"]] for group in groups]
    optimizer.step()
    deltas = {group["name"]: float(torch.linalg.vector_norm(torch.stack(
        [(p.detach() - before).norm() for p, before in zip(group["params"], values, strict=True)])))
        for group, values in zip(groups, deltas_before, strict=True)}
    if not all(math.isfinite(value) for value in deltas.values()):
        raise FloatingPointError(f"Nonfinite parameter update {deltas}")
    next_version = f"{name}:{step + 1}"

    def commit():
        resume = run / "resume"
        resume.mkdir(exist_ok=True)
        target = resume / f"step_{step + 1:06d}"
        if target.exists():
            raise FileExistsError(target)
        state = parameter_state(adapters, native, next_version)
        with tempfile.TemporaryDirectory(prefix=".commit-", dir=resume) as holding:
            pending = Path(holding) / "commit"
            pending.mkdir()
            atomic_torch(pending / "policy.pt", state)
            atomic_torch(pending / "training.pt", dict(policy=state, optimizer=optimizer.state_dict(),
                         contract=contract, cursor=(step + 1) * 4, step=step + 1,
                         torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
            save_json(pending / "metrics.json", dict(step=step + 1, version=version, next_version=next_version,
                                                     instructions=[row["uid"] for row in rows],
                                                     scoring=CONFIG["scoring"]["active"],
                                                     elapsed=time.perf_counter() - started, lr=optimizer.param_groups[0]["lr"],
                                                     group_lr={g["name"]: g["lr"] for g in groups}, gradient_norm=grad_norm,
                                                     group_gradient_norm=groups_norm, group_parameter_delta=deltas,
                                                     **snapshot_metrics))
            pending.rename(target)
            descriptor = os.open(resume, os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        print(f"Committed step {step + 1}, version={next_version}, deltas={deltas}", flush=True)

    process.primary_call(commit)


def export(args, process):
    sync_runtime_config(args.root)
    if process.world_size != 1:
        raise ValueError("Strict snapshot export runs on one GPU")
    run, step = args.run, args.step
    total = CONFIG["smoke_updates"] if args.smoke else CONFIG["pilot_updates"]
    root = args.root
    model, serializer = load_checkpoint(PILOT, MODEL, device=0)
    adapters, native, optimizer, _, _ = initialize(model)
    manifest = root / f"manifest_{32 if args.smoke else 256}.json"
    if not 1 <= step <= total:
        raise ValueError("Snapshot step is outside the checkpoint contract")
    restore(run / "resume" / f"step_{step:06d}" / "training.pt",
            checkpoint_contract(root, args.arm, manifest, total), step, adapters, native, optimizer)
    checkpoint = run / "snapshots" / f"step_{step:06d}" / "checkpoint"
    if not checkpoint.exists():
        calibration = read(PILOT / "calibration.json")
        export_merged_checkpoint(model, serializer, adapters, checkpoint, calibration,
                                 dict(arm=args.arm, step=step, provenance_sha256=sha256(root / "provenance.json")))
    expected, aliases, _ = merged_state_dict(model, adapters)
    del model, adapters, native, optimizer
    torch.cuda.empty_cache()
    restored, _ = load_checkpoint(checkpoint, MODEL, device=0)
    actual = restored.state_dict()
    if set(expected) | set(aliases) != set(actual):
        raise ValueError("Readback state dict has unexpected or missing keys")
    for key, param in actual.items():
        if not torch.equal(param.cpu(), expected[aliases.get(key, key)]):
            raise ValueError(f"Strict checkpoint readback differs for {key}")
    save_json(checkpoint.parent / "strict_readback.json",
              dict(passed=True, step=step, intended_updates=total, tensors=len(actual), checkpoint=str(checkpoint),
                   weights_sha256=sha256(checkpoint / "model.safetensors")))


def post_smoke(args, process):
    if process.world_size != 1 or not args.smoke or args.step != CONFIG["smoke_updates"]:
        raise ValueError("Post-smoke KL requires the final smoke snapshot")
    run = args.run
    model, serializer = load_checkpoint(PILOT, MODEL, device=0)
    ref, _ = load_checkpoint(PILOT, MODEL, device=0)
    model.eval()
    ref.eval().requires_grad_(False)
    adapters, native, optimizer, _, _ = initialize(model)
    manifest = args.root / "manifest_32.json"
    last = run / "resume" / f"step_{args.step:06d}"
    version = restore(last / "training.pt", checkpoint_contract(args.root, args.arm, manifest, args.step),
                      args.step, adapters, native, optimizer)
    results = {}
    source = [read(path) for path in sorted((run / "batch_000000").rglob("rollout.json"))]
    for dataset in ("r2r", "rxr"):
        record = next(rec for rec in source if rec["row"]["dataset"] == dataset)
        sequence, executed, actions, _ = replay(record, "main", model, serializer, 1)
        frames = recorded_frame_map(actions)
        with torch.no_grad():
            _, current = action_scores(model, serializer, sequence, executed, recorded_frames=frames)
            _, anchor = action_scores(ref, serializer, sequence, executed, recorded_frames=frames)
            mask = torch.tensor([a["action_source"] == "policy" for a in actions], device=current.device)
            current, anchor = current[mask].double(), anchor[mask].double()
            values = (current.exp() * (current - anchor)).sum(dim=-1).cpu().tolist()
        results[dataset] = dict(uid=record["row"]["uid"], rollout_id=record["rollout_id"], **distribution(values))
    deltas = read(last / "metrics.json")["group_parameter_delta"]
    save_json(run / "post_smoke_health.json", dict(version=version, kl=results, group_parameter_delta=deltas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--post-smoke", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    process = TrainingProcess.from_environment()
    try:
        entry = export if args.export else post_smoke if args.post_smoke else trainer
        entry(args, process)
    finally:
        process.close()


if __name__ == "__main__":
    main()
