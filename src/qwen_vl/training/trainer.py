"""SFT, reproducible sampling, calibration and optimizer checkpoints."""

import hashlib
import json
import logging
import math
import os
import random
import resource
import signal
from statistics import median
import time
import warnings
from collections import defaultdict
from collections import Counter
from contextlib import ExitStack, nullcontext
from itertools import zip_longest

import numpy as np
import torch
from torch.distributed import ReduceOp

from qwen_vl.contracts import ACTIONS, HABITAT_IDS
from qwen_vl.eval.habitat_r2r import atomic_json
from qwen_vl.memory.contract import (
    MIN_DRIFT_FLOOR, QWEN35_4B_PAIRS, canonical_sha256, drift_floor_record, parse_memory_spec,
)
from qwen_vl.stream.timing import StageTimer, timed
from qwen_vl.training.adapters import adapter_state, gradient_groups, restore_adapters, restore_native
from qwen_vl.training.distributed import (
    TrainingProcess, local_episodes, parameter_buckets, synchronize_parameters,
)
from qwen_vl.training.geometry import COMPONENT_STEPS, GRADIENT_MONITOR_STEPS, GeometryGradients
from qwen_vl.training.forward import (
    action_losses, encode_episode, exact_actions, supervised_forward, transition_weighted_mean,
)
from qwen_vl.training.resume import checkpoint_digest, validate_state_contract

logger = logging.getLogger(__name__)


def memory_artifacts(floors, calibration=None):
    record = drift_floor_record(floors)
    artifacts = dict(drift_denominator_floor=record,
                     drift_denominator_floor_sha256=canonical_sha256(record))
    if calibration is not None:
        artifacts["calibration_sha256"] = canonical_sha256(calibration)
    return artifacts


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def calibration_episodes(episodes, count, seed, smoke=False):
    ranked = lambda ep: canonical_sha256([seed, ep.uid])
    if smoke:
        return sorted(episodes, key=ranked)[:count]
    datasets = sorted({ep.dataset for ep in episodes})
    selected = []
    for i, dataset in enumerate(datasets):
        quota = count // len(datasets) + (i < count % len(datasets))
        pool = sorted((ep for ep in episodes if ep.dataset == dataset), key=ranked)
        long = [ep for ep in pool if len(ep) >= 128]
        middle = [ep for ep in pool if 64 <= len(ep) < 128]
        short = sorted((ep for ep in pool if len(ep) < 64), key=lambda ep: (-len(ep), ranked(ep)))
        long_quota = quota // (4 if dataset == "r2r" else 2)
        chosen = long[:long_quota]
        middle_count = quota - len(chosen)
        chosen.extend(middle[:middle_count])
        chosen.extend(long[long_quota:long_quota + quota - len(chosen)])
        selected.extend(chosen + short[:quota - len(chosen)])
    if len(selected) < count:
        used = {ep.uid for ep in selected}
        rest = sorted((ep for ep in episodes if ep.uid not in used),
                      key=lambda ep: (-len(ep), ranked(ep)))
        selected.extend(rest[:count - len(selected)])
    return selected


def ordered_episode_results(process, local, episode_order):
    shards = process.gather(local)
    if process.primary:
        rows = {uid: value for shard in shards for uid, value in shard}
        return [rows[uid] for uid in episode_order]


@torch.no_grad()
def collect_norms(model, serializer, root, episodes, steps, encoding, drift_batch, *, process=None):
    model.eval()
    parallel = process is not None and process.world_size > 1
    if parallel:
        order = [ep.uid for ep in episodes]
        episodes = local_episodes(episodes, process.rank, process.world_size)
    rows = []
    for i, episode in enumerate(episodes, 1):
        sequence = encode_episode(model, serializer, root, episode, steps=steps, **encoding)
        norms = {}
        supervised_forward(model, sequence, norms=norms, drift_batch=drift_batch, return_logits=False)
        rows.append((episode.uid, norms))
        if i % 8 == 0 or i == len(episodes):
            logger.info("Drift samples %d/%d", i, len(episodes))
    if parallel:
        norms_by_episode = ordered_episode_results(process, rows, order)
        if not process.primary:
            return None
    else:
        norms_by_episode = [norms for _, norms in rows]
    samples = {str(gdn): [] for gdn, _ in model.memory_spec.scoring_pairs}
    for norms in norms_by_episode:
        for layer, values in norms.items():
            samples[str(layer)].append(values)
    return samples


def summarize_norms(samples, floors):
    result = {}
    for layer, rows in samples.items():
        phases = {"steps_0_to_63": [value for row in rows for value in row[:64]],
                  "steps_64_onward": [value for row in rows for value in row[64:]]}
        result[layer] = {}
        for phase, values in phases.items():
            data = np.asarray(values)
            result[layer][phase] = dict(
                count=len(data), p05=float(np.quantile(data, 0.05)) if len(data) else None,
                p50=float(np.median(data)) if len(data) else None,
                clipped=float((data < floors[layer]).mean()) if len(data) else None)
    return result


def drift_alerts(distribution, path):
    buckets = [dict(layer=layer, phase=phase, count=row["count"], clipped=row["clipped"])
               for layer, phases in distribution.items() for phase, row in phases.items()
               if row["count"]]
    alerts = [row for row in buckets if row["clipped"] > 0.25]
    for row in alerts:
        warnings.warn(f"GDN layer {row['layer']} {row['phase']} clipped {row['clipped']:.2%} "
                      f"of {row['count']} observations ({path})", RuntimeWarning)
    return dict(path=path, maximum=max(buckets, key=lambda r: r["clipped"], default=None),
                warning_threshold=0.25, alerts=alerts)


def resolve_floor_scale(requested, calibration):
    if calibration is None:
        return 0.5 if requested is None else requested
    frozen = calibration.get("floor_scale", 1.0)
    if requested is not None and requested != frozen:
        raise ValueError("Drift floor scale differs from frozen calibration")
    return frozen


def calibrate(model, serializer, root, episodes, index_sha256, steps, encoding, drift_batch,
              floor_scale=0.5, *, process=None):
    options = {} if process is None else {"process": process}
    samples = collect_norms(model, serializer, root, episodes, steps, encoding, drift_batch, **options)

    def summarize():
        quantile = 0.05
        p05 = {layer: float(np.quantile([x for row in rows for x in row], quantile))
               for layer, rows in samples.items()}
        floors = {layer: max(MIN_DRIFT_FLOOR, value * floor_scale) for layer, value in p05.items()}
        return dict(rule="scaled linear quantile of pooled observation pre-state Frobenius norms",
                    version=2, floor_scale=floor_scale, raw_p05=p05,
                    quantile=quantile, minimum=MIN_DRIFT_FLOOR, bootstrap_floor=MIN_DRIFT_FLOOR,
                    index_sha256=index_sha256, episodes=[ep.uid for ep in episodes], max_steps=steps,
                    strata=[dict(uid=ep.uid, episode_steps=len(ep), sampled_steps=min(steps, len(ep)))
                            for ep in episodes],
                    norms=samples, floors=floors, distribution=summarize_norms(samples, floors))

    return summarize() if process is None else process.primary_call(summarize)


def apply_calibration(model, calibration):
    model.navigation_config["memory"]["artifacts"] = memory_artifacts(
        calibration["floors"], calibration)
    model.memory_spec = parse_memory_spec(model.navigation_config, model.config.text_config)


def shortest(episodes, count, seed):
    """Choose short episodes, prioritizing diverse expert actions and distinct trajectories."""
    ordered = sorted(episodes, key=lambda ep: (len(ep), canonical_sha256([seed, ep.uid])))
    chosen, paths, uncovered = [], set(), set(HABITAT_IDS)
    for require_coverage in (True, False):
        for episode in ordered:
            if len(chosen) == count:
                return chosen
            key = (episode.scene, len(episode),
                   hashlib.sha256(bytes(episode.actions)).hexdigest())
            if key in paths or (require_coverage and uncovered.isdisjoint(episode.actions)):
                continue
            chosen.append(episode)
            paths.add(key)
            uncovered.difference_update(episode.actions)
    return chosen


class EpisodeSampler:
    def __init__(self, episodes, seed, batch_size, *, mega_batch_size=0, warmup_episodes=()):
        if not episodes or batch_size < 1:
            raise ValueError("Sampling requires at least one episode and a positive batch size")
        if mega_batch_size < 0 or mega_batch_size % batch_size:
            raise ValueError("Mega-batch size must be zero or a multiple of the global batch size")
        self.episodes = sorted(episodes, key=lambda ep: ep.uid)
        self.seed = seed
        self.batch_size = batch_size
        self.mega_batch_size = mega_batch_size
        self.warmup_episodes = tuple(warmup_episodes)
        if len(self.warmup_episodes) % batch_size:
            raise ValueError("Benchmark preheat must use complete batches")
        self.epoch, self.batch_offset = (-1 if self.warmup_episodes else 0), 0
        self._set_order()

    def _epoch_batches(self, epoch):
        if epoch == -1 and self.warmup_episodes:
            return [self.warmup_episodes[start:start + self.batch_size]
                    for start in range(0, len(self.warmup_episodes), self.batch_size)]
        order = self.episodes.copy()
        rng = random.Random(self.seed + epoch)
        rng.shuffle(order)
        size = self.batch_size
        if not self.mega_batch_size:
            return [order[start:start + size] for start in range(0, len(order), size)]

        full = len(order) - len(order) % size
        batches = []
        for start in range(0, full, self.mega_batch_size):
            window = sorted(order[start:min(full, start + self.mega_batch_size)], key=len, reverse=True)
            batches.extend(window[offset:offset + size] for offset in range(0, len(window), size))
        rng.shuffle(batches)
        if full < len(order):
            batches.append(order[full:])
        return batches

    def _set_order(self):
        self.batches = self._epoch_batches(self.epoch)
        uids = [[ep.uid for ep in batch] for batch in self.batches]
        permutation = uids if self.mega_batch_size else [uid for batch in uids for uid in batch]
        self.permutation_sha256 = canonical_sha256(permutation)

    def peek_batches(self, count):
        """Look ahead without advancing the checkpointed batch offset."""
        epoch, offset, batches = self.epoch, self.batch_offset, self.batches
        for _ in range(count):
            if offset == len(batches):
                epoch += 1
                batches = self._epoch_batches(epoch)
                offset = 0
            yield batches[offset]
            offset += 1

    def next_batch(self):
        batch = self.batches[self.batch_offset]
        self.batch_offset += 1
        if self.batch_offset == len(self.batches):
            self.epoch += 1
            self.batch_offset = 0
            self._set_order()
        return batch

    def state(self):
        state = dict(seed=self.seed, epoch=self.epoch, batch_offset=self.batch_offset,
                     permutation_sha256=self.permutation_sha256)
        if self.mega_batch_size:
            state.update(algorithm="mega_batch_v1", mega_batch_size=self.mega_batch_size)
        return state

    def restore(self, state):
        self.epoch, self.batch_offset = state["epoch"], state["batch_offset"]
        if self.epoch < (-1 if self.warmup_episodes else 0):
            raise ValueError("Invalid sampler epoch")
        self._set_order()
        if (not 0 <= self.batch_offset < len(self.batches)
                or self.state() != state):
            raise ValueError("Sampler state or episode permutation differs from training checkpoint")


def learning_rate_factor(step, updates, warmup_steps):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - max(0, warmup_steps - 1)) / max(1, updates - max(0, warmup_steps - 1))
    return 0.1 + 0.9 * (1 + math.cos(math.pi * min(progress, 1))) / 2


def training_rng(device):
    numpy_rng = np.random.get_state()
    return dict(python=random.getstate(), numpy=(numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def seed_rank(seed, step, rank):
    seed_everything(int(canonical_sha256([seed, step, rank])[:8], 16))


def save_training_state(path, run_sha, step, adapters, optimizer, scheduler, sampler, journal_bytes,
                        rng_by_rank, gpu_models, native=None, geometry=None):
    temporary = path.with_suffix(".tmp")
    state = dict(version=3, run_sha256=run_sha, step=step, adapters=adapter_state(adapters),
                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    sampler=sampler.state(), rng_by_rank=rng_by_rank, world_size=len(rng_by_rank),
                    gpu_models=gpu_models, journal_bytes=journal_bytes)
    if native:
        state["native"] = {name: param.detach() for name, (_, param, _) in native.items()}
    if geometry is not None:
        state["geometry"] = geometry.state_dict()
    torch.save(state, temporary)
    temporary.replace(path)


def load_training_state(path, run, adapters, optimizer, scheduler, sampler, process, native=None, geometry=None):
    started = time.monotonic()
    logger.info("Loading training checkpoint %s", path)
    state = torch.load(path, weights_only=True, map_location="cpu")
    validate_state_contract(state, run)
    restore_adapters(adapters, state["adapters"])
    restore_native(native or {}, state.get("native", {}))
    if geometry is not None:
        geometry.load_state_dict(state["geometry"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    sampler.restore(state["sampler"])
    rng_by_rank = [state["rng"]] if state["version"] == 2 else state["rng_by_rank"]
    if not rng_by_rank or len(rng_by_rank) != state.get("world_size", 1):
        raise ValueError("Invalid per-rank RNG state in training checkpoint")
    if len(rng_by_rank) == process.world_size:
        rng = rng_by_rank[process.rank]
        random.setstate(rng["python"])
        name, values, position, has_gauss, cached = rng["numpy"]
        np.random.set_state((name, np.asarray(values, dtype=np.uint32), position, has_gauss, cached))
        torch.set_rng_state(rng["torch"])
        if process.device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], process.device)
    else:
        seed_rank(sampler.seed, state["step"], process.rank)
    logger.info("Resumed step %d in %.1fs (checkpoint world_size=%d current world_size=%d "
                "epoch=%d batch_offset=%d journal_bytes=%d)",
                state["step"], time.monotonic() - started, len(rng_by_rank), process.world_size,
                sampler.epoch, sampler.batch_offset, state["journal_bytes"])
    return state["step"], state["journal_bytes"]


def balanced_dev(episodes, limit):
    """Sample an already seed-ranked pool, alternating datasets until either is exhausted."""
    pools = ([ep for ep in episodes if ep.dataset == name] for name in ("r2r", "rxr"))
    return [ep for pair in zip_longest(*pools) for ep in pair if ep is not None][:limit]


def persistent_zero_stop(out, current):
    reports = []
    for step in (200, 400):
        path = out / f"dev_step_{step:06d}.json"
        if not path.exists():
            return []
        report = json.loads(path.read_text())
        if report["episodes"] != current["episodes"]:
            return []
        reports.append(report)
    flagged = []
    for dataset in current["by_dataset"]:
        stops = [r.get("by_dataset", {}).get(dataset, {}).get("per_action", {}).get("STOP")
                 for r in [*reports, current]]
        if all(stop and stop["count"] and stop["correct"] == 0 for stop in stops):
            flagged.append(dataset)
    return flagged


@torch.no_grad()
def accuracy_rows(model, sequences, backend, drift_batch, *, progress_total,
                  supervision, serializer, return_predictions):
    model.eval()
    for index, (episode, sequence) in enumerate(sequences, 1):
        actions = episode.actions[:len(sequence.groups)]
        if supervision == "expert" and actions != episode.expert_actions[:len(actions)]:
            from qwen_vl.training.dagger_forward import dagger_forward, dagger_losses, prepare_dagger

            actions = episode.expert_actions[:len(actions)]
            labels = prepare_dagger(model, serializer, sequence, episode.actions[:len(actions)], actions)
            logits = dagger_forward(model, labels, backend, recompute=False)
            losses = dagger_losses(logits, labels)
            token_match = logits.argmax(-1).eq(labels.targets)
            matches = [bool(part.all()) for part in token_match.split(labels.target_counts)]
        else:
            logits = supervised_forward(model, sequence, backend, drift_batch=drift_batch)
            losses = action_losses(logits, sequence)
            matches = exact_actions(logits, sequence)
        disagreement = []
        if supervision is not None:
            disagreement = [(executed != expert, value)
                            for executed, expert, value in zip(episode.actions, episode.expert_actions,
                                                               losses.tolist())]
        if supervision == "matched_expert":
            mask = matched_expert_mask(episode)[:len(actions)]
            loss, _ = matched_expert_loss(losses, mask)
            actions = [action for action, keep in zip(actions, mask, strict=True) if keep]
            matches = [match for match, keep in zip(matches, mask, strict=True) if keep]
        else:
            loss = losses.mean()
        if progress_total and (index % 32 == 0 or index == progress_total):
            logger.info("Dev episodes evaluated %d/%d", index, progress_total)
        yield (episode.dataset, float(loss), actions, matches, disagreement,
               logits.argmax(-1).cpu() if return_predictions else None)


def summarize_accuracy(rows, supervision, return_predictions):
    groups, predictions = {}, []
    supervision_counts, supervision_loss = Counter(), Counter()
    for dataset, loss, actions, matches, disagreement, tokens in rows:
        for differs, value in disagreement:
            supervision_counts[differs] += 1
            supervision_loss[differs] += value
        for key in ("overall", dataset):
            if key not in groups:
                groups[key] = ([], Counter(), Counter())
            losses, totals, correct = groups[key]
            losses.append(loss)
            totals.update(actions)
            correct.update(action for action, matched in zip(actions, matches, strict=True) if matched)
        if return_predictions:
            predictions.append(tokens)
    metrics = {}
    for key, (losses, totals, correct) in groups.items():
        per_action = {name: dict(correct=correct[action], count=totals[action],
                                 accuracy=correct[action] / totals[action] if totals[action] else None)
                      for name, action in zip(ACTIONS, HABITAT_IDS, strict=True)}
        total = totals.total()
        metrics[key] = dict(loss=sum(losses) / len(losses), action_accuracy=correct.total() / total if total else None,
                            episodes=len(losses), per_action=per_action)
    overall = metrics.pop("overall")
    if supervision is not None:
        overall["supervision"] = supervision
        overall["by_disagreement"] = {name: dict(count=supervision_counts[key],
                                                loss=supervision_loss[key] / supervision_counts[key]
                                                if supervision_counts[key] else None)
                                      for key, name in ((False, "matching"), (True, "differing"))}
    return overall | {"by_dataset": metrics}, torch.cat(predictions) if return_predictions else None


def accuracy(model, sequences, backend, drift_batch=16, *, progress_total=None,
             supervision=None, serializer=None):
    rows = accuracy_rows(model, sequences, backend, drift_batch, progress_total=progress_total,
                         supervision=supervision, serializer=serializer, return_predictions=True)
    return summarize_accuracy(rows, supervision, True)


def evaluate_accuracy(process, model, episodes, encode, backend, drift_batch, *,
                      progress=False, supervision=None, serializer=None, return_predictions=False):
    local = local_episodes(episodes, process.rank, process.world_size)
    rows = accuracy_rows(
        model, ((ep, encode(ep)) for ep in local), backend, drift_batch,
        progress_total=len(local) if progress else None, supervision=supervision, serializer=serializer,
        return_predictions=return_predictions)
    if process.world_size == 1:
        return summarize_accuracy(rows, supervision, return_predictions)
    # Serialize flat token IDs so short export probes can be gathered without tensor storage.
    results = []
    for episode, row in zip(local, rows, strict=True):
        results.append((episode.uid, (*row[:-1], row[-1].tolist() if return_predictions else None)))
    ordered = ordered_episode_results(process, results, [ep.uid for ep in episodes])

    def summarize():
        restored = ((*row[:-1], torch.tensor(row[-1], dtype=torch.long)) for row in ordered)
        metrics, tokens = summarize_accuracy(restored if return_predictions else ordered,
                                              supervision, return_predictions)
        return metrics, tokens.tolist() if return_predictions else None

    metrics, tokens = process.primary_call(summarize)
    return metrics, torch.tensor(tokens, dtype=torch.long) if return_predictions else None


def geometry_gradient_report(path):
    with path.open() as lines:
        values = [row["geometry_gradient_ratio"] for line in lines
                  if "geometry_gradient_ratio" in (row := json.loads(line))]
    ratios = [row["aux_over_action"] for row in values if row["aux_over_action"] is not None]
    return dict(steps=len(values), measured_ratios=len(ratios), target_band=[.15, .25],
                median_aux_over_action=median(ratios) if ratios else None,
                early_median=median(ratios[:4]) if ratios else None,
                late_median=median(ratios[45:50]) if len(ratios) >= 46 else None,
                within_target=sum(.15 <= ratio <= .25 for ratio in ratios))


def episode_supervision(model, serializer, episode, sequence, args, **forward_args):
    """Return training logits and their token-aligned per-action losses."""
    if getattr(args, "supervision", None) == "expert" and episode.expert_actions != episode.actions:
        from qwen_vl.training.dagger_forward import dagger_forward, dagger_losses, prepare_dagger

        branch = prepare_dagger(model, serializer, sequence, episode.actions, episode.expert_actions)
        logits = dagger_forward(model, branch, args.attention, deterministic=args.deterministic)
        return logits, dagger_losses(logits, branch)
    logits = supervised_forward(model, sequence, args.attention, **forward_args)
    return logits, action_losses(logits, sequence)


def repeated_forward_turns(episode):
    """Mark repeats of one turn label during uninterrupted policy-forward execution."""
    previous = None
    repeated = []
    for executed, expert, interventions, takeover in zip(
            episode.actions, episode.expert_actions, episode.interventions, episode.takeover_ids, strict=True):
        policy_only = (interventions == "policy" if isinstance(interventions, str)
                       else not any(interventions.values()))
        direction = expert if executed == 1 and expert in (2, 3) and takeover is None and policy_only else None
        repeated.append(direction is not None and direction == previous)
        previous = direction
    return repeated


def repeated_turn_loss(per_action, episode, weight):
    repeated = repeated_forward_turns(episode)
    count = sum(repeated)
    if not count:
        return per_action.mean(), count
    weights = torch.ones_like(per_action).masked_fill(per_action.new_tensor(repeated, dtype=torch.bool), weight)
    return (per_action * weights).sum() / weights.sum(), count


def matched_expert_mask(episode):
    if not getattr(episode, "frame_root", None):
        return (True,) * len(episode.actions)
    return tuple(executed == expert for executed, expert in
                 zip(episode.actions, episode.expert_actions, strict=True))


def matched_expert_loss(per_action, mask):
    supervised = sum(mask)
    if supervised == per_action.numel() and supervised:
        return per_action.mean(), supervised
    keep = per_action.new_tensor(mask, dtype=torch.bool)
    return per_action.masked_fill(~keep, 0).sum() / max(supervised, 1), supervised


def should_run_dev(step, updates, periodic, explicit=()):
    return (step in explicit
            or bool(periodic and (0 < step < updates and step % periodic == 0 or step in (200, 400, 600))))


def train(model, adapters, parameters, sampler, run, args, get_sequence, on_snapshot, on_dev,
          process=None, *, native=None, groups=None, geometry=None, prefetch=None, serializer=None,
          distributed_dev=False):
    process = process or TrainingProcess(parameters[0].device)
    transition_weight = run.get("args", {}).get("transition_weight", 1.)
    repeat_weight = getattr(args, "repeated_forward_turn_weight", None)
    activation_checkpoint = getattr(args, "activation_checkpoint", "full")
    prefetch_steps = getattr(args, "prefetch_steps", 0)
    mixed = getattr(args, "s2_index", None) is not None
    matched_expert = mixed and args.supervision == "matched_expert"
    monitored_gdn = (adapters[f"layers.{geometry.layer}.linear_attn.out_proj"][2].b
                     if geometry is not None else None)
    cuda = process.device.type == "cuda"
    parallel = process.world_size > 1
    buckets = parameter_buckets(parameters) if parallel else []
    gpu_models = process.gather(torch.cuda.get_device_name(process.device) if cuda else None)
    optimizer = torch.optim.AdamW(groups if groups is not None else parameters,
                                  lr=args.lr, weight_decay=args.weight_decay)
    native_groups = defaultdict(list)
    for group, parameter, _ in (native or {}).values():
        native_groups[group].append(parameter)
    warmup = math.ceil(args.updates * args.warmup)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, args.updates, warmup))
    run_sha = checkpoint_digest(run)
    state_path = args.out / "training.pt"
    journal_path = args.out / "training_metrics.jsonl"
    if args.resume:
        step, journal_bytes = load_training_state(state_path, run, adapters, optimizer, scheduler,
                                                 sampler, process, native, geometry)
    else:
        step, journal_bytes = 0, 0
        if parallel:
            synchronize_parameters(buckets, gradients=False)
            seed_rank(sampler.seed, step, process.rank)
    limit = min(args.stop_after or args.updates, args.updates)
    if limit < step:
        raise ValueError("Requested stop step precedes the saved update")
    interrupted = False
    journal = None

    def stop(*_):
        nonlocal interrupted
        interrupted = True

    def save():
        rng_by_rank = process.gather(training_rng(process.device))

        def write_state():
            started = time.monotonic()
            logger.info("Saving step %d checkpoint to %s", step, state_path)
            journal.flush()
            os.fsync(journal.fileno())
            save_training_state(state_path, run_sha, step, adapters, optimizer, scheduler, sampler,
                                journal.tell(), rng_by_rank, gpu_models, native, geometry)
            logger.info("Saved step %d checkpoint in %.1fs to %s", step,
                        time.monotonic() - started, state_path)

        process.primary_call(write_state)

    def open_journal(stack):
        nonlocal journal
        journal = stack.enter_context(journal_path.open("a+b"))
        previous_size = journal.seek(0, os.SEEK_END)
        if previous_size < journal_bytes:
            raise ValueError("Training journal is shorter than the saved checkpoint")
        if previous_size > journal_bytes:
            logger.info("Truncating training journal from %d to %d bytes", previous_size, journal_bytes)
        journal.truncate(journal_bytes)
        journal.seek(journal_bytes)
        logger.info("Writing updates to %s", journal_path)

    def record(batch, rank_metrics, lr, norm, group_checks, native_norms, group_lrs, geometry_gradient):
        count = sum(len(rank["episodes"]) for rank in rank_metrics)
        if count != len(batch):
            raise RuntimeError("Distributed SFT did not cover the entire global batch")
        elapsed = max(rank["seconds"] for rank in rank_metrics)
        actions = sum(rank["supervised_actions"] for rank in rank_metrics)
        row = dict(step=step, loss=sum(rank["loss_sum"] for rank in rank_metrics) / count,
                   lr=lr, gradient_norm=norm, episodes=[ep.uid for ep in batch],
                   supervised_actions=actions, seconds=elapsed, actions_per_second=actions / elapsed,
                   sampler=sampler.state(), world_size=process.world_size, gpu_models=gpu_models,
                   frame_workers_per_rank=getattr(args, "frame_workers", None),
                   prefetch_steps=prefetch_steps, prefetch_host_mib=getattr(args, "prefetch_host_mib", None),
                   activation_checkpoint=activation_checkpoint,
                   peak_allocated_gib=max(rank["peak_allocated_gib"] for rank in rank_metrics),
                   peak_reserved_gib=max(rank["peak_reserved_gib"] for rank in rank_metrics),
                   rank_metrics=rank_metrics)
        if group_checks is not None:
            row["nonzero_gradients"] = group_checks
        if native_norms:
            row["native_gradient_norm"] = native_norms
            row["optimizer_group_lr"] = group_lrs
        if geometry is not None:
            contributions = [r["geometry_loss_sum"] for r in rank_metrics]
            row["geometry_losses"] = {
                name: sum(r.get(name, 0.) for r in contributions) / count for name in geometry.slices}
            weighted = geometry.weighted(row["geometry_losses"])
            total = sum(weighted.values())
            row["geometry_weighted_losses"] = weighted
            row["geometry_loss_shares"] = {name: value / total if total else None
                                           for name, value in weighted.items()}
            row["action_loss"] = row["loss"] - args.geometry_loss_weight * total / len(weighted)
            if geometry_gradient is not None:
                row["geometry_gradient_ratio"] = geometry_gradient
        if mixed:
            sources = {}
            for source in ("s1", "s2"):
                totals = Counter()
                for rank in rank_metrics:
                    totals.update(rank["supervision_by_source"].get(source, {}))
                if totals["episodes"]:
                    sources[source] = dict(totals)
                    sources[source]["loss"] = totals["loss_sum"] / totals["episodes"]
            row["supervision_by_source"] = sources
        if matched_expert:
            row["supervised_steps"] = actions
            row["masked_disagreement_steps"] = sum(rank["masked_disagreement_steps"] for rank in rank_metrics)
        if args.profile:
            times = [rank["component_seconds"] for rank in rank_metrics]
            components = {name for stage in times for name in stage}
            row["component_seconds"] = {name: max(stage.get(name, 0) for stage in times)
                                        for name in sorted(components)}
        journal.write((json.dumps(row, allow_nan=False) + "\n").encode())
        journal.flush()
        logger.info("step %d/%d loss=%.4f lr=%.3g grad_norm=%.4g episodes=%d actions=%d "
                    "elapsed=%.2fs actions/s=%.1f peak=%.2f GiB",
                    step, args.updates, row["loss"], lr, norm, count, actions, elapsed,
                    row["actions_per_second"], row["peak_allocated_gib"])
        if geometry_gradient is not None:
            logger.info("Geometry GDN %d out_proj LoRA B step %d: aux=%.4g, action=%.4g, aux/action=%s",
                        geometry.layer, step, geometry_gradient["weighted_aux_norm"],
                        geometry_gradient["action_norm"], geometry_gradient["aux_over_action"])
            if step == GRADIENT_MONITOR_STEPS:
                report = geometry_gradient_report(journal_path)
                report.update(gdn_layer=geometry.layer, parameter="out_proj LoRA B",
                              auxiliary_loss_weight=args.geometry_loss_weight)
                atomic_json(args.out / "geometry_gradient_report.json", report)
                logger.info("Geometry gradient ratios after %d steps: %s", step, report)

    def due(interval):
        return interval and 0 < step < args.updates and step % interval == 0

    def snapshot_due():
        return step in getattr(args, "snapshot_steps", ()) or due(args.export_every)

    def dev_due():
        return should_run_dev(step, args.updates, args.eval_every, getattr(args, "dev_steps", ()))

    def repair_publications():
        imported = args.out / "resume_import.json"
        provenance = json.loads(imported.read_text()) if imported.exists() else {}
        # Imports bind to the original run.json, including its creation metadata.
        published = (provenance.get("run_sha256") == canonical_sha256(run)
                     and provenance.get("published_step") == step)
        if snapshot_due() and not published:
            on_snapshot(step, state_path)
        return dev_due() and not (args.out / f"dev_step_{step:06d}.json").exists()

    def evaluate_dev():
        if distributed_dev:
            on_dev(step)
        else:
            process.primary_call(on_dev, step)

    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.signal(sig, stop) for sig in signals}
    model.train()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    try:
        with ExitStack() as stack:
            process.primary_call(open_journal, stack)
            if args.resume:
                if process.primary_call(repair_publications):
                    evaluate_dev()
                model.train()
            else:
                save()
            logger.info("Starting training loop after step %d, target step %d, stop limit %d",
                        step, args.updates, limit)
            scheduled_through = step
            if prefetch is not None:
                stack.enter_context(prefetch)
            stopping, = process.reduce([interrupted], ReduceOp.MAX)
            while step < limit and not stopping:
                optimizer.zero_grad(set_to_none=True)
                started = time.perf_counter()
                model._stage_timer = StageTimer() if args.profile else None
                if prefetch is not None:
                    lookahead = min(1 + prefetch_steps, limit - step)
                    for offset, upcoming in enumerate(sampler.peek_batches(lookahead), start=1):
                        target = step + offset
                        if target > scheduled_through:
                            prefetch.schedule(target, local_episodes(upcoming, process.rank, process.world_size))
                            scheduled_through = target
                batch = sampler.next_batch()
                local_batch = local_episodes(batch, process.rank, process.world_size)
                losses, actions, masked_steps = [], 0, 0
                lr = optimizer.param_groups[0]["lr"]
                assigned = [ep.uid for ep in local_batch]
                geometry_totals = defaultdict(float)
                sources = defaultdict(Counter)
                input_timings = dict(read_decode_seconds=0., processor_seconds=0., wait_seconds=0.)
                fallback_episodes = 0
                decompose = (monitored_gdn is not None and geometry.recipe == "balanced"
                             and step + 1 in COMPONENT_STEPS)
                gradients = None
                if monitored_gdn is not None and (step < GRADIENT_MONITOR_STEPS or decompose):
                    gradients = GeometryGradients(monitored_gdn, geometry.slices if decompose else ())
                if parallel:
                    logger.info("Step %d assigned episodes=%s", step + 1, assigned)
                for episode in local_batch:
                    try:
                        if prefetch is not None and prefetch.fits(episode):
                            sequence = get_sequence(episode, prepared_blocks=prefetch.batches(step + 1, episode))
                        else:
                            if prefetch is not None:
                                fallback_episodes += 1
                                logger.info("Episode %s exceeds the prefetch block budget; using per-episode input", episode.uid)
                            sequence = get_sequence(episode)
                        for name, seconds in getattr(sequence, "input_timings", {}).items():
                            input_timings[name] += seconds
                        forward_args = dict(drift_batch=args.drift_batch, deterministic=args.deterministic,
                                            activation_checkpoint=activation_checkpoint)
                        if geometry is not None:
                            readout = []
                            forward_args["observation_readout"] = (geometry.layer, readout)
                        with (gradients.capture(model, geometry.layer, sequence) if decompose else nullcontext()):
                            if mixed:
                                logits, per_action = episode_supervision(model, serializer, episode, sequence, args,
                                                                         **forward_args)
                            else:
                                logits = supervised_forward(model, sequence, args.attention, **forward_args)
                        with timed(model, "loss_backward"):
                            supervised = len(sequence.groups)
                            if not mixed:
                                per_action = action_losses(logits, sequence)
                            else:
                                source = sources["s2" if getattr(episode, "frame_root", None) else "s1"]
                                differing = per_action.new_tensor(
                                    [executed != expert for executed, expert in
                                     zip(episode.actions, episode.expert_actions, strict=True)], dtype=torch.bool)
                                per_step = per_action.detach()
                                source.update(dict(episodes=1, actions=len(sequence.groups),
                                              differing_actions=int(differing.sum()),
                                              differing_loss_sum=float(per_step.masked_fill(~differing, 0).sum()),
                                              matching_loss_sum=float(per_step.masked_fill(differing, 0).sum())))
                                if not matched_expert:
                                    source["loss_sum"] += float(per_step.mean())
                            if matched_expert:
                                loss, supervised = matched_expert_loss(per_action, matched_expert_mask(episode))
                                masked = len(sequence.groups) - supervised
                                masked_steps += masked
                                source.update(supervised_steps=supervised, masked_disagreement_steps=masked,
                                              zero_supervision_episodes=int(supervised == 0))
                                source["loss_sum"] += float(loss.detach())
                                if not supervised:
                                    logger.warning("Episode %s has no matching supervision at step %d on rank %d",
                                                   episode.uid, step + 1, process.rank)
                            elif mixed and repeat_weight is not None and getattr(episode, "frame_root", None):
                                loss, repeated = repeated_turn_loss(per_action, episode, repeat_weight)
                                source["repeated_forward_turn_actions"] += repeated
                            else:
                                loss = (per_action.mean() if transition_weight == 1. else
                                        transition_weighted_mean(per_action, episode.actions, transition_weight))
                            if geometry is not None:
                                auxiliary, components = geometry.loss(episode, readout[0])
                                if decompose:
                                    gradients.add_local(geometry, episode, readout[0], args.geometry_loss_weight / len(batch))
                                elif gradients is not None:
                                    gradients.add(geometry, auxiliary, components, args.geometry_loss_weight / len(batch))
                                loss = loss + args.geometry_loss_weight * auxiliary
                                for key, value in components.items():
                                    geometry_totals[key] += float(value.detach())
                                del auxiliary, components, readout
                            (loss / len(batch)).backward()
                            del per_action
                        losses.append(float(loss.detach()))
                        actions += supervised
                        del sequence, logits, loss
                    except Exception as exc:
                        exc.add_note(f"SFT step {step + 1}, rank {process.rank}, episode {episode.uid}")
                        raise
                episode_work_seconds = time.perf_counter() - started
                if parallel:
                    logger.info("Step %d finished %d episodes, %d actions in %.2fs, synchronizing gradients",
                                step + 1, len(local_batch), actions, episode_work_seconds)
                    with timed(model, "gradient_sync"):
                        synchronize_parameters(buckets, gradients=True)
                geometry_gradient = (gradients.measure(monitored_gdn.grad, parallel=parallel)
                                     if gradients is not None else None)
                del gradients
                native_norms = {
                    name: float(torch.linalg.vector_norm(torch.stack([
                        p.grad.float().norm() for p in group if p.grad is not None])))
                    for name, group in native_groups.items()
                }
                group_lrs = {group["name"]: group["lr"] for group in optimizer.param_groups} if native_groups else {}
                norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
                group_checks = None
                if step == 0:
                    group_checks = {name: any(p.grad is not None and bool(torch.count_nonzero(p.grad))
                                              for p in group)
                                    for name, group in (gradient_groups(adapters) | native_groups).items()}
                    if not all(group_checks.values()):
                        raise RuntimeError(f"Missing training gradients: {group_checks}")
                optimizer.step()
                scheduler.step()
                if cuda:
                    torch.cuda.synchronize()
                step += 1
                local = dict(rank=process.rank, device=str(process.device), episodes=assigned,
                             supervised_actions=actions, loss_sum=sum(losses),
                             seconds=time.perf_counter() - started,
                             episode_work_seconds=episode_work_seconds,
                             input_timings=input_timings,
                             prefetch_peak_bytes=prefetch.peak_bytes if prefetch is not None else 0,
                             prefetch_fallback_episodes=fallback_episodes,
                             host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                             peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30 if cuda else 0,
                             peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30 if cuda else 0)
                if mixed:
                    local["supervision_by_source"] = {key: dict(value) for key, value in sources.items()}
                if matched_expert:
                    local.update(supervised_steps=actions, masked_disagreement_steps=masked_steps)
                if geometry is not None:
                    local["geometry_loss_sum"] = dict(geometry_totals)
                if model._stage_timer is not None:
                    local["component_seconds"] = model._stage_timer.seconds
                model._stage_timer = None
                rank_metrics = process.gather(local)
                process.primary_call(record, batch, rank_metrics, lr, norm, group_checks,
                                     native_norms, group_lrs, geometry_gradient)
                stopping, = process.reduce([interrupted], ReduceOp.MAX)
                snapshot = snapshot_due()
                evaluation = dev_due()
                if step % args.save_every == 0 or step == limit or stopping or snapshot or evaluation:
                    save()
                if snapshot:
                    process.primary_call(on_snapshot, step, state_path)
                if evaluation:
                    evaluate_dev()
                    model.train()
                stopping, = process.reduce([interrupted], ReduceOp.MAX)
            if stopping:
                logger.info("Stop signal received, saving completed step %d", step)
                save()
    finally:
        model._stage_timer = None
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    optimizer.zero_grad(set_to_none=True)
    return step
