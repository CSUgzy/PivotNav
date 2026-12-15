"""Frozen 4K E1b quality and throughput gate for mega-batch sampling."""

from collections import Counter
import random
import shlex

import torch
from transformers import AutoProcessor

import evaluate
import run_step1_batch as batch
import stage0
from benchmark_sft import BATCH, SEED, run_training, training_command
from qwen_vl.data.episode_serializer import EpisodeSerializer
from qwen_vl.data.sft_actions import HABITAT_TO_CLASS
from qwen_vl.data.sft_index import load_index
from qwen_vl.training.forward import _observation_batches
from qwen_vl.training.prefetch import ObservationPrefetch
from stage0_report import compare, success

ARMS = (("mega0", 0), ("mega256", 256))
OPTIONS = ["--alpha", "64", "--lr", "0.0001", "--warmup", "0.05", "--weight-decay", "0.01",
           "--transition-weight", "1", "--prefetch-steps", "1", "--activation-checkpoint", "full",
           "--updates", "1024", "--stop-after", "512", "--snapshot-steps", "512",
           "--eval-every", "128", "--export-every", "0"]


def verify_prefetch(uids):
    _, episodes = load_index(stage0.INDEX)
    serializer = EpisodeSerializer(AutoProcessor.from_pretrained(str(batch.BASE), local_files_only=True),
                                   stage0.load(batch.CONFIG))
    probes = [min((episodes[uid] for uid in uids if episodes[uid].dataset == dataset and len(episodes[uid]) > 32),
                  key=lambda ep: (len(ep), ep.uid)) for dataset in ("r2r", "rxr")]
    records = []
    with ObservationPrefetch(serializer, stage0.DATA, 32, 4, 2 << 30, 8 << 20) as prefetch:
        for step, episode in enumerate(probes, 1):
            prefetch.schedule(step, [episode])
            inline = _observation_batches(serializer, stage0.DATA, episode, len(episode), 32, 4, None, None)
            records.append(dict(uid=episode.uid, frames=len(episode), action_sha256=batch.canonical_sha256(episode.actions),
                                target_sha256=batch.canonical_sha256(
                                    [serializer.action_ids[HABITAT_TO_CLASS[action]] for action in episode.actions])))
            for direct, queued in zip(inline, prefetch.batches(step, episode), strict=True):
                if direct.tensors.keys() != queued.tensors.keys():
                    raise ValueError(f"Prefetch changed processor fields for {episode.uid}")
                for key, value in direct.tensors.items():
                    torch.testing.assert_close(value, queued.tensors[key], atol=0, rtol=0)
    return records


def journal_evidence(path, uids, order, window):
    records = list(stage0.journal(path / "training_metrics.jsonl"))
    expected_steps = list(range(1, len(uids) // BATCH + 1))
    used = [uid for row in records for uid in row["episodes"]]
    if ([r["step"] for r in records] != expected_steps or Counter(used) != Counter(uids)
            or any(len(r["episodes"]) != BATCH or r["world_size"] != 4 or r["prefetch_steps"] != 1
                   or r["activation_checkpoint"] != "full" for r in records)):
        raise ValueError(f"Unexpected training journal in {path}")
    if window == 0 and used != order:
        raise ValueError(f"Unbucketed training order changed in {path}")
    run = stage0.load(path / "run.json")
    config = {"mega_batch_size": 0, **run["args"]}
    expected = dict(mega_batch_size=window, rank=32, alpha=64., lr=1e-4, gdn_weight_decay=0.,
                    seed=SEED, updates=1024, accumulate=BATCH, native_parameters="gdn")
    if (any(config.get(key) != value for key, value in expected.items())
            or config.get("init_checkpoint") or "geometry" in run):
        raise ValueError(f"Unexpected E1b training configuration in {path}")
    stable = records[16:]
    return dict(order_sha256=batch.canonical_sha256(used), uid_multiset_sha256=batch.canonical_sha256(sorted(used)),
                updates=len(stable), actions=sum(r["supervised_actions"] for r in stable),
                seconds=sum(r["seconds"] for r in stable))


def paired_interval(first, second, value):
    differences = [value(second[uid]) - value(first[uid]) for uid in first]
    rng = random.Random(SEED)
    n = len(differences)
    draws = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(10_000))
    return [draws[249], draws[9749]]


def exact_evidence(args, panel, name, checkpoint):
    summary = batch.evaluate_snapshot(args, name, panel, checkpoint)
    digest = stage0.sha256(checkpoint / "model.safetensors")
    rows = {}
    for dataset, value in summary.items():
        out = args.out / name / "dev_exact" / dataset / "merged"
        contract = stage0.load(out / "evaluation_contract.json")
        if (value["episodes"] != 200 or not value["complete"] or value["failures"]
                or value["invalid_responses"] or contract.get("fast_inference")
                or contract["max_steps"] != 500 or contract["weights_sha256"] != digest):
            raise ValueError(f"Invalid exact panel coverage in {out}")
        rows[dataset] = {r["episode_id"]: r for r in stage0.journal(out / "episodes.jsonl")}
    if summary["rxr"]["ndtw_coverage"] != 200:
        raise ValueError(f"Missing RxR nDTW values for {name}")
    return summary, rows


def bucket_gate(args):
    frozen, panel, uids, order = batch.verify_inputs()
    options = {name: ["--train-list", str(batch.TRAIN_LIST), "--mega-batch-size", str(window), *OPTIONS]
               for name, window in ARMS}
    commands = {name: shlex.join(training_command(args, args.out / name, 4, options[name]))
                for name, _ in ARMS}
    if args.dry_run:
        for cmd in commands.values():
            print(cmd, flush=True)
        return True
    visible = torch.cuda.device_count()
    devices = [int(device) for device in args.gpus]
    if any(device >= visible for device in devices):
        raise ValueError(f"The 4K gate requested GPUs {args.gpus}, with {visible} CUDA devices visible")
    if any("H200" not in torch.cuda.get_device_name(device) for device in devices):
        raise ValueError("The frozen 4K bucket gate requires four H200 devices")

    sources = (batch.ROOT / "src/qwen_vl").rglob("*.py")
    contract = dict(source_sha256={str(p.relative_to(batch.ROOT)): stage0.sha256(p) for p in sorted(sources)},
                    train_list_sha256=frozen["train_list_sha256"], index_sha256=frozen["index_sha256"],
                    calibration_sha256=frozen["fixed_calibration_sha256"],
                    panel_sha256=stage0.sha256(stage0.OUT / "panel.json"),
                    commands=commands)
    stage0.freeze(args.out / "contract.json", contract)
    decision = args.out / "decision.json"
    evaluate.write_json(decision, dict(status="running"))
    prefetch_path = args.out / "prefetch_equivalence.json"
    if not prefetch_path.is_file():
        evaluate.write_json(prefetch_path, dict(probes=verify_prefetch(uids), passed=True))
    training, summaries, observations = {}, {}, {}
    for name, window in ARMS:
        directory = args.out / name
        checkpoint = directory / "snapshots/step_000512/checkpoint"
        if not (checkpoint / "model.safetensors").is_file():
            run_training(args, name, options[name])
        training[name] = run = journal_evidence(directory, uids, order, window)
        run["actions_per_second"] = run["actions"] / run["seconds"]
        summaries[name], observations[name] = exact_evidence(args, panel, name, checkpoint)

    base, candidate = (summaries[name] for name, _ in ARMS)
    deltas = {f"{ds}_{metric}": candidate[ds][metric] - base[ds][metric]
              for ds, metric in (("r2r", "sr"), ("rxr", "sr"), ("rxr", "ndtw"))}
    comparisons = {}
    for dataset in ("r2r", "rxr"):
        before, after = (observations[name][dataset] for name, _ in ARMS)
        metric_functions = dict(sr=success, spl=lambda row: row["metrics"]["spl"],
                                forced_stops=lambda row: int(row.get("forced_stop", False)))
        if dataset == "rxr":
            metric_functions["ndtw"] = lambda row: row["metrics"]["ndtw"]
        comparisons[dataset] = dict(compare(before, after), intervals_95={
            name: paired_interval(before, after, value) for name, value in metric_functions.items()
        })
    faster = training["mega256"]["actions_per_second"] > training["mega0"]["actions_per_second"]
    passed = faster and all(delta >= -0.01 - 1e-12 for delta in deltas.values())
    evaluate.write_json(decision, dict(status="go" if passed else "no_go", mega_batch_size=256 if passed else 0,
                                       prefetch_steps=1, activation_checkpoint="full", throughput_improved=faster,
                                       training=training, deltas=deltas, compared_with="same_version_mega0",
                                       intervals_seed=SEED, comparisons=comparisons, summaries=summaries))
    return passed
