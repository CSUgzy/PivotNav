"""Single-H200 differentiable DAgger branch benchmark used by benchmark_sft.py."""

from collections import defaultdict
import random
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

import evaluate
import run_step1_batch as batch
import stage0
from qwen_vl.data.sft_actions import HABITAT_TO_CLASS
from qwen_vl.data.sft_index import load_index
from qwen_vl.runtime import load_checkpoint
from qwen_vl.training.adapters import add_adapters, configure_native, optimizer_groups
from qwen_vl.training.dagger_forward import dagger_forward, dagger_losses, prefix_reference, prepare_dagger
from qwen_vl.training.forward import encode_episode
from qwen_vl.training.trainer import seed_everything

SEED = 429
CASES = (
    ("500_base", 500, 0, "spread"),
    ("500_15pct_spread", 500, 75, "spread"),
    ("500_15pct_block", 500, 75, "block"),
    ("500_50pct_spread", 500, 250, "spread"),
    ("500_50pct_block", 500, 250, "block"),
    ("500_100pct", 500, 500, "spread"),
    ("576_base", 576, 0, "spread"),
)


def label_actions(executed, count, layout):
    rng = random.Random(SEED)
    expert = list(executed)
    if layout == "spread":
        # One draw per interval prevents the spread case from becoming clustered.
        selected = [rng.randrange(i * len(executed) // count, (i + 1) * len(executed) // count)
                    for i in range(count)]
    else:
        start = rng.randrange(len(executed) - count + 1)
        selected = range(start, start + count)
    for step in selected:
        expert[step] = rng.choice(sorted(HABITAT_TO_CLASS.keys() - {executed[step]}))
    return expert


def training_episode(args):
    manifest, episodes = load_index(stage0.INDEX)
    rxr = [episodes[uid] for uid in manifest["split"]["train"] if episodes[uid].dataset == "rxr"]
    if args.episode:
        matches = [ep for ep in rxr if ep.uid == args.episode]
    else:
        matches = [ep for ep in rxr if len(ep) >= 576]
    if not matches or min(map(len, matches)) < 576:
        raise ValueError("Expected a frozen RxR training episode of at least 576 actions")
    return min(matches, key=lambda ep: (len(ep), ep.uid))


def gradient_check(model, main, serializer, actions, parameter_groups, deterministic, branch_block):
    labels = label_actions(actions, len(actions), "spread")
    sequence = prepare_dagger(model, serializer, main, actions, labels)
    parameters = [parameter for group in parameter_groups for parameter in group["params"]]
    compare = (lambda: dagger_forward(model, sequence, deterministic=deterministic, branch_block=branch_block),
               lambda: prefix_reference(model, sequence, backend="sparse", recompute=True, match_shape=True))
    losses, gradients = [], []
    for forward in compare:
        logits = forward()
        ce = F.cross_entropy(logits.float(), sequence.targets, reduction="none")
        losses.append(ce.detach())
        gradients.append(torch.autograd.grad(dagger_losses(logits, sequence).mean(), parameters))
        del ce, logits
    distances = defaultdict(float)
    sizes = defaultdict(float)
    start = 0
    for group in parameter_groups:
        end = start + len(group["params"])
        name = group["name"]
        for actual, expected in zip(gradients[0][start:end], gradients[1][start:end], strict=True):
            distances[name] += float((actual.float() - expected.float()).square().sum())
            sizes[name] += float(expected.float().square().sum())
        start = end
    relative = {name: (distance / sizes[name]) ** .5 if sizes[name] else None
                for name, distance in distances.items()}
    difference = float((losses[0] - losses[1]).abs().mean())
    return dict(token_ce_mean_abs_diff=difference, gradient_relative_l2=relative,
                passed=difference <= .01 and all(value is not None and value <= .05 for value in relative.values()))


def update(model, sequence, optimizer, parameters, device, deterministic, branch_block):
    optimizer.zero_grad(set_to_none=True)
    logits = dagger_forward(model, sequence, deterministic=deterministic, branch_block=branch_block)
    loss = dagger_losses(logits, sequence).mean()
    if not bool(loss.detach().isfinite()):
        raise FloatingPointError("Nonfinite expert CE")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize(device)
    return float(loss.detach()), float(norm)


def measure(args, name, mode, count, encode, expert, executed, model, serializer, optimizer,
            parameters, initial, device, profile=False):
    with torch.no_grad():
        for p, value in zip(parameters, initial, strict=True):
            p.copy_(value)
    optimizer.zero_grad(set_to_none=True)
    optimizer.state.clear()
    torch.cuda.empty_cache()
    deterministic = not args.no_deterministic

    def sample(cached):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        seq = cached if mode == "decoder" else prepare_dagger(model, serializer, encode(), executed, expert)
        loss, norm = update(model, seq, optimizer, parameters, device, deterministic, args.branch_block)
        return dict(seconds=perf_counter() - start, loss=loss, grad_norm=norm,
                    allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                    reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30)

    cached = prepare_dagger(model, serializer, encode(), executed, expert) if mode == "decoder" else None
    samples = []
    error = None
    try:
        for i in range(args.branch_warmup + args.branch_repeats):
            row = sample(cached)
            evaluate.log(f"{name} {mode} iteration {i + 1}: {row['seconds']:.2f}s, "
                         f"allocated {row['allocated_gib']:.2f} GiB, reserved {row['reserved_gib']:.2f} GiB")
            if i >= args.branch_warmup:
                samples.append(row)
    except (torch.OutOfMemoryError, FloatingPointError) as exc:
        error = str(exc).splitlines()[0]
    profile_report = None
    if profile and error is None:
        trace = args.out / "branch_cuda_trace.json"
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA],
                                    profile_memory=True) as prof:
            profiled = sample(cached)
        prof.export_chrome_trace(str(trace))
        counts = {e.key: e.count for e in prof.key_averages()}
        profile_report = dict(trace=str(trace),
                              gdn_main_calls=counts.get("dagger.gdn.main_scan", 0),
                              gdn_expert_calls=counts.get("dagger.gdn.expert_prefixes", 0),
                              attention_blocks=counts.get("dagger.attention.expert_block", 0),
                              cuda_events=sum(e.device_type == torch.autograd.DeviceType.CUDA for e in prof.events()),
                              cuda_kernel_launches=sum(v for k, v in counts.items() if "LaunchKernel" in k),
                              allocated_gib=profiled["allocated_gib"], reserved_gib=profiled["reserved_gib"])
    typical = median(row["seconds"] for row in samples) if samples else None
    return dict(samples=samples, error=error, median_seconds=typical,
                actions_per_second=count / typical if typical else None,
                allocated_gib=max((r["allocated_gib"] for r in samples), default=None),
                reserved_gib=max((r["reserved_gib"] for r in samples), default=None),
                profile=profile_report)


def benchmark(args):
    seed_everything(SEED)
    device = torch.device("cuda", int(args.gpus[0]))
    if "H200" not in torch.cuda.get_device_name(device):
        raise ValueError("The 0A thresholds are defined for H200")
    checkpoint = args.checkpoint.resolve()
    episode = training_episode(args)
    output = args.out / "branch_benchmark.json"
    decision = args.out / "decision.json"
    report = dict(seed=SEED, device=torch.cuda.get_device_name(device), torch=torch.__version__,
                  checkpoint=str(checkpoint), weights_sha256=stage0.sha256(checkpoint / "model.safetensors"),
                  navigation_sha256=stage0.sha256(checkpoint / "navigation.json"),
                  index_sha256=stage0.sha256(stage0.INDEX), episode=episode.uid, warmups=args.branch_warmup,
                  repeats=args.branch_repeats, vision_batch=args.vision_batch, mode=args.branch_mode,
                  branch_block=args.branch_block, cases={},
                  source_sha256={name: stage0.sha256(batch.ROOT / name) for name in (
                      "src/qwen_vl/training/dagger_forward.py", "src/qwen_vl/training/dagger_gdn.py",
                  )})
    evaluate.write_json(output, report)
    evaluate.write_json(decision, dict(status="running", benchmark=str(output)))
    model, serializer = load_checkpoint(checkpoint, str(batch.BASE), device=device.index)
    model.train()
    adapters = add_adapters(model, 32, 64)
    native = configure_native(model, "gdn")
    groups = optimizer_groups(adapters, native, 3e-5, .01, model, gdn_weight_decay=0.)
    # The production --gdn-lr interface belongs to the mixed trainer.
    for group in groups:
        if group["name"].startswith("gdn_"):
            group["lr"] = 3e-6
    parameters = [p for group in groups for p in group["params"]]
    initial = [p.detach().cpu().clone() for p in parameters]
    optimizer = torch.optim.AdamW(groups)

    def encode(count):
        return encode_episode(model, serializer, stage0.DATA, episode, steps=count, vision_batch=args.vision_batch)

    short = 6
    report["short_bf16"] = gradient_check(model, encode(short), serializer, episode.actions[:short], groups,
                                          not args.no_deterministic, min(args.branch_block, 4))
    evaluate.write_json(output, report)
    evaluate.log(f"Short BF16 comparison {report['short_bf16']}")
    if not report["short_bf16"]["passed"]:
        evaluate.write_json(decision, dict(status="no_go", reason="short_bf16", benchmark=str(output)))
        return False
    if args.branch_short_only:
        evaluate.write_json(decision, dict(status="short_check_passed", benchmark=str(output)))
        return True

    modes = ("decoder", "end_to_end") if args.branch_mode == "both" else (args.branch_mode,)
    requested = set(args.branch_case or ())
    cases = [case for case in CASES if not requested or case[0] in requested or case[0] == "500_base"]
    for name, steps, count, layout in cases:
        executed = episode.actions[:steps]
        expert = label_actions(executed, count, layout)
        report["cases"][name] = case = dict(steps=steps, disagreements=count, layout=layout)
        for mode in modes:
            case[mode] = results = measure(args, name, mode, steps, lambda: encode(steps), expert, executed,
                                           model, serializer, optimizer, parameters, initial, device,
                                           args.branch_profile and name == "500_15pct_spread" and mode == "decoder")
            baseline = report["cases"]["500_base"][mode]["median_seconds"]
            typical = results["median_seconds"]
            results["ratio_to_500_base"] = typical / baseline if baseline and typical else None
            evaluate.write_json(output, report)
    checks = []
    for name, _, count, _ in cases:
        for mode in modes:
            result = report["cases"][name][mode]
            checks.append(result["error"] is None and result["allocated_gib"] <= 120 and result["reserved_gib"] <= 138)
            if mode == "decoder" and count in (75, 250):
                ratio = result["ratio_to_500_base"]
                checks.append(ratio is not None and ratio <= (1.6 if count == 75 else 2.5))
    complete = (len(cases) == len(CASES) and args.branch_mode == "both"
                and args.branch_warmup >= 2 and args.branch_repeats >= 5 and args.branch_profile)
    status = "go" if complete and all(checks) else "no_go" if not all(checks) else "partial"
    evaluate.write_json(decision, dict(status=status, benchmark=str(output)))
    return status != "no_go"
