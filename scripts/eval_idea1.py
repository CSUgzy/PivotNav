#!/usr/bin/env python3
"""Run the frozen Stage 1 R2R fork pilot in the Habitat environment."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen_vl.eval.habitat_r2r import ModelProcess, atomic_json, sha256, validate_prediction
from qwen_vl.eval.idea1 import (
    CONDITIONS, choose_trace, check_variant, forced_walk, natural_outcome, notes, reset_env,
    rollout_branch, run_step, summarize_pairs, validate_trace, MAX_STEPS,
)
from qwen_vl.eval.idea1_geometry import candidates, gate, straight_walkable


@contextmanager
def habitat_env(data, config_path, case_list):
    from habitat import Env, config, make_dataset
    from habitat.config.default import get_config

    cfg = get_config(str(config_path))
    with config.read_write(cfg):
        cfg.habitat.dataset.split = "train"
        cfg.habitat.dataset.data_path = str(data / "datasets/r2r/train/train.json.gz")
        cfg.habitat.dataset.scenes_dir = str(data / "scene_datasets")
        cfg.habitat.seed = 42
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id = -1
        cfg.habitat.environment.iterator_options.shuffle = False
    dataset = make_dataset(cfg.habitat.dataset.type, config=cfg.habitat.dataset)
    ids = {case["episode_id"] for case in case_list}
    dataset.episodes = [episode for episode in dataset.episodes if str(episode.episode_id) in ids]
    episodes = {str(episode.episode_id): episode for episode in dataset.episodes}
    if set(episodes) != ids:
        raise ValueError("A case episode is missing from R2R train")
    with Env(config=cfg, dataset=dataset) as env:
        yield env, episodes


def fixed_trace(env, episode, case, frames_dir=None):
    return validate_trace(env, episode, case, case["prefix_actions"], case["outbound_actions"],
                          case["return_actions"], verify_witness=True, frames_dir=frames_dir)


def save_views(env, episode, case, directory):
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    observation, _ = forced_walk(env, reset_env(env, episode), case["prefix_actions"])
    Image.fromarray(observation["rgb"]).save(directory / "anchor.png")
    observation, _ = forced_walk(env, observation, case["outbound_actions"])
    Image.fromarray(observation["rgb"]).save(directory / "wrong_branch.png")
    observation, _ = forced_walk(env, observation, case["return_actions"])
    Image.fromarray(observation["rgb"]).save(directory / "returned.png")
    observation, witness = forced_walk(env, observation, case["witness_actions"])
    Image.fromarray(observation["rgb"]).save(directory / "correct_branch.png")
    return witness


def save_map(env, case, trace, witness, path):
    from habitat.utils.visualizations import maps
    from PIL import Image, ImageDraw

    finder = env.sim.pathfinder
    grid = maps.get_topdown_map(finder, trace["anchor"]["position"][1], map_resolution=768)
    bitmap = Image.fromarray(grid).convert("P")
    bitmap.putpalette([30, 33, 36, 234, 230, 221, 140, 143, 145] + [0] * 759)
    bitmap = bitmap.convert("RGB")

    def pixel(position):
        row, col = maps.to_grid(position[2], position[0], grid.shape, pathfinder=finder)
        return col, row

    draw = ImageDraw.Draw(bitmap)
    colors = {"correct": "#14683d", "tried": "#b62421"}
    anchor = pixel(trace["anchor"]["position"])
    points = [anchor]
    prefix, end = len(trace["prefix"]), len(trace["prefix"]) + len(trace["outbound"])
    for rows, color in ((trace["actions"][max(0, prefix - 6):prefix], "#2067bd"),
                        (trace["actions"][prefix:end], colors["tried"]),
                        (witness, colors["correct"])):
        line = [pixel(row["observation"]["position"]) for row in rows]
        line.append(pixel(rows[-1]["after"]["position"]))
        draw.line(line, fill=color, width=3)
        points.extend(line)
    for name, spec in case["gates"].items():
        x, y, z = spec["center"]
        dx, dz = spec["outward"]
        w = spec["half_width"]
        line = [pixel((x - w * dz, y, z + w * dx)), pixel((x + w * dz, y, z - w * dx))]
        draw.line(line, fill=colors.get(name, "#8b5395"), width=3)
        points.extend(line)
    x, y = anchor
    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="black")
    xs, ys = zip(*points)
    bitmap.crop((min(xs) - 30, min(ys) - 30, max(xs) + 31, max(ys) + 31)).save(path)


def add_other_gates(env, case, trace):
    import numpy as np

    x, y, z = trace["anchor"]["position"]
    yaw = trace["anchor"]["yaw"]
    gates = dict(case["gates"])
    for label, offset in (("left", -90), ("right", 90), ("straight", 0)):
        angle = math.radians(yaw + offset)
        direction = np.array([math.cos(angle), math.sin(angle)])
        if any(direction @ spec["outward"] > .65 for spec in gates.values()):
            continue
        if straight_walkable(env.sim.pathfinder, (x, y, z), direction, 5):
            gates[f"other_{label}"] = gate((x, y, z), direction)
    return dict(case, gates=gates)


def prepare_review(env, episodes, case_list, out, excluded, target):
    """Build a review packet without loading the navigation policy."""
    packets = defaultdict(list)
    for case in case_list:
        route = (case["scene"], case["trajectory_id"])
        if route not in excluded:
            packets[case["scene"]].append(case)
    accepted, rejected, routes = [], [], set()
    counts = Counter()
    review_dir = out / "review"
    review_dir.mkdir(exist_ok=True)
    scenes = sorted(packets)
    quotas = {scene: target // len(scenes) + (index < target % len(scenes))
              for index, scene in enumerate(scenes)} if scenes else {}
    while len(accepted) < target and packets:
        for scene in sorted(packets):
            options = packets[scene]
            while options and counts[scene] < quotas[scene] and len(accepted) < target:
                depth = "short" if counts[scene] % 2 == 0 else "long"
                choice = next((i for i, row in enumerate(options) if row["depth"] == depth), 0)
                case = options.pop(choice)
                route = (scene, case["trajectory_id"])
                if route in routes:
                    continue
                directory = review_dir / case["case_id"]
                cached = directory / "evidence.json"
                if cached.exists():
                    reviewed = json.loads(cached.read_text())["case"]
                    if {k: v for k, v in case.items() if k != "gates"} == {
                            k: v for k, v in reviewed.items() if k != "gates"} and all(
                            reviewed["gates"].get(k) == v for k, v in case["gates"].items()):
                        accepted.append(reviewed)
                        routes.add(route)
                        counts[scene] += 1
                        continue
                episode = episodes[case["episode_id"]]
                try:
                    trace = fixed_trace(env, episode, case)
                    case = add_other_gates(env, case, trace)
                    if case["gates"] != trace["gates"]:
                        trace = fixed_trace(env, episode, case)
                except ValueError as exc:
                    rejected.append(dict(case_id=case["case_id"], reason=str(exc)))
                    continue
                witness = save_views(env, episode, case, directory)
                save_map(env, case, trace, witness, directory / "navmesh.png")
                evidence = {key: trace[key] for key in ("anchor", "returned", "anchor_sha256", "returned_sha256",
                                                        "direction", "witness_steps", "remaining")}
                atomic_json(directory / "evidence.json", dict(case=case, **evidence))
                accepted.append(case)
                routes.add(route)
                counts[scene] += 1
                print(f"Reviewed geometry {len(accepted)}/{target}: {case['case_id']}", flush=True)
            if not options:
                del packets[scene]
        for scene in packets:
            quotas[scene] += 1
    atomic_json(review_dir / "proposals.json", accepted)
    atomic_json(review_dir / "rejected.json", rejected)
    print(f"{len(accepted)} cases with RGB, navmesh and physical-return evidence in {review_dir}", flush=True)


def match_neutral(env, episode, case, model, trace):
    uid = f"{case['case_id']}:screen"
    _, neutral = notes(case["direction"], "experience")
    observation = reset_env(env, episode)
    model.reset(uid, case["instruction"])
    for step, action in enumerate(trace["prefix"]):
        model.advance(uid, step, observation["rgb"], action)
        observation = env.step(action)
    observation, _ = forced_walk(env, observation, trace["outbound"] + trace["back"])
    prediction = model.observe(uid, len(trace["prefix"]), observation["rgb"], note=neutral)
    return validate_prediction(prediction)


def engineering_cases(env, episodes, case_list, model, out):
    selection_path = out / "engineering_cases.json"
    if selection_path.exists():
        cases = json.loads(selection_path.read_text())
        return [(case, fixed_trace(env, episodes[case["episode_id"]], case)) for case in cases]
    selected, routes, screening = [], set(), []
    for case in case_list:
        route = (case["scene"], case["trajectory_id"])
        if any(c["direction"] == case["direction"] for c, _ in selected) or route in routes:
            continue
        episode = episodes[case["episode_id"]]
        screen = dict(case_id=case["case_id"], direction=case["direction"])
        try:
            trace = fixed_trace(env, episode, case)
            if trace["direction"] != case["direction"]:
                raise ValueError("Wrong branch changed direction in the returned view")
            action = match_neutral(env, episode, case, model, trace)
        except ValueError as exc:
            screen["error"] = str(exc)
        else:
            screen["neutral_action"] = action
            if action == case["wrong_action"]:
                selected.append((case, trace))
                routes.add(route)
                save_views(env, episode, case, out / "views" / case["case_id"])
        screening.append(screen)
        atomic_json(out / "engineering_screening.json", screening)
        print(screen, flush=True)
        if len(selected) == 3:
            atomic_json(selection_path, [case for case, _ in selected])
            return selected
    raise ValueError(f"Found {len(selected)}/3 eligible engineering cases. See engineering_screening.json")


def run_gate(env, episodes, case_list, model, out, contract):
    gate_path = out / "prompt_gate.json"
    if gate_path.exists():
        return json.loads(gate_path.read_text())
    selected = engineering_cases(env, episodes, case_list, model, out)
    reports = []
    for variant in ("experience", "short"):
        path = out / f"prompt_{variant}.json"
        if path.exists():
            results = json.loads(path.read_text())
        else:
            results = check_variant(env, episodes, selected, model, variant, out / "gate" / variant)
            atomic_json(path, results)
        reports.append({k: v for k, v in results.items() if k != "cases"})
        print(reports[-1], flush=True)
        if results["passed"]:
            break
    gate = dict(passed=results["passed"], variants=reports, engineering_cases=[c["case_id"] for c, _ in selected],
                engineering_routes=[[c["scene"], c["trajectory_id"]] for c, _ in selected],
                selected_variant=results["variant"] if results["passed"] else None, contract=contract)
    atomic_json(gate_path, gate)
    return gate


def audit_failure_baselines(args, data, root):
    from qwen_vl.eval.idea1_failure import read
    from qwen_vl.eval.idea1 import rgb_hash

    output = root / "baseline_replay.json"
    if output.exists():
        return
    candidates = [r for r in read(root / "screen.json")["routes"] if "case_id" in r]
    ordered = sorted(candidates, key=lambda r: (r["scene"], r["episode_id"]))
    results = []
    with habitat_env(data, args.config, ordered) as (env, episodes):
        for row in ordered:
            uid = row["episode_id"]
            rollout = read(args.survey_root / "survey" / f"{uid}.json")
            trace = read(Path(row["source"]))["trace"]
            observation = reset_env(env, episodes[uid])
            for step, logged in enumerate(rollout["actions"]):
                if env.episode_over or rgb_hash(observation) != logged["observation"]["rgb_sha256"]:
                    raise ValueError(f"Survey replay mismatch at {uid}/{step}")
                if step == len(trace["prefix"]):
                    anchor_dtg = float(env.get_metrics()["distance_to_goal"])
                observation = env.step(logged["action"])
            measures = env.get_metrics()
            if (not env.episode_over or int(measures["success"]) != row["base_sr"]
                    or abs(measures["distance_to_goal"] - row["base_dtg"]) > 1e-4
                    or abs(anchor_dtg - row["anchor_dtg"]) > 1e-4):
                raise ValueError(f"Habitat outcome differs from cache for {uid}")
            results.append(dict(episode_id=uid, steps=len(rollout["actions"]), sr=int(measures["success"]),
                                final_dtg=measures["distance_to_goal"], anchor_dtg=anchor_dtg))
    atomic_json(output, dict(verified_routes=len(results), routes=results))


def run_cases(args, data, weights, case_list, out, gate):
    with habitat_env(data, args.config, case_list) as (env, episodes):
        model = ModelProcess(args.model_python, weights, args.base_model.resolve())
        try:
            if args.phase == "failure-pairs":
                from qwen_vl.eval.idea1_failure import GROUPS, passive_stop, read
                for case in case_list:
                    uid = case["case_id"]
                    directory = out / "cases" / uid
                    trace = read(directory / "baseline.json")["trace"]
                    for group, (memory, intervention) in GROUPS.items():
                        path = directory / f"{group}.json"
                        if path.exists() and not passive_stop(read(path)):
                            continue
                        result = rollout_branch(env, episodes[case["episode_id"]], case, trace, model,
                                                f"{uid}:{group}", memory, None,
                                                avoid_reentry=intervention == "single",
                                                suppress_sector=intervention == "sector")
                        atomic_json(path, dict(case_id=uid, scene=case["scene"], cohort="natural",
                                               group=group, hint=None, **result))
                        print(f"{uid} {group} saved", flush=True)
                return [], []
            if args.phase == "natural-pairs":
                from qwen_vl.eval.idea1_failure import passive_stop, read
                from qwen_vl.eval.idea1_diagnostics import audit_trace
                rows = []
                for case in case_list:
                    uid = case["case_id"]
                    episode = episodes[case["episode_id"]]
                    directory = out / "cases" / uid
                    trace = json.loads((directory / "baseline.json").read_text())["trace"]
                    diagnostic = directory / "memory_rgb.json"
                    if not diagnostic.exists():
                        atomic_json(diagnostic, audit_trace(env, episode, case, trace, model, True))
                    for group in ("C", "M"):
                        path = directory / f"{group}.json"
                        if not path.exists() or passive_stop(read(path)):
                            result = rollout_branch(env, episode, case, trace, model, f"{uid}:{group}",
                                                    "anchor", None, avoid_reentry=group == "M")
                            atomic_json(path, dict(case_id=uid, scene=case["scene"], cohort="natural",
                                                   group=group, hint=None, **result))
                        rows.append(json.loads(path.read_text()))
                    print(f"{uid} natural rewind/mask pair saved", flush=True)
                return rows, []
            if args.phase == "audit":
                from qwen_vl.eval.idea1_diagnostics import audit_trace
                for case in case_list:
                    directory = out / "cases" / case["case_id"]
                    path = directory / "memory_rgb.json"
                    if path.exists():
                        continue
                    baseline = json.loads((directory / "baseline.json").read_text())
                    natural = "trace" in baseline
                    trace = baseline.get("trace") or json.loads((directory / "fixed_trace.json").read_text())
                    result = audit_trace(env, episodes[case["episode_id"]], case, trace, model, natural)
                    atomic_json(path, result)
                    print(f"{case['case_id']} memory/RGB audit saved", flush=True)
                return [], []
            if args.phase == "survey":
                for case in case_list:
                    uid = case["episode_id"]
                    path = out / "survey" / f"{uid}.json"
                    if path.exists():
                        continue
                    observation = reset_env(env, episodes[uid])
                    model.reset(uid, case["instruction"])
                    rows, failure = [], None
                    for step in range(MAX_STEPS):
                        try:
                            action = validate_prediction(model.observe(uid, step, observation["rgb"]))
                        except ValueError as exc:
                            failure = str(exc)
                            break
                        observation, row = run_step(env, observation, action)
                        rows.append(row)
                        if env.episode_over:
                            break
                    atomic_json(path, dict(episode_id=uid, trajectory_id=case["trajectory_id"],
                                           scene=case["scene"], actions=rows, failure=failure))
                    print(f"{uid} survey: {len(rows)} actions", flush=True)
                return [], []
            return run_pilot(env, episodes, case_list, model, out, gate)
        finally:
            model.close()


def run_pilot(env, episodes, case_list, model, out, gate):
    case_dir = out / "cases"
    case_dir.mkdir(exist_ok=True)
    rows, flow = [], []
    for case in case_list:
        uid = case["case_id"]
        episode = episodes[case["episode_id"]]
        root = case_dir / uid
        root.mkdir(exist_ok=True)
        if (root / "ineligible.json").exists():
            flow.append(json.loads((root / "ineligible.json").read_text()))
            continue
        trace_path, baseline_path = root / "fixed_trace.json", root / "baseline.json"
        if not trace_path.exists():
            try:
                atomic_json(trace_path, fixed_trace(env, episode, case, root / "fixed_rgb"))
            except ValueError as exc:
                outcome = dict(case_id=uid, outcome="ineligible", failure=str(exc))
                atomic_json(root / "ineligible.json", outcome)
                flow.append(outcome)
                continue
        fixed = json.loads(trace_path.read_text())
        if not baseline_path.exists():
            atomic_json(baseline_path, natural_outcome(env, episode, case, model, fixed["anchor"], root / "natural_rgb"))
        baseline = json.loads(baseline_path.read_text())
        flow.append(dict(case_id=uid, **{k: v for k, v in baseline.items() if k != "trace"},
                         valid_natural_return="trace" in baseline))
        cohort, trace = choose_trace(baseline, fixed)
        for group, (memory, use_note) in CONDITIONS.items():
            path = root / f"{group}.json"
            if not path.exists():
                note = notes(trace["direction"], gate["selected_variant"])[0] if use_note else None
                result = rollout_branch(env, episode, case, trace, model, f"{uid}:{group}", memory, note)
                atomic_json(path, dict(case_id=uid, scene=case["scene"], group=group,
                                       cohort=cohort, hint=note, **result))
            row = json.loads(path.read_text())
            if (row["case_id"] != uid or row["cohort"] != cohort or row["group"] != group
                    or row["scene"] != case["scene"] or row["returned_sha256"] != trace["returned_sha256"]
                    or row["prior_steps"] != len(trace["actions"])
                    or row["hint"] != (notes(trace["direction"], gate["selected_variant"])[0] if use_note else None)):
                raise ValueError(f"Cached branch differs from selected trace: {path}")
            rows.append(row)
        print(f"{uid} {cohort}: six paired conditions saved", flush=True)
    return rows, flow


def evaluate_pilot(args, data, weights, cases, root, gate):
    locked = root / ("natural_cases.json" if args.phase == "natural-pairs" else "locked_cases.json")
    if locked.exists() and json.loads(locked.read_text()) != cases:
        raise ValueError("Case manifest differs from the locked pilot")
    if not locked.exists():
        atomic_json(locked, cases)
    workers = min(args.workers, len(cases))
    if workers == 1:
        rows, flow = run_cases(args, data, weights, cases, root, gate)
    else:
        scenes = defaultdict(list)
        for case in cases:
            scenes[case["scene"]].append(case)
        ordered = [case for group in scenes.values() for case in group]
        batches = [ordered[rank * len(cases) // workers:(rank + 1) * len(cases) // workers]
                   for rank in range(workers)]
        rows, flow = [], []
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(run_cases, args, data, weights, batch, root, gate) for batch in batches]
            for future in futures:
                batch_rows, batch_flow = future.result()
                rows.extend(batch_rows)
                flow.extend(batch_flow)
    if args.phase == "failure-pairs":
        from qwen_vl.eval.idea1_failure import summarize_failure_panel
        atomic_json(root / "summary.json", summarize_failure_panel(root, cases))
    if args.phase == "pilot":
        atomic_json(root / "summary.json", summarize_pairs(rows, flow))
    elif args.phase == "natural-pairs":
        from qwen_vl.eval.idea1_pairs import paired_effects, validate_pair
        from qwen_vl.eval.idea1_diagnostics import check_physical_control
        items = defaultdict(dict)
        for row in rows:
            items[row["case_id"]][row["group"]] = row
        controls = {}
        strata = defaultdict(list)
        for case_id, item in items.items():
            validate_pair(item, ("C", "M"))
            baseline = json.loads((root / "cases" / case_id / "baseline.json").read_text())
            tier = baseline.get("selection_tier", "pilot")
            strata[tier].append(item)
            d = json.loads((root / "cases" / case_id / "memory_rgb.json").read_text())
            controls[case_id] = dict(original_reproduced=all(r["greedy"] == r["actual"] for r in d["views"]["original"]),
                                     physical_steps_verified=check_physical_control(d, item["C"]))
            if not item["M"]["mask"]["applied"] and (
                [r["action"] for r in item["C"]["actions"]] != [r["action"] for r in item["M"]["actions"]]
            ):
                raise ValueError(f"Untriggered mask changed the free rollout for {case_id}")
        atomic_json(root / "natural_pairs.json", dict(n=len(items),
                    paired_effects=paired_effects(list(items.values()), pairs=(("M", "C"),)),
                    by_selection_tier={k: paired_effects(v, pairs=(("M", "C"),)) for k, v in strata.items()},
                    rgb_controls=controls, mask_evaluated=sum(i["M"]["mask"]["evaluated"] for i in items.values()),
                    mask_applied=sum(i["M"]["mask"]["applied"] for i in items.values()),
                    failures=sum(r["failed"] for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("candidates", "gate", "review", "pilot", "survey", "screen", "audit", "natural-pairs", "failure-pairs"))
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--index", type=Path, default=ROOT / "results/sft/episodes_r2r_v2.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/eval/vln_r2r.yaml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "results/sft/stage1_r2r/checkpoint")
    parser.add_argument("--base-model", type=Path, default=ROOT / "checkpoints/Qwen3.5-4B")
    parser.add_argument("--model-python", default="/dfs/data/GZY/miniconda3/envs/glancenav/bin/python")
    parser.add_argument("--out", type=Path, default=ROOT / "results/idea1/r2r_pilot")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--survey-root", type=Path, default=ROOT / "results/idea1/natural_survey")
    parser.add_argument("--search-visits", action="store_true", help="Audit all autonomous visits near each GT fork")
    parser.add_argument("--proposals", type=Path, default=ROOT / "results/idea1/r2r_pilot/candidates.json")
    parser.add_argument("--review-count", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1, help="Independent Habitat and model processes for the pilot")
    args = parser.parse_args()
    if args.review_count < 1:
        parser.error("--review-count must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.out.resolve()
    data = args.data_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / (".visits.lock" if args.phase == "screen" and args.search_visits else
                 f".{args.phase}.lock" if args.phase in ("audit", "screen", "natural-pairs") else ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "candidates":
            rows = list(candidates(data, args.index, 429))
            atomic_json(root / "candidates.json", rows)
            print(f"{len(rows)} geometry proposals in {root / 'candidates.json'}", flush=True)
            return
        if args.phase in ("pilot", "survey", "audit", "screen", "natural-pairs") and args.cases is None:
            parser.error(f"{args.phase} requires --cases")
        existing_panel = any((root / name).exists() for name in
                             ("locked_cases.json", "natural_cases.json", "prompt_gate.json", "cases"))
        if args.phase == "failure-pairs" and existing_panel and not (root / "design.json").exists():
            parser.error("failure-pairs requires a separate --out directory")
        manifest = args.survey_root / "locked_cases.json" if args.phase == "failure-pairs" else (args.cases or root / "candidates.json")
        cases = json.loads(manifest.read_text())
        if len({case["case_id"] for case in cases}) != len(cases) or not cases:
            raise ValueError("Cases must have nonempty, unique IDs")
        weights = args.checkpoint.resolve()
        contract = dict(checkpoint=str(weights), weights_sha256=sha256(weights / "model.safetensors"),
                        navigation_sha256=sha256(weights / "navigation.json"),
                        config_sha256=sha256(args.config),
                        dataset_sha256=sha256(data / "datasets/r2r/train/train.json.gz"),
                        index_sha256=sha256(args.index), seed=429, habitat_seed=42, renderer="mesa")
        lock_contract = root / "contract.json"
        if lock_contract.exists() and json.loads(lock_contract.read_text()) != contract:
            raise ValueError("Evaluation contract changed")
        if not lock_contract.exists():
            atomic_json(lock_contract, contract)
        gate_path = root / "prompt_gate.json"
        gate_report = json.loads(gate_path.read_text()) if gate_path.exists() else None
        if args.phase == "pilot":
            if gate_report is None or not gate_report["passed"] or gate_report["contract"] != contract:
                raise ValueError("The engineering prompt gate has not passed for this evaluation contract")
            routes = {(case["scene"], case["trajectory_id"]) for case in cases}
            if len(routes) != len(cases) or routes.intersection(map(tuple, gate_report["engineering_routes"])):
                raise ValueError("Pilot routes must be unique and independent of engineering cases")
        source = [str(ROOT / "src"), str(ROOT / "third_party")]
        if os.environ.get("PYTHONPATH"):
            source.append(os.environ["PYTHONPATH"])
        os.environ.update(PYTHONPATH=os.pathsep.join(source), LIBGL_ALWAYS_SOFTWARE="1",
                          __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json")
        os.environ.setdefault("LP_NUM_THREADS", "1" if args.phase == "pilot" and args.workers > 1 else "2")
        os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
        os.environ.setdefault("MAGNUM_LOG", "quiet")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        if args.phase == "failure-pairs":
            from qwen_vl.eval.idea1_failure import prepare_failure_panel
            cases = prepare_failure_panel(args.survey_root.resolve(), root, data, contract)
            audit_failure_baselines(args, data, root)
            if not cases:
                atomic_json(root / "summary.json", dict(n=0))
                return
            evaluate_pilot(args, data, weights, cases, root, gate_report)
            return
        if args.phase == "screen":
            from qwen_vl.eval.idea1_screen import screen_routes
            if json.loads((root / "locked_cases.json").read_text()) != cases:
                raise ValueError("Screening routes differ from the baseline survey")
            screen_routes(args, cases, data, root, habitat_env, add_other_gates)
            return
        if args.phase == "survey":
            if len({(c["scene"], c["trajectory_id"]) for c in cases}) != len(cases):
                raise ValueError("The natural baseline survey requires independent routes")
            (root / "survey").mkdir(exist_ok=True)
        if args.phase in ("pilot", "survey", "audit", "natural-pairs"):
            evaluate_pilot(args, data, weights, cases, root, gate_report)
            return
        with habitat_env(data, args.config, cases) as (env, selected):
            if args.phase == "review":
                excluded = set(map(tuple, gate_report["engineering_routes"])) if gate_report else set()
                prepare_review(env, selected, cases, root, excluded, args.review_count)
                return
            model = ModelProcess(args.model_python, weights, args.base_model.resolve())
            try:
                print(run_gate(env, selected, cases, model, root, contract), flush=True)
            finally:
                model.close()


if __name__ == "__main__":
    main()
