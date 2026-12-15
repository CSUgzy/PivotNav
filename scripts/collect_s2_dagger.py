#!/usr/bin/env python3
"""Collect online DAgger episodes with exact streaming and route-aware expert labels."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

import evaluate
import export_3a_geometry as geometry
import stage0
from stage0_replay import habitat_env
from qwen_vl.contracts import invalid_policy_response
from qwen_vl.data.sft_actions import REPLAY_DATASETS
from qwen_vl.eval.habitat_r2r import ModelProcess, ModelProcessError, atomic_json, goal_distance, scalar_metrics


ROUTE_LOOKAHEAD_M = 1.25
ROUTE_MATCH_RADIUS_M = 1.5
RXR_RELOCATION_WINDOW_M = 15.
RXR_RELOCATION_RADIUS_M = 1.
RXR_RELOCATION_ADVANTAGE_M = .25
SCRIPT = Path(__file__).resolve()
OUTCOMES = ("episode.json", "expert_failure.json", "rejected.json")


def seeded_rank(uid, seed):
    return hashlib.sha256(f"{seed}:{uid}".encode()).digest()


def choose_ids(train_list, per_dataset, seed, *, full_train=False):
    ids = geometry.read_json(train_list)
    if full_train:
        frozen = geometry.read_json(train_list.with_name("manifest.json"))
        if stage0.sha256(stage0.INDEX) != frozen["index_sha256"]:
            raise ValueError("Full DAgger collection requires the frozen training split")
        ids = geometry.read_json(stage0.INDEX)["split"]["train"]
        if len(ids) != 28735 or len(set(ids)) != 28735:
            raise ValueError("Full DAgger split differs from Stage 1")
    elif len(ids) != 4096 or stage0.sha256(train_list) != geometry.read_json(train_list.with_name("manifest.json"))["train_list_sha256"]:
        raise ValueError("Expected the frozen 4,096 training IDs")
    result = {}
    for dataset in REPLAY_DATASETS:
        prefix = f"{dataset}:train:"
        available = [uid for uid in ids if uid.startswith(prefix)]
        result[dataset] = [uid.rsplit(":", 1)[-1] for uid in
                           sorted(available, key=lambda uid: seeded_rank(uid, seed))[:per_dataset]]
    return result


class ExpertRouteUnavailable(RuntimeError):
    pass


class RejectedEpisode(ValueError):
    pass


class RouteExpert:
    def __init__(self, env, reference, goals):
        from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
        from habitat_sim.errors import GreedyFollowerError

        self.reference = np.asarray(reference, dtype=np.float32)
        if (self.reference.ndim != 2 or self.reference.shape[1] != 3
                or not len(self.reference) or not np.isfinite(self.reference).all()):
            raise ValueError("The expert requires a nonempty ordered reference path")
        lengths = np.linalg.norm(np.diff(self.reference, axis=0), axis=1)
        self.reference = self.reference[np.r_[True, lengths > 1e-6]]
        self.segments = np.diff(self.reference, axis=0)
        self.lengths = np.linalg.norm(self.segments, axis=1)
        self.arc = np.r_[0., np.cumsum(self.lengths)]
        self.distance_along = 0.
        self.previous_position = None
        self.goals = tuple(np.asarray(goal, dtype=np.float32) for goal in goals)
        self.follower = ShortestPathFollower(env.sim, goal_radius=.35, return_one_hot=False, stop_on_error=False)
        self.follower_error = GreedyFollowerError

    def projections(self, position, start, stop):
        if not len(self.segments):
            return np.empty(0, dtype=int), np.empty(0), self.reference[:0], np.empty(0)
        first = max(0, int(np.searchsorted(self.arc, start, side="right") - 1))
        last = int(np.searchsorted(self.arc, stop, side="left"))
        arcs = self.arc[first:last]
        points, segments, lengths = self.reference[first:last], self.segments[first:last], self.lengths[first:last]
        along = arcs + ((position - points) * segments).sum(axis=1) / lengths
        along = np.clip(along, np.maximum(arcs, start), np.minimum(arcs + lengths, stop))
        projected = points + ((along - arcs) / lengths)[:, None] * segments
        distances = np.linalg.norm(position - projected, axis=1)
        return np.arange(first, last), along, projected, distances

    def local_projection(self, position, motion):
        start = self.distance_along
        stop = min(float(self.arc[-1]), start + min(1.25, 2 * motion + .15))
        _, along, _, distances = self.projections(position, start, stop)
        if not len(distances):
            return start, float(np.linalg.norm(position - self.reference[-1]))
        nearest = int(np.argmin(distances))
        return float(along[nearest]), float(distances[nearest])

    def route_projections(self, position):
        _, arcs, _, distances = self.projections(position, 0., float(self.arc[-1]))
        if not len(arcs):
            return self.arc[:1], np.array([np.linalg.norm(position - self.reference[0])])
        return arcs, distances

    def motion(self, position):
        previous, self.previous_position = self.previous_position, position.copy()
        return 0. if previous is None else float(np.linalg.norm(position - previous))

    def align(self, position):
        motion = self.motion(position)
        if motion >= 1e-4 and self.distance_along < self.arc[-1]:
            along, residual = self.local_projection(position, motion)
            if residual <= ROUTE_MATCH_RADIUS_M:
                self.distance_along = along

    def progress(self):
        cursor = int(np.searchsorted(self.arc, self.distance_along, side="right") - 1)
        return cursor, self.distance_along / max(float(self.arc[-1]), 1e-6)

    def can_stop(self, dtg, cursor, progress):
        return dtg is not None and dtg < 3.0 and (progress >= .85 or cursor == len(self.reference) - 1)

    def target(self, along):
        return min(int(np.searchsorted(self.arc, along + ROUTE_LOOKAHEAD_M)), len(self.reference) - 1)

    def movement(self, target, dtg, *, allow_goal=True):
        targets = (self.reference[target], *self.goals) if allow_goal else (self.reference[target],)
        for index, goal in enumerate(targets):
            try:
                action = self.follower.get_next_action(goal)
            except self.follower_error:
                continue
            if action in (1, 2, 3):
                return int(action), "lookahead" if index == 0 else "goal_fallback"
        raise ExpertRouteUnavailable(f"No expert movement to reference index {target}, DTG {dtg}")

    def action(self, position, dtg):
        self.align(position)
        cursor, progress = self.progress()
        if self.can_stop(dtg, cursor, progress):
            return 0, cursor, progress
        action, _ = self.movement(self.target(self.distance_along), dtg)
        return action, cursor, progress


class RouteExpertV3(RouteExpert):
    """Resolve off-route states with bounded, geodesically checked projections."""

    def __init__(self, env, reference, goals):
        super().__init__(env, reference, goals)
        self.geodesic = env.sim.geodesic_distance
        self.unmatched = 0
        self.traveled = 0.
        self.pending = None
        self.audit = {}

    def candidates(self, position, start, stop, radius, max_geodesic):
        segments, arcs, points, residuals = self.projections(position, start, stop)
        corridors = []
        previous = None
        for segment, arc, point, residual in zip(segments, arcs, points, residuals):
            if residual > radius:
                continue
            geodesic = self.geodesic(position, point)
            if not np.isfinite(geodesic) or geodesic > max_geodesic:
                continue
            candidate = (float(residual), float(arc), int(segment), int(segment))
            if previous is not None and segment == previous + 1:
                best = min(candidate, corridors[-1])
                corridors[-1] = (*best[:2], corridors[-1][2], int(segment))
            else:
                corridors.append(candidate)
            previous = segment
        return sorted(corridors)

    def terminal_recovery(self, position):
        end = float(self.arc[-1])
        if self.distance_along < .8 * end or self.distance_along >= end:
            return False
        split = .85 * end
        tail = self.candidates(position, split, end, 2., 2.)
        if len(tail) != 1 or end - tail[0][1] > 4.:
            return False
        # A continuous corridor that straddles the 85% cut is one candidate.
        # An equally close earlier, disjoint pass through it is ambiguous.
        old = self.candidates(position, 0., split, 2., 2.)
        return not any(residual < tail[0][0] + .5 and last < tail[0][2] - 1
                       for residual, _, _, last in old)

    def action(self, position, dtg):
        motion = self.motion(position)
        moved = motion >= 1e-4
        predicted, residual = self.local_projection(position, motion)
        _, _, _, distances = self.projections(position, 0., float(self.arc[-1]))
        previous = self.distance_along
        reliable = residual <= ROUTE_MATCH_RADIUS_M
        traveled = self.traveled + (motion if moved else 0.)
        self.audit = dict(local_residual_m=residual,
                          nearest_route_m=float(distances.min()) if len(distances) else residual,
                          matched_arc_m=predicted, previous_arc_m=previous, traveled_m=traveled, dtg_m=dtg,
                          target_arc_m=None, source=None, relocated=False)
        if moved and reliable:
            self.distance_along = predicted
            self.unmatched, self.traveled, self.pending = 0, 0., None
        elif moved:
            self.unmatched += 1
            self.traveled = traveled

        cursor, progress = self.progress()
        if self.can_stop(dtg, cursor, progress):
            self.audit["source"] = "stop"
            return 0, cursor, progress
        near_goal_off_route = not reliable and dtg is not None and dtg < 3.0
        if near_goal_off_route and self.terminal_recovery(position):
            self.audit["source"] = "terminal_recovery"
            return 0, cursor, progress

        along = self.distance_along
        allow_goal = True
        if self.unmatched >= 3:
            limit = min(float(self.arc[-1]), along + min(8., self.traveled + 1.5))
            candidates = self.candidates(position, along, limit, 1., 1.5)
            ambiguous = len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .5
            if not candidates or ambiguous:
                self.pending = None
                if ambiguous and not reliable:
                    self.audit["source"] = "ambiguous_relocation"
                    raise ExpertRouteUnavailable("No unambiguous downstream route for the expert")
            else:
                _, along, first, last = candidates[0]
                allow_goal = False
                if moved:
                    pending = self.pending
                    self.pending = (along, first, last)
                    if pending and along >= pending[0] and first <= pending[2] and pending[1] <= last:
                        self.distance_along = along
                        self.unmatched, self.traveled, self.pending = 0, 0., None
                        self.audit["relocated"] = True
                        cursor, progress = self.progress()
                        if self.can_stop(dtg, cursor, progress):
                            self.audit["source"] = "stop"
                            return 0, cursor, progress

        target = self.target(along)
        self.audit["target_arc_m"] = float(self.arc[target])
        if allow_goal and near_goal_off_route and progress >= .80:
            goal_distances = (float(self.geodesic(self.reference[target], goal)) for goal in self.goals)
            target_dtg = min((distance for distance in goal_distances if math.isfinite(distance)), default=None)
            self.audit["target_dtg_m"] = target_dtg
            if target_dtg is None or target_dtg > dtg:
                self.audit["source"] = "ambiguous_terminal"
                raise ExpertRouteUnavailable("Could not verify a safe terminal action")
        try:
            action, source = self.movement(target, dtg, allow_goal=allow_goal)
        except ExpertRouteUnavailable:
            self.audit["source"] = "no_movement"
            raise
        self.audit["source"] = source if allow_goal else "downstream_lookahead"
        return action, cursor, progress


class R2RGoalExpert(RouteExpert):
    """Use the goal navmesh path, with reference progress for diagnostics."""

    def __init__(self, env, reference, goals):
        super().__init__(env, reference, goals)
        self.geodesic = env.sim.geodesic_distance

    def action(self, position, dtg):
        previous = self.distance_along
        arcs, distances = self.route_projections(position)
        nearest = int(np.argmin(distances))
        nearest_arc, nearest_m = float(arcs[nearest]), float(distances[nearest])
        self.distance_along = max(previous, nearest_arc)
        cursor, progress = self.progress()
        self.audit = dict(local_residual_m=nearest_m, nearest_route_m=nearest_m, nearest_arc_m=nearest_arc,
                          matched_arc_m=self.distance_along, previous_arc_m=previous, dtg_m=dtg,
                          target_arc_m=None, source="goal_shortest_path", relocated=False)
        if dtg is not None and dtg < 3.:
            self.audit["source"] = "stop"
            return 0, cursor, progress
        goals = self.goals if len(self.goals) < 2 else sorted(self.goals, key=lambda goal: self.geodesic(position, goal))
        for goal in goals:
            try:
                action = self.follower.get_next_action(goal)
            except self.follower_error:
                continue
            if action in (1, 2, 3):
                return int(action), cursor, progress
        self.audit["source"] = "no_movement"
        raise ExpertRouteUnavailable(f"No shortest-path movement to an R2R goal, DTG {dtg}")


class RxRRouteExpertV4(RouteExpertV3):
    """Track ordered RxR geometry through reachable shortcuts and re-entry."""

    def action(self, position, dtg):
        motion = self.motion(position)
        moved = motion >= 1e-4
        previous = self.distance_along
        predicted, residual = self.local_projection(position, motion)
        arcs, distances = self.route_projections(position)
        nearest = int(np.argmin(distances))
        self.audit = dict(local_residual_m=residual, nearest_route_m=float(distances[nearest]),
                          nearest_arc_m=float(arcs[nearest]), previous_arc_m=previous, dtg_m=dtg,
                          target_arc_m=None, source=None, relocated=False)

        # A clear, reachable downstream projection can advance faster than
        # physical motion when the policy shortcuts a bend in the reference.
        limit = previous + RXR_RELOCATION_WINDOW_M
        close_forward = ((arcs > predicted) & (arcs <= limit) & (distances <= RXR_RELOCATION_RADIUS_M)
                         & (distances + RXR_RELOCATION_ADVANTAGE_M < residual))
        if moved and close_forward.any():
            # Check the entire reference for competing passes through the same
            # space, including crossings outside the forward search window.
            corridors = self.candidates(position, 0., float(self.arc[-1]), ROUTE_MATCH_RADIUS_M, 1.5)
            if corridors:
                best_distance, best_arc, *_ = corridors[0]
                ambiguous = len(corridors) > 1 and corridors[1][0] - best_distance < .5
                if (not ambiguous and predicted < best_arc <= limit and best_distance <= RXR_RELOCATION_RADIUS_M
                        and best_distance + RXR_RELOCATION_ADVANTAGE_M < residual):
                    predicted, residual = best_arc, best_distance
                    self.audit["relocated"] = True
        reliable = residual <= ROUTE_MATCH_RADIUS_M
        if moved and reliable:
            self.distance_along = predicted
        self.audit["matched_arc_m"] = self.distance_along

        cursor, progress = self.progress()
        if self.can_stop(dtg, cursor, progress):
            self.audit["source"] = "stop"
            return 0, cursor, progress
        near_goal_off_route = not reliable and dtg is not None and dtg < 3.
        if near_goal_off_route and self.terminal_recovery(position):
            self.audit["source"] = "terminal_recovery"
            return 0, cursor, progress

        target = self.target(self.distance_along)
        self.audit["target_arc_m"] = float(self.arc[target])
        if near_goal_off_route and progress >= .80:
            distances_to_goal = (float(self.geodesic(self.reference[target], goal)) for goal in self.goals)
            target_dtg = min((distance for distance in distances_to_goal if math.isfinite(distance)), default=None)
            self.audit["target_dtg_m"] = target_dtg
            if target_dtg is None or target_dtg > dtg:
                self.audit["source"] = "ambiguous_terminal"
                raise ExpertRouteUnavailable("Could not verify a safe terminal action")
        try:
            action, self.audit["source"] = self.movement(target, dtg)
        except ExpertRouteUnavailable:
            self.audit["source"] = "no_movement"
            raise
        return action, cursor, progress


def expert_class(dataset, version):
    if version == 4:
        return {"r2r": R2RGoalExpert, "rxr": RxRRouteExpertV4}[dataset]
    return {2: RouteExpert, 3: RouteExpertV3}[version]


def rollout(env, policy, episode, expert, rng, probability, takeover_length, max_steps, save_frame, *,
            protocol="probe-advance", legacy_rng=False):
    uid = str(episode.episode_id)
    env.current_episode = episode
    observation = env.reset()
    instruction = episode.instruction.instruction_text.strip()
    policy.reset(uid, instruction)
    rows, remaining, takeover_id = [], 0, 0
    for step in range(max_steps):
        rgb = observation["rgb"]
        position = env.sim.get_agent_state().position
        dtg = goal_distance(env)
        try:
            teacher, ref_index, progress = expert.action(position, dtg)
        except ExpertRouteUnavailable as exc:
            error = ExpertRouteUnavailable(f"step {step}: {exc}")
            error.audit = getattr(expert, "audit", {})
            raise error from exc
        # Consume a fixed uniform per physical step so protocols and takeover
        # probabilities share the same random value whenever both are idle.
        draw = 1. if legacy_rng and remaining else rng.random()
        if remaining == 0 and draw < probability:
            takeover_id += 1
            remaining = takeover_length
        takeover = remaining > 0
        if protocol == "dagger-step":
            receipt = policy.dagger_step(uid, step, rgb, teacher, takeover)
            proposed, executed = receipt["proposed_action"], receipt["executed_action"]
            flags, mode, policy_error = receipt["interventions"], receipt["intervention"], receipt["model_error"]
        else:
            policy_error = None
            try:
                proposed = policy.probe(uid, step, rgb, include_greedy=True)["greedy_action"]
            except ValueError as exc:
                if not invalid_policy_response(exc):
                    raise
                proposed, policy_error = None, str(exc)
            if proposed is not None and (type(proposed) is not int or proposed not in (0, 1, 2, 3)):
                raise ValueError(f"Unrecognized model action: {proposed}")
            flags = dict(invalid_policy=proposed is None, near_goal_stop=teacher == 0 and proposed != 0,
                         expert=takeover)
            executed = teacher if any(flags.values()) else proposed
            mode = next((name for name, active in flags.items() if active), "policy")
            receipt = policy.advance(uid, step, rgb, executed)
        if type(executed) is not int or executed not in (0, 1, 2, 3) or receipt["habitat_action_id"] != executed:
            raise ValueError("The streaming process committed an action different from the rollout")
        active_takeover = takeover_id if takeover else None
        if takeover:
            remaining -= 1
        save_frame(step, rgb)
        rows.append(dict(step=step, proposed_action=proposed, expert_action=teacher,
                         executed_action=executed, intervention=mode, interventions=flags,
                         takeover_id=active_takeover, model_error=policy_error, position=position.tolist(), dtg_m=dtg,
                         reference_index=ref_index, reference_progress=progress,
                         expert_audit=getattr(expert, "audit", {})))
        observation = env.step(executed)
        if env.episode_over or executed == 0:
            break
    termination = ("executed_stop" if rows[-1]["executed_action"] == 0 else
                   "step_cap" if len(rows) == max_steps else "unexpected_environment_stop")
    if termination == "unexpected_environment_stop":
        raise RejectedEpisode(f"Environment ended before STOP or the step cap for {uid}")
    return dict(episode_id=uid, scene_id=episode.scene_id, instruction=instruction, actions=rows,
                metrics=scalar_metrics(env), termination=termination, capped=termination == "step_cap")


@contextmanager
def model_load_slot(out):
    if out is None:
        yield
        return
    while True:
        for slot in range(3):
            with (out / f".load-{slot}.lock").open("a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
        time.sleep(.2)


@contextmanager
def collector_policy(args, checkpoint):
    model = None

    def get():
        nonlocal model
        if model is None:
            with model_load_slot(getattr(args, "shard_dir", None)):
                model = ModelProcess(str(args.model_python), checkpoint, evaluate.ROOT / "checkpoints/Qwen3.5-4B",
                                     shared_rgb=True, fast_inference=False)
        return model

    def reopen():
        nonlocal model
        if model is not None:
            model.close()
            model = None

    try:
        yield get, reopen
    finally:
        reopen()


def run_episode(args, dataset, dataset_out, env, episode, reference, get_policy, reopen, legacy):
    from PIL import Image

    eid = str(episode.episode_id)
    for attempt in range(3):
        expert_cls = expert_class(dataset, args.route_expert_version)
        expert = expert_cls(env, reference, [goal.position for goal in episode.goals])
        rng = random.Random(int.from_bytes(seeded_rank(f"{dataset}:train:{eid}", args.seed), "big"))
        try:
            with tempfile.TemporaryDirectory(dir=dataset_out) as staging:
                folder = Path(staging) / eid
                folder.mkdir()

                pending, frame_hashes = deque(), []
                with ThreadPoolExecutor(max_workers=2) as writer:
                    def save_frame(step, rgb):
                        if step != len(frame_hashes):
                            raise ValueError(f"Out-of-order frame {step} for {dataset} {eid}")
                        if len(pending) == 8:
                            pending.popleft().result()
                        with BytesIO() as buffer:
                            Image.fromarray(rgb).save(buffer, format="PNG", compress_level=1)
                            png = buffer.getvalue()
                        frame_hashes.append(hashlib.sha256(png).hexdigest())
                        pending.append(writer.submit((folder / f"{step:04d}.png").write_bytes, png))

                    result = rollout(env, get_policy(), episode, expert, rng, args.expert_probability,
                                     args.takeover_length, args.max_steps, save_frame,
                                     protocol=args.protocol, legacy_rng=legacy)
                    for write in pending:
                        write.result()
                if len(frame_hashes) != len(result["actions"]):
                    raise ValueError(f"Frame/action count differs for {dataset} {eid}")
                result["dataset"] = dataset
                if "scene_id" in result:
                    scene = Path(result["scene_id"])
                    if scene.is_absolute():
                        scene = scene.resolve().relative_to((stage0.DATA / "scene_datasets").resolve())
                    result["source_scene"] = scene.as_posix()
                result["frame_sha256"] = frame_hashes
                atomic_json(folder / "episode.json", result)
                folder.rename(dataset_out / eid)
            return result, None
        except (ModelProcessError, OSError) as exc:
            reopen()
            print(f"{dataset} {eid} infrastructure failure ({attempt + 1}/3): {exc}", flush=True)
            if attempt == 2:
                raise
        except (ExpertRouteUnavailable, RejectedEpisode) as exc:
            failure = dict(dataset=dataset, episode_id=eid, reason=str(exc), audit=getattr(exc, "audit", {}))
            with tempfile.TemporaryDirectory(dir=dataset_out) as staging:
                folder = Path(staging) / eid
                folder.mkdir()
                filename = "expert_failure.json" if isinstance(exc, ExpertRouteUnavailable) else "rejected.json"
                atomic_json(folder / filename, failure)
                folder.rename(dataset_out / eid)
            print(f"{dataset} {eid} rejected: {exc}", flush=True)
            return None, (filename, failure)
        except ValueError as exc:
            if "Complete step cannot fit serving context" not in str(exc):
                raise
            failure = dict(dataset=dataset, episode_id=eid, reason=str(exc), category="context_overflow")
            with tempfile.TemporaryDirectory(dir=dataset_out) as staging:
                folder = Path(staging) / eid
                folder.mkdir()
                atomic_json(folder / "rejected.json", failure)
                folder.rename(dataset_out / eid)
            return None, ("rejected.json", failure)


def collection_contract(args, checkpoint, ids, *, manifest_sha=None, shards=None):
    contract = dict(checkpoint=str(checkpoint), weights_sha256=stage0.sha256(checkpoint / "model.safetensors"),
                    inference="exact",
                    ids=ids, seed=args.seed, expert_probability=args.expert_probability,
                    takeover_length=args.takeover_length, max_steps=args.max_steps,
                    route_expert_version=args.route_expert_version, lookahead_m=ROUTE_LOOKAHEAD_M,
                    route_match_radius_m=ROUTE_MATCH_RADIUS_M)
    if args.route_expert_version == 4:
        contract.update(route_experts={"r2r": "goal_shortest_path", "rxr": "reference_path"},
                        rxr_relocation_window_m=RXR_RELOCATION_WINDOW_M,
                        rxr_relocation_radius_m=RXR_RELOCATION_RADIUS_M,
                        rxr_relocation_advantage_m=RXR_RELOCATION_ADVANTAGE_M)
    if manifest_sha is None:
        contract["train_list_sha256"] = stage0.sha256(args.train_list)
    else:
        contract.update(manifest_sha256=manifest_sha, shards=shards)
        if args.protocol == "dagger-step":
            contract["stream_session_sha256"] = stage0.sha256(evaluate.ROOT / "src/qwen_vl/stream/session.py")
    if args.full_train or manifest_sha is not None:
        contract["index_sha256"] = stage0.sha256(stage0.INDEX)
    args.out.mkdir(parents=True, exist_ok=True)
    contract_path = args.out / "contract.json"
    legacy = manifest_sha is None and contract_path.is_file() and "protocol" not in geometry.read_json(contract_path)
    if legacy and (args.protocol != "probe-advance" or args.route_expert_version != 2):
        raise ValueError("Legacy collection requires its original probe-advance protocol and v2 expert")
    if not legacy:
        contract.update(index_sha256=stage0.sha256(stage0.INDEX), protocol=args.protocol, renderer="mesa",
                        rgb_transport="shared", navigation_sha256=stage0.sha256(checkpoint / "navigation.json"),
                        calibration_sha256=stage0.sha256(checkpoint / "calibration.json"),
                        collection_source_sha256=stage0.sha256(SCRIPT))
    stage0.freeze(contract_path, contract)
    return contract


def episode_outcome(out, dataset, uid, *, verify=True):
    directory = out / dataset / uid
    if not directory.exists():
        return None
    matches = [name for name in OUTCOMES if (directory / name).is_file()]
    if not matches and directory.is_dir() and not any(directory.iterdir()):
        return None
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one committed outcome in {directory}: {matches}")
    name = matches[0]
    outcome = geometry.read_json(directory / name)
    if (outcome.get("dataset"), str(outcome.get("episode_id"))) != (dataset, uid):
        raise ValueError(f"Outcome identity differs from its path: {directory}")
    if name == "episode.json" and verify:
        verify_episode_frames(directory, outcome)
    return name, outcome


def collect_episodes(args, checkpoint, ids, *, legacy=False):
    with collector_policy(args, checkpoint) as (get_policy, reopen):
        for dataset, selected in ids.items():
            pending = []
            for uid in selected:
                outcome = episode_outcome(args.out, dataset, uid, verify=not legacy)
                if outcome is None:
                    pending.append(uid)
                else:
                    yield outcome
            if not pending:
                continue
            stem, config, *_ = REPLAY_DATASETS[dataset]
            refs = geometry.read_json(stage0.DATA / f"datasets/{dataset}/train/{stem}_gt.json.gz")
            dataset_out = args.out / dataset
            dataset_out.mkdir(exist_ok=True)
            with habitat_env(dataset, config, pending, "train") as (env, episodes, _):
                for eid, episode in episodes.items():
                    result, rejection = run_episode(args, dataset, dataset_out, env, episode,
                                                    refs[eid]["locations"], get_policy, reopen, legacy)
                    if rejection:
                        yield rejection
                        continue
                    yield "episode.json", result
                    print(f"{dataset} {eid} {len(result['actions'])} actions", flush=True)
def summarize(outcomes, scheduled):
    report = dict.fromkeys(("episodes", "actions", "proposed_expert_disagreements", "execution_overrides",
                            "executed_expert_disagreements", "successful_episodes"), 0)
    report.update(scheduled_episodes=scheduled, expert_failures=[], rejected_episodes=[])
    interventions = Counter()
    for name, episode in outcomes:
        if name == "expert_failure.json":
            report["expert_failures"].append(episode)
        elif name == "rejected.json":
            report["rejected_episodes"].append(episode)
        else:
            report["episodes"] += 1
            report["successful_episodes"] += bool(episode["metrics"].get("success"))
            report["actions"] += len(episode["actions"])
            for row in episode["actions"]:
                proposed, expert, executed = (row[f"{kind}_action"] for kind in ("proposed", "expert", "executed"))
                report["proposed_expert_disagreements"] += proposed is not None and proposed != expert
                report["execution_overrides"] += executed != proposed
                report["executed_expert_disagreements"] += executed != expert
                interventions[row["intervention"]] += 1
    report["intervention_counts"] = dict(interventions)
    return report


def collect(args, checkpoint, ids):
    contract = collection_contract(args, checkpoint, ids)
    outcomes = collect_episodes(args, checkpoint, ids, legacy="protocol" not in contract)
    report = summarize(outcomes, sum(map(len, ids.values())))
    atomic_json(args.out / "summary.json", report)
    print(json.dumps(report), flush=True)


def verify_episode_frames(directory, report):
    expected = report["frame_sha256"]
    if len(expected) != len(report["actions"]) or len(list(directory.glob("*.png"))) != len(expected):
        raise ValueError(f"Frame/action count changed in {directory}")
    for step, digest in enumerate(expected):
        if stage0.sha256(directory / f"{step:04d}.png") != digest:
            raise ValueError(f"Frame digest changed in {directory} at step {step}")


def manifest_entries(path, index=None):
    manifest = geometry.read_json(path)
    if manifest.get("version") != 1 or not isinstance(manifest.get("episodes"), list):
        raise ValueError("Expected a v1 DAgger manifest with an episodes list")
    entries = manifest["episodes"]
    ids = set()
    for row in entries:
        dataset, uid = row.get("dataset"), row.get("episode_id")
        if (dataset not in REPLAY_DATASETS or not isinstance(uid, str) or not uid.isascii() or not uid.isdecimal()
                or not isinstance(row.get("scene"), str) or not row["scene"]
                or type(row.get("steps")) is not int or row["steps"] < 1):
            raise ValueError(f"Invalid manifest entry: {row}")
        if (dataset, uid) in ids:
            raise ValueError(f"Duplicate manifest UID: {dataset}:train:{uid}")
        ids.add((dataset, uid))
    if not entries:
        raise ValueError("An empty DAgger manifest cannot be collected")
    if index is not None:
        if stage0.sha256(stage0.INDEX) != manifest.get("index_sha256"):
            raise ValueError("Manifest index differs from the Stage 1 index")
        allowed = set(index["split"]["train"])
        indexed = {(ep["dataset"], ep["episode_id"]): ep for ep in index["episodes"]
                   if (ep["dataset"], ep["episode_id"]) in ids and ep["split"] == "train"}
        for row in entries:
            dataset, uid = row["dataset"], row["episode_id"]
            entry = indexed.get((dataset, uid))
            if (f"{dataset}:train:{uid}" not in allowed or entry is None
                    or (row["scene"], row["steps"]) != (entry["scene"], len(entry["actions"]))):
                raise ValueError(f"Manifest metadata or train membership differs for {dataset}:train:{uid}")
    return entries


def group_ids(entries):
    grouped = {}
    for row in entries:
        grouped.setdefault(row["dataset"], []).append(row["episode_id"])
    return grouped


def plan_shards(entries, count, max_steps):
    if not 1 <= count <= len(entries):
        raise ValueError("Shard count must be between one and the episode count")
    scenes = defaultdict(list)
    for row in entries:
        scenes[row["dataset"], row["scene"]].append(row)
    chunk_size = min(16, math.ceil(len(entries) / count))
    chunks = [rows[i:i + chunk_size] for _, rows in sorted(scenes.items())
              for i in range(0, len(rows), chunk_size)]
    # Ensure each requested shard can receive work even in a single scene.
    while len(chunks) < count:
        largest = max(range(len(chunks)), key=lambda i: len(chunks[i]))
        chunk = chunks[largest]
        chunks[largest:largest + 1] = [chunk[:-1], chunk[-1:]]
    loads = [0] * count
    assignments = [[] for _ in loads]
    def cost(chunk):
        return sum(min(row["steps"], max_steps) for row in chunk)

    for chunk in sorted(chunks, key=cost, reverse=True):
        shard = min(range(count), key=lambda i: (loads[i], i))
        assignments[shard].extend(chunk)
        loads[shard] += cost(chunk)
    return [group_ids(rows) for rows in assignments]


@contextmanager
def collection_lock(path, *, shared=False, blocking=False):
    operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    with path.open("a+") as handle:
        fcntl.flock(handle, operation if blocking else operation | fcntl.LOCK_NB)
        yield


def read_shards(out, ids, *, verify=True):
    for dataset, selected in ids.items():
        directory = out / dataset
        if directory.exists():
            extra = {path.name for path in directory.iterdir() if path.name.isdecimal()} - set(selected)
            if extra:
                raise ValueError(f"Unexpected committed IDs in {directory}: {sorted(extra)[:10]}")
        for uid in selected:
            outcome = episode_outcome(out, dataset, uid, verify=verify)
            if outcome is None:
                raise ValueError(f"Missing committed outcome for {dataset}:train:{uid}")
            yield outcome


def merge_shards(out, contract, elapsed=None):
    ids = contract["ids"]
    report = summarize(read_shards(out, ids), sum(map(len, ids.values())))
    receipts = [out / ".shards" / f"{shard:04d}.json" for shard in range(len(contract["shards"]))]
    report.update(complete=True, wall_seconds=elapsed, shards=[geometry.read_json(path) for path in receipts
                                                               if path.is_file()])
    atomic_json(out / "summary.json", report)
    print(json.dumps(report), flush=True)
    return report


def pending_episodes(out, ids):
    for dataset, selected in ids.items():
        for uid in selected:
            if not any((out / dataset / uid / name).is_file() for name in OUTCOMES):
                yield dataset, uid


def collect_shard(out, contract, shard, model_python):
    shard_dir = out / ".shards"
    with collection_lock(shard_dir / f"{shard:04d}.lock"):
        start = time.monotonic()
        ids = contract["shards"][shard]
        args = argparse.Namespace(out=out, shard_dir=shard_dir, model_python=model_python,
                                  **{key: contract[key] for key in ("route_expert_version", "seed", "expert_probability",
                                                                  "takeover_length", "max_steps", "protocol")})
        pending = sum(1 for _ in pending_episodes(out, ids))
        result = summarize(collect_episodes(args, Path(contract["checkpoint"]), ids), sum(map(len, ids.values())))
        completed = result["episodes"] + len(result["expert_failures"]) + len(result["rejected_episodes"])
        if completed != result["scheduled_episodes"]:
            raise ValueError(f"Shard {shard} committed {completed} of {result['scheduled_episodes']} outcomes")
        receipt = shard_dir / f"{shard:04d}.json"
        if pending or not receipt.exists():
            atomic_json(receipt, dict(shard_id=shard, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                                      wall_seconds=time.monotonic() - start, newly_attempted=pending,
                                      episodes=result["episodes"], scheduled_episodes=completed,
                                      actions=result["actions"]))


def worker_environment(gpu, workers_per_gpu):
    env = evaluate.child_env(gpu, workers_per_gpu)
    env.update(__EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json",
               LIBGL_ALWAYS_SOFTWARE="1")
    return env


def dispatch(args, contract):
    contract_path = args.out / "contract.json"
    digest = stage0.sha256(contract_path)
    slots = deque(gpu for _ in range(args.workers_per_gpu) for gpu in args.gpus)
    queue = deque(i for i, ids in enumerate(contract["shards"]) if any(pending_episodes(args.out, ids)))
    running = {}
    try:
        while queue or running:
            while queue and slots:
                shard, gpu = queue.popleft(), slots.popleft()
                log = args.out / ".shards" / f"{shard:04d}.log"
                command = [str(args.habitat_python), "-u", str(SCRIPT), "--out", str(args.out),
                           "--shard-id", str(shard), "--prepared-contract", digest,
                           "--model-python", str(args.model_python)]
                with log.open("a") as handle:
                    process = subprocess.Popen(command, cwd=evaluate.ROOT,
                                               env=worker_environment(gpu, args.workers_per_gpu),
                                               stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                running[process] = gpu, shard, log
                print(f"Started shard {shard} on GPU {gpu}, log {log}", flush=True)
            time.sleep(.2)
            for process, (gpu, shard, log) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                del running[process]
                slots.append(gpu)
                if code:
                    # The worker and its model share a process group.
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    raise RuntimeError(f"Collection shard {shard} failed (exit {code}), see {log}")
    finally:
        for process in running:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for process in running:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def run_manifest(args, checkpoint):
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    shard_dir = args.out / ".shards"
    shard_dir.mkdir(exist_ok=True)
    with collection_lock(args.out / ".lock", shared=True):
        with collection_lock(shard_dir / ".contract.lock", blocking=True):
            index = geometry.read_json(stage0.INDEX)
            entries = manifest_entries(args.manifest, index)
            contract_path = args.out / "contract.json"
            frozen = geometry.read_json(contract_path).get("shards") if contract_path.is_file() else None
            if frozen is None:
                count = args.num_shards or min(len(entries), len(args.gpus) * args.workers_per_gpu)
                shards = plan_shards(entries, count, args.max_steps)
            else:
                if args.num_shards is not None and args.num_shards != len(frozen):
                    raise ValueError(f"This collection already uses {len(frozen)} shards")
                shards = frozen
            contract = collection_contract(args, checkpoint, group_ids(entries),
                                           manifest_sha=stage0.sha256(args.manifest), shards=shards)
        if args.shard_id is not None:
            os.environ.update(worker_environment(args.gpu, args.workers_per_gpu))
            collect_shard(args.out, contract, args.shard_id, args.model_python)
            return
        with collection_lock(shard_dir / ".dispatch.lock"):
            dispatch(args, contract)
    with collection_lock(args.out / ".lock"):
        merge_shards(args.out, contract, time.monotonic() - started)


def gpu_list(value):
    gpus = value.split(",")
    if len(set(gpus)) != len(gpus) or any(not gpu or gpu.strip() != gpu for gpu in gpus):
        raise argparse.ArgumentTypeError("Provide distinct comma-separated CUDA device indices or UUIDs")
    return gpus


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--decision", type=Path)
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-list", type=Path,
                        default=geometry.RESULTS / "step1_preflight/train_4096.json")
    parser.add_argument("--full-train", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--shard-id", type=int, help="zero-based shard index for a separately launched worker")
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--prepared-contract", help=argparse.SUPPRESS)
    parser.add_argument("--model-python", type=Path, default=Path(evaluate.default_python("glancenav")))
    parser.add_argument("--habitat-python", type=Path, default=Path(evaluate.default_python("glancenav-habitat")))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--gpus", type=gpu_list)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--seed", type=int, default=429)
    parser.add_argument("--per-dataset", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=48)
    parser.add_argument("--expert-probability", type=float, default=.3)
    parser.add_argument("--takeover-length", type=int, default=4)
    parser.add_argument("--route-expert-version", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument("--protocol", choices=("probe-advance", "dagger-step"), default="probe-advance")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    args.model_python = args.model_python.absolute()
    args.habitat_python = args.habitat_python.absolute()
    if args.merge_only or args.prepared_contract:
        path = args.out / "contract.json"
        with collection_lock(args.out / ".lock", shared=not args.merge_only):
            contract = geometry.read_json(path)
            if "shards" not in contract:
                parser.error("Expected a frozen sharded collection contract")
            if args.manifest and stage0.sha256(args.manifest) != contract["manifest_sha256"]:
                parser.error("Manifest differs from the frozen contract")
            if args.merge_only:
                merge_shards(args.out, contract)
            else:
                if (args.shard_id is None or not 0 <= args.shard_id < len(contract["shards"])
                        or stage0.sha256(path) != args.prepared_contract):
                    parser.error("Worker contract or shard assignment differs from the launcher")
                collect_shard(args.out, contract, args.shard_id, args.model_python)
        return
    if not (args.checkpoint or args.decision):
        parser.error("A checkpoint or decision is required")
    if (min(args.per_dataset, args.max_steps, args.takeover_length, args.workers_per_gpu) < 1
            or args.max_steps > 500 or not 0 <= args.expert_probability <= 1):
        parser.error("Expected positive counts, a step cap up to 500, and probability in [0, 1]")
    if args.num_shards is not None and args.num_shards < 1:
        parser.error("--num-shards must be positive")
    if args.shard_id is not None and (args.gpus or args.num_shards is None or not 0 <= args.shard_id < args.num_shards):
        parser.error("--shard-id requires a valid --num-shards and single --gpu")
    if args.manifest is None and (args.num_shards is not None or args.gpus or args.workers_per_gpu != 1):
        parser.error("Sharded collection requires --manifest")
    if args.manifest and args.full_train:
        parser.error("--manifest already selects the training IDs")
    checkpoint = args.checkpoint or Path(geometry.read_json(args.decision)["first_batch_checkpoint"])
    if args.manifest:
        args.gpus = args.gpus or [args.gpu]
        run_manifest(args, checkpoint.resolve())
    else:
        ids = choose_ids(args.train_list, args.per_dataset, args.seed, full_train=args.full_train)
        os.environ.update(worker_environment(args.gpu, 1))
        args.out.mkdir(parents=True, exist_ok=True)
        with collection_lock(args.out / ".lock"):
            collect(args, checkpoint.resolve(), ids)


if __name__ == "__main__":
    main()
