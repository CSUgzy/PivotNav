import os
import random
import sys
from copy import copy
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import collect_s2_dagger as collector
from collect_s2_dagger import ExpertRouteUnavailable, RouteExpert, RouteExpertV3, rollout
from qwen_vl.contracts import invalid_policy_response
from qwen_vl.eval.habitat_r2r import ModelProcess, ModelProcessError
from qwen_vl.memory.state import MemoryState
from qwen_vl.stream.cache import kv_length
from qwen_vl.stream.session import SessionState, StreamSession


def point(x, z=0):
    return np.array([x, 0., z], dtype=np.float32)


@pytest.fixture
def route(monkeypatch):
    follower = ModuleType("habitat.tasks.nav.shortest_path_follower")
    follower.ShortestPathFollower = lambda sim, **_: sim.follower
    errors = ModuleType("habitat_sim.errors")
    errors.GreedyFollowerError = type("GreedyFollowerError", (RuntimeError,), {})
    monkeypatch.setitem(sys.modules, follower.__name__, follower)
    monkeypatch.setitem(sys.modules, errors.__name__, errors)

    def make(cls=RouteExpertV3, reference=None, position=0., geodesic=None, action=1):
        reference = list(map(point, range(21))) if reference is None else reference
        sim = SimpleNamespace(geodesic_distance=geodesic or (lambda a, b: np.linalg.norm(a - b)),
                              follower=SimpleNamespace(get_next_action=lambda _: action))
        expert = cls(SimpleNamespace(sim=sim), reference, [reference[-1]])
        expert.distance_along = position
        return expert

    return make


def test_route_terminal_recovery_and_hard_distance_boundary(route):
    pos = point(18, 1.6)
    original = route(RouteExpert, position=16.4)
    assert original.action(pos, 2.5)[0] == 1
    upgraded = route(position=16.4)
    assert upgraded.action(pos, 2.5)[0] == 0
    assert upgraded.audit["source"] == "terminal_recovery"
    assert route(position=16.4).action(pos, 3.0)[0] == 1
    assert route(position=17).action(point(17), 2.99)[0] == 0
    blocked = route(position=16.4, geodesic=lambda *_: float("inf"))
    with pytest.raises(ExpertRouteUnavailable, match="terminal"):
        blocked.action(pos, 2.5)


def test_paper_waypoint_arrival_reanchors_dense_progress_after_shortcut(route):
    reference = [point(0), point(0, 14), point(2, 14), point(2), point(8)]
    dense = route(reference=reference)
    env = SimpleNamespace(sim=SimpleNamespace(follower=dense.follower))
    expert = collector.PaperRouteExpert(env, "rxr", [reference[i] for i in (0, 3, 4)],
                                        dense, ExpertRouteUnavailable)
    action, _, progress = expert.action(point(2), 6.)
    assert action == 1
    assert expert.waypoint == 2
    assert dense.distance_along == pytest.approx(30.)
    assert progress == pytest.approx(30 / 36)
    assert expert.audit["local_residual_m"] == pytest.approx(0.)
    assert expert.audit["waypoints_reached"][0]["dense_ahead_m"] == pytest.approx(30.)


def test_paper_waypoint_extra_jump_requires_close_arrival(route):
    reference = [point(0), point(2), point(2, 10), point(3, 10), point(3), point(12)]
    dense = route(reference=reference)
    env = SimpleNamespace(sim=SimpleNamespace(follower=dense.follower))
    expert = collector.PaperRouteExpert(env, "rxr", [reference[i] for i in (0, 1, 4, 5)],
                                        dense, ExpertRouteUnavailable)
    expert.action(point(2), 10.)
    assert [r["index"] for r in expert.audit["waypoints_reached"]] == [1]
    assert expert.waypoint == 2
    expert.action(point(2), 10.)
    assert [r["index"] for r in expert.audit["waypoints_reached"]] == [2]
    assert dense.distance_along >= expert.waypoint_arcs[2]


def test_paper_waypoint_rejects_another_floor(route):
    reference = [point(0), np.array([2., .8, 0.]), point(8)]
    dense = route(reference=reference, geodesic=lambda *_: .1)
    env = SimpleNamespace(sim=SimpleNamespace(follower=dense.follower))
    expert = collector.PaperRouteExpert(env, "rxr", reference, dense, ExpertRouteUnavailable)
    expert.action(point(2), 6.)
    assert not expert.audit["waypoints_reached"]
    assert expert.waypoint == 1


def test_route_downstream_reentry_needs_two_moving_observations(route):
    expert = route(position=4.0)
    observations = [point(4.0), point(4.5, 2), point(6, 2), point(8, .2)]
    for position in observations:
        expert.action(position, 8.)
    assert expert.distance_along == 4.0
    assert expert.pending is not None
    assert expert.audit["target_arc_m"] >= 9.
    expert.action(observations[-1], 8.)
    assert expert.distance_along == 4.0
    expert.action(point(8.25, .1), 8.)
    assert expert.distance_along == pytest.approx(8.25)
    assert expert.audit["relocated"]


def test_route_keeps_guiding_five_moves_outside_reentry_radius(route):
    expert = route(position=4.)
    targets = []
    expert.follower.get_next_action = lambda target: targets.append(target.copy()) or 1
    expert.action(point(4., 1.8), 10.)
    for step in range(1, 6):
        assert expert.action(point(4. + step * .25, 1.8), 10.) == (1, 4, .20)
        assert expert.audit["source"] == "lookahead"
        assert expert.pending is None
    assert expert.unmatched == 5
    np.testing.assert_array_equal(targets, [point(6)] * 6)


@pytest.mark.parametrize("unmatched", [0, 2])
def test_route_near_goal_can_follow_a_closer_lookahead(route, unmatched):
    reference = [point(x) for x in range(28)] + [point(27, 1), point(27, 2), point(26, 2)]
    expert = route(reference=reference, position=24.3)
    expert.previous_position = point(23.05, 1.6)
    expert.unmatched = unmatched
    position, dtg = point(23.3, 1.6), 2.8
    assert expert.arc[-1] - expert.distance_along > 4.
    assert not expert.terminal_recovery(position)
    target = expert.target(expert.distance_along)
    assert expert.geodesic(expert.reference[target], expert.goals[0]) < dtg
    action, cursor, progress = expert.action(position, dtg)
    assert (action, cursor, progress) == (1, 24, pytest.approx(.81))
    assert expert.audit["source"] == "lookahead"
    assert expert.audit["target_arc_m"] == 26.
    assert expert.audit["target_dtg_m"] == 2.


def test_route_rejects_ambiguous_reentry_without_a_local_match(route):
    expert = route(reference=[point(0), point(4), point(4, 1), point(0, 1), point(0, 5)])
    expert.unmatched, expert.traveled = 2, 7.
    expert.previous_position = point(2.5, .25)
    position = point(2.5, .5)
    assert len(expert.candidates(position, 0., 8., 1., 1.5)) == 2
    with pytest.raises(ExpertRouteUnavailable, match="downstream"):
        expert.action(position, 10.)
    assert expert.distance_along == 0.
    assert expert.pending is None
    assert expert.audit["source"] == "ambiguous_relocation"


def test_route_loop_and_normal_tracking(route):
    loop = [point(0), point(10), point(10, 4), point(0, 4), point(0), point(10)]
    expert = route(reference=loop, position=5.)
    assert expert.action(point(9.5), 1.0)[0] == 1
    assert expert.distance_along == 5.
    overlap = [point(0, 1.8), point(10, 1.8), point(10, 14), point(20, 14), point(20), point(10), point(0)]
    stop = route(reference=overlap)
    stop.distance_along = .82 * stop.arc[-1]
    position = point(1, 1.7)
    assert len(stop.candidates(position, .85 * stop.arc[-1], stop.arc[-1], 2., 2.)) == 1
    assert not stop.terminal_recovery(position)
    with pytest.raises(ExpertRouteUnavailable, match="terminal"):
        stop.action(position, 2.5)
    assert stop.audit["target_dtg_m"] == 10.
    normal, control = route(), route(RouteExpert)
    for x in np.arange(0, 8, .25):
        assert normal.action(point(x), 10.) == control.action(point(x), 10.)
    with pytest.raises(ExpertRouteUnavailable):
        route(action=None).action(point(0), 10.)


def test_r2r_v4_follows_episode_goal_and_stops_inside_success_radius(route):
    expert = route(collector.expert_class("r2r", 4))
    targets = []
    expert.follower.get_next_action = lambda goal: targets.append(goal) or 1
    assert expert.action(point(1), 3.)[0] == 1
    np.testing.assert_array_equal(targets, [point(20)])
    assert expert.audit["source"] == "goal_shortest_path"
    assert expert.action(point(1), 2.99)[0] == 0
    assert len(targets) == 1


def test_rxr_v4_relocates_at_the_first_reachable_pose_after_a_shortcut(route):
    reference = [point(0), point(2), point(2, 2), point(3, 2), point(3), point(4), point(8)]
    cls = collector.expert_class("rxr", 4)
    expert = route(cls, reference, position=1.9)
    expert.action(point(3, .06), 7.)
    assert expert.distance_along == 1.9
    expert.action(point(3.25, .06), 7.)
    assert expert.distance_along == pytest.approx(7.25)
    assert expert.audit["relocated"]
    assert expert.audit["target_arc_m"] >= 8.5
    expert.action(point(3.5, .06), 7.)
    assert expert.distance_along == pytest.approx(7.5)

    blocked = route(cls, reference, position=1.9,
                    geodesic=lambda a, b: float("inf") if b[0] >= 3. else np.linalg.norm(a - b))
    blocked.action(point(3, .06), 7.)
    blocked.action(point(3.25, .06), 7.)
    assert blocked.distance_along < 3.
    assert not blocked.audit["relocated"]


def test_rxr_v4_does_not_relocate_across_a_nearby_loop(route):
    reference = [point(0), point(4), point(4, 2.5), point(0, 2.5), point(0, 1), point(4, 1)]
    expert = route(collector.expert_class("rxr", 4), reference, position=1.)
    expert.action(point(2.75, .55), 2.)
    position = point(3, .55)
    corridors = expert.candidates(position, 0., expert.arc[-1], 1.5, 1.5)
    assert len(corridors) == 2 and corridors[0][1] == 15.
    action, _, _ = expert.action(position, 2.)
    assert action == 1
    assert expert.distance_along < 2.
    assert not expert.audit["relocated"]


def test_rxr_v4_terminal_follower_stop_requires_both_targets_and_safe_geometry(route):
    cls = collector.RxRRouteExpertV4
    terminal = point(8)
    goal = point(8, .05)
    position = point(7.8)
    expert = route(cls, [point(0), terminal], position=6.78, action=0)
    expert.goals = (goal,)
    action, _, progress = expert.action(position, .21)
    assert (action, expert.audit["source"]) == (0, "terminal_follower_stop")
    assert progress < .85

    expert.follower.get_next_action = lambda target: 1 if target is goal else 0
    assert expert.action(position, .21)[0] == 1
    assert expert.audit["source"] == "goal_fallback"

    expert.follower.get_next_action = lambda _: 0
    with pytest.raises(ExpertRouteUnavailable):
        expert.action(position, .36)
    expert.goals = (np.array([8., .5, 0.]),)
    with pytest.raises(ExpertRouteUnavailable):
        expert.action(position, .21)

    loop = route(cls, [point(0), point(10), point(10, 3), point(8, 3), terminal],
                 position=17., action=0)
    assert loop.terminal_goal(position, .21, len(loop.reference) - 1, True) is None


def test_event_takeover_uses_policy_only_same_turn_streaks():
    event = collector.EventTakeover("r2r", 4, 24)
    for step, teacher in enumerate((2, 2, 3, 3, 3, 3)):
        assert event.begin_step(step, 2., 1., 0.) == "none"
        flags = {"expert": step == 2}
        event.observe(step, 1, teacher, flags, .25, 2.)
    assert event.begin_step(6, 2., 1., 0.) == "turn_streak"
    assert event.active["start_step"] == 6


def test_event_takeover_blockage_and_off_route():
    blocked = collector.EventTakeover("r2r", 4, 24)
    blocked.observe(0, 1, 1, {}, .099, 2.)
    assert blocked.begin_step(1, 2., 0., .05) == "blocked_forward"

    for dataset in ("r2r", "rxr"):
        event = collector.EventTakeover(dataset, 4, 24)
        for step in range(3):
            assert event.begin_step(step, 1.6, 1., 0.) == "none"
            event.observe(step, 1, 1, {}, .10, 1.6)
        assert event.begin_step(3, 1.6, 1., 0.) == ("off_route" if dataset == "rxr" else "none")


def test_event_takeover_accumulates_forward_and_checks_post_action_rxr_residual():
    event = collector.EventTakeover("rxr", 4, 24)
    for step, action in enumerate((1, 2, 1, 2, 1, 1)):
        assert event.begin_step(step, 1.05, 0., .05) == "random"
        event.observe(step, action, action, {"expert": True}, .15 if action == 1 else 0., 1.05)
    assert event.begin_step(6, 1., 0., .05) == "none"
    assert event.blocks[0]["exit_reason"] == "recovered_forward"
    assert event.blocks[0]["length"] == 6
    assert event.blocks[0]["effective_forward_steps"] == 4
    assert (event.turn_streak, event.off_route_streak, event.blocked) == (0, 0, False)


@pytest.mark.parametrize(("stop", "expected_length", "reason"), [(False, 24, "max_steps"), (True, 1, "stop")])
def test_event_takeover_hard_cap_and_terminal_stop(stop, expected_length, reason):
    event = collector.EventTakeover("rxr", 4, 24)
    for step in range(expected_length):
        assert event.begin_step(step, .1, 0., .05) == "random"
        action = 0 if stop else 2
        event.observe(step, action, action, {"expert": True}, 0., .1)
    assert event.active is None and event.blocks[0]["exit_reason"] == reason
    assert event.blocks[0]["length"] == expected_length


def test_release_recurrence_tracks_same_trigger_and_censors_short_tails():
    blocks = [dict(trigger="blocked_forward", end_step=5, start_step=1, exit_reason="recovered_forward"),
              dict(trigger="turn_streak", end_step=9, start_step=6, exit_reason="recovered_forward"),
              dict(trigger="blocked_forward", end_step=16, start_step=12, exit_reason="recovered_forward")]
    assert collector.release_recurrence(blocks, 18) == {
        "4": {"recur": 0, "observed": 2}, "8": {"recur": 1, "observed": 2},
    }


def test_response_fork_owns_pending_scores():
    memory = object.__new__(MemoryState)
    memory.scorers = {0: SimpleNamespace(pending=[])}
    memory.resident = {}
    fork = memory.fork_response()
    fork.scorers[0].pending.append("response")
    assert memory.scorers[0].pending == []


class StubSession(StreamSession):
    def __init__(self, proposals, *, noncanonical_steps=()):
        self.cfg = {"runtime": {}}
        self.model = SimpleNamespace()
        self.serializer = SimpleNamespace(action_ids=([1, 8], [2, 8], [3, 8], [4, 8]))
        self.episode_uid = "sample"
        self.next_step = self.memory_step = 0
        self.last_result = self.last_request = None
        self.pending_proposal = None
        self.valid, self.busy, self.fast, self.report_frames = True, False, False, True
        self.positions = SimpleNamespace(logical_token_count=0, mrope_cursor=0)
        self.memory = SimpleNamespace(running={"layer": SimpleNamespace(frame_sources=np.array([1, 2]))},
                                      close_group=lambda end: None)
        self.memory.clone = lambda: copy(self.memory)
        self.memory.fork_response = lambda: copy(self.memory)
        self.cache = SimpleNamespace(layers=[])
        self.tokens = []
        self.proposals = proposals
        self.noncanonical_steps = noncanonical_steps
        self.writes = []
        self.reads = 0
        self.fail_read = False

    def _state(self):
        self.cache.tokens = self.tokens
        return super()._state()

    def _load_state(self, state):
        super()._load_state(state)
        self.tokens = getattr(self.cache, "tokens", []).copy()
        self.cache.tokens = self.tokens

    def _read_observation(self, rgb, note):
        self.reads += 1
        self.positions.logical_token_count += 3
        self.positions.mrope_cursor += 2
        if self.fail_read:
            raise ValueError("Complete step cannot fit serving context")
        self.tokens.append(int(rgb.flat[0]))

    def _decode_action(self, hidden, prefix=()):
        action = self.proposals[self.next_step]
        if action is None:
            self._write_response_token(99)
            raise ValueError("Invalid navigation response")
        cls = (1, 2, 3, 0).index(action)
        tokens = [99, 8] if self.next_step in self.noncanonical_steps else self.serializer.action_ids[cls]
        for token in tokens:
            self._write_response_token(token)
        return cls, tokens, ""

    def probe(self, episode_uid, step_id, rgb, **kwargs):
        original = self._state()
        try:
            self._load_state(SessionState(copy(original.cache), copy(original.memory), copy(original.positions),
                                          original.memory_step))
            self._read_observation(rgb, None)
            return {"greedy_action": (1, 2, 3, 0)[self._decode_action(None)[0]]}
        finally:
            self._load_state(original)

    def _write_response_token(self, token):
        self.writes.append(token)
        self.tokens.append(token)
        self.positions.logical_token_count += 1
        self.positions.mrope_cursor += 1
        # Mimic exact EOS merging the separator into the closing block.
        if token == 8:
            self.tokens.append(0)
            self.positions.logical_token_count += 1
            self.positions.mrope_cursor += 1


def test_dagger_step_matches_probe_advance_and_retries(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    proposal = [2, 0, None, 1, 2, 1, 3]
    teachers = [1, 3, 0, 2, 0, 2, 3]
    takeovers = [True, False, True, False, False, False, True]
    noncanonical = (5,)
    baseline, candidate = (StubSession(proposal, noncanonical_steps=noncanonical) for _ in range(2))
    writes_per_step = (4, 2, 3, 2, 4, 4, 2)
    for step, (proposed, expert, takeover) in enumerate(zip(proposal, teachers, takeovers, strict=True)):
        frame = np.array([step], dtype=np.uint8)
        if proposed is None:
            with pytest.raises(ValueError, match="Invalid navigation"):
                baseline.probe("sample", step, frame, include_greedy=True)
        else:
            assert baseline.probe("sample", step, frame, include_greedy=True)["greedy_action"] == proposed
        action = expert if proposed is None or takeover or expert == 0 else proposed
        ref = baseline.advance("sample", step, frame, action)
        previous_writes = len(candidate.writes)
        out = candidate.dagger_step("sample", step, frame, expert, takeover)
        assert len(candidate.writes) - previous_writes == writes_per_step[step]
        assert out["proposed_action"] == proposed
        assert out["executed_action"] == out["habitat_action_id"] == ref["habitat_action_id"]
        assert out["retained_frames"] == ref["retained_frames"]
        assert baseline.tokens == candidate.tokens and 99 not in candidate.tokens
        assert baseline.positions == candidate.positions
        assert candidate.dagger_step("sample", step, frame, expert, takeover) == out
        with pytest.raises(ValueError, match="Conflicting retry"):
            candidate.dagger_step("sample", step, frame + 1, expert, takeover)
    assert candidate.reads == len(proposal)
    assert baseline.reads == 2 * len(proposal)
    frame = np.zeros(1, dtype=np.uint8)
    candidate.fail_read = True
    tokens, tokens_count = candidate.tokens.copy(), candidate.positions.logical_token_count
    with pytest.raises(ValueError, match="serving context"):
        candidate.dagger_step("sample", len(proposal), frame, 1, False)
    assert candidate.valid and candidate.next_step == len(proposal)
    assert candidate.tokens == tokens and candidate.positions.logical_token_count == tokens_count


def test_model_process_dagger_step_copies_frame_once(monkeypatch):
    instance = object.__new__(ModelProcess)
    seen = []
    monkeypatch.setattr(instance, "frame", lambda rgb: seen.append(rgb) or {"rgb_shared": True})
    monkeypatch.setattr(instance, "call", lambda **request: request)
    rgb = object()
    result = instance.dagger_step("id", 4, rgb, 3, True)
    assert seen == [rgb]
    assert result == dict(operation="dagger_step", episode_uid="id", step_id=4, expert_action=3,
                          takeover_active=True, rgb_shared=True)


def test_two_phase_commit_matches_advance(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    proposed, executed = [2, 0, 1, 3, None], [1, 3, 1, 3, 0]
    baseline, candidate = [StubSession(proposed, noncanonical_steps=(3,)) for _ in range(2)]
    for step, (student, action) in enumerate(zip(proposed, executed)):
        frame = np.array([step], dtype=np.uint8)
        previous = candidate.tokens.copy()
        reply = candidate.dagger_propose("sample", step, frame)
        assert reply["proposed_action"] == student
        assert candidate.dagger_propose("sample", step, frame) == reply
        assert candidate.next_step == step and candidate.tokens == previous
        with pytest.raises(ValueError, match="awaiting commit"):
            candidate.advance("sample", step, frame, action)
        with pytest.raises(ValueError, match="Conflicting retry"):
            candidate.dagger_propose("sample", step, frame + 1)
        result = candidate.dagger_commit("sample", step, action)
        expected = baseline.advance("sample", step, frame, action)
        assert result["response_token_ids"] == expected["response_token_ids"]
        assert result["reused_proposal"] is (step == 2)
        assert candidate.tokens == baseline.tokens
        assert candidate.positions == baseline.positions
        assert candidate.dagger_commit("sample", step, action) == result
    assert candidate.reads == len(proposed)


def test_paper_error_accumulates_across_matches_and_waypoints():
    state = collector.PaperTakeover("rxr", gt_steps=10, waypoint_count=3)
    for waypoint, proposed in enumerate((2, 1, 2, 1, 2), start=1):
        decision = state.decide(proposed, 1, 8., .4, waypoint, False)
        assert not decision["force_expert"]
    assert state.accumulated_error == 3
    assert not state.decide(2, 1, 8., .4, 5, False)["force_expert"]
    assert state.decide(2, 1, 8., .4, 5, False)["force_expert"]
    assert state.decide(3, 1, 8., .4, 5, False)["accumulated_error"] == 0
    released = state.decide(1, 1, 8., .4, 6, False)
    assert not released["force_expert"] and not released["model_success"]


def test_paper_stop_guard_and_near_goal_override():
    state = collector.PaperTakeover("rxr", 100, 2)
    guarded = state.decide(0, 1, 2., .79, 1, False)
    assert guarded["rxr_progress_guard_triggered"] and not guarded["janus_premature_stop"]
    assert guarded["force_expert"]
    override = state.decide(0, 1, 2., .80, 2, True)
    assert override["autonomous_proposal"] and override["interventions"]["near_goal_stop"]
    assert override["executed_action"] == 1
    assert not override["model_success"]
    assert state.decide(0, 1, 3., .90, 2, True)["janus_premature_stop"]


def test_rollout_physical_cap_and_early_stop():
    class Environment:
        sim = SimpleNamespace(get_agent_state=lambda: SimpleNamespace(position=point(0)))
        task = SimpleNamespace(measurements=SimpleNamespace(measures={}))
        get_metrics = lambda self: {"success": 0}

        def reset(self):
            self.episode_over = False
            self.steps = []
            return {"rgb": np.zeros(1, dtype=np.uint8)}

        def step(self, action):
            self.steps.append(action)
            self.episode_over = len(self.steps) == 500 or action == 0
            return {"rgb": np.zeros(1, dtype=np.uint8)}

    class Policy:
        def __init__(self, proposal):
            self.proposal = proposal

        reset = lambda self, *_: None
        probe = lambda self, *_, **__: {"greedy_action": self.proposal}
        advance = lambda self, uid, step, rgb, action: {"habitat_action_id": action}

    env = Environment()
    episode = SimpleNamespace(episode_id="1", scene_id="scene",
                              instruction=SimpleNamespace(instruction_text="Walk."))
    expert = SimpleNamespace(action=lambda *_: (1, 0, 0.))
    result = rollout(env, Policy(1), episode, expert, random.Random(1), 0, 4, 500, lambda *_: None)
    assert len(result["actions"]) == 500 and result["termination"] == "step_cap"
    assert env.episode_over
    early = rollout(env, Policy(0), episode, expert, random.Random(1), 0, 4, 500, lambda *_: None)
    assert [row["executed_action"] for row in early["actions"]] == [0]
    assert early["actions"][-1]["expert_action"] == 1 and early["termination"] == "executed_stop"


@pytest.mark.parametrize("failure", ["model", "write"])
def test_collection_restarts_failed_worker_and_commits_once(tmp_path, monkeypatch, failure):
    trace = []
    original_write = Path.write_bytes
    writes = 0

    def write(path, data):
        nonlocal writes
        writes += 1
        if writes == 1 and failure == "write":
            raise OSError("Injected PNG write error")
        return original_write(path, data)

    monkeypatch.setattr(Path, "write_bytes", write)

    def scripted_rollout(env, policy, episode, expert, rng, probability, takeover_length, max_steps, save_frame, **kw):
        trace.append(("attempt", policy, rng.random()))
        save_frame(0, np.zeros((480, 640, 3), dtype=np.uint8))
        if policy == 1 and failure == "model":
            raise ModelProcessError("Disconnected")
        return {"actions": [{"step": 0}], "termination": "step_cap"}

    monkeypatch.setattr(collector, "RouteExpert", lambda *_: object())
    monkeypatch.setattr(collector, "rollout", scripted_rollout)
    episode = SimpleNamespace(episode_id="21", goals=[SimpleNamespace(position=point(0))])
    args = SimpleNamespace(route_expert_version=2, seed=429, expert_probability=0., takeover_length=4,
                           max_steps=1, protocol="dagger-step")
    get = iter([1, 2]).__next__
    result, rejection = collector.run_episode(args, "r2r", tmp_path, None, episode, [point(0)],
                                              get, lambda: trace.append(("reopen",)), False)
    assert rejection is None and result["dataset"] == "r2r"
    assert len(list(tmp_path.iterdir())) == 1
    assert len(list((tmp_path / "21").glob("*.png"))) == 1
    assert trace == [("attempt", 1, trace[0][-1]), ("reopen",), ("attempt", 2, trace[0][-1])]
    collector.verify_episode_frames(tmp_path / "21", result)


@pytest.mark.skipif(not os.environ.get("GLANCENAV_DAGGER_CHECKPOINT"), reason="opt-in exact H200 integration")
@pytest.mark.parametrize("two_phase", (False, True))
def test_real_exact_state_matches_probe_advance(two_phase):
    from qwen_vl.data.sft_index import load_index, open_frame
    from qwen_vl.runtime import load_checkpoint

    model, serializer = load_checkpoint(Path(os.environ["GLANCENAV_DAGGER_CHECKPOINT"]),
                                        ROOT / "checkpoints/Qwen3.5-4B")
    manifest, index = load_index(ROOT / "results/sft/episodes_v2.json")
    episode = index["rxr:train:58330"]
    assert episode.uid in manifest["split"]["train"]
    baseline, candidate = (StreamSession(model, serializer, report_frames=True) for _ in range(2))
    decode = candidate._decode_action
    write = candidate._write_response_token
    proposed_tokens, written = [], []

    def track_decode(*args):
        result = decode(*args)
        proposed_tokens.extend(result[1])
        return result

    def track_write(token):
        written.append(token)
        return write(token)

    candidate._decode_action = track_decode
    candidate._write_response_token = track_write
    reused = 0
    for session in (baseline, candidate):
        session.reset(episode.uid, episode.instruction)
    for step in range(9):
        frame = np.asarray(open_frame(ROOT / "data", episode, step))
        expert = (1, 2, 3, 0)[step % 4]
        takeover = step % 2 == 1
        try:
            expected = baseline.probe(episode.uid, step, frame, include_greedy=True)["greedy_action"]
        except ValueError as exc:
            if not invalid_policy_response(exc):
                raise
            expected = None
        action = expert if expected is None or takeover or (expert == 0 and expected != 0) else expected
        if two_phase and step % 3 == 0 and expected is not None:
            action = next(value for value in (1, 2, 3) if value != expected)
        elif two_phase and step % 3 == 1 and expected is not None:
            action = expected
        committed = baseline.advance(episode.uid, step, frame, action)
        proposed_tokens.clear()
        written.clear()
        if two_phase:
            proposal = candidate.dagger_propose(episode.uid, step, frame)
            assert proposal["proposed_action"] == expected
            actual = candidate.dagger_commit(episode.uid, step, action) | proposal
        else:
            actual = candidate.dagger_step(episode.uid, step, frame, expert, takeover)
        if expected == action and proposed_tokens == committed["response_token_ids"]:
            assert written == proposed_tokens
            reused += 1
        assert actual["proposed_action"] == expected and actual["habitat_action_id"] == action
        assert actual["response_token_ids"] == committed["response_token_ids"]
        assert actual["retained_frames"] == committed["retained_frames"]
        assert baseline.positions == candidate.positions
        assert kv_length(candidate.cache) == kv_length(baseline.cache)
        for primary, branch in zip(baseline.cache.layers, candidate.cache.layers, strict=True):
            for attr in ("keys", "values", "conv_states", "recurrent_states"):
                value = getattr(primary, attr, None)
                if value is not None:
                    torch.testing.assert_close(value, getattr(branch, attr), rtol=0, atol=0)
        for layer, scorer in baseline.memory.scorers.items():
            torch.testing.assert_close(candidate.memory.scorers[layer].state, scorer.state, rtol=0, atol=0)
    assert reused > 0
