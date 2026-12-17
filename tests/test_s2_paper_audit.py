import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_s2_paper as audit


def row(step, *, proposed=0, autonomous=False, distance=.5, progress=.95, rescue=False, loop=False):
    return dict(step=step, proposed_action=proposed, autonomous_proposal=autonomous,
                executed_action=0, force_expert=not autonomous, dtg_m=distance,
                reference_progress=progress, position=[0., 0., 0.],
                expert_audit=dict(final_waypoint_active=True, terminal_geometry_verified=rescue,
                                  loop_ambiguous=loop, route_match_reliable=True,
                                  matched_arc_m=6., previous_arc_m=5.8))


def test_first_learner_stop_can_be_proposed_under_expert_control():
    rows = [row(0, proposed=1), row(1), row(2, autonomous=True)]
    assert audit.stop_candidates(rows) == dict(A=1, B=1, C=1, C_autonomous_only=2)
    assert audit.stop_observations(rows) == dict(
        expert_control_near_goal_steps=2, expert_control_near_goal_stop_proposals=1,
        autonomous_near_goal_steps=1, autonomous_near_goal_stop_proposals=1,
        final_waypoint_steps=3, final_waypoint_expert_steps=2)


def test_strict_c_geometry_and_distance_boundaries():
    rows = [row(0, distance=3.), row(1, progress=.79, distance=.351, rescue=True),
            row(2, progress=.79, distance=.35, rescue=True, loop=True),
            row(3, progress=.79, distance=.35, rescue=True),
            row(4, progress=.8, distance=2.999, autonomous=True)]
    assert audit.stop_candidates(rows) == dict(A=1, B=4, C=3, C_autonomous_only=4)


@pytest.mark.parametrize("dataset", ("r2r", "rxr"))
def test_non_learner_stop_does_not_key_on_control_state(dataset):
    reference = [[-1., 0., 0.], [0., 0., 0.], [.5, 0., 0.]]
    assert audit.independent_stop_risks(row(0), reference, reference[-1], dataset) == []
    expert_only = row(0, proposed=1)
    assert audit.independent_stop_risks(expert_only, reference, reference[-1], dataset) == ["non_learner_stop"]


def test_rxr_geometric_risk_checks_survive_learner_stop_change():
    reference = [[0., 0., 0.], [0., 0., 4.], [0., 0., 8.], [0., 2., 0.]]
    learner = row(0, loop=True, progress=.79)
    learner["expert_audit"]["matched_arc_m"] = 9.
    assert set(audit.independent_stop_risks(learner, reference, reference[-1], "rxr")) == {
        "unfinished_reference_tail", "goal_floor_differs", "loop_ambiguous", "dense_projection_jump",
        "terminal_geometry_unverified",
    }


def test_distribution_gate_applies_to_each_dataset_and_includes_boundaries():
    def group(retention, disagreement):
        return dict(retention=retention, disagreements=dict(retained_rollouts=disagreement))

    overall = group(.45, .30)
    assert audit.distribution_checks(dict(overall=overall, r2r=group(.20, .45), rxr=group(.70, .15))) == {
        "r2r_retention": True, "r2r_retained_disagreement": True,
        "rxr_retention": True, "rxr_retained_disagreement": True,
    }
    assert audit.distribution_checks(dict(overall=overall, r2r=group(.19, .45), rxr=group(.70, .46))) == {
        "r2r_retention": False, "r2r_retained_disagreement": True,
        "rxr_retention": True, "rxr_retained_disagreement": False,
    }


def test_partial_retention_uses_completed_rollouts():
    valid_unretained = dict(raw_steps=10, keep=False, waypoint_jumps=[], stop_observations={},
                            raw_disagreements=2, proposed_disagreements=3, rxr_progress_guard_triggered=False)
    outcome = audit.summary([valid_unretained, dict(raw_steps=0, keep=False)], 10)
    assert outcome["completion"] == .5
    assert outcome["retention"] == 0.
    assert outcome["disagreements"]["all_rollouts"] == .2


def test_retention_diagnostics_are_independent():
    raw = dict(pl_gt=.84, pl_rollout=.85, gt_length_m=12., executed_length_m=11.)
    assert audit.retention_diagnostics([row(0)], raw) == dict(
        forced_expert_ever=True, gt_has_natural_detour=True, rollout_pl_below_085=False,
        rollout_pl_below_093=True, excess_vs_gt_m=-1.)
    result = audit.retention_diagnostics([row(0, autonomous=True)], raw | dict(pl_gt=.85, pl_rollout=.93))
    assert result == dict(forced_expert_ever=False, gt_has_natural_detour=False, rollout_pl_below_085=False,
                          rollout_pl_below_093=False, excess_vs_gt_m=-1.)
