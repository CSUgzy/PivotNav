from pathlib import Path
import runpy

import numpy as np
import pytest

from qwen_vl.eval.idea1 import choose_trace, first_crossing
from qwen_vl.eval.idea1_diagnostics import phase_counts
from qwen_vl.eval.idea1_geometry import close_pose, crossed_gate, gate, reverse_walk
from qwen_vl.eval.idea1_pairs import cluster_interval, contrast, validate_pair


def test_witnessed_natural_trace_and_induced_admission():
    fixed = {"remaining": 415}
    for outcome in ("correct", "not_reached", "no_crossing", "wrong_gate"):
        assert choose_trace({"outcome": outcome}, fixed) == ("induced", fixed)
    natural = {"remaining": 441}
    assert choose_trace({"outcome": "wrong_gate", "trace": natural}, fixed) == ("natural", natural)


def test_crossing_and_pose_geometry():
    spec = gate([0, 0, 0], np.array([1., 0.]))
    gates = {"correct": spec, "tried": dict(spec, center=[1.5, 0, 0])}
    assert crossed_gate([0, 0, 0], [2, 0, 0], gates) == "correct"
    assert crossed_gate([2, 0, 0], [0, 0, 0], gates) is None
    assert crossed_gate([0, 0, .5], [1, 0, .5], gates) is None
    assert first_crossing([], gates) == (None, None)
    assert close_pose(dict(position=[0, 0, 0], yaw=179), dict(position=[0, 0, .5], yaw=-179))
    assert reverse_walk([1, 2, 3]) == [2] * 12 + [2, 3, 1] + [2] * 12


def test_scene_bootstrap_preserves_pairs_and_episode_weighting():
    def row(scene, steps):
        return dict(scene=scene, prior_steps=50, total_steps=50 + steps)
    items = [{"C": row("s", 5), "A": row("s", 10)}] * 2 + [{"C": row("t", 13), "A": row("t", 10)}]
    res = contrast(items, "C", "A", "steps_after_return")
    assert res["mean_difference"] == pytest.approx(-7/3)
    assert (res["wins"], res["losses"], res["ties"]) == (2, 1, 0)
    assert cluster_interval({"s": [1]}) is None
    assert res["scene_ci95"][0] < res["mean_difference"] < res["scene_ci95"][1]
    assert phase_counts([0, 7, 8, 15], 8, 7) == dict(prefix=2, outbound=1, back=1)


def test_pair_rejects_missing_or_unmatched_views():
    row = dict(case_id="r", scene="s", cohort="induced", returned_sha256="abc", prior_steps=37,
               total_steps=38, actions=[{"observation": {"rgb_sha256": "abc"}}])
    validate_pair({"C": row, "A": row}, ("C", "A"))
    with pytest.raises(ValueError, match="Incomplete"):
        validate_pair({"C": row}, ("C", "A"))
    with pytest.raises(ValueError, match="Unmatched"):
        validate_pair({"C": row, "A": dict(row, prior_steps=33)}, ("C", "A"))


def test_empirical_quantile_includes_zero_scene_with_one_of_27_draws():
    scenes = {"a": [0], "b": [1, 0, 0], "c": [1, 1, 0]}
    assert cluster_interval(scenes)[0] > 0
    assert cluster_interval(scenes, method="inverted_cdf") == pytest.approx([0, 2 / 3])


def test_frozen_snapshot_restore_probe_and_advance():
    import torch
    from qwen_vl.data.sft_index import load_index, open_frame
    from qwen_vl.runtime import load_checkpoint
    from qwen_vl.stream.session import StreamSession

    root = Path(__file__).resolve().parents[1]
    checkpoint = root / "results/sft/stage1_r2r/checkpoint"
    index = root / "results/sft/episodes_r2r_v2.json"
    if not torch.cuda.is_available() or not index.exists() or not (checkpoint / "model.safetensors").exists():
        pytest.skip("Frozen Stage 1 checkpoint, pilot frames and CUDA required")
    _, episodes = load_index(index)
    episode = episodes["r2r:train:2269"]
    frames = [open_frame(root / "data", episode, i) for i in range(11)]
    model, serializer = load_checkpoint(checkpoint, str(root / "checkpoints/Qwen3.5-4B"))
    verify = runpy.run_path(str(root / "scripts/validate_idea1.py"))["verify"]
    result = verify(StreamSession(model, serializer), episode.uid, episode.instruction, frames, episode.actions)
    assert result["first_token_logit_max_error"] == 0.


def test_failure_screen_uses_autonomous_stop_and_actual_anchor():
    from qwen_vl.eval.idea1_failure import failure_filter

    assert failure_filter(True, 2.999, 6.) == "baseline_success"
    assert failure_filter(False, 2., 6.) == "included"
    assert failure_filter(True, 3., 3.01) == "included"
    assert failure_filter(True, 4., 3.) == "anchor_within_3m"


def test_sector_uses_walk_bearing_and_wraps_at_180_degrees():
    from qwen_vl.eval.idea1_failure import bearing, sector_forbidden, within_radius

    assert bearing([0, 2, 0], [0, 3, 1]) == 90.
    with pytest.raises(ValueError):
        bearing([0, 1, 0], [0, 2, 0])
    assert sector_forbidden(-179, 179) == [1]
    assert sector_forbidden(30, 0) == [1, 2]
    assert sector_forbidden(-50, 0) == [3]
    assert sector_forbidden(90, 0) == []
    assert within_radius([.8, 0, 0], [0, 0, 0])
    assert not within_radius([.801, 0, 0], [0, 0, 0])


@pytest.mark.parametrize(("greedy", "forbidden", "expected"), [
    (0, [1, 2], 0), (1, [2], 1), (2, [2], 3), (3, [2, 3], 1),
])
def test_only_greedy_policy_can_stop_under_mask(greedy, forbidden, expected):
    from qwen_vl.eval.idea1 import masked_action

    scores = dict(STOP=-0.01, TURN_RIGHT=-1., TURN_LEFT=-2., MOVE_FORWARD=-3.)
    assert masked_action(dict(greedy_action=greedy, log_probs=scores), forbidden) == expected


def test_delayed_segment_stays_on_recorded_wrong_exit():
    from qwen_vl.eval.idea1_geometry import delayed_segment

    def movement(a, b):
        return dict(action=1, observation=dict(position=[a, 0, 0]), after=dict(position=[b, 0, 0]))
    tried = gate([0, 0, 0], np.array([1., 0.]))
    gates = dict(tried=tried, correct=dict(tried, center=[2., 0, 0]))
    walk = [movement(.7, 1.), movement(1., 1.25)]
    assert delayed_segment(walk, 0, 1, 1, gates) == [1, 1]
    for extra, reason in ((movement(1.25, .7), "recrossed"), (movement(1.25, 2.), "crossed_correct"),
                          (dict(action=0), "insufficient")):
        with pytest.raises(ValueError, match=reason):
            delayed_segment(walk + [extra], 0, 1, 2, gates)
    with pytest.raises(ValueError, match="insufficient"):
        delayed_segment(walk, 0, 1, 2, gates)
