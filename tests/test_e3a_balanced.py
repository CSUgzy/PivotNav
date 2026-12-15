import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_e3a_balanced import weight_update, window
from report_e3a_balanced import classify, paired
from diagnose_step1_geometry import fpr_at_recall, rgb_dependence
from qwen_vl.training.adapters import LoRALinear
from qwen_vl.training.geometry import GeometryGradients, GeometryTask


def test_weight_bounds():
    assert weight_update(1, 1e-300, pilot=True)["weight"] == 5
    assert weight_update(5, 1e30)["weight"] == .1
    assert weight_update(1, .1, pilot=True)["weight"] == pytest.approx(2/2.13)
    assert weight_update(.8, .15)["weight"] == .8
    assert weight_update(1, .25)["weight"] == 1
    assert weight_update(.8, .1)["weight"] == pytest.approx(1.6)
    for x in (0, float("inf"), float("nan"), -1):
        with pytest.raises(ValueError):
            weight_update(1, x)
    rows = [dict(step=i, geometry_gradient_ratio=dict(aux_over_action=i)) for i in range(1, 51)]
    assert window(rows, 6, 10) == 8
    assert window(rows, 21, 50) == 35.5
    with pytest.raises(ValueError):
        window(rows[:-1], 21, 50)


@pytest.fixture
def sample(tmp_path):
    n = 24
    valid = np.ones((n, 3), dtype=bool)
    blocked = np.zeros((n, 2, 3), dtype=bool)
    blocked[0] = True
    a = np.arange(n) % 4
    path = tmp_path / "labels.npz"
    np.savez(path, actions=a, waypoint_xz_m=np.ones((n, 3, 2)), waypoint_valid=valid,
             ref_position_error_m=np.zeros(n), bearing_valid=valid, travel_valid=~np.zeros_like(blocked),
             blocked=blocked, waypoint_sin_cos=np.zeros((n, 3, 2)), dtg_normalized=np.ones(n),
             reference_progress=np.zeros(n), travel_m=np.zeros_like(blocked, dtype=float),
             dtg_valid=valid[:, 0], progress_valid=np.zeros(n, dtype=bool))
    meta = dict(labels_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                episodes=[dict(uid="ep", partition="train", start=0, end=n)])
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    return tmp_path, SimpleNamespace(uid="ep", actions=a)


@pytest.mark.parametrize("recipe,cap,beta,coefficient", [("original", 10., 1., 1.), ("balanced", 4., .1, .25)])
def test_geometry(sample, recipe, cap, beta, coefficient):
    path, ep = sample
    task = GeometryTask(path, ["ep"], 8, 18, recipe)
    assert task.blocked_weight == [cap] * 3
    hidden = torch.randn(24, 8)
    pred = task.predict(hidden)
    aux, raw = task.loss(ep, hidden)
    assert raw["progress"] == 0
    for name, sl in task.slices.items():
        mask = task.valid[:, sl]
        x, y = pred[:, sl], task.targets[:, sl]
        if name == "blocked":
            expected = F.binary_cross_entropy_with_logits(x, y, pos_weight=torch.full((3,), cap))
        elif mask.any():
            expected = F.smooth_l1_loss(x[mask], y[mask], beta=beta)
        else:
            continue
        torch.testing.assert_close(raw[name], expected)
    torch.testing.assert_close(aux, (sum(raw.values()) + (coefficient - 1) * raw["blocked"]) / 6)


def test_local_gradient_equivalence(sample):
    path, ep = sample
    task = GeometryTask(path, [ep.uid], 8, 18, "balanced")
    proj = LoRALinear(nn.Linear(8, 8), 3, 6)
    decoder = SimpleNamespace(linear_attn=SimpleNamespace(out_proj=proj),
                              post_attention_layernorm=nn.LayerNorm(8), mlp=nn.Linear(8, 8))
    obj = SimpleNamespace
    model = obj(backbone=obj(model=obj(language_model=obj(layers={18: decoder}))))
    seq = obj(groups=[obj(response_start=i+1) for i in range(0, 48, 2)])
    x = torch.randn(1, 48, 8)
    monitor = GeometryGradients(proj.b, task.slices)
    with monitor.capture(model, 18, seq):
        residual = x + proj(x)
        y = residual + decoder.mlp(decoder.post_attention_layernorm(residual))
    hidden = y[0, ::2]
    aux, raw = task.loss(ep, hidden)
    monitor.add_local(task, ep, hidden, .3)
    reference = torch.autograd.grad(aux * .3, proj.b, retain_graph=True)[0]
    torch.testing.assert_close(monitor.buffer.sum(0), reference)
    assert monitor.buffer.dtype == torch.float32 and proj.b.grad is None
    for (key, term), buffer in zip(task.weighted(raw).items(), monitor.buffer):
        torch.testing.assert_close(buffer, torch.autograd.grad(term * .3 / 6, proj.b, retain_graph=True)[0])
    loss = y.square().mean() + .3 * aux
    expected = torch.autograd.grad(loss, proj.b, retain_graph=True)[0]
    loss.backward()
    measurement = monitor.measure(proj.b.grad)
    torch.testing.assert_close(expected, proj.b.grad)
    assert sum(x["share"] for x in measurement["components"].values()) == pytest.approx(1.)
    assert measurement["components"]["progress"]["action_cosine"] is None


def test_diagnostic_directions():
    def scores(dtg, wp, ap):
        return dict(dtg_mae_m=dict(mean=dtg), waypoints_error_m={"16": dict(mean=wp)},
                    blocked=[dict(average_precision=ap)] * 3)
    data = dict(geometry=scores(3, 1, .5), shortcut=scores(5, 2, .2), shuffled=scores(4, 3, .1))
    result = rgb_dependence(data)
    assert result["dtg"]["fraction_lost"] == .5
    assert result["waypoint16"]["fraction_lost"] == 2.
    assert result["blocked_ap"]["fraction_lost"] == pytest.approx(4/3)
    assert fpr_at_recall(np.array([1., 2., 2., 0.]), np.array([True, False, True, False]), .5) == .5


def test_paired_metrics():
    def row(win, scene):
        return dict(metrics=dict(success=win, spl=win), failed=False, forced_stop=not win, actions=[], scene_id=scene)
    before = {"a": row(0, "x"), "b": row(0, "y")}
    after = {"a": row(1, "x"), "b": row(1, "y")}
    result = paired(before, after)
    assert result["metric_deltas"]["sr"]["ci95"] == [1., 1.]
    assert result["without_best"] == 1 and result["recovered_timeouts"] == 2
    old = dict(average_sr=.4225, rxr=dict(sr=.365, ndtw=.483023))
    new = dict(average_sr=.4425, rxr=dict(sr=.38, ndtw=.484, forced_stops=44), r2r=dict(sr=.505))
    assert classify(new, old, result["scene_net_wins"])["grade"] == "强正向"
    new["rxr"]["ndtw"] = .483
    assert classify(new, old, result["scene_net_wins"])["grade"] == "无明显收益"


def _four_ranks(rank, rendezvous):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4)
    try:
        parameter = nn.Parameter(torch.zeros(3, 4))
        gradients = GeometryGradients(parameter, ("a", "b"))
        gradients.buffer[0].fill_((rank + 1) / 8)
        gradients.buffer[1].fill_(2 / 8)
        info = gradients.measure(torch.full_like(parameter, 3.25), parallel=True)
        assert info["aux_over_action"] == pytest.approx(2.25)
        assert info["components"]["b"]["share"] == pytest.approx(1 / 2.25)
    finally:
        dist.destroy_process_group()


def test_four_rank_sum(tmp_path):
    torch.multiprocessing.spawn(_four_ranks, args=((tmp_path / "group").as_uri(),), nprocs=4)


@pytest.mark.parametrize("observed,restart", [(.2, False), (.05, True)])
def test_calibration_continuation(tmp_path, monkeypatch, observed, restart):
    import run_e3a_balanced as runner
    from qwen_vl.training.geometry import COMPONENT_STEPS

    def simulate(args, directory, weight, stop, order, source=None):
        directory.mkdir(parents=True)
        if stop == 512:
            assert (source is None) == restart
            assert weight == pytest.approx(4. if restart else 1.)
            (directory / "run.json").write_text(json.dumps(dict(geometry=dict(component_steps=COMPONENT_STEPS))))
        ratio = {10: .2 / 2.13, 50: observed, 512: .2}[stop]
        return [dict(step=i, geometry_gradient_ratio=dict(aux_over_action=ratio,
                     **({"components": {}} if i in COMPONENT_STEPS else {}))) for i in range(1, stop+1)]

    monkeypatch.setattr(runner, "train_phase", simulate)
    runner.experiment(SimpleNamespace(out=tmp_path), [])
    report = json.loads((tmp_path / "calibration/calibration.json").read_text())
    assert report["restart"] == restart and report["calibrated"]
