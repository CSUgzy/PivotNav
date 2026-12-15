import gzip
import json
import threading
import warnings
from types import SimpleNamespace

import pytest
import torch

from qwen_vl.data.sft_actions import replay_geometry
from qwen_vl.data.sft_index import build_index
from qwen_vl.eval.habitat_r2r import sha256
from qwen_vl.memory.contract import MIN_DRIFT_FLOOR, canonical_sha256
from qwen_vl.training import trainer
from qwen_vl.training.resume import import_state


def test_scaled_floor_and_clip_warning_boundary(monkeypatch):
    samples = {"2": [[8.0] * 68], "6": [[1e-8] * 4]}
    monkeypatch.setattr(trainer, "collect_norms", lambda *a: samples)
    calibration = trainer.calibrate(None, None, None, [], "hash", 128, {}, 16, 0.5)
    assert calibration["floors"] == {"2": 4.0, "6": MIN_DRIFT_FLOOR}
    assert calibration["raw_p05"]["2"] == 8.0


def test_drift_summary_excludes_empty_buckets():
    dist = trainer.summarize_norms({"2": [[1, 2, 2, 2]], "6": [[1, 1, 2, 2]]}, {"2": 2, "6": 2})
    with pytest.warns(RuntimeWarning, match="layer 6") as caught:
        report = trainer.drift_alerts(dist, "post.json")
    assert len(caught) == 1
    assert report["maximum"] == report["alerts"][0]
    assert report["maximum"]["clipped"] == 0.5
    assert dist["2"]["steps_64_onward"]["clipped"] is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert trainer.drift_alerts({"2": dist["2"]}, "post.json")["alerts"] == []


def test_resume_inherits_the_saved_scale_including_legacy_calibration():
    assert trainer.resolve_floor_scale(None, None) == 0.5
    assert trainer.resolve_floor_scale(None, {"quantile": 0.05}) == 1.0
    assert trainer.resolve_floor_scale(None, {"floor_scale": 0.1}) == 0.1
    assert trainer.resolve_floor_scale(1., {"quantile": 0.05}) == 1.
    with pytest.raises(ValueError, match="frozen calibration"):
        trainer.resolve_floor_scale(0.5, {"quantile": 0.05})


@pytest.mark.parametrize(("sizes", "limit", "expected"), [
    ((50, 40), 32, (16, 16)), ((11, 20), 5, (3, 2)),
    ((1, 10), 6, (1, 5)), ((10, 0), 32, (10, 0))])
def test_balanced_probe(sizes, limit, expected):
    episodes = [SimpleNamespace(dataset=ds, uid=f"{ds}:{i}")
                for ds, count in zip(("r2r", "rxr"), sizes) for i in range(count)]
    panel = trainer.balanced_dev(episodes, limit)
    assert [sum(ep.dataset == ds for ep in panel) for ds in ("r2r", "rxr")] == list(expected)
    assert panel == trainer.balanced_dev(panel, limit)


def test_metrics_single_forward_per_episode(monkeypatch):
    calls = []
    def forward(model, sequence, *args, **kwargs):
        calls.append(sequence)
        return sequence.scores
    monkeypatch.setattr(trainer, "supervised_forward", forward)
    seq = SimpleNamespace(scores=torch.tensor([[0., 1.], [0., 1.]]),
                          targets=torch.tensor([0, 1]), groups=[SimpleNamespace(target_count=1)] * 2)
    episodes = [SimpleNamespace(dataset="r2r", actions=[0, 1]), SimpleNamespace(dataset="rxr", actions=[1, 0])]
    metric, tokens = trainer.accuracy(torch.nn.Identity(), [(ep, seq) for ep in episodes], "dense")
    assert len(calls) == 2 and len(tokens) == 4
    assert metric["per_action"]["STOP"] == dict(count=2, correct=1, accuracy=0.5)
    assert metric["by_dataset"]["rxr"]["per_action"]["STOP"]["correct"] == 1
    assert metric["by_dataset"]["r2r"]["per_action"]["STOP"]["correct"] == 0


def test_retry_import_from_complete_snapshot(tmp_path):
    origin, out = tmp_path / "source", tmp_path / "out"
    checkpoint = origin / "snapshots/step_000500/checkpoint"
    checkpoint.mkdir(parents=True)
    out.mkdir()
    run = {"version": 2, "args": {}}
    (origin / "run.json").write_text(json.dumps(run))
    (origin / "calibration.json").write_text("{}")
    for name in ("model.safetensors", "navigation.json", "calibration.json"):
        (checkpoint / name).touch()
    (checkpoint / "sft_run.json").write_text(json.dumps(run | dict(step=500, shared_text_weights=True)))
    source = checkpoint.parent / "training.pt"
    state = dict(version=2, run_sha256=canonical_sha256(run), step=500, journal_bytes=4)
    torch.save(state, source)
    journal = origin / "training_metrics.jsonl"
    journal.write_bytes(b"A")
    with pytest.raises(ValueError, match="shorter"):
        import_state(source, origin, out, run, 501)
    with pytest.raises(ValueError, match="configuration"):
        import_state(source, origin, out, dict(version=1), 501)
    with pytest.raises(ValueError, match="step"):
        import_state(source, origin, out, run, 499)
    assert not list(out.iterdir())
    journal.write_bytes(b"A\nB\nfuture\n")
    import_state(source, origin, out, run, 501)
    assert json.loads((out / "run.json").read_text()) == run
    assert (out / "training_metrics.jsonl").read_bytes() == b"A\nB\n"
    assert json.loads((out / "resume_import.json").read_text())["published_step"] == 500
    assert not (out / "snapshots").exists()
    assert torch.load(out / "training.pt", weights_only=True) == state


def test_prefix_encoding_stays_on_main_thread_and_preserves_index(tmp_path):
    name = "configs/vln_r2r.yaml"
    (tmp_path / name).parent.mkdir()
    (tmp_path / name).touch()
    base = tmp_path / "datasets/r2r/train"
    base.mkdir(parents=True)
    annotations = [dict(episode_id=i, scene_id="scene", instruction={"instruction_text": text})
                   for i, text in enumerate(["forward", "stop", "bad"])]
    for file, data in [("train", {"episodes": annotations}), ("train_gt", {str(i): {"actions": [0]} for i in range(3)})]:
        with gzip.open(base / (file + ".json.gz"), "wt") as fh:
            json.dump(data, fh)
    class Serializer:
        template_hash = "template"
        action_ids = [[1], [2], [3], [4]]
        separator = [10]
        config = {"runtime": {"max_logical_context_tokens": 200000},
                  "observations": {"max_prefix_tokens": 500, "max_step_group_tokens": 330}}
        def encode_observation(self, _):
            return {"input_ids": torch.ones(314)}
        def encode_prefix(self, text):
            assert threading.current_thread() is threading.main_thread()
            if text == "bad":
                raise ValueError("bad prefix")
            return {"input_ids": torch.ones(4)}
    def build(workers):
        return build_index(tmp_path, ["r2r"], 1, 0, Serializer(), tmp_path / "configs",
                           audit_samples=0, workers=workers)
    contract = dict(replay_geometry("r2r"), annotation_sha256=sha256(base / "train.json.gz"),
                    gt_sha256=sha256(base / "train_gt.json.gz"), habitat_config_sha256=sha256(tmp_path / name))
    for i in range(2):
        directory = tmp_path / "trajectory_data/R2R-CE-640x480-hfov79/train" / str(i)
        directory.mkdir(parents=True)
        (directory / "step_0000_STOP.png").touch()
        (directory / "replay.json").write_text(json.dumps(contract | dict(episode_id=str(i), frames=1)))
    one = build(1)
    assert one == build(16) and len(one["episodes"]) == 2
    assert len(one["anomalies"]) == 1 and one["anomalies"][0]["reason"] == "bad prefix"


def test_resume_repairs_unpublished_snapshot_and_reproduces_weights(tmp_path, monkeypatch):
    """Exercise the optimizer, scheduler, sampler, RNG and journal without loading the 4B model."""
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.get_rng_state)
    monkeypatch.setattr(torch.cuda, "set_rng_state", torch.set_rng_state)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(trainer, "gradient_groups", lambda model: {"weight": [model.weight]})
    monkeypatch.setattr(trainer, "adapter_state", lambda model: model.state_dict())
    monkeypatch.setattr(trainer, "restore_adapters", lambda model, state: model.load_state_dict(state))
    monkeypatch.setattr(trainer, "supervised_forward", lambda model, seq, *args, **kw: model(seq.x))
    monkeypatch.setattr(trainer, "action_losses", lambda preds, seq: preds.square())

    clean, interrupted, fork = [tmp_path / directory for directory in ("clean", "interrupted", "fork")]
    run = {"version": 2}
    for directory in (clean, interrupted):
        directory.mkdir()
        (directory / "run.json").write_text(json.dumps(run))
        (directory / "calibration.json").write_text("{}")
    episodes = [SimpleNamespace(uid=str(k), x=torch.tensor([[float(k + 1)]]), groups=[0])
                for k in range(3)]
    def execute(directory, resume, snapshot, limit):
        torch.manual_seed(123)
        model = torch.nn.Linear(1, 1, bias=False)
        args = SimpleNamespace(out=directory, lr=0.01, weight_decay=0.01, warmup=0.05, updates=5,
                               stop_after=limit, profile=False, attention="sparse", drift_batch=1,
                               deterministic=True, save_every=2, export_every=2, eval_every=0, resume=resume)
        sampler = trainer.EpisodeSampler(episodes, 42, 2)
        trainer.train(model, model, list(model.parameters()), sampler, run, args,
                      lambda ep: ep, snapshot, lambda step: None)
        return model.weight.detach()
    def publish(step, path):
        # Use the real filenames and metadata consumed by forked resume.
        directory = path.parent / "snapshots" / f"step_{step:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "training.pt").hardlink_to(path)
        checkpoint = directory / "checkpoint"
        checkpoint.mkdir()
        for name in ("model.safetensors", "navigation.json", "calibration.json"):
            (checkpoint / name).touch()
        (checkpoint / "sft_run.json").write_text(json.dumps(run | dict(step=step, shared_text_weights=True)))
    expected = execute(clean, False, publish, 5)
    def crash(*_):
        raise RuntimeError("simulated interrupted export")
    with pytest.raises(RuntimeError, match="interrupted export"):
        execute(interrupted, False, crash, 2)
    actual = execute(interrupted, True, publish, 5)
    torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    origin = interrupted / "snapshots/step_000002/training.pt"
    fork.mkdir()
    import_state(origin, interrupted, fork, run, 5)
    forked = execute(fork, True, publish, 5)
    torch.testing.assert_close(expected, forked, rtol=0, atol=0)
    assert not (fork / "snapshots/step_000002").exists()
    assert (fork / "snapshots/step_000004").exists()
    def trace(directory):
        rows = [json.loads(line) for line in (directory / "training_metrics.jsonl").read_text().splitlines()]
        return [[row[k] for k in ("step", "lr", "loss", "gradient_norm", "episodes", "sampler")] for row in rows]
    assert trace(clean) == trace(interrupted) == trace(fork)


def test_stop_warning_requires_three_matching_nonempty_panels(tmp_path):
    def report(hits, total):
        def metric(correct, count):
            return {"per_action": {"STOP": {"correct": correct, "count": count}}}
        return {"episodes": ["a", "b"], "by_dataset": {"r2r": metric(hits, total), "rxr": metric(1, 2)}}
    current = report(0, 4)
    path200 = tmp_path / "dev_step_000200.json"
    path400 = tmp_path / "dev_step_000400.json"
    path200.write_text(json.dumps(current))
    assert trainer.persistent_zero_stop(tmp_path, current) == []
    path400.write_text(json.dumps(current))
    assert trainer.persistent_zero_stop(tmp_path, current) == ["r2r"]
    for earlier in (report(1, 4), report(0, 0), current | {"episodes": ["other"]}):
        path200.write_text(json.dumps(earlier))
        assert trainer.persistent_zero_stop(tmp_path, current) == []
