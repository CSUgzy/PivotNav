import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import collect_s2_dagger as collect
from qwen_vl.eval.habitat_r2r import atomic_json


def test_parallel_collection_resumes_and_checks_frame_digests(tmp_path, monkeypatch):
    out = tmp_path / "out"
    entries = [dict(dataset=dataset, episode_id=str(i), scene=f"{dataset}/scene{i // 4}", steps=i + 1)
               for dataset in ("r2r", "rxr") for i in range(4)]
    index = tmp_path / "index.json"
    atomic_json(index, dict(split=dict(train=[f"{e['dataset']}:train:{e['episode_id']}" for e in entries]),
                            episodes=[dict(e, split="train", actions=[1] * e["steps"]) for e in entries]))
    monkeypatch.setattr(collect.stage0, "INDEX", index)
    manifest = tmp_path / "manifest.json"
    atomic_json(manifest, dict(version=1, index_sha256=collect.stage0.sha256(index), episodes=entries))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for name in ("model.safetensors", "navigation.json", "calibration.json"):
        (checkpoint / name).write_text("test")
    worker = tmp_path / "worker.py"
    worker.write_text(f"""import os
import sys
import time
from pathlib import Path

sys.path.insert(0, {str(ROOT / "scripts")!r})
import collect_s2_dagger as collect
from PIL import Image

def fake_episodes(args, checkpoint, ids):
    shard = sys.argv[sys.argv.index("--shard-id") + 1]
    rendezvous = args.out / ".shards"
    (rendezvous / f"{{shard}}.started").write_text(os.environ["CUDA_VISIBLE_DEVICES"])
    deadline = time.monotonic() + 15
    while len(list(rendezvous.glob("*.started"))) != 4:
        if time.monotonic() > deadline:
            raise RuntimeError("Workers did not run concurrently")
        time.sleep(.05)
    for dataset, selected in ids.items():
        for uid in selected:
            outcome = collect.episode_outcome(args.out, dataset, uid)
            if outcome is None:
                destination = args.out / dataset / uid
                stage = rendezvous / (dataset + uid)
                stage.mkdir()
                frame = stage / "0000.png"
                Image.new("RGB", (2, 2)).save(frame)
                row = dict(dataset=dataset, episode_id=uid, metrics={{"success": 0}},
                           actions=[dict(step=0, proposed_action=1, expert_action=2,
                                         executed_action=1, intervention="policy")],
                           frame_sha256=[collect.stage0.sha256(frame)])
                collect.atomic_json(stage / "episode.json", row)
                destination.parent.mkdir(exist_ok=True)
                stage.rename(destination)
                outcome = "episode.json", row
                if shard == "0" and os.environ.get("GLANCENAV_TEST_ABORT") == "1":
                    os._exit(41)
            yield outcome

collect.collect_episodes = fake_episodes
collect.main()
""")
    monkeypatch.setattr(collect, "SCRIPT", worker)
    argv = ["--out", str(out), "--manifest", str(manifest), "--checkpoint", str(checkpoint),
            "--gpus", "fake0,fake1", "--workers-per-gpu", "2", "--habitat-python", sys.executable]
    monkeypatch.setenv("GLANCENAV_TEST_ABORT", "1")
    with pytest.raises(RuntimeError, match="shard 0 failed"):
        collect.main(argv)
    committed = {path: path.stat().st_mtime_ns for path in out.rglob("episode.json")}
    assert committed and len(committed) < len(entries)
    assert not (out / "summary.json").exists()

    shard_ids = json.loads((out / "contract.json").read_text())["shards"]
    pending = [out / dataset / uid for ids in shard_ids for dataset, uid in collect.pending_episodes(out, ids)]
    assert pending
    for folder in pending:
        folder.mkdir(parents=True, exist_ok=True)
    observed = sorted(path.read_text() for path in (out / ".shards").glob("*.started"))
    assert observed == ["fake0", "fake0", "fake1", "fake1"]

    monkeypatch.delenv("GLANCENAV_TEST_ABORT")
    argv[argv.index("fake0,fake1")] = "fake2"
    argv[argv.index("--workers-per-gpu") + 1] = "1"
    collect.main(argv)
    assert all(path.stat().st_mtime_ns == stamp for path, stamp in committed.items())
    assert json.loads((out / "contract.json").read_text())["shards"] == shard_ids
    assert (out / ".shards/0.started").read_text() == "fake2"
    report = json.loads((out / "summary.json").read_text())
    assert report["complete"] and report["episodes"] == report["actions"] == len(entries)
    assert len(list(out.rglob("episode.json"))) == len(entries)

    collect.main(["--out", str(out), "--merge-only", "--manifest", str(manifest)])
    next(out.rglob("0000.png")).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Frame digest changed"):
        collect.main(["--out", str(out), "--merge-only"])
