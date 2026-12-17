import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from qwen_vl.data.dagger_index import DaggerEpisode, build_dagger_index, load_dagger_index
from qwen_vl.data.sft_index import Episode, context_contract, load_index, open_frame
from qwen_vl.eval.habitat_r2r import sha256


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def sources(tmp_path):
    serializer = SimpleNamespace(
        template_hash="template", action_ids=[[4, 5, 3], [6, 7, 3], [6, 8, 3], [9, 3]], separator=[10],
        config=dict(observations=dict(max_prefix_tokens=20, max_step_group_tokens=400),
                    runtime=dict(max_logical_context_tokens=1000)),
        encode_prefix=lambda _: dict(input_ids=torch.arange(8)[None]),
    )
    episodes = [Episode("r2r", "train", str(i), "train/scene", "Walk.", f"demo/{i}",
                        ("0000.png", "0001.png"), (1, 0), 128) for i in range(3)]
    episodes.append(Episode("r2r", "train", "3", "dev/scene", "Turn.", "demo/3",
                            ("0000.png", "0001.png"), (2, 0), 128))
    parent = tmp_path / "s1.json"
    write(parent, dict(version=2, context=context_contract(serializer, 50), episodes=list(map(asdict, episodes)),
                       split=dict(train=[ep.uid for ep in episodes[:3]], dev=[episodes[-1].uid]), anomalies=[]))
    collection = tmp_path / "collection"
    write(collection / "contract.json", dict(inference="exact", index_sha256=sha256(parent),
                                              ids={"r2r": ["0", "1"]}, max_steps=2, weights_sha256="weights",
                                              calibration_sha256="calibration", navigation_sha256="navigation"))
    for i in (0, 1):
        directory = collection / "r2r" / str(i)
        directory.mkdir(parents=True)
        digests = []
        for step in range(2):
            frame = directory / f"{step:04d}.png"
            Image.new("RGB", (640, 480), (i, step, 0)).save(frame)
            digests.append(sha256(frame))
        # STOP in the online labels is valid before termination. A final
        # movement label remains valid when policy stopped prematurely.
        rows = [dict(step=step, proposed_action=a, expert_action=b, executed_action=a,
                     intervention="policy", takeover_id=None)
                for step, (a, b) in enumerate(zip((2, i), (0, 3), strict=True))]
        write(directory / "episode.json", dict(dataset="r2r", episode_id=str(i), instruction="Walk.",
                                              scene_id="/simulator/scene", source_scene="train/scene", actions=rows, frame_sha256=digests,
                                              termination="executed_stop" if i == 0 else "step_cap"))
    return parent, collection, tmp_path / "mix", serializer


def test_freeze_and_read_mixed_index(sources, tmp_path):
    parent, collection, out, serializer = sources
    _, originals = load_index(parent)
    assert originals["r2r:train:0"].expert_actions == (1, 0)
    build_dagger_index(parent, collection, 2, 12, out, serializer)
    manifest, episodes = load_dagger_index(out, expected_parent=parent)
    build_dagger_index(parent, collection, 2, 12, out, serializer)
    count = {key: sum(isinstance(episodes[uid], DaggerEpisode) == key for uid in manifest["split"]["train"])
             for key in (True, False)}
    assert count == {True: 2, False: 1}
    executed, capped = (episodes[f"dagger/r2r/train/{i}"] for i in (0, 1))
    assert executed.source_uid == originals["r2r:train:0"].uid
    assert episodes[executed.source_uid].actions == (1, 0)
    assert executed.actions == (2, 0) and capped.actions == (2, 1)
    assert executed.expert_actions == capped.expert_actions == (0, 3)
    assert open_frame(tmp_path / "unrelated", capped, 1).getpixel((0, 0)) == (1, 1, 0)
    frame = collection / capped.frame_dir / capped.frames[1]
    Image.new("RGB", (640, 480)).save(frame)
    with pytest.raises(ValueError, match="digest changed"):
        open_frame(tmp_path, capped, 1)


@pytest.mark.parametrize("defect,match", [
    ("held_out", "non-training"),
    ("duplicate", "duplicate"),
    ("invalid_action", "Invalid DAgger"),
    ("stop_then_move", "continues after STOP"),
    ("wrong_step", "not contiguous"),
    ("missing_frame", "frame count"),
    ("escaped_frame", "approved root"),
    ("bad_source", "instruction/scene"),
])
def test_reject_unusable_collections(sources, tmp_path, defect, match):
    parent, collection, out, serializer = sources
    directory = collection / "r2r/0"
    report = directory / "episode.json"
    row = json.loads(report.read_text())
    contract_path = collection / "contract.json"
    contract = json.loads(contract_path.read_text())
    if defect in ("held_out", "duplicate"):
        contract["ids"]["r2r"].append("3" if defect == "held_out" else "0")
        write(contract_path, contract)
    elif defect in ("missing_frame", "escaped_frame"):
        frame = directory / "0000.png"
        if defect == "escaped_frame":
            external = tmp_path / "external.png"
            frame.rename(external)
            frame.symlink_to(external)
        else:
            frame.unlink()
    else:
        if defect == "invalid_action":
            row["actions"][0]["expert_action"] = False
        elif defect == "stop_then_move":
            row["actions"][0]["executed_action"] = 0
        elif defect == "wrong_step":
            row["actions"][0]["step"] = 1
        else:
            row["instruction"] = "Different."
        write(report, row)
    with pytest.raises(ValueError, match=match):
        build_dagger_index(parent, collection, 2, 12, out, serializer)
    assert not out.exists()


def test_resume_detects_changed_index_rows_and_episode(sources):
    parent, collection, out, serializer = sources
    build_dagger_index(parent, collection, 2, 12, out, serializer)
    episode = collection / "r2r/0/episode.json"
    original = episode.read_bytes()
    episode.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="episode digest changed"):
        load_dagger_index(out)
    episode.write_bytes(original)
    rows = out / "episodes.jsonl"
    rows.write_bytes(rows.read_bytes() + b" ")
    with pytest.raises(ValueError, match="provenance digest"):
        load_dagger_index(out)


def test_complementary_mix_reuses_exact_source_and_derives_stop(sources):
    parent, collection, out, serializer = sources
    contract_path = collection / "contract.json"
    contract = json.loads(contract_path.read_text())
    write(contract_path, contract | {"takeover_mode": "paper"})
    findings = {}
    for uid in ("0", "1"):
        path = collection / "r2r" / uid / "episode.json"
        raw = json.loads(path.read_text())
        raw["actions"][0]["proposed_action"] = 0
        keep = uid == "0"
        raw["raw_rollout_metrics"] = {"keep": keep}
        write(path, raw)
        findings[f"r2r:train:{uid}"] = dict(keep=keep, stop_step=0 if keep else None,
                                           raw_episode_sha256=sha256(path))
    corrections = out.parent / "corrections.json"
    write(corrections, dict(status="go", collection_sha256=sha256(contract_path), episodes=findings))
    build_dagger_index(parent, collection, None, 429, out, serializer, corrections=corrections)
    index, episodes = load_dagger_index(out)
    assert index["dagger"]["mix_policy"] == "complementary_by_source_uid"
    assert set(index["split"]["train"]) == {"dagger/r2r/train/0", "r2r:train:1"}
    corrected = episodes["dagger/r2r/train/0"]
    assert corrected.actions == corrected.expert_actions == corrected.proposed_actions == (0,)
    assert corrected.frames == ("0000.png",)
    path = collection / "r2r/0/episode.json"
    assert len(json.loads(path.read_text())["actions"]) == 2
    assert sha256(path) == findings["r2r:train:0"]["raw_episode_sha256"]
