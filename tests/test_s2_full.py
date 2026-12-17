import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_s2_full as full


def row(eid, scene="a"):
    return dict(dataset="rxr", episode_id=str(eid), scene=scene, steps=25)


def test_reuse_pilot_and_replace_in_frozen_stratum_order():
    kept, rejected = row(1), row(2)
    first, second, spare, other = row(3), row(4), row(5), row(6, scene="b")
    pool = dict(target_by_dataset={"rxr": 4}, strata=[
        dict(dataset="rxr", scene="a", step_bucket=full.stage0.BUCKETS[0], full_target=3,
             ordered_candidates=[rejected, first, second, spare]),
        dict(dataset="rxr", scene="b", step_bucket=full.stage0.BUCKETS[0], full_target=1,
             ordered_candidates=[other]),
    ])
    primaries, reserves = full.cohort_plan(pool, [kept, rejected], {full.uid(kept)})
    assert primaries == [first, second, other]
    assert full.replacements([second], reserves, 1) == [spare]
    with pytest.raises(ValueError, match="budget"):
        full.replacements([spare], reserves, 0)


def test_one_replacement_keeps_128_shard_slots(tmp_path, monkeypatch):
    params = dict(expert_probability=.1, takeover_length=4, route_expert_version=4,
                  protocol="dagger-step", max_steps=500)
    pool = dict(collection_parameters=params, seed=429, checkpoint="/checkpoint", index_sha256="index")
    layout = dict(checkpoint=pool["checkpoint"], seed=429, **params)

    def fake_contract(args, checkpoint, ids, *, manifest_sha, shards):
        assert len(shards) == 128 and sum(bool(shard) for shard in shards) == 1
        full.stage0.freeze(args.out / "contract.json",
                           dict(layout, ids=ids, manifest_sha256=manifest_sha, shards=shards))

    def fake_run(argv):
        assert argv[argv.index("--num-shards") + 1] == "128"
        assert argv[argv.index("--gpus") + 1] == "0,1,2,3,4,5,6,7"
        directory = Path(argv[argv.index("--out") + 1])
        full.stage0.freeze(directory / "summary.json", dict(complete=True, scheduled_episodes=1))

    monkeypatch.setattr(full.collect, "collection_contract", fake_contract)
    monkeypatch.setattr(full, "run", fake_run)
    args = SimpleNamespace(gpus=list(map(str, range(8))), workers_per_gpu=6)
    round_dir = tmp_path / "round_001"
    assert full.collect_round(args, pool, layout, round_dir, [row(1)]) == round_dir / "collection"
    monkeypatch.setattr(full, "run", lambda argv: pytest.fail("Completed reserve round was relaunched"))
    full.collect_round(args, pool, layout, round_dir, [row(1)])


def test_assembly_reuses_pilot_frames_and_resumes_after_source_move(tmp_path):
    pilot = tmp_path / "pilot"
    supplement = tmp_path / "supplement"
    collection = tmp_path / "collection"
    selected = []
    for base, eid in ((pilot, "1"), (supplement, "2")):
        source = base / "rxr" / eid
        source.mkdir(parents=True)
        episode = source / "episode.json"
        episode.write_text(json.dumps(row(eid)))
        (source / "0000.png").write_bytes(b"frame")
        selected.append(dict(row(eid), source=str(source), episode_sha256=full.stage0.sha256(episode)))

    contract = dict(ids={"rxr": ["1", "2"]})
    full.assemble(collection, pilot, selected, contract)
    assert (pilot / "rxr/1/0000.png").samefile(collection / "rxr/1/0000.png")
    assert (collection / "rxr/2/episode.json").is_file()
    assert not (supplement / "rxr/2").exists()
    full.assemble(collection, pilot, selected, contract)


def test_panel_gate_requires_gain_and_checks_timeout_regression():
    base = dict(complete=True, episodes=200, scheduled_episodes=200, failures=0, invalid_responses=0,
                oracle_success_coverage=200, ndtw_coverage=200, ndtw=.6, sr=.5, spl=.4,
                oracle_success=.6, forced_stops=5)
    baseline = {ds: dict(base) for ds in full.DATASETS}
    candidate = {ds: dict(base, sr=.51) for ds in full.DATASETS}
    assert all(full.panel_checks(candidate, baseline).values())
    candidate["rxr"]["forced_stops"] = 6
    assert not full.panel_checks(candidate, baseline)["rxr_timeouts"]


def test_full_training_uses_the_weighted_pilot_recipe(tmp_path):
    args = SimpleNamespace(out=tmp_path, gpus=list(map(str, range(4))))
    pilot = tmp_path / "pilot"
    variant = tmp_path / "turn_weighted"
    training = variant / "training"
    checkpoint = training / "snapshots/step_000288/checkpoint"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.safetensors").touch()
    pool = dict(checkpoint="/stage1", seed=429, checkpoint_weights_sha256="digest")
    snapshot = dict(step=288, initial_weights_sha256=pool["checkpoint_weights_sha256"],
                    args=dict(s2_index=str(pilot / "index"), init_checkpoint=pool["checkpoint"],
                              supervision="expert", repeated_forward_turn_weight=0.0))
    (training / "verification.json").write_text(json.dumps(dict(step=288, strict_load=True)))
    (checkpoint / "sft_run.json").write_text(json.dumps(snapshot))
    command = full.training_command(args, pool, 0)
    assert command[command.index("--repeated-forward-turn-weight") + 1] == "0.0"
    assert full.weighted_pilot_gate(variant, pilot, pool, {}, "panel", {}, {}) == ["incomplete_exact"]
    snapshot["args"]["repeated_forward_turn_weight"] = .25
    (checkpoint / "sft_run.json").write_text(json.dumps(snapshot))
    with pytest.raises(ValueError, match="differs from the full training recipe"):
        full.weighted_pilot_gate(variant, pilot, pool, {}, "panel", {}, {})
