"""Checks that need neither a GPU nor Habitat: ``python -m pytest tests`` in the model environment."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import pytest
import yaml

from qwen_vl.eval.metrics import summarize
from qwen_vl.memory import contract

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'configs' / 'eval'
CHECKSUMS = json.loads((CONFIGS / 'checksums.json').read_text())


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluate = load_script('evaluate')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.mark.parametrize('name', ['vln_r2r.yaml', 'vln_rxr.yaml'])
def test_habitat_configs_are_the_evaluated_ones(name):
    assert sha256(CONFIGS / name) == CHECKSUMS['habitat_configs'][name]


def test_rxrce_agent_config_changes_only_the_agent_footprint():
    base = yaml.safe_load((CONFIGS / 'vln_rxr.yaml').read_text())
    agent = yaml.safe_load((CONFIGS / 'vln_rxr_rxrce_agent.yaml').read_text())
    main = agent['habitat']['simulator']['agents']['main_agent']
    assert (main.pop('height'), main.pop('radius')) == (0.88, 0.18)
    assert agent == base


def test_rxrce_agent_episode_list():
    ids = json.loads((CONFIGS / 'rxr_rxrce_agent_episodes.json').read_text())
    assert len(ids) == len(set(ids)) == 99
    assert all(isinstance(i, str) and i.isdigit() for i in ids)


def test_checksums_cover_every_scene_file():
    scenes = {Path(p).parent.name for p in CHECKSUMS['scenes']}
    assert len(scenes) == 11
    for scene in scenes:
        for suffix in ('glb', 'navmesh'):
            assert f'scene_datasets/mp3d/{scene}/{scene}.{suffix}' in CHECKSUMS['scenes']
    assert all(len(v) == 64 for group in ('annotations', 'scenes') for v in CHECKSUMS[group].values())


@pytest.mark.parametrize('count,shards', [(1, 1), (7, 3), (1839, 16), (99, 200)])
def test_contiguous_shards_cover_the_order(count, shards):
    ids = [str(i) for i in range(count)]
    parts = evaluate.contiguous_shards(ids, shards)
    assert [i for part in parts for i in part] == ids
    assert all(parts) and len(parts) <= shards


def test_rxr_groups_split_the_agent_episodes():
    fix = json.loads((CONFIGS / 'rxr_rxrce_agent_episodes.json').read_text())
    ids = ['1', fix[0], '2', fix[1]]
    groups = evaluate.plan_groups('rxr', ids, rxrce_fix=True)
    assert [(g[0], g[1], g[2]) for g in groups] == [
        ('rxr', 'vln_rxr.yaml', ['1', '2']),
        ('rxr_rxrce_agent', 'vln_rxr_rxrce_agent.yaml', [fix[0], fix[1]])]
    assert evaluate.plan_groups('rxr', ids, rxrce_fix=False) == [('rxr', 'vln_rxr.yaml', ids)]
    assert evaluate.plan_groups('r2r', ids, rxrce_fix=True) == [('r2r', 'vln_r2r.yaml', ids)]


def test_failed_episodes_stay_in_the_denominator():
    ok = dict(failed=False, metrics=dict(success=1.0, spl=0.5, distance_to_goal=1.0, oracle_success=1.0))
    failed = dict(failed=True, failure_reason='Required simulator metrics unavailable',
                  metrics=dict(distance_to_goal=math.inf))
    summary = summarize([ok, failed])
    assert summary['episodes'] == 2 and summary['failures'] == 1
    assert summary['sr'] == 0.5 and summary['spl'] == 0.25
    assert summary['navigation_error'] == 1.0 and summary['navigation_error_undefined'] == 1


def released_config(**memory_overrides):
    """A configuration with the released memory section (synthetic drift floors)."""
    floors = {str(gdn): 0.001 * (i + 1) for i, (gdn, _) in enumerate(contract.QWEN35_4B_PAIRS)}
    memory = dict(
        mode=contract.MEMORY_MODE, recent_groups_including_current=4, episodic_budget_tokens=1200,
        selection_unit='frame300', score_id='S8N', head_reduction='full_state_frobenius',
        scorer_backend=contract.BOUNDARY_BACKEND, score_segmentation=contract.SCORE_SEGMENTATION,
        selector_seed=429, evict_before_new_step=True, kv_guard_tokens=2048 + 4 * 384 + 1200,
        artifacts=dict(drift_denominator_floor=floors,
                       drift_denominator_floor_sha256=contract.canonical_sha256(floors)),
        **contract.FIXED)
    memory.update(memory_overrides)
    return dict(model=dict(backbone='Qwen/Qwen3.5-4B', revision='0' * 40, output_mode='qwen_text'),
                observations=dict(max_prefix_tokens=2048, max_step_group_tokens=384),
                runtime=dict(text_attention=contract.TEXT_ATTENTION), memory=memory)


def test_memory_contract_parses_the_released_configuration():
    spec = contract.parse_memory_spec(released_config())
    assert spec.attention_layers == (3, 7, 11, 15, 19, 23, 27, 31)
    assert (spec.recent_groups, spec.frame_budget, spec.statistic) == (4, 4, 'net_state_drift')
    assert spec.floor(2) == 0.001
    assert json.loads(json.dumps(spec.to_dict())) == spec.to_dict()


@pytest.mark.parametrize('overrides', [
    dict(mode='window8'), dict(score_id='S0'), dict(kv_guard_tokens=4000),
    dict(episodic_budget_tokens=1000, kv_guard_tokens=2048 + 4 * 384 + 1000)])
def test_memory_contract_rejects_other_configurations(overrides):
    with pytest.raises(ValueError):
        contract.parse_memory_spec(released_config(**overrides))


def test_memory_contract_rejects_altered_drift_floors():
    config = released_config()
    config['memory']['artifacts']['drift_denominator_floor']['2'] = 0.5
    with pytest.raises(ValueError, match='SHA-256'):
        contract.parse_memory_spec(config)


def test_frame_bank_keeps_the_top_frames_in_original_order():
    np = pytest.importorskip('numpy')
    state = pytest.importorskip('qwen_vl.memory.state')
    rng = np.random.default_rng(0)
    priorities = rng.integers(0, 6, 40).astype(np.float64)       # many ties
    bank = state.RunningTopFrames(4)
    for source, priority in enumerate(priorities):
        start = 100 + 400 * source
        ids = bank.admit(np.arange(start, start + 300), priority, source)
        best = sorted(range(source + 1), key=lambda s: (-priorities[s], s))[:4]
        expected = np.concatenate([np.arange(100 + 400 * s, 400 + 400 * s) for s in sorted(best)])
        assert np.array_equal(ids, expected)
