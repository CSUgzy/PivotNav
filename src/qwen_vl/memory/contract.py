"""GlanceNav memory contract (no model/CUDA imports).

Memory mode ``episodic_window_gdn_sweep_v1`` keeps, in every full-attention
layer, the instruction prefix, the ``R`` most recent complete
observation/action groups (including the current one) and at most ``B`` older
*visual* K/V rows at their original logical positions.  Older frames compete
for the budget as whole 300-token frames (``frame300``), ranked by a fixed
birth-time priority: the S8N drift score, i.e. the Frobenius norm of the
change that the frame's observation block makes to the state of the gated
DeltaNet (GDN) layer just below each attention layer, divided by
``max(||S_before||_F, floor)``.  The GDN layers themselves still process every
token and are never evicted.

The whole memory section is stored in ``navigation.json``; the parser below
accepts exactly the released configuration and rejects anything else instead
of silently falling back to another rule.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math

MEMORY_MODE = 'episodic_window_gdn_sweep_v1'
TEXT_ATTENTION = 'glancenav_step_attention'
VISUAL_TOKENS_PER_GROUP = 300
SCORE_BLOCK_TOKENS = 64
SCORE_SEGMENTATION = 'prefix_obs_response_block64_v1'
ATTENTION_BACKEND = 'episodic_fa2_varlen_gather_fp32acc_v1'
BOUNDARY_BACKEND = 'fp32_torch_wy_block64_boundary_v1'
FRAME = 'frame300'
MIN_DRIFT_FLOOR = 1e-6

# score_id -> (selection unit, head reduction, scorer backend, statistic).
ARM_REGISTRY = {
    'S8N': (FRAME, 'full_state_frobenius', BOUNDARY_BACKEND, 'net_state_drift'),
}

# Fixed conventions recorded in every checkpoint contract.
FIXED = dict(
    priority_timing='birth_fixed',
    score_dtype='float32',
    key_normalization='native_additive_eps_1e-6',
    cosine_epsilon=1e-6,
    zero_value_threshold=1e-6,
    state_layout='value_heads_key_by_value',
    attention_backend=ATTENTION_BACKEND,
    logical_position_policy='preserve',
    candidate_policy='resident_plus_newly_eligible',
    tie_break='priority_desc_original_id_asc',
)
REQUIRED_KEYS = frozenset((
    'mode', 'recent_groups_including_current', 'episodic_budget_tokens', 'selection_unit',
    'score_id', 'head_reduction', 'scorer_backend', 'score_segmentation', 'selector_seed',
    'evict_before_new_step', 'kv_guard_tokens', *FIXED))
OPTIONAL_KEYS = frozenset(('artifacts', 'frame_selection'))
QUERY_GAMMA = 1.5
CONFIG_SECTIONS = frozenset(('model', 'observations', 'generation', 'training', 'runtime', 'memory'))
MODEL_KEYS = frozenset(('backbone', 'revision', 'output_mode'))

# Pinned Qwen3.5-4B layout (GDN layer, full-attention layer); validated
# against the real text config when the model is loaded.
QWEN35_4B_PAIRS = tuple((layer - 1, layer) for layer in range(3, 32, 4))


def canonical_sha256(value):
    """SHA-256 of canonical JSON (sorted keys, no whitespace, float repr)."""
    text = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class MemorySpec:
    """Parsed memory section; ``to_dict()`` is stored as ``navigation.json['episodic']``."""
    version: str
    recent_groups: int
    budget_tokens: int
    granularity: str                  # selection unit
    score: str                        # registry score_id
    scoring_pairs: tuple[tuple[int, int], ...]
    selector_seed: int
    per_source_cap: None
    score_backend: str
    score_segmentation: str
    attention_backend: str
    head_reduction: str
    statistic: str
    priority_timing: str
    score_dtype: str
    key_normalization: str
    cosine_epsilon: float
    zero_value_threshold: float
    state_layout: str
    logical_position_policy: str
    candidate_policy: str
    tie_break: str
    slow_head_mask: None = None
    slow_head_mask_sha256: None = None
    drift_floor: tuple[tuple[int, float], ...] | None = None
    drift_floor_sha256: str | None = None
    calibration_sha256: str | None = None

    @property
    def attention_layers(self):
        return tuple(attention for _, attention in self.scoring_pairs)

    @property
    def frame_budget(self):
        return self.budget_tokens // VISUAL_TOKENS_PER_GROUP

    def floor(self, gdn_layer):
        return dict(self.drift_floor)[gdn_layer]

    def to_dict(self):
        result = asdict(self)
        result['scoring_pairs'] = [list(pair) for pair in self.scoring_pairs]
        result['drift_floor'] = [[layer, value] for layer, value in self.drift_floor]
        return result


def scoring_pairs_from_layer_types(layer_types):
    """Each full-attention layer is scored only by the GDN layer immediately below it."""
    pairs = []
    for index, kind in enumerate(layer_types):
        if kind == 'full_attention':
            if index == 0 or layer_types[index - 1] != 'linear_attention':
                raise ValueError(f'Attention layer {index} has no preceding GDN scorer')
            pairs.append((index - 1, index))
        elif kind != 'linear_attention':
            raise ValueError(f'Unsupported layer type {kind!r}')
    if not pairs:
        raise ValueError('Episodic memory requires full-attention layers')
    return tuple(pairs)


def derived_kv_guard(config, spec):
    """Structural bound: prefix cap + R complete groups + B old visual rows."""
    obs = config['observations']
    return (obs['max_prefix_tokens'] + spec.recent_groups * obs['max_step_group_tokens']
            + spec.budget_tokens)


def drift_floor_record(floors):
    return {str(int(layer)): float(value) for layer, value in dict(floors).items()}


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _parse_floor(raw, gdn_layers):
    if not isinstance(raw, dict) or set(raw) != {str(layer) for layer in gdn_layers}:
        raise ValueError('drift_denominator_floor must name exactly the scoring GDN layers')
    floors = []
    for layer in gdn_layers:
        value = raw[str(layer)]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < MIN_DRIFT_FLOOR):
            raise ValueError(f'drift floor for layer {layer} must be finite and >= {MIN_DRIFT_FLOOR}')
        floors.append((layer, float(value)))
    return tuple(floors)


def parse_memory_spec(config, text_config=None):
    """Strict parser for the released GlanceNav memory configuration."""
    memory = config.get('memory', {})
    if 'frame_selection' in memory and memory['frame_selection'] != {'mode': 'query', 'gamma': QUERY_GAMMA}:
        raise ValueError('Unsupported checkpoint frame selection')
    if memory.get('mode') != MEMORY_MODE:
        raise ValueError(f'Unsupported memory mode {memory.get("mode")!r}; '
                         f'released checkpoints use {MEMORY_MODE!r}')
    unknown = set(memory) - REQUIRED_KEYS - OPTIONAL_KEYS
    missing = REQUIRED_KEYS - set(memory)
    if unknown or missing:
        raise ValueError(f'Memory keys: unknown {sorted(unknown)}, missing {sorted(missing)}')
    if set(config) - CONFIG_SECTIONS or set(config['model']) - MODEL_KEYS:
        raise ValueError(f'Unsupported config sections {sorted(set(config) - CONFIG_SECTIONS)} '
                         f'or model keys {sorted(set(config["model"]) - MODEL_KEYS)}')
    if config['model']['output_mode'] != 'qwen_text':
        raise ValueError('GlanceNav memory is defined for canonical text actions')
    if config['runtime']['text_attention'] != TEXT_ATTENTION:
        raise ValueError(f'GlanceNav memory requires the {TEXT_ATTENTION!r} attention')
    if memory['evict_before_new_step'] is not True:
        raise ValueError('Episodic window promotes/evicts before each new observation')
    score = memory['score_id']
    if score not in ARM_REGISTRY:
        raise ValueError(f'Unsupported score_id {score!r}; this release implements {sorted(ARM_REGISTRY)}')
    unit, reduction, backend, statistic = ARM_REGISTRY[score]
    declared = (memory['selection_unit'], memory['head_reduction'], memory['scorer_backend'])
    if declared != (unit, reduction, backend):
        raise ValueError(f'{score} must declare unit/reduction/backend {(unit, reduction, backend)}, '
                         f'got {declared}')
    if memory['score_segmentation'] != SCORE_SEGMENTATION:
        raise ValueError(f'{score} score_segmentation must be {SCORE_SEGMENTATION!r}')
    for key, expected in FIXED.items():
        value = memory[key]
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f'{key}={value!r} differs from the fixed convention {expected!r}')
    recent = _integer(memory['recent_groups_including_current'], 'recent groups', 1)
    budget = _integer(memory['episodic_budget_tokens'], 'episodic budget', 1)
    if budget % VISUAL_TOKENS_PER_GROUP:
        raise ValueError('frame300 budget must be a whole number of 300-row frames')
    seed = _integer(memory['selector_seed'], 'selector seed', 0)
    pairs = QWEN35_4B_PAIRS
    if text_config is not None:
        pairs = scoring_pairs_from_layer_types(list(text_config.layer_types))
    gdn_layers = tuple(gdn for gdn, _ in pairs)
    artifacts = memory.get('artifacts') or {}
    if not isinstance(artifacts, dict):
        raise ValueError('artifacts must be a mapping')
    allowed = {'drift_denominator_floor', 'drift_denominator_floor_sha256', 'calibration_sha256'}
    if not {'drift_denominator_floor', 'drift_denominator_floor_sha256'} <= set(artifacts):
        raise ValueError(f'{score} requires embedded frozen drift floors and their SHA-256')
    floor = _parse_floor(artifacts['drift_denominator_floor'], gdn_layers)
    floor_sha = artifacts['drift_denominator_floor_sha256']
    if canonical_sha256(drift_floor_record(floor)) != floor_sha:
        raise ValueError('drift_denominator_floor SHA-256 mismatch')
    if set(artifacts) - allowed:
        raise ValueError(f'{score} does not consume artifacts {sorted(set(artifacts) - allowed)}')
    calibration = artifacts.get('calibration_sha256')
    if calibration is not None and (not isinstance(calibration, str) or len(calibration) != 64):
        raise ValueError('calibration_sha256 must be a SHA-256 hex digest')
    spec = MemorySpec(
        version=MEMORY_MODE, recent_groups=recent, budget_tokens=budget, granularity=unit,
        score=score, scoring_pairs=pairs, selector_seed=seed, per_source_cap=None,
        score_backend=backend, score_segmentation=SCORE_SEGMENTATION,
        head_reduction=reduction, statistic=statistic,
        drift_floor=floor, drift_floor_sha256=floor_sha, calibration_sha256=calibration,
        **FIXED)
    guard = derived_kv_guard(config, spec)
    if memory['kv_guard_tokens'] != guard:
        raise ValueError(f'kv_guard_tokens must equal the derived structural guard {guard}')
    return spec
