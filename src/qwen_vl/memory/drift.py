"""S8N frame priority: GDN state drift caused by one observation (score-only side pass).

For the GDN layer ``l-1`` below each full-attention layer ``l``, a helper
copy of the gated delta rule is run in FP32 on that layer's *input* hidden
states, using the layer's own modules (input RMSNorm, in_proj_qkv/b/a, causal
conv + SiLU, sigmoid beta, softplus decay, L2 key normalization).  For value
head h and token i, with key-by-value state S:

    S_decay = exp(g_i) * S_prev
    delta_i = beta_i * (v_i - S_decay^T k_i)
    S_next  = S_decay + k_i delta_i^T

Each segment (the prefix, every observation block, every complete response)
is split into blocks of at most 64 tokens from its own start and solved in
the exact block (WY) form with carried state.  For an observation block the
scan records ``||S_after - S_before||_F`` and ``||S_before||_F``; the frame
priority is their ratio with a per-layer floor on the denominator.

The pass runs under ``torch.no_grad`` and never alters the native forward:
the decoder layer itself still runs unchanged on the same hidden states.
"""
import torch
import torch.nn.functional as F
from qwen_vl.memory.contract import SCORE_BLOCK_TOKENS

L2_EPS = 1e-6
# Boundary statistics per tracked observation segment (full-layer Frobenius).
BOUNDARY_FIELDS = ('net_drift', 'transported_write', 'before_norm', 'decay_part_norm',
                   'decay_write_cross', 'after_norm')


def _gdn(decoder_layer):
    mixer = getattr(decoder_layer, 'linear_attn', None)
    if mixer is None or decoder_layer.layer_type != 'linear_attention':
        raise ValueError('Drift scores come only from native GDN layers')
    return mixer


def empty_conv_tail(decoder_layer, device, dtype=torch.bfloat16):
    mixer = _gdn(decoder_layer)
    return torch.zeros(mixer.conv_kernel_size - 1, mixer.conv_dim, device=device, dtype=dtype)


@torch.no_grad()
def prepare_gdn_inputs(decoder_layer, hidden, conv_tail):
    """Native GDN k/v/g/beta for ``hidden`` [T, width] given the previous conv inputs.

    Returns FP32 L2-normalized keys [T, Hk, Dk], FP32 values [T, Hv, Dv],
    FP32 log decay g [T, Hv], FP32 beta [T, Hv] and the new conv tail.
    """
    mixer = _gdn(decoder_layer)
    if hidden.ndim != 2:
        raise ValueError('Expected [tokens, width] hidden state')
    normed = decoder_layer.input_layernorm(hidden[None])[0]
    mixed = mixer.in_proj_qkv(normed)                              # [T, conv_dim]
    b = mixer.in_proj_b(normed)
    a = mixer.in_proj_a(normed)
    window = torch.cat((conv_tail.to(mixed.dtype), mixed), 0)        # causal left context
    conv = F.conv1d(window.t()[None], mixer.conv1d.weight, mixer.conv1d.bias,
                    groups=mixer.conv_dim)[0].t()                    # [T, conv_dim]
    conv = F.silu(conv)
    new_tail = window[-(mixer.conv_kernel_size - 1):].clone()
    _, key, value = torch.split(conv, [mixer.key_dim, mixer.key_dim, mixer.value_dim], dim=-1)
    key = key.reshape(-1, mixer.num_k_heads, mixer.head_k_dim).float()
    key = key * torch.rsqrt((key * key).sum(-1, keepdim=True) + L2_EPS)
    value = value.reshape(-1, mixer.num_v_heads, mixer.head_v_dim).float()
    beta = b.sigmoid().float()
    g = -mixer.A_log.float().exp() * F.softplus(a.float() + mixer.dt_bias)
    return key, value, g.float(), beta, new_tail


def internal_blocks(segments, block=SCORE_BLOCK_TOKENS):
    """Split each (start, end) segment into blocks of <= ``block`` from its own start."""
    result = []
    for start, end in segments:
        if end <= start:
            raise ValueError('Empty score segment')
        result.extend((s, min(s + block, end)) for s in range(start, end, block))
    return result


def _tile(key, value, g, beta, blocks, value_per_key):
    """Padded block tensors for the WY solve."""
    device, block_len = key.device, SCORE_BLOCK_TOKENS
    count = len(blocks)
    index = torch.full((count, block_len), -1, dtype=torch.long)
    cursor = 0
    for row, (start, end) in enumerate(blocks):
        if start != cursor or not 0 < end - start <= block_len:
            raise ValueError('Internal blocks must tile the super-block')
        index[row, :end - start] = torch.arange(start, end)
        cursor = end
    if cursor != key.shape[0]:
        raise ValueError('Internal blocks must cover every token')
    index = index.to(device, non_blocking=True)
    valid = index.ge(0)
    flat = index.clamp(min=0)
    mask = valid[..., None].to(key.dtype)
    kb = (key[flat].repeat_interleave(value_per_key, dim=2) * mask[..., None])   # [n, L, Hv, Dk]
    vb = value[flat] * mask[..., None]                                          # [n, L, Hv, Dv]
    gb = g[flat] * mask                                                          # [n, L, Hv]
    bb = beta[flat] * mask
    kb, vb = kb.transpose(1, 2), vb.transpose(1, 2)                              # [n, Hv, L, D]
    c = gb.cumsum(1).transpose(1, 2)                                             # [n, Hv, L]
    bb = bb.transpose(1, 2)
    lower = torch.ones(block_len, block_len, dtype=torch.bool, device=device).tril(-1)
    exponent = torch.where(lower, c[..., :, None] - c[..., None, :], torch.zeros((), device=device))
    decay_pairs = torch.where(lower, exponent.exp(), torch.zeros((), device=device))
    return count, valid, kb, vb, bb, c, decay_pairs


@torch.no_grad()
def boundary_scan(key, value, g, beta, state, blocks, value_per_key, tracked=()):
    """Exact WY block scan with carried state and boundary statistics.

    ``tracked``: inclusive (first_row, last_row) block-row ranges, one per
    observation segment.  Returns (final state, stats [len(tracked), 6]).
    """
    count, valid, kb, vb, bb, c, decay_pairs = _tile(key, value, g, beta, blocks, value_per_key)
    device, block_len = key.device, SCORE_BLOCK_TOKENS
    system = bb[..., :, None] * decay_pairs * (kb @ kb.transpose(-1, -2))
    system = system + torch.eye(block_len, device=device, dtype=key.dtype)
    rhs = torch.cat((bb[..., None] * vb, (bb * c.exp())[..., None] * kb), -1)
    solved = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
    width = vb.shape[-1]
    u, w = solved[..., :width], solved[..., width:]
    last = c[..., -1]                                                            # pads carry g=0
    decay = last.exp()                                                           # [n, Hv]
    keys_to_end = (last[..., None] - c).exp()[..., None] * kb                    # [n, Hv, L, Dk]
    starts = {first: last_row for first, last_row in tracked}
    if len(starts) != len(tracked) or any(not 0 <= a <= b < count for a, b in tracked):
        raise ValueError('Tracked segments must be disjoint block-row ranges')
    stats, open_until, before, write, log_decay = [], None, None, None, None
    for row in range(count):
        if row in starts:
            if open_until is not None:
                raise ValueError('Tracked segments overlap')
            open_until, before = starts[row], state.clone()
            write, log_decay = torch.zeros_like(state), torch.zeros_like(last[row])
        delta = torch.baddbmm(u[row], w[row], state, alpha=-1.0)                 # [Hv, L, Dv]
        if open_until is not None:
            write = torch.baddbmm(decay[row][:, None, None] * write,
                                  keys_to_end[row].transpose(-1, -2), delta)
            log_decay = log_decay + last[row]
        state = torch.baddbmm(decay[row][:, None, None] * state,
                              keys_to_end[row].transpose(-1, -2), delta)
        if open_until == row:
            stats.append(boundary_statistics(before, state, write, log_decay))
            open_until = None
    if open_until is not None:
        raise ValueError('Tracked segment extends past the scanned blocks')
    stats = torch.stack(stats) if stats else torch.empty(0, len(BOUNDARY_FIELDS), device=device,
                                                         dtype=key.dtype)
    return state, stats


def boundary_statistics(before, after, write, log_decay):
    """Full-layer Frobenius drift terms; ``write`` is the carried transported write."""
    decay_part = (log_decay.exp() - 1)[:, None, None] * before                   # (A - 1) S_before
    return torch.stack(((after - before).norm(), write.norm(), before.norm(), decay_part.norm(),
                        (decay_part * write).sum(), after.norm()))


def drift_priority(stats, statistic, floor):
    """S8N frame priority: numerator / max(||S_before||_F, floor), FP32."""
    if stats.ndim != 2 or stats.shape[1] != len(BOUNDARY_FIELDS):
        raise ValueError('Expected [frames, boundary fields] statistics')
    if not bool(torch.isfinite(stats).all()):
        raise ValueError('Nonfinite drift statistics')
    column = {'net_state_drift': 0, 'transported_write': 1}[statistic]
    if not floor > 0:
        raise ValueError('Drift denominator floor must be positive')
    return stats[:, column] / torch.clamp_min(stats[:, 2], floor)


class DriftScorer:
    """Carried helper state for one scoring GDN layer of one episode.

    Segments: the prefix, each observation block and each complete response
    (response tokens + EOS + separator) are separate; the helper state is
    never reset within an episode.
    """

    def __init__(self, decoder_layer, device):
        mixer = _gdn(decoder_layer)
        self.layer = decoder_layer
        self.value_per_key = mixer.num_v_heads // mixer.num_k_heads
        self.conv_tail = empty_conv_tail(decoder_layer, device)
        self.state = torch.zeros(mixer.num_v_heads, mixer.head_k_dim, mixer.head_v_dim,
                                 device=device, dtype=torch.float32)
        self.pending = []   # prepared response tokens awaiting their closing segment

    def _prepare(self, hidden):
        key, value, g, beta, self.conv_tail = prepare_gdn_inputs(self.layer, hidden, self.conv_tail)
        return key, value, g, beta

    def _scan(self, prepared, length, track):
        key, value, g, beta = prepared
        blocks = internal_blocks([(0, length)])
        tracked = [(0, len(blocks) - 1)] if track else []
        self.state, stats = boundary_scan(key, value, g, beta, self.state, blocks,
                                          self.value_per_key, tracked=tracked)
        return stats

    @torch.no_grad()
    def append(self, hidden, kind):
        """``kind``: prefix | observation | response_token | response_close.

        Returns the [1, 6] boundary statistics for an observation, else ``None``.
        """
        hidden = hidden.reshape(-1, hidden.shape[-1])
        prepared = self._prepare(hidden)
        if kind in ('prefix', 'observation'):
            if self.pending:
                raise RuntimeError('Unclosed response before a new segment')
            stats = self._scan(prepared, hidden.shape[0], kind == 'observation')
            return stats if kind == 'observation' else None
        if kind not in ('response_token', 'response_close'):
            raise ValueError(f'Unknown score segment kind {kind!r}')
        self.pending.append(prepared)
        if kind == 'response_token':
            return None
        joined = [torch.cat(parts, 0) for parts in zip(*self.pending)]
        self.pending = []
        self._scan(joined, joined[0].shape[0], False)
        return None
