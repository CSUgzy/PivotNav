"""FP32 adjoint of a single native FLA gated-delta recurrence."""

import torch
import triton
import triton.language as tl

from fla.ops.utils.op import exp


@triton.jit
def _backward(Q, K, V, G, Beta, State, DOut, DState, DVR, DStateIn, Part,
              key_dim: tl.constexpr, value_dim: tl.constexpr,
              key_block: tl.constexpr, value_block: tl.constexpr, tiles: tl.constexpr):
    head = tl.program_id(0)
    tile = tl.program_id(1)
    key = tl.arange(0, key_block)
    value = tile * value_block + tl.arange(0, value_block)
    key_ok = key < key_dim
    value_ok = value < value_dim
    mask = key_ok[:, None] & value_ok[None, :]
    offset = head * key_dim * value_dim + key[:, None] * value_dim + value[None, :]
    q = tl.load(Q + head * key_dim + key, key_ok, 0).to(tl.float32)
    k = tl.load(K + head * key_dim + key, key_ok, 0).to(tl.float32)
    v = tl.load(V + head * value_dim + value, value_ok, 0).to(tl.float32)
    gate = exp(tl.load(G + head))
    beta = tl.load(Beta + head).to(tl.float32)
    state = tl.load(State + offset, mask, 0)
    out_grad = tl.load(DOut + head * value_dim + value, value_ok, 0).to(tl.float32)
    state_grad = tl.load(DState + offset, mask, 0)
    q_inv = tl.rsqrt(tl.sum(q * q) + 1.e-6)
    k_inv = tl.rsqrt(tl.sum(k * k) + 1.e-6)
    q_hat = q * q_inv
    k_hat = k * k_inv
    scale: tl.constexpr = key_dim ** -.5
    decayed = state * gate
    residual = v - tl.sum(decayed * k_hat[:, None], axis=0)
    update = beta * residual
    after = decayed + k_hat[:, None] * update[None, :]
    d_after = state_grad + q_hat[:, None] * (scale * out_grad[None, :])
    d_update = tl.sum(d_after * k_hat[:, None], axis=0)
    d_residual = d_update * beta
    d_decayed = d_after - k_hat[:, None] * d_residual[None, :]
    dq_hat = tl.sum(after * out_grad[None, :], axis=1) * scale
    dk_hat = tl.sum(d_after * update[None, :] - decayed * d_residual[None, :], axis=1)
    dq = (dq_hat - q_hat * tl.sum(q_hat * dq_hat)) * q_inv
    dk = (dk_hat - k_hat * tl.sum(k_hat * dk_hat)) * k_inv
    dg = tl.sum(tl.sum(d_decayed * decayed, axis=0))
    db = tl.sum(d_update * residual)
    tl.store(DVR + head * value_dim + value, d_residual, value_ok)
    tl.store(DStateIn + offset, d_decayed * gate, mask)
    partial = Part + head * tiles * (2 * key_dim + 2) + tile * (2 * key_dim + 2)
    tl.store(partial + key, dq, key_ok)
    tl.store(partial + key_dim + key, dk, key_ok)
    tl.store(partial + (2 * key_dim), dg)
    tl.store(partial + (2 * key_dim + 1), db)


def recurrent_adjoint(q, k, v, decay, beta, state, output_grad, state_grad):
    """Accumulate output and terminal-state gradients with tiled FP32 reductions."""
    batch, _, heads, key_dim = q.shape
    value_dim = v.size(-1)
    packed_heads = batch * heads
    value_block = 32
    tiles = triton.cdiv(value_dim, value_block)
    partial = q.new_empty((packed_heads, tiles, 2 * key_dim + 2), dtype=torch.float32)
    dv = torch.empty_like(v, memory_format=torch.contiguous_format)
    dstate = torch.empty_like(state, memory_format=torch.contiguous_format)
    _backward[(packed_heads, tiles)](
        q.contiguous(), k.contiguous(), v.contiguous(), decay.contiguous(), beta.contiguous(),
        state.contiguous(), output_grad.contiguous(), state_grad.contiguous(), dv, dstate, partial,
        key_dim, value_dim, triton.next_power_of_2(key_dim), value_block, tiles,
    )
    gradients = partial.sum(dim=1)
    dq, dk, dg, db = (field.reshape(source.shape).to(source.dtype)
                      for field, source in zip(gradients.split((key_dim, key_dim, 1, 1), dim=-1),
                                               (q, k, decay, beta), strict=True))
    return dq, dk, dv, dg, db, dstate
