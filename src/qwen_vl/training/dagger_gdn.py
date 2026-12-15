"""Qwen GDN scan with sparse FP32 boundary outputs and their adjoints.

This is the unpadded, key-first form of FLA's chunked delta rule. The two
state kernels adapt FLA's MIT-licensed chunk_delta_h recurrence (Songlin Yang,
Yu Zhang, Zhiyuan Li and contributors). FLA still implements the local WY
solve, attention output, and their derivatives.
"""

# MIT License
#
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import torch
import triton
import triton.language as tl

from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd, recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp2

CHUNK_SIZE = 64


@triton.jit
def _chunk_rows(ptr, tokens, features, length, width: tl.constexpr, heads: tl.constexpr):
    return tl.load(ptr + tokens[:, None] * heads * width + features[None, :],
                   (tokens[:, None] < length) & (features[None, :] < width), other=0)


@triton.jit
def _state_offset(chunk, head, keys, values, heads: tl.constexpr, key_dim: tl.constexpr, value_dim: tl.constexpr):
    return ((chunk.to(tl.int64) * heads + head) * key_dim + keys[:, None]) * value_dim + values[None, :]


@triton.jit(do_not_specialize=["length"])
def _state_forward(K, W, U, G, H, NewValue, Boundaries, Slots, length,
                   heads: tl.constexpr, key_dim: tl.constexpr, value_dim: tl.constexpr, block_value: tl.constexpr):
    head = tl.program_id(0)
    keys = tl.arange(0, 64)
    values = tl.program_id(1) * block_value + tl.arange(0, block_value)
    mask0 = (keys[:, None] < key_dim) & (values[None, :] < value_dim)
    mask1 = (keys[:, None] + 64 < key_dim) & (values[None, :] < value_dim)
    left = tl.zeros((64, block_value), tl.float32)
    right = tl.zeros((64, block_value), tl.float32)
    k = K + head * key_dim
    w = W + head * key_dim
    u = U + head * value_dim
    for chunk in range(tl.cdiv(length, 64)):
        tokens = chunk * 64 + tl.arange(0, 64)
        offset0 = _state_offset(chunk, head, keys, values, heads, key_dim, value_dim)
        tl.store(H + offset0, left, mask0)
        if key_dim > 64:
            tl.store(H + offset0 + 64 * value_dim, right, mask1)
        slot = tl.load(Slots + chunk)
        if slot >= 0:
            selected = _state_offset(slot, head, keys, values, heads, key_dim, value_dim)
            tl.store(Boundaries + selected, left, mask0)
            if key_dim > 64:
                tl.store(Boundaries + selected + 64 * value_dim, right, mask1)

        w0 = _chunk_rows(w, tokens, keys, length, key_dim, heads)
        memory = tl.dot(w0, left.to(w0.dtype))
        if key_dim > 64:
            w1 = _chunk_rows(w, tokens, keys + 64, length, key_dim, heads)
            memory += tl.dot(w1, right.to(w1.dtype))
        value = _chunk_rows(u, tokens, values, length, value_dim, heads) - memory
        value_offset = (tokens[:, None] * heads + head) * value_dim + values[None, :]
        tl.store(NewValue + value_offset, value, (tokens[:, None] < length) & (values[None, :] < value_dim))

        last = tl.load(G + (tl.minimum((chunk + 1) * 64, length) - 1) * heads + head)
        g = tl.load(G + tokens * heads + head, tokens < length, other=0)
        value = (value * tl.where(tokens < length, exp2(last - g), 0)[:, None]).to(K.dtype.element_ty)
        k0 = _chunk_rows(k, tokens, keys, length, key_dim, heads)
        left = left * exp2(last) + tl.dot(tl.trans(k0), value)
        if key_dim > 64:
            k1 = _chunk_rows(k, tokens, keys + 64, length, key_dim, heads)
            right = right * exp2(last) + tl.dot(tl.trans(k1), value)


@triton.jit(do_not_specialize=["length"])
def _state_backward(Q, K, W, G, DOut, DV, DValue, DH, DBoundaries, Slots, length,
                    scale: tl.constexpr, heads: tl.constexpr, key_dim: tl.constexpr,
                    value_dim: tl.constexpr, block_value: tl.constexpr):
    head = tl.program_id(0)
    keys = tl.arange(0, 64)
    values = tl.program_id(1) * block_value + tl.arange(0, block_value)
    mask0 = (keys[:, None] < key_dim) & (values[None, :] < value_dim)
    mask1 = (keys[:, None] + 64 < key_dim) & (values[None, :] < value_dim)
    left = tl.zeros((64, block_value), tl.float32)
    right = tl.zeros((64, block_value), tl.float32)
    q = Q + head * key_dim
    k = K + head * key_dim
    w = W + head * key_dim
    dout = DOut + head * value_dim
    dv = DV + head * value_dim
    count = tl.cdiv(length, 64)
    for chunk in range(count - 1, -1, -1):
        tokens = chunk * 64 + tl.arange(0, 64)
        offset0 = _state_offset(chunk, head, keys, values, heads, key_dim, value_dim)
        # The initial state of chunk i+1 is also the final state of chunk i.
        slot = tl.load(Slots + chunk + 1, chunk + 1 < count, other=-1)
        if slot >= 0:
            selected = _state_offset(slot, head, keys, values, heads, key_dim, value_dim)
            left += tl.load(DBoundaries + selected, mask0, other=0)
            if key_dim > 64:
                right += tl.load(DBoundaries + selected + 64 * value_dim, mask1, other=0)
        tl.store(DH + offset0, left, mask0)
        if key_dim > 64:
            tl.store(DH + offset0 + 64 * value_dim, right, mask1)

        last = tl.load(G + (tl.minimum((chunk + 1) * 64, length) - 1) * heads + head)
        g = tl.load(G + tokens * heads + head, tokens < length, other=0)
        k0 = _chunk_rows(k, tokens, keys, length, key_dim, heads)
        dvalue = tl.dot(k0, left.to(k0.dtype))
        if key_dim > 64:
            k1 = _chunk_rows(k, tokens, keys + 64, length, key_dim, heads)
            dvalue += tl.dot(k1, right.to(k1.dtype))
        dvalue *= tl.where(tokens < length, exp2(last - g), 0)[:, None]
        dvalue += _chunk_rows(dv, tokens, values, length, value_dim, heads)
        value_offset = (tokens[:, None] * heads + head) * value_dim + values[None, :]
        tl.store(DValue + value_offset, dvalue, (tokens[:, None] < length) & (values[None, :] < value_dim))

        do = _chunk_rows(dout, tokens, values, length, value_dim, heads).to(tl.float32)
        q0 = _chunk_rows(q, tokens, keys, length, key_dim, heads) * exp2(g)[:, None]
        w0 = _chunk_rows(w, tokens, keys, length, key_dim, heads)
        left = left * exp2(last) + (
            tl.dot(tl.trans(q0), do) * scale - tl.dot(tl.trans(w0), dvalue.to(w0.dtype))
        )
        if key_dim > 64:
            q1 = _chunk_rows(q, tokens, keys + 64, length, key_dim, heads) * exp2(g)[:, None]
            w1 = _chunk_rows(w, tokens, keys + 64, length, key_dim, heads)
            right = right * exp2(last) + (
                tl.dot(tl.trans(q1), do) * scale - tl.dot(tl.trans(w1), dvalue.to(w1.dtype))
            )


def _states(k, w, u, g, slots, boundaries):
    _, length, heads, key_dim = k.shape
    value_dim = u.size(-1)
    h = k.new_empty((1, slots.numel(), heads, key_dim, value_dim))
    value = torch.empty_like(u)
    block_value = 32
    _state_forward[(heads, triton.cdiv(value_dim, block_value))](
        k, w, u, g, h, value, boundaries, slots, length, heads, key_dim, value_dim, block_value,
    )
    return h, value


class _ScanWithBoundaries(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, slots, count):
        q, q_rstd = l2norm_fwd(q)
        k, k_rstd = l2norm_fwd(k)
        g = chunk_local_cumsum(g, chunk_size=CHUNK_SIZE, scale=RCP_LN2)
        w, u, wy = chunk_gated_delta_rule_fwd_intra(k=k, v=v, g=g, beta=beta, chunk_size=CHUNK_SIZE)
        boundaries = k.new_empty((count, k.size(2), k.size(3), v.size(3)), dtype=torch.float32)
        h, value = _states(k, w, u, g, slots, boundaries)
        scale = k.size(-1) ** -.5
        out = chunk_fwd_o(q=q, k=k, v=value, h=h, g=g, scale=scale, chunk_size=CHUNK_SIZE)
        ctx.set_materialize_grads(False)
        ctx.boundary_count = count
        ctx.save_for_backward(q, q_rstd, k, k_rstd, v, g, beta, slots, wy)
        return out.to(q.dtype), boundaries

    @staticmethod
    def backward(ctx, grad, boundary_grad):
        q, q_rstd, k, k_rstd, v, g, beta, slots, wy = ctx.saved_tensors
        w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=wy, g=g)
        _, length, heads, key_dim = q.shape
        value_dim = v.size(-1)
        scale = key_dim ** -.5
        if grad is None:
            grad = q.new_zeros(v.shape)
        if boundary_grad is None:
            boundary_grad = q.new_zeros((ctx.boundary_count, heads, key_dim, value_dim), dtype=torch.float32)
        # Rebuild the native low-precision output states. No boundary state is
        # saved from the forward pass, or needed by the local WY derivative.
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h

        h, value, _ = chunk_gated_delta_rule_fwd_h(k=k, w=w, u=u, g=g, chunk_size=CHUNK_SIZE)
        grad = grad.contiguous()
        local_dv = chunk_bwd_dv_local(q=q, k=k, g=g, do=grad, scale=scale, chunk_size=CHUNK_SIZE)
        dv = torch.empty_like(local_dv)
        dh = torch.empty_like(h)
        block_value = 32
        _state_backward[(heads, triton.cdiv(value_dim, block_value))](
            q, k, w, g, grad, local_dv, dv, dh, boundary_grad.contiguous(), slots, length,
            scale, heads, key_dim, value_dim, block_value,
        )
        dq, dk, dw, dg = chunk_bwd_dqkwg(q=q, k=k, v=value, w=w, g=g, h=h, dv=dv, do=grad,
                                        dh=dh, scale=scale, chunk_size=CHUNK_SIZE)
        wy_dk, dv, db, wy_dg = prepare_wy_repr_bwd(k=k, v=v, beta=beta, g=g, A=wy, dw=dw, du=dv)
        dg = chunk_local_cumsum(dg + wy_dg, chunk_size=CHUNK_SIZE, reverse=True)
        return l2norm_bwd(q, q_rstd, dq), l2norm_bwd(k, k_rstd, dk + wy_dk), dv, dg, db, None, None


def scan_with_boundaries(projections, slots, count):
    """Return native-sequence output and selected pre-chunk FP32 states."""
    q, k, v, _, _ = projections
    if q.size(0) != 1 or q.shape != k.shape or q.size(2) != v.size(2) or q.size(-1) > 128:
        raise ValueError("Unsupported DAgger GDN layout")
    return _ScanWithBoundaries.apply(*(x.contiguous() for x in projections), slots, count)
