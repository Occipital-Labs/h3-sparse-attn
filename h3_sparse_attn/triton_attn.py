"""Triton block-sparse attention: exact over the selected blocks, summary rows for the rest."""

import torch
import triton
import triton.language as tl

from .routing import BLOCK_SIZE, route

LOG2E = 1.4426950408889634
# Stands in for -inf so the first running-max update cannot produce inf - inf.
NEG = tl.constexpr(-1.0e30)


@triton.jit
def _sparse_attention_kernel(
    Q,
    K,
    V,
    KEY_MEANS,
    VALUE_MEANS,
    INDICES,
    LOG2_COUNTS,
    OUT,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_mb,
    stride_mh,
    stride_mn,
    stride_ib,
    stride_ih,
    stride_iq,
    seq_len,
    n_blocks,
    top_k,
    num_heads,
    qk_scale,
    ROUTE_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
    COARSE_N: tl.constexpr,
    TAYLOR: tl.constexpr,
):
    query_block = tl.program_id(0)
    head = tl.program_id(1) % num_heads
    batch = tl.program_id(1) // num_heads

    dims = tl.arange(0, HEAD_DIM)
    rows = (query_block * ROUTE_BLOCK + tl.arange(0, ROUTE_BLOCK)).to(tl.int64)
    # Long sequences pack more than 2^31 elements per tensor, so offsets are 64-bit.
    qkv_base = batch.to(tl.int64) * stride_qb + head.to(tl.int64) * stride_qh
    q = tl.load(
        Q + qkv_base + rows[:, None] * stride_qs + dims[None, :],
        mask=(rows < seq_len)[:, None],
        other=0.0,
    )

    indices = INDICES + batch * stride_ib + head * stride_ih + query_block * stride_iq

    running_max = tl.full((ROUTE_BLOCK,), NEG, tl.float32)
    denominator = tl.zeros((ROUTE_BLOCK,), tl.float32)
    acc = tl.zeros((ROUTE_BLOCK, HEAD_DIM), tl.float32)

    for slot in range(top_k):
        block = tl.load(indices + slot)
        for offset in tl.static_range(0, ROUTE_BLOCK, BLOCK_N):
            cols = (block * ROUTE_BLOCK + offset + tl.arange(0, BLOCK_N)).to(tl.int64)
            live = cols < seq_len
            k = tl.load(
                K + qkv_base + cols[:, None] * stride_qs + dims[None, :],
                mask=live[:, None],
                other=0.0,
            )
            scores = tl.where(live[None, :], tl.dot(q, tl.trans(k)) * qk_scale, NEG)
            block_max = tl.maximum(running_max, tl.max(scores, 1))
            weights = tl.exp2(scores - block_max[:, None])
            rescale = tl.exp2(running_max - block_max)
            denominator = denominator * rescale + tl.sum(weights, 1)
            acc = acc * rescale[:, None]
            v = tl.load(
                V + qkv_base + cols[:, None] * stride_qs + dims[None, :],
                mask=live[:, None],
                other=0.0,
            )
            acc = tl.dot(weights.to(v.dtype), v, acc)
            running_max = block_max

    if TAYLOR:
        slots = tl.arange(0, TOP_K_PAD)
        selected = tl.load(indices + slots, mask=slots < top_k, other=-1)
        means_base = batch.to(tl.int64) * stride_mb + head.to(tl.int64) * stride_mh
        for start in range(0, n_blocks, COARSE_N):
            cols = (start + tl.arange(0, COARSE_N)).to(tl.int64)
            # Every block contributes a summary except the ones already attended to exactly.
            live = (cols < n_blocks) & (tl.sum(tl.where(cols[:, None] == selected[None, :], 1, 0), 1) == 0)
            key_mean = tl.load(
                KEY_MEANS + means_base + cols[:, None] * stride_mn + dims[None, :],
                mask=live[:, None],
                other=0.0,
            )
            bias = tl.load(LOG2_COUNTS + cols, mask=live, other=0.0)
            scores = tl.dot(q, tl.trans(key_mean)) * qk_scale + bias[None, :]
            scores = tl.where(live[None, :], scores, NEG)
            block_max = tl.maximum(running_max, tl.max(scores, 1))
            weights = tl.exp2(scores - block_max[:, None])
            rescale = tl.exp2(running_max - block_max)
            denominator = denominator * rescale + tl.sum(weights, 1)
            acc = acc * rescale[:, None]
            value_mean = tl.load(
                VALUE_MEANS + means_base + cols[:, None] * stride_mn + dims[None, :],
                mask=live[:, None],
                other=0.0,
            )
            acc = tl.dot(weights.to(value_mean.dtype), value_mean, acc)
            running_max = block_max

    out = acc / denominator[:, None]
    tl.store(
        OUT + qkv_base + rows[:, None] * stride_qs + dims[None, :],
        out.to(OUT.dtype.element_ty),
        mask=(rows < seq_len)[:, None],
    )


def sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    top_k: int,
    block_size: int = BLOCK_SIZE,
    taylor: bool = True,
) -> torch.Tensor:
    """Block-sparse attention over (batch, seq, heads, dim) tensors, matching `sparse_attention_reference`."""
    query, key, value = (x.contiguous() for x in (query, key, value))
    batch, seq_len, heads, head_dim = query.shape
    key_means, value_means, indices, counts = route(query, key, value, top_k, block_size)
    out = torch.empty_like(query)

    _sparse_attention_kernel[(triton.cdiv(seq_len, block_size), batch * heads)](
        query,
        key,
        value,
        key_means,
        value_means,
        indices,
        counts.log2(),
        out,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key_means.stride(0),
        key_means.stride(1),
        key_means.stride(2),
        indices.stride(0),
        indices.stride(1),
        indices.stride(2),
        seq_len,
        counts.numel(),
        top_k,
        heads,
        head_dim**-0.5 * LOG2E,
        ROUTE_BLOCK=block_size,
        BLOCK_N=128,
        HEAD_DIM=head_dim,
        TOP_K_PAD=triton.next_power_of_2(top_k),
        COARSE_N=64,
        TAYLOR=taylor,
        num_warps=8,
        num_stages=2,
    )
    return out
