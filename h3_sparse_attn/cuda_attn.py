"""CUDA block-sparse attention, built on first use. Requires sm_120 and head_dim 128."""

import functools
import pathlib

import torch

from .routing import BLOCK_SIZE, route


@functools.cache
def _extension():
    from torch.utils.cpp_extension import load

    source = pathlib.Path(__file__).parent / "csrc" / "sparse_attn.cu"
    return load(
        name="h3_sparse_attn_cuda",
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_120,code=sm_120"],
        verbose=False,
    )


@functools.cache
def is_available() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        return False
    try:
        _extension()
    except Exception:
        return False
    return True


def sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    top_k: int,
    block_size: int = BLOCK_SIZE,
    taylor: bool = True,
) -> torch.Tensor:
    """Block-sparse attention over (batch, seq, heads, dim) tensors, matching `sparse_attention_reference`."""
    if block_size != BLOCK_SIZE:
        raise ValueError(f"the CUDA kernel is compiled for a block size of {BLOCK_SIZE}, got {block_size}")
    query, key, value = (x.contiguous() for x in (query, key, value))
    key_means, value_means, indices, _ = route(query, key, value, top_k, block_size)
    return _extension().sparse_attention(query, key, value, key_means, value_means, indices, top_k, taylor)
