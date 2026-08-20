"""Block routing: pool K/V into block means and pick the top-k blocks per query block."""

import torch

BLOCK_SIZE = 128


def num_blocks(seq_len: int, block_size: int = BLOCK_SIZE) -> int:
    return (seq_len + block_size - 1) // block_size


def block_counts(seq_len: int, block_size: int, device: torch.device) -> torch.Tensor:
    counts = torch.full((num_blocks(seq_len, block_size),), block_size, dtype=torch.float32, device=device)
    counts[-1] = seq_len - (counts.numel() - 1) * block_size
    return counts


def block_means(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Mean of every block of `x` (batch, seq, heads, dim), returned as (batch, heads, blocks, dim)."""
    batch, seq_len, heads, dim = x.shape
    full = seq_len // block_size
    means = x[:, : full * block_size].view(batch, full, block_size, heads, dim).mean(2)
    if seq_len > full * block_size:
        means = torch.cat([means, x[:, full * block_size :].mean(1, keepdim=True)], 1)
    return means.transpose(1, 2).contiguous()


def route(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, top_k: int, block_size: int):
    """Return K/V block means, the top-k selection per query block, and the block token counts."""
    key_means = block_means(key, block_size)
    value_means = block_means(value, block_size)
    query_means = block_means(query, block_size)
    scores = torch.matmul(query_means, key_means.transpose(-1, -2))
    indices = scores.topk(top_k, dim=-1).indices.to(torch.int32)
    return key_means, value_means, indices, block_counts(query.shape[1], block_size, query.device)
