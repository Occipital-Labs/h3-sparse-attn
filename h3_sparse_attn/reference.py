"""PyTorch reference for block-sparse attention. Defines the output the kernels must match."""

import torch
import torch.nn.functional as F

from .routing import BLOCK_SIZE, route


def sparse_attention_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    top_k: int,
    block_size: int = BLOCK_SIZE,
    taylor: bool = True,
) -> torch.Tensor:
    """Block-sparse attention over (batch, seq, heads, dim) tensors.

    Each unselected block enters as a single summary key/value pair carrying a ``log(block tokens)`` logit bias.
    """
    seq_len = query.shape[1]
    key_means, value_means, indices, counts = route(query, key, value, top_k, block_size)
    query, key, value = (x.transpose(1, 2) for x in (query, key, value))

    padding = counts.numel() * block_size - seq_len
    keys = F.pad(key, (0, 0, 0, padding))
    values = F.pad(value, (0, 0, 0, padding))

    within = torch.arange(block_size, device=query.device)
    neg_inf = torch.finfo(query.dtype).min
    log_counts = counts.log().to(query.dtype)
    out = torch.empty_like(query)

    for block in range(indices.shape[2]):
        rows = slice(block * block_size, min(seq_len, (block + 1) * block_size))
        selected = indices[:, :, block].long()
        positions = (selected[..., None] * block_size + within).flatten(2)
        gather = positions[..., None].expand(-1, -1, -1, query.shape[-1])
        fine_keys = keys.gather(2, gather)
        fine_values = values.gather(2, gather)
        bias = torch.where(positions < seq_len, 0.0, neg_inf).to(query.dtype)

        if taylor:
            coarse_bias = log_counts.expand(*selected.shape[:2], -1).scatter(-1, selected, neg_inf)
            fine_keys = torch.cat([fine_keys, key_means], dim=2)
            fine_values = torch.cat([fine_values, value_means], dim=2)
            bias = torch.cat([bias, coarse_bias], dim=-1)

        out[:, :, rows] = F.scaled_dot_product_attention(
            query[:, :, rows], fine_keys, fine_values, attn_mask=bias[:, :, None, :]
        )

    return out.transpose(1, 2)
