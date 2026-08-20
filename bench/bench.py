"""Attention-only benchmark: block-sparse against the dense path H3 ships."""

import argparse
import time

import torch
import torch.nn.functional as F

from h3_sparse_attn.routing import num_blocks

HEADS = 56
HEAD_DIM = 128
# H3 packed sequence lengths at 24 fps: 768p 5s / 10s / 15s, 2K 5s.
SEQ_LENS = [37740, 73416, 103996, 133644]


def timed(fn, iters: int) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1e3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--backend", default="triton", choices=["triton", "cuda"])
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seq-lens", type=int, nargs="+", default=SEQ_LENS)
    args = parser.parse_args()

    if args.backend == "cuda":
        from h3_sparse_attn.cuda_attn import sparse_attention
    else:
        from h3_sparse_attn.triton_attn import sparse_attention

    print(f"{torch.cuda.get_device_name(0)}  heads={HEADS} head_dim={HEAD_DIM} top_k={args.top_k} {args.backend}")
    print(f"{'seq':>8} {'sparsity':>9} {'dense ms':>10} {'sparse ms':>10} {'speedup':>8} {'no taylor':>10} {'speedup':>8}")
    for seq_len in args.seq_lens:
        shape = (1, seq_len, HEADS, HEAD_DIM)
        q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
        transposed = tuple(x.transpose(1, 2) for x in (q, k, v))
        dense = timed(lambda: F.scaled_dot_product_attention(*transposed), args.iters)
        full = timed(lambda: sparse_attention(q, k, v, args.top_k, taylor=True), args.iters)
        bare = timed(lambda: sparse_attention(q, k, v, args.top_k, taylor=False), args.iters)
        sparsity = 1 - args.top_k / num_blocks(seq_len)
        print(
            f"{seq_len:>8} {sparsity:>9.3f} {dense:>10.1f} {full:>10.1f} {dense / full:>7.2f}x"
            f" {bare:>10.1f} {dense / bare:>7.2f}x"
        )
        del q, k, v, transposed
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
