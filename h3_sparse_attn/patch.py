"""In-place replacement of H3's self-attention with the block-sparse path."""

import torch

from .routing import BLOCK_SIZE, num_blocks

HEAD_DIM = 128


class SparseAttnProcessor:
    """Drop-in `MiniMaxH3AttnProcessor` that falls back to the original for unsupported shapes."""

    _attention_backend = None
    _parallel_config = None

    def __init__(self, fallback, top_k: int, block_size: int, taylor: bool, kernel):
        self.fallback = fallback
        self.top_k = top_k
        self.block_size = block_size
        self.taylor = taylor
        self.kernel = kernel

    def _applies(self, attn, hidden_states: torch.Tensor, attention_mask) -> bool:
        return (
            attention_mask is None
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and attn.head_dim == HEAD_DIM
            and self.top_k < num_blocks(hidden_states.shape[1], self.block_size)
        )

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        if not self._applies(attn, hidden_states, attention_mask):
            return self.fallback(attn, hidden_states, rotary_emb, attention_mask)

        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

        query = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1)))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
        if rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)

        out = self.kernel(query, key, value, self.top_k, self.block_size, self.taylor)
        return attn.to_out[1](attn.to_out[0](out.flatten(2, 3).type_as(query)))


def _select_kernel(backend: str):
    if backend == "cuda":
        from .cuda_attn import sparse_attention
    else:
        from .triton_attn import sparse_attention
    return sparse_attention


def patch(model, top_k: int = 64, block_size: int = BLOCK_SIZE, taylor: bool = True, backend: str = "triton"):
    """Replace the self-attention of every H3 DiT block with block-sparse attention and return `model`.

    `model` is a `MiniMaxH3Transformer3DModel` or anything holding one under `.transformer`. Only the DiT stack is
    touched; the text token refiner keeps full attention.
    """
    transformer = getattr(model, "transformer", model)
    kernel = _select_kernel(backend)
    for block in transformer.transformer_blocks:
        attn = block.attn
        processor = attn.processor
        # Patching twice re-parameterises rather than nesting.
        original = processor.fallback if isinstance(processor, SparseAttnProcessor) else processor
        attn.set_processor(SparseAttnProcessor(original, top_k, block_size, taylor, kernel))
    return model
