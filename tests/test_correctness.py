import pytest
import torch

from h3_sparse_attn import cuda_attn, triton_attn
from h3_sparse_attn.patch import SparseAttnProcessor, patch
from h3_sparse_attn.reference import sparse_attention_reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

KERNELS = [
    pytest.param(triton_attn.sparse_attention, id="triton"),
    pytest.param(
        cuda_attn.sparse_attention,
        id="cuda",
        marks=pytest.mark.skipif(not cuda_attn.is_available(), reason="needs sm_120"),
    ),
]


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("taylor", [True, False])
@pytest.mark.parametrize("seq_len, heads, top_k", [(1024, 4, 4), (4096, 8, 8), (4223, 4, 6), (16384, 2, 32)])
def test_matches_reference(kernel, taylor, seq_len, heads, top_k):
    torch.manual_seed(seq_len)
    shape = (1, seq_len, heads, 128)
    q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))

    expected = sparse_attention_reference(q, k, v, top_k, taylor=taylor)
    torch.testing.assert_close(kernel(q, k, v, top_k, taylor=taylor), expected, atol=8e-3, rtol=0)


def test_patch_leaves_unsupported_shape_untouched():
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention

    torch.manual_seed(0)
    attn = MiniMaxH3Attention(hidden_size=256, heads=2, dim_head=128).to("cuda", torch.bfloat16)
    block = torch.nn.Module()
    block.attn = attn
    model = torch.nn.Module()
    model.transformer_blocks = torch.nn.ModuleList([block])

    # Four blocks of 128 rows cannot supply 64 selected blocks, so it has to keep full attention.
    hidden_states = torch.randn(1, 512, 256, device="cuda", dtype=torch.bfloat16)
    expected = attn(hidden_states)

    patch(model, top_k=64)
    assert isinstance(attn.processor, SparseAttnProcessor)
    torch.testing.assert_close(attn(hidden_states), expected, atol=0, rtol=0)
