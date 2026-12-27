"""Part 3 Tests: Triton Paged Decode Attention (GQA + Split-K / FlashDecoding)."""

from __future__ import annotations

import math

import pytest
import torch

from infra2027.reference import ref_paged_decode_attention
from tests.adapters import run_paged_decode_attention
from tests.conftest import requires_cuda


@pytest.mark.gpu
@requires_cuda
@pytest.mark.parametrize("B,H_q,H_kv,D,block_size", [
    (4, 8, 8, 64, 16),     # MHA (G=1)
    (4, 16, 4, 128, 16),   # GQA (G=4)
    (2, 32, 4, 128, 16),   # GQA (G=8)
])
@pytest.mark.parametrize("num_splits", [1, 4])
def test_paged_attention_numerical_accuracy(
    B: int, H_q: int, H_kv: int, D: int, block_size: int, num_splits: int
) -> None:
    device = "cuda"
    dtype = torch.bfloat16
    max_blocks_per_seq = 16
    num_blocks = B * max_blocks_per_seq + 8

    q = torch.randn((B, H_q, D), device=device, dtype=dtype)
    k_cache = torch.randn((num_blocks, H_kv, block_size, D), device=device, dtype=dtype) * 0.2
    v_cache = torch.randn((num_blocks, H_kv, block_size, D), device=device, dtype=dtype) * 0.2

    # Non-divisible context lengths to test boundary masking
    context_lens = torch.tensor(
        [max(1, (i * 37 + 19) % (max_blocks_per_seq * block_size)) for i in range(B)],
        device=device,
        dtype=torch.int32,
    )
    perm = torch.randperm(num_blocks, device=device, dtype=torch.int32)
    block_table = perm[: B * max_blocks_per_seq].view(B, max_blocks_per_seq).contiguous()
    scale = 1.0 / math.sqrt(D)

    ref = ref_paged_decode_attention(q, k_cache, v_cache, block_table, context_lens, scale=scale)
    out = run_paged_decode_attention(
        q, k_cache, v_cache, block_table, context_lens, scale=scale, num_splits=num_splits
    )

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    assert not torch.isnan(out).any(), "Output contains NaN (check boundary masking / empty splits)"
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
