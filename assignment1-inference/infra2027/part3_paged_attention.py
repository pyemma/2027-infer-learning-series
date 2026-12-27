"""Part 3: Paged Decode Attention Kernel (Triton, GQA + Split-K / FlashDecoding).

Fill in `paged_decode_attention` using Triton kernels.
See docs/assignment1_handout.md (Section 4) for math, invariants, and hints.
"""

from __future__ import annotations

import math

import torch


def paged_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
    num_splits: int = 1,
) -> torch.Tensor:
    """Compute paged decode attention with GQA and optional Split-K (FlashDecoding).

    Args:
        q: [B, H_q, D] (bfloat16 or float16, CUDA)
        k_cache: [num_blocks, H_kv, block_size, D]
        v_cache: [num_blocks, H_kv, block_size, D]
        block_table: [B, max_num_blocks_per_seq] (int32)
        context_lens: [B] (int32)
        scale: optional softmax scale (defaults to 1 / sqrt(D))
        num_splits: 1 for single-pass online softmax; >1 for two-stage Split-K reduction

    Returns:
        out: [B, H_q, D] in q.dtype
    """
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    raise NotImplementedError(
        "Part 3: Implement Triton paged_decode_attention (GQA + Split-K)"
    )
