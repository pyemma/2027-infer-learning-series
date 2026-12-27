"""CS336-style adapter interface connecting tests/ to your implementation.

By default, every adapter forwards to `infra2027/part{1,2,3,4}_*.py`.
If you organize your code elsewhere, simply wire these functions/factories to your classes.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from infra2027.part1_kv_cache import KVCachePool, RadixCache
from infra2027.part2_scheduler import OverlapExecutor, Scheduler
from infra2027.part3_paged_attention import paged_decode_attention
from infra2027.part4_grouped_gemm import (
    fp8_block_scaled_gemm_nt,
    m_grouped_gemm_contiguous,
    m_grouped_gemm_masked,
    quantize_fp8_1x128,
    quantize_fp8_128x128,
)
from infra2027.types import ScheduleBatch


# ---------------------------------------------------------------------------
# Part 1: Paged KV Cache Pool & RadixAttention Prefix Tree
# ---------------------------------------------------------------------------
def get_kv_cache_pool(num_pages: int, block_size: int = 16) -> KVCachePool:
    return KVCachePool(num_pages=num_pages, block_size=block_size)


def get_radix_cache(kv_pool: KVCachePool | None = None, block_size: int = 1) -> RadixCache:
    return RadixCache(kv_pool=kv_pool, block_size=block_size)


# ---------------------------------------------------------------------------
# Part 2: Continuous Batching, Chunked Prefill & Overlap Scheduling
# ---------------------------------------------------------------------------
def get_scheduler(
    kv_pool: KVCachePool,
    radix_cache: RadixCache | None = None,
    max_num_batched_tokens: int = 512,
    chunked_prefill_size: int = 256,
    max_running_requests: int = 64,
) -> Scheduler:
    return Scheduler(
        kv_pool=kv_pool,
        radix_cache=radix_cache,
        max_num_batched_tokens=max_num_batched_tokens,
        chunked_prefill_size=chunked_prefill_size,
        max_running_requests=max_running_requests,
    )


def get_overlap_executor(
    scheduler: Scheduler,
    step_fn: Callable[[ScheduleBatch], dict[str, int]],
) -> OverlapExecutor:
    return OverlapExecutor(scheduler=scheduler, step_fn=step_fn)


# ---------------------------------------------------------------------------
# Part 3: Paged Decode Attention Kernel (Triton)
# ---------------------------------------------------------------------------
def run_paged_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
    num_splits: int = 1,
) -> torch.Tensor:
    return paged_decode_attention(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        block_table=block_table,
        context_lens=context_lens,
        scale=scale,
        num_splits=num_splits,
    )


# ---------------------------------------------------------------------------
# Part 4: MoE Grouped GEMM & Block-Scaled FP8 Kernel (DeepGEMM track)
# ---------------------------------------------------------------------------
def run_m_grouped_gemm_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    m_indices: torch.Tensor,
) -> torch.Tensor:
    return m_grouped_gemm_contiguous(a=a, b=b, m_indices=m_indices)


def run_m_grouped_gemm_masked(
    a: torch.Tensor,
    b: torch.Tensor,
    masked_m: torch.Tensor,
) -> torch.Tensor:
    return m_grouped_gemm_masked(a=a, b=b, masked_m=masked_m)


def run_quantize_fp8_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize_fp8_1x128(x)


def run_quantize_fp8_128x128(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize_fp8_128x128(w)


def run_fp8_block_scaled_gemm_nt(
    a_fp8: torch.Tensor,
    s_a: torch.Tensor,
    b_fp8: torch.Tensor,
    s_b: torch.Tensor,
) -> torch.Tensor:
    return fp8_block_scaled_gemm_nt(a_fp8=a_fp8, s_a=s_a, b_fp8=b_fp8, s_b=s_b)
