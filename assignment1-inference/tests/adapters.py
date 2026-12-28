"""CS336-style adapter interface connecting tests/ to your implementation.

Every pytest/benchmark entry point is defined here with a fixed signature.
Until you wire your code, each adapter raises ``NotImplementedError``.

After implementing the names listed in ``infra2027/part{1,2,3,4,5}_*.py``
(signatures and contracts are in ``docs/assignment1_handout.md``), import your
classes/functions and return them from the corresponding adapters below.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from infra2027.types import ScheduleBatch


# ---------------------------------------------------------------------------
# Part 1: Paged KV Cache Pool & RadixAttention Prefix Tree
# ---------------------------------------------------------------------------
def get_kv_cache_pool(num_pages: int, block_size: int = 16) -> Any:
    raise NotImplementedError(
        "Wire your KVCachePool into tests/adapters.get_kv_cache_pool "
        "(see docs/assignment1_handout.md Section 2)."
    )


def get_radix_cache(kv_pool: Any | None = None, block_size: int = 1) -> Any:
    raise NotImplementedError(
        "Wire your RadixCache into tests/adapters.get_radix_cache "
        "(see docs/assignment1_handout.md Section 2)."
    )


# ---------------------------------------------------------------------------
# Part 2: Continuous Batching, Chunked Prefill & Overlap Scheduling
# ---------------------------------------------------------------------------
def get_scheduler(
    kv_pool: Any,
    radix_cache: Any | None = None,
    max_num_batched_tokens: int = 512,
    chunked_prefill_size: int = 256,
    max_running_requests: int = 64,
) -> Any:
    raise NotImplementedError(
        "Wire your Scheduler into tests/adapters.get_scheduler "
        "(see docs/assignment1_handout.md Section 3)."
    )


def get_overlap_executor(
    scheduler: Any,
    step_fn: Callable[[ScheduleBatch], dict[str, int]],
) -> Any:
    raise NotImplementedError(
        "Wire your OverlapExecutor into tests/adapters.get_overlap_executor "
        "(see docs/assignment1_handout.md Section 3)."
    )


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
    raise NotImplementedError(
        "Wire your paged_decode_attention into tests/adapters.run_paged_decode_attention "
        "(see docs/assignment1_handout.md Section 4)."
    )


# ---------------------------------------------------------------------------
# Part 4: MoE Grouped GEMM & Block-Scaled FP8 Kernel (DeepGEMM track)
# ---------------------------------------------------------------------------
def run_m_grouped_gemm_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    m_indices: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError(
        "Wire your m_grouped_gemm_contiguous into tests/adapters.run_m_grouped_gemm_contiguous "
        "(see docs/assignment1_handout.md Section 5)."
    )


def run_m_grouped_gemm_masked(
    a: torch.Tensor,
    b: torch.Tensor,
    masked_m: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError(
        "Wire your m_grouped_gemm_masked into tests/adapters.run_m_grouped_gemm_masked "
        "(see docs/assignment1_handout.md Section 5)."
    )


def run_quantize_fp8_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError(
        "Wire your quantize_fp8_1x128 into tests/adapters.run_quantize_fp8_1x128 "
        "(see docs/assignment1_handout.md Section 5)."
    )


def run_quantize_fp8_128x128(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError(
        "Wire your quantize_fp8_128x128 into tests/adapters.run_quantize_fp8_128x128 "
        "(see docs/assignment1_handout.md Section 5)."
    )


def run_fp8_block_scaled_gemm_nt(
    a_fp8: torch.Tensor,
    s_a: torch.Tensor,
    b_fp8: torch.Tensor,
    s_b: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError(
        "Wire your fp8_block_scaled_gemm_nt into tests/adapters.run_fp8_block_scaled_gemm_nt "
        "(see docs/assignment1_handout.md Section 5)."
    )


# ---------------------------------------------------------------------------
# Part 5: GPU Paged KV Engine, Decode CUDA Graph & Async Stream Overlap
# ---------------------------------------------------------------------------
def get_paged_kv_cache_tensor(
    num_layers: int,
    num_pages: int,
    num_kv_heads: int,
    page_size: int,
    head_dim: int,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> Any:
    raise NotImplementedError(
        "Wire your PagedKVCacheTensor into tests/adapters.get_paged_kv_cache_tensor "
        "(see docs/assignment1_handout.md Section 6)."
    )


def get_page_table(
    max_running_reqs: int,
    max_pages_per_seq: int,
    num_pages: int,
    page_size: int = 16,
    device: torch.device | str = "cpu",
    with_token_pool: bool = True,
) -> Any:
    raise NotImplementedError(
        "Wire your PageTable into tests/adapters.get_page_table "
        "(see docs/assignment1_handout.md Section 6)."
    )


def run_sample_tokens(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor | None = None,
    top_ps: torch.Tensor | None = None,
) -> torch.Tensor:
    raise NotImplementedError(
        "Wire your sample_tokens into tests/adapters.run_sample_tokens "
        "(see docs/assignment1_handout.md Section 6)."
    )


def get_graph_runner(
    model: Any,
    kv_cache: Any,
    page_table: Any,
    max_bs: int = 32,
    graph_bs_list: list[int] | None = None,
    device: torch.device | str = "cuda",
    attn_fn: Callable | None = None,
) -> Any:
    raise NotImplementedError(
        "Wire your GraphRunner into tests/adapters.get_graph_runner "
        "(see docs/assignment1_handout.md Section 6)."
    )


def get_async_overlap_engine(
    model: Any,
    kv_cache: Any,
    page_table: Any,
    *,
    graph_runner: Any | None = None,
    attn_fn: Callable | None = None,
    device: torch.device | str = "cuda",
) -> Any:
    raise NotImplementedError(
        "Wire your AsyncOverlapEngine into tests/adapters.get_async_overlap_engine "
        "(see docs/assignment1_handout.md Section 6)."
    )
