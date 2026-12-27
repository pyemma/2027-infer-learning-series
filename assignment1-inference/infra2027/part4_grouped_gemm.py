"""Part 4: MoE Grouped GEMM (Contiguous & Masked) & Block-Scaled FP8 Kernel (DeepGEMM track).

Fill in the functions marked with `raise NotImplementedError`.
See docs/assignment1_handout.md (Section 5) for layouts, CUDA Graph constraints, and hints.
"""

from __future__ import annotations

import torch


def m_grouped_gemm_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    m_indices: torch.Tensor,
) -> torch.Tensor:
    """Contiguous M-Grouped GEMM in NT layout: C[i] = A[i] @ B[m_indices[i]]^T.

    Args:
        a: [M_total, K] (bfloat16 / float16, CUDA)
        b: [E, N, K] (bfloat16 / float16, CUDA)
        m_indices: [M_total] (int32), expert id in [0, E-1] or -1 for padding rows

    Returns:
        c: [M_total, N] in a.dtype (rows with m_indices == -1 must be 0)
    """
    raise NotImplementedError("Part 4A: Implement Triton m_grouped_gemm_contiguous")


def m_grouped_gemm_masked(
    a: torch.Tensor,
    b: torch.Tensor,
    masked_m: torch.Tensor,
) -> torch.Tensor:
    """Masked M-Grouped GEMM in NT layout (CUDA-Graph compatible, zero host sync!).

    Args:
        a: [E, M_max, K] (bfloat16 / float16, CUDA)
        b: [E, N, K] (bfloat16 / float16, CUDA)
        masked_m: [E] (int32 on GPU), valid token count per expert (<= M_max)

    Returns:
        c: [E, M_max, N] in a.dtype (valid rows [0:masked_m[e]] exact;
           program tiles with m_start >= masked_m[e] must early-exit without host sync)
    """
    raise NotImplementedError("Part 4A: Implement Triton m_grouped_gemm_masked (CUDA-Graph safe)")


def quantize_fp8_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize activations `x: [M, K]` to float8_e4m3fn with 1x128 FP32 scales `[M, K // 128]`."""
    raise NotImplementedError("Part 4B: Implement quantize_fp8_1x128")


def quantize_fp8_128x128(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize weights `w: [N, K]` to float8_e4m3fn with 128x128 FP32 scales `[N // 128, K // 128]`."""
    raise NotImplementedError("Part 4B: Implement quantize_fp8_128x128")


def fp8_block_scaled_gemm_nt(
    a_fp8: torch.Tensor,
    s_a: torch.Tensor,
    b_fp8: torch.Tensor,
    s_b: torch.Tensor,
) -> torch.Tensor:
    """Hopper (SM90) 1x128 / 128x128 Block-Scaled FP8 GEMM (NT layout).

    Args:
        a_fp8: [M, K] (torch.float8_e4m3fn)
        s_a: [M, K // 128] (torch.float32)
        b_fp8: [N, K] (torch.float8_e4m3fn)
        s_b: [N // 128, K // 128] (torch.float32)

    Returns:
        c: [M, N] (torch.bfloat16)
    """
    raise NotImplementedError("Part 4B: Implement Triton/CUDA fp8_block_scaled_gemm_nt")
