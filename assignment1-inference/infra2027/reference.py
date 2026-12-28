"""Exact PyTorch FP32 reference implementations for Parts 3 & 4 numerical testing."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

FP8_E4M3_MAX = 448.0


def ref_paged_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for paged decode attention with GQA.

    Args:
        q: [B, H_q, D]
        k_cache: [num_blocks, H_kv, block_size, D]
        v_cache: [num_blocks, H_kv, block_size, D]
        block_table: [B, max_num_blocks_per_seq] (int32/int64)
        context_lens: [B] (int32/int64)
        scale: optional softmax scale (defaults to 1 / sqrt(D))
    Returns:
        out: [B, H_q, D] in q.dtype
    """
    B, H_q, D = q.shape
    _, H_kv, block_size, _ = k_cache.shape
    assert H_q % H_kv == 0
    G = H_q // H_kv
    if scale is None:
        scale = 1.0 / math.sqrt(D)

    out = torch.empty_like(q, dtype=torch.float32)
    for b in range(B):
        ctx_len = int(context_lens[b].item())
        num_blocks = (ctx_len + block_size - 1) // block_size
        phys_blocks = block_table[b, :num_blocks].long()
        # [num_blocks, H_kv, block_size, D] -> [H_kv, num_blocks * block_size, D]
        k_seq = k_cache[phys_blocks].permute(1, 0, 2, 3).reshape(H_kv, -1, D)[:, :ctx_len, :].float()
        v_seq = v_cache[phys_blocks].permute(1, 0, 2, 3).reshape(H_kv, -1, D)[:, :ctx_len, :].float()

        k_exp = k_seq.repeat_interleave(G, dim=0)  # [H_q, ctx_len, D]
        v_exp = v_seq.repeat_interleave(G, dim=0)
        q_b = q[b].float()  # [H_q, D]

        scores = torch.einsum("hd,hld->hl", q_b, k_exp) * scale
        probs = F.softmax(scores, dim=-1)
        out[b] = torch.einsum("hl,hld->hd", probs, v_exp)

    return out.to(q.dtype)


def ref_m_grouped_gemm_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    m_indices: torch.Tensor,
) -> torch.Tensor:
    """Reference for Contiguous M-Grouped GEMM (NT layout: C[i] = A[i] @ B[e]^T).

    Args:
        a: [M_total, K]
        b: [E, N, K]
        m_indices: [M_total] (int32), expert id in [0, E-1] or -1 for padded rows
    Returns:
        c: [M_total, N] in a.dtype (padded rows are 0)
    """
    M_total, _ = a.shape
    E, N, _ = b.shape
    out = torch.zeros((M_total, N), device=a.device, dtype=torch.float32)
    for e in range(E):
        mask = m_indices == e
        if mask.any():
            out[mask] = a[mask].float() @ b[e].float().T
    return out.to(a.dtype)


def ref_m_grouped_gemm_masked(
    a: torch.Tensor,
    b: torch.Tensor,
    masked_m: torch.Tensor,
) -> torch.Tensor:
    """Reference for Masked M-Grouped GEMM (NT layout, CUDA-Graph friendly).

    Args:
        a: [E, M_max, K]
        b: [E, N, K]
        masked_m: [E] (int32), valid token count for each expert
    Returns:
        c: [E, M_max, N] in a.dtype (valid rows [0:masked_m[e]] exact; rows >= masked_m[e] zeroed)
    """
    E, M_max, _ = a.shape
    _, N, _ = b.shape
    out = torch.zeros((E, M_max, N), device=a.device, dtype=torch.float32)
    for e in range(E):
        valid = int(masked_m[e].item())
        if valid > 0:
            out[e, :valid] = a[e, :valid].float() @ b[e].float().T
    return out.to(a.dtype)


def ref_quantize_fp8_1x128(x: torch.Tensor, block_k: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference 1x128 per-token block quantization for activations A: [M, K]."""
    M, K = x.shape
    assert K % block_k == 0
    x_f32 = x.float().view(M, K // block_k, block_k)
    amax = x_f32.abs().amax(dim=-1).clamp(min=1e-12)
    scales = amax / FP8_E4M3_MAX  # [M, K // block_k]
    q = (x_f32 / scales.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.view(M, K), scales


def ref_quantize_fp8_128x128(w: torch.Tensor, block_n: int = 128, block_k: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference 128x128 block quantization for weights B: [N, K]."""
    N, K = w.shape
    assert N % block_n == 0 and K % block_k == 0
    w_f32 = w.float().view(N // block_n, block_n, K // block_k, block_k)
    amax = w_f32.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scales = amax / FP8_E4M3_MAX  # [N // block_n, K // block_k]
    q = (w_f32 / scales[:, None, :, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.view(N, K), scales


def ref_fp8_block_scaled_gemm_nt(
    a_fp8: torch.Tensor,
    s_a: torch.Tensor,
    b_fp8: torch.Tensor,
    s_b: torch.Tensor,
    block_n: int = 128,
    block_k: int = 128,
) -> torch.Tensor:
    """Reference FP32 dequantize + matmul for 1x128 / 128x128 Block-Scaled FP8 GEMM (NT)."""
    M, K = a_fp8.shape
    N, K2 = b_fp8.shape
    assert K == K2 and K % block_k == 0 and N % block_n == 0
    a_deq = (a_fp8.float().view(M, K // block_k, block_k) * s_a.float().unsqueeze(-1)).view(M, K)
    b_deq = (
        b_fp8.float().view(N // block_n, block_n, K // block_k, block_k)
        * s_b.float()[:, None, :, None]
    ).view(N, K)
    return (a_deq @ b_deq.T).to(torch.bfloat16)


def ref_per_tensor_fp8_gemm_nt(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-tensor FP8 baseline used to demonstrate outlier degradation vs block-scaled FP8."""
    sa = a.float().abs().amax().clamp(min=1e-12) / FP8_E4M3_MAX
    sb = b.float().abs().amax().clamp(min=1e-12) / FP8_E4M3_MAX
    aq = (a.float() / sa).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    bq = (b.float() / sb).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return ((aq.float() * sa) @ (bq.float() * sb).T).to(torch.bfloat16)
