"""Part 4 Tests: Contiguous/Masked M-Grouped GEMM & Block-Scaled FP8 (DeepGEMM track)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from infra2027.reference import (
    ref_fp8_block_scaled_gemm_nt,
    ref_m_grouped_gemm_contiguous,
    ref_m_grouped_gemm_masked,
    ref_per_tensor_fp8_gemm_nt,
)
from tests.adapters import (
    run_fp8_block_scaled_gemm_nt,
    run_m_grouped_gemm_contiguous,
    run_m_grouped_gemm_masked,
    run_quantize_fp8_1x128,
    run_quantize_fp8_128x128,
)
from tests.conftest import requires_cuda, requires_sm90


@pytest.mark.gpu
@requires_cuda
def test_grouped_gemm_contiguous_with_padding() -> None:
    device = "cuda"
    dtype = torch.bfloat16
    E, N, K = 4, 256, 256
    # Block-aligned chunks per expert + a -1 padding chunk
    counts = [128, 128, 0, 128]
    m_indices_list: list[int] = []
    for e, c in enumerate(counts):
        m_indices_list.extend([e] * c)
    m_indices_list.extend([-1] * 64)

    M_total = len(m_indices_list)
    a = torch.randn((M_total, K), device=device, dtype=dtype) * 0.2
    b = torch.randn((E, N, K), device=device, dtype=dtype) * 0.2
    m_indices = torch.tensor(m_indices_list, device=device, dtype=torch.int32)

    ref = ref_m_grouped_gemm_contiguous(a, b, m_indices)
    out = run_m_grouped_gemm_contiguous(a, b, m_indices)

    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@requires_cuda
def test_grouped_gemm_masked_and_cuda_graph() -> None:
    device = "cuda"
    dtype = torch.bfloat16
    E, M_max, N, K = 8, 128, 256, 256

    a = torch.randn((E, M_max, K), device=device, dtype=dtype) * 0.2
    b = torch.randn((E, N, K), device=device, dtype=dtype) * 0.2
    masked_m = torch.tensor([17, 0, 64, 128, 5, 33, 91, 12], device=device, dtype=torch.int32)

    # Eager correctness
    out = run_m_grouped_gemm_masked(a, b, masked_m)
    ref = ref_m_grouped_gemm_masked(a, b, masked_m)
    for e in range(E):
        v = int(masked_m[e].item())
        if v > 0:
            torch.testing.assert_close(out[e, :v], ref[e, :v], atol=2e-2, rtol=2e-2)

    # CUDA Graph capture & replay with dynamically updated GPU masked_m (zero host sync!)
    g = torch.cuda.CUDAGraph()
    # Warmup
    _ = run_m_grouped_gemm_masked(a, b, masked_m)
    torch.cuda.synchronize()

    with torch.cuda.graph(g):
        graph_out = run_m_grouped_gemm_masked(a, b, masked_m)

    # Mutate masked_m in-place on GPU and replay without re-capturing
    new_m = torch.tensor([0, 42, 10, 88, 128, 1, 0, 77], device=device, dtype=torch.int32)
    masked_m.copy_(new_m)
    g.replay()
    torch.cuda.synchronize()

    ref2 = ref_m_grouped_gemm_masked(a, b, masked_m)
    for e in range(E):
        v = int(new_m[e].item())
        if v > 0:
            torch.testing.assert_close(graph_out[e, :v], ref2[e, :v], atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@pytest.mark.sm90
@requires_cuda
@requires_sm90
def test_fp8_block_scaled_gemm_accuracy_and_outliers() -> None:
    device = "cuda"
    M, N, K = 256, 512, 512
    a = torch.randn((M, K), device=device, dtype=torch.bfloat16)
    b = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 0.5

    # Inject 1% extreme outliers (50x magnitude)
    outlier_mask = torch.rand((M, K), device=device) < 0.01
    a = torch.where(outlier_mask, a * 50.0, a)

    a_fp8, s_a = run_quantize_fp8_1x128(a)
    b_fp8, s_b = run_quantize_fp8_128x128(b)

    out = run_fp8_block_scaled_gemm_nt(a_fp8, s_a, b_fp8, s_b)
    ref_deq = ref_fp8_block_scaled_gemm_nt(a_fp8, s_a, b_fp8, s_b)
    ref_fp32 = (a.float() @ b.float().T)
    ref_pertensor = ref_per_tensor_fp8_gemm_nt(a, b)

    cos_vs_deq = F.cosine_similarity(out.float().flatten(), ref_deq.float().flatten(), dim=0).item()
    assert cos_vs_deq > 0.9995, f"Expected cosine similarity > 0.9995, got {cos_vs_deq:.6f}"

    err_block = (out.float() - ref_fp32).norm() / ref_fp32.norm()
    err_pertensor = (ref_pertensor.float() - ref_fp32).norm() / ref_fp32.norm()
    assert err_block < err_pertensor, (
        f"Block-scaled FP8 error ({err_block:.4f}) should beat per-tensor FP8 ({err_pertensor:.4f})"
    )
