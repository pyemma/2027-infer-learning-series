"""Deliverable 4 Benchmark: Contiguous/Masked Grouped GEMM TFLOPS & CUDA Graph Overhead.

Run from ``assignment1-inference/``:
    uv run python -m benchmarks.bench_grouped_gemm

Or on Modal H100/A100:
    modal run modal_run.py --gpu H100 --cmd "python -m benchmarks.bench_grouped_gemm"
"""

from __future__ import annotations

import torch

from tests.adapters import run_m_grouped_gemm_contiguous, run_m_grouped_gemm_masked


def benchmark_ms(fn, warmup: int = 10, rep: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(rep):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / rep


def main() -> None:
    assert torch.cuda.is_available(), "Run this benchmark on an NVIDIA GPU (Modal / RunPod)."
    device = "cuda"
    dtype = torch.bfloat16
    E, N, K = 8, 2048, 2048

    print(f"GPU: {torch.cuda.get_device_name(0)}\n")

    # 1. Uniform vs Skewed routing (Contiguous Grouped GEMM vs Python loop)
    for label, counts in [
        ("Uniform", [256] * E),
        ("Skewed (high maxvio)", [1024, 512, 256, 128, 128, 0, 0, 0]),
    ]:
        m_indices_list = []
        for e, c in enumerate(counts):
            m_indices_list.extend([e] * c)
        M_total = len(m_indices_list)
        a = torch.randn((M_total, K), device=device, dtype=dtype)
        b = torch.randn((E, N, K), device=device, dtype=dtype)
        m_indices = torch.tensor(m_indices_list, device=device, dtype=torch.int32)
        flops = 2.0 * M_total * N * K

        def loop_baseline():
            out = torch.empty((M_total, N), device=device, dtype=dtype)
            offset = 0
            for e, c in enumerate(counts):
                if c > 0:
                    out[offset : offset + c] = a[offset : offset + c] @ b[e].T
                    offset += c
            return out

        t_loop = benchmark_ms(loop_baseline)
        t_contig = benchmark_ms(lambda: run_m_grouped_gemm_contiguous(a, b, m_indices))
        print(f"[{label}] Python loop:       {t_loop:.3f} ms ({flops / (t_loop * 1e9):.1f} TFLOPS)")
        print(f"[{label}] Contiguous Triton: {t_contig:.3f} ms ({flops / (t_contig * 1e9):.1f} TFLOPS)\n")

    # 2. Masked Grouped GEMM: Eager vs CUDA Graph (E=8, M_max=64)
    M_max = 64
    a_m = torch.randn((E, M_max, K), device=device, dtype=dtype)
    b_m = torch.randn((E, N, K), device=device, dtype=dtype)
    masked_m = torch.tensor([16, 8, 32, 4, 12, 0, 24, 6], device=device, dtype=torch.int32)

    t_eager = benchmark_ms(lambda: run_m_grouped_gemm_masked(a_m, b_m, masked_m))
    g = torch.cuda.CUDAGraph()
    _ = run_m_grouped_gemm_masked(a_m, b_m, masked_m)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        _ = run_m_grouped_gemm_masked(a_m, b_m, masked_m)
    t_graph = benchmark_ms(g.replay)
    print(f"[Masked Decode E=8, M_max=64] Eager:      {t_eager:.3f} ms")
    print(f"[Masked Decode E=8, M_max=64] CUDA Graph: {t_graph:.3f} ms (speedup: {t_eager / t_graph:.2f}x)")


if __name__ == "__main__":
    main()
