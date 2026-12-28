"""Deliverable 3 Benchmark: Paged Decode Attention HBM Bandwidth & Split-K Sweep.

Run from ``assignment1-inference/``:
    uv run python -m benchmarks.bench_paged_attention

Or on Modal H100/A100:
    modal run modal_run.py --gpu H100 --cmd "python -m benchmarks.bench_paged_attention"
"""

from __future__ import annotations

import math

import torch

from tests.adapters import run_paged_decode_attention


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
    H_q, H_kv, D, block_size = 32, 8, 128, 16
    scale = 1.0 / math.sqrt(D)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'B':>4} {'CtxLen':>7} {'Splits':>6} {'Time(ms)':>10} {'Eff BW (GB/s)':>15}")
    print("-" * 48)

    for B in [1, 8, 32, 64]:
        for ctx_len in [512, 4096, 8192]:
            blocks_per_seq = (ctx_len + block_size - 1) // block_size
            num_blocks = B * blocks_per_seq
            q = torch.randn((B, H_q, D), device=device, dtype=dtype)
            k_cache = torch.randn((num_blocks, H_kv, block_size, D), device=device, dtype=dtype)
            v_cache = torch.randn((num_blocks, H_kv, block_size, D), device=device, dtype=dtype)
            block_table = torch.arange(num_blocks, device=device, dtype=torch.int32).view(B, blocks_per_seq)
            context_lens = torch.full((B,), ctx_len, device=device, dtype=torch.int32)

            # Minimum HBM bytes read: K + V cache + Q + output
            bytes_moved = (2 * B * H_kv * ctx_len * D + 2 * B * H_q * D) * 2

            for num_splits in [1, 4, 8]:
                ms = benchmark_ms(
                    lambda: run_paged_decode_attention(
                        q, k_cache, v_cache, block_table, context_lens, scale=scale, num_splits=num_splits
                    )
                )
                gb_s = (bytes_moved / 1e9) / (ms / 1e3)
                print(f"{B:>4} {ctx_len:>7} {num_splits:>6} {ms:>10.3f} {gb_s:>15.1f}")


if __name__ == "__main__":
    main()
