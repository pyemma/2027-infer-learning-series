"""Deliverable 1 Benchmark: TP=2 vs single-GPU latency/throughput + CUDA Graph.

Run from ``assignment1b-multi-gpu/``:
    uv run python -m benchmarks.bench_tp_cuda_graph

Or on Modal 2x H100/A100:
    modal run modal_run.py --gpu H100 --cmd "python -m benchmarks.bench_tp_cuda_graph"

Reports:
  - Per-batch-size (B = 1, 2, 4, 8, 16, 32) eager TP=2 latency vs single-GPU baseline
  - AllReduce latency share (estimated)
  - CUDA Graph speedup vs eager TP=2
"""

from __future__ import annotations

import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from infra2027_1b.dist_utils import find_free_port, init_process_group, destroy_process_group
from infra2027_1b.types import TPInfo
from tests.adapters import get_tp_graph_runner, get_tp_transformer_layer


BATCH_SIZES = [1, 2, 4, 8, 16, 32]


def _benchmark_ms(fn, warmup: int = 5, rep: int = 20, use_cuda: bool = True) -> float:
    for _ in range(warmup):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(rep):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / rep
    t0 = time.perf_counter()
    for _ in range(rep):
        fn()
    return (time.perf_counter() - t0) * 1e3 / rep


def _single_gpu_baseline(hidden: int, inter: int, num_heads: int, head_dim: int, dtype) -> dict[int, float]:
    device = torch.device("cuda:0")
    tp = TPInfo(rank=0, world_size=1)
    layer = get_tp_transformer_layer(hidden, inter, num_heads, head_dim, tp_info=tp)
    w_qkv = torch.randn(3 * hidden, hidden, device=device, dtype=dtype)
    w_o = torch.randn(hidden, hidden, device=device, dtype=dtype)
    w_up = torch.randn(inter, hidden, device=device, dtype=dtype)
    w_down = torch.randn(hidden, inter, device=device, dtype=dtype)
    layer.load_full_weights(w_qkv=w_qkv, w_o=w_o, w_up=w_up, w_down=w_down)
    times = {}
    for B in BATCH_SIZES:
        x = torch.randn(B, hidden, device=device, dtype=dtype)
        times[B] = _benchmark_ms(lambda x=x: layer.forward(x, kv_cache=None))
    return times


def _tp_worker(rank: int, world_size: int, master_port: int, result_queue: mp.Queue) -> None:
    init_process_group(rank, world_size, "nccl", master_port)
    device = torch.device(f"cuda:{rank}")
    dtype = torch.bfloat16
    hidden, inter, num_heads, head_dim = 4096, 11008, 32, 128

    tp = TPInfo(rank=rank, world_size=world_size)
    layer = get_tp_transformer_layer(hidden, inter, num_heads, head_dim, tp_info=tp)
    w_qkv = torch.randn(3 * hidden, hidden, device=device, dtype=dtype)
    w_o = torch.randn(hidden, hidden, device=device, dtype=dtype)
    w_up = torch.randn(inter, hidden, device=device, dtype=dtype)
    w_down = torch.randn(hidden, inter, device=device, dtype=dtype)
    for t in (w_qkv, w_o, w_up, w_down):
        dist.broadcast(t, src=0)
    layer.load_full_weights(w_qkv=w_qkv, w_o=w_o, w_up=w_up, w_down=w_down)

    eager_ms: dict[int, float] = {}
    graph_ms: dict[int, float] = {}
    ar_share: dict[int, float] = {}

    runner = get_tp_graph_runner(layer, tp_info=tp, batch_buckets=BATCH_SIZES)
    runner.capture()

    for B in BATCH_SIZES:
        x = torch.randn(B, hidden, device=device, dtype=dtype)
        dist.broadcast(x, src=0)

        def eager(x=x):
            return layer.forward(x, kv_cache=None)

        def graphed(x=x):
            return runner.replay(x)

        e = _benchmark_ms(eager)
        g = _benchmark_ms(graphed)
        # Rough AllReduce share: time a standalone all_reduce of the hidden activation.
        buf = torch.randn(B, hidden, device=device, dtype=dtype)

        def ar(buf=buf):
            dist.all_reduce(buf)
            return buf

        ar_ms = _benchmark_ms(ar)
        eager_ms[B] = e
        graph_ms[B] = g
        ar_share[B] = ar_ms / max(e, 1e-6)

    if rank == 0:
        result_queue.put({"eager": eager_ms, "graph": graph_ms, "ar_share": ar_share})
    dist.barrier()
    destroy_process_group()


def main() -> None:
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, (
        "Run this benchmark on a 2-GPU NVIDIA machine (Modal / RunPod)."
    )
    print(f"GPU0: {torch.cuda.get_device_name(0)}")
    print(f"GPU1: {torch.cuda.get_device_name(1)}")

    # Single-GPU baseline on GPU0 only (world_size=1 adapter path).
    print("\n=== Single-GPU baseline (optional; skips if adapters require TP world_size=2) ===")
    single = {}
    try:
        single = _single_gpu_baseline(4096, 11008, 32, 128, torch.bfloat16)
    except Exception as exc:  # noqa: BLE001
        print(f"(single-GPU baseline skipped: {exc})")

    port = find_free_port()
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    mp.spawn(_tp_worker, args=(2, port, q), nprocs=2, join=True)
    stats = q.get(timeout=10)

    print(f"\n{'B':>4} {'Eager TP2(ms)':>14} {'Graph TP2(ms)':>14} {'Graph speedup':>14} {'AR share':>10} {'1GPU(ms)':>10}")
    print("-" * 72)
    for B in BATCH_SIZES:
        e = stats["eager"][B]
        g = stats["graph"][B]
        speedup = e / max(g, 1e-6)
        ar = stats["ar_share"][B]
        s = single.get(B, float("nan"))
        print(f"{B:>4} {e:>14.3f} {g:>14.3f} {speedup:>14.2f}x {ar:>9.1%} {s:>10.3f}")

    print("\nProfiling questions (deliverable):")
    print("  1. At which B does TP=2 beat single-GPU decode latency? Why?")
    print("  2. What fraction of step time is AllReduce at B=1 vs B=32?")
    print("  3. How much does CUDA Graph reduce CPU launch overhead for TP decode?")


if __name__ == "__main__":
    # Ensure adapters import path works when run as module.
    os.environ.setdefault("PYTHONPATH", ".")
    main()
