"""Deliverable 2 Benchmark: EP=2 baseline vs Two-Batch Overlap + Zipf redundant experts.

Run from ``assignment1b-multi-gpu/``:
    uv run python -m benchmarks.bench_ep_overlap

Or on Modal 2x H100/A100:
    modal run modal_run.py --gpu H100 --cmd "python -m benchmarks.bench_ep_overlap"
"""

from __future__ import annotations

import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from infra2027_1b.dist_utils import destroy_process_group, find_free_port, init_process_group
from infra2027_1b.reference import make_uniform_expert_ids, make_zipf_expert_ids
from tests.adapters import (
    get_dpa_ep_transformer_layer,
    get_redundant_expert_router,
    get_two_batch_overlap_runner,
)


def _ms(fn, warmup: int = 5, rep: int = 20) -> float:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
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


def _worker(rank: int, world_size: int, master_port: int, result_queue: mp.Queue) -> None:
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    init_process_group(rank, world_size, backend, master_port)
    device = torch.device(f"cuda:{rank}" if backend == "nccl" else "cpu")
    dtype = torch.bfloat16 if backend == "nccl" else torch.float32

    hidden, inter, num_heads, head_dim = 1024, 4096, 16, 64
    num_experts, top_k, T = 64, 2, 128

    layer = get_dpa_ep_transformer_layer(
        hidden, inter, num_heads, head_dim, num_experts, top_k, rank, world_size
    )
    w_qkv = torch.randn(3 * hidden, hidden, device=device, dtype=dtype)
    w_o = torch.randn(hidden, hidden, device=device, dtype=dtype)
    w_up = torch.randn(num_experts, inter, hidden, device=device, dtype=dtype)
    w_down = torch.randn(num_experts, hidden, inter, device=device, dtype=dtype)
    for t in (w_qkv, w_o, w_up, w_down):
        dist.broadcast(t, src=0)
    layer.load_weights(w_qkv=w_qkv, w_o=w_o, expert_up=w_up, expert_down=w_down)
    runner = get_two_batch_overlap_runner(layer, rank=rank)

    rows = []
    for label, make_ids in [
        ("uniform", lambda: make_uniform_expert_ids(T, num_experts, top_k, seed=1 + rank)),
        ("zipf", lambda: make_zipf_expert_ids(T, num_experts, top_k, alpha=1.5, seed=2 + rank)),
    ]:
        x = torch.randn(T, hidden, device=device, dtype=dtype)
        expert_ids = make_ids().to(device)

        def baseline(x=x, expert_ids=expert_ids):
            return layer.forward(x, expert_ids=expert_ids)

        def tbo(x=x, expert_ids=expert_ids):
            return runner.run_tbo_step(x, expert_ids=expert_ids)

        base_ms = _ms(baseline)
        tbo_ms = _ms(tbo)
        rows.append((label, base_ms, tbo_ms, base_ms / max(tbo_ms, 1e-6)))

    # Redundant expert router imbalance under Zipf.
    tokens_per_expert = [0] * num_experts
    zipf_ids = make_zipf_expert_ids(T * 8, num_experts, top_k=1, alpha=1.5, seed=9)
    for t in range(zipf_ids.shape[0]):
        tokens_per_expert[int(zipf_ids[t, 0].item())] += 1
    router = get_redundant_expert_router(num_experts, world_size, num_redundant_slots=8)
    placement = router.place_redundant_experts(tokens_per_expert)
    routed = router.route_with_replicas(zipf_ids, placement)
    load = [0] * world_size
    for t in range(routed.shape[0]):
        load[int(routed[t, 0].item())] += 1

    if rank == 0:
        result_queue.put({"rows": rows, "load": load, "tokens_per_expert_head": tokens_per_expert[:8]})
    dist.barrier()
    destroy_process_group()


def main() -> None:
    world_size = 2
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        print(f"GPU0: {torch.cuda.get_device_name(0)}")
        print(f"GPU1: {torch.cuda.get_device_name(1)}")
    else:
        print("Running EP overlap benchmark with gloo CPU (2 processes).")

    port = find_free_port()
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    mp.spawn(_worker, args=(world_size, port, q), nprocs=world_size, join=True)
    stats = q.get(timeout=10)

    print(f"\n{'routing':>10} {'baseline(ms)':>14} {'TBO(ms)':>10} {'speedup':>10}")
    print("-" * 50)
    for label, base, tbo, sp in stats["rows"]:
        print(f"{label:>10} {base:>14.3f} {tbo:>10.3f} {sp:>9.2f}x")

    print(f"\nZipf per-rank dispatch load with redundant experts: {stats['load']}")
    print(f"Hottest experts token counts (head): {stats['tokens_per_expert_head']}")
    print("\nProfiling questions (deliverable):")
    print("  1. How much does Two-Batch Overlap hide All-to-All latency under uniform routing?")
    print("  2. How does Zipf skew change the TBO speedup? Why?")
    print("  3. By what factor does RedundantExpertRouter reduce max/mean rank load under Zipf?")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONPATH", ".")
    main()
