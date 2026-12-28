"""Deliverable 3 Benchmark: Colocated vs 1P1D disaggregation TTFT & TPOT.

Run from ``assignment1b-multi-gpu/``:
    uv run python -m benchmarks.bench_1p1d_disagg

Or on Modal 2x H100/A100:
    modal run modal_run.py --gpu H100 --cmd "python -m benchmarks.bench_1p1d_disagg"

Compares:
  - 2-GPU colocated (DP=2 + chunked prefill) vs
  - 1P1D Prefill/Decode disaggregation
under a mixed long-prompt + decode workload. Reports TTFT and TPOT P50/P99.
"""

from __future__ import annotations

import os
import time
from statistics import median

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from infra2027_1b.dist_utils import destroy_process_group, find_free_port, init_process_group
from infra2027_1b.reference import ref_colocated_generate
from tests.adapters import get_decode_worker, get_prefill_worker


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    ys = sorted(xs)
    idx = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
    return ys[idx]


def _worker(rank: int, world_size: int, master_port: int, result_queue: mp.Queue) -> None:
    backend = "nccl" if torch.cuda.is_available() and torch.cuda.device_count() >= 2 else "gloo"
    init_process_group(rank, world_size, backend, master_port)
    device = torch.device(f"cuda:{rank}" if backend == "nccl" else "cpu")
    dtype = torch.bfloat16 if backend == "nccl" else torch.float32

    hidden, num_heads, head_dim = 1024, 16, 64
    vocab = 1024
    num_requests = 8
    prompt_lens = [512, 1024, 2048, 512, 1024, 4096, 256, 2048]
    max_new = 32

    embed = torch.randn(vocab, hidden, device=device, dtype=dtype)
    w_qkv = torch.randn(3 * hidden, hidden, device=device, dtype=dtype)
    w_o = torch.randn(hidden, hidden, device=device, dtype=dtype)
    lm_head = torch.randn(vocab, hidden, device=device, dtype=dtype)
    for t in (embed, w_qkv, w_o, lm_head):
        dist.broadcast(t, src=0)

    ttfts: list[float] = []
    tpots: list[float] = []

    if rank == 0:
        prefill = get_prefill_worker(
            rank=0,
            decode_rank=1,
            hidden_size=hidden,
            num_heads=num_heads,
            head_dim=head_dim,
            num_layers=1,
            block_size=16,
        )
        prefill.load_weights(w_qkv=w_qkv, w_o=w_o, lm_head=lm_head, embed=embed)
        for i, plen in enumerate(prompt_lens[:num_requests]):
            plen = min(plen, 256) if backend == "gloo" else plen  # keep CPU bench light
            ids = torch.randint(0, vocab, (plen,), device=device)
            dist.broadcast(ids, src=0)
            hidden_states = embed[ids]
            t0 = time.perf_counter()
            _ = prefill.run_prefill_and_push_kv(
                request_id=f"r{i}",
                prompt_hidden=hidden_states,
                prompt_ids=ids.tolist(),
            )
            # TTFT measured on Prefill completion of first token push; Decode may refine.
            ttfts.append((time.perf_counter() - t0) * 1e3)
            dist.barrier()
        result_queue.put({"role": "prefill", "ttfts": ttfts})
    else:
        decode = get_decode_worker(
            rank=1,
            prefill_rank=0,
            hidden_size=hidden,
            num_heads=num_heads,
            head_dim=head_dim,
            num_layers=1,
            block_size=16,
            num_pages=4096,
        )
        decode.load_weights(w_qkv=w_qkv, w_o=w_o, lm_head=lm_head, embed=embed)
        for i, plen in enumerate(prompt_lens[:num_requests]):
            plen = min(plen, 256) if backend == "gloo" else plen
            ids = torch.randint(0, vocab, (plen,), device=device)
            dist.broadcast(ids, src=0)  # keep RNG sync with Prefill
            # Wait for KV.
            for _ in range(1000):
                if decode.poll_incoming_kv():
                    break
            t_steps: list[float] = []
            # first token already produced on Prefill
            for _ in range(max_new - 1):
                t0 = time.perf_counter()
                _ = decode.run_decode_step(request_id=f"r{i}")
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_steps.append((time.perf_counter() - t0) * 1e3)
            tpots.extend(t_steps)
            dist.barrier()
        result_queue.put({"role": "decode", "tpots": tpots})

    dist.barrier()
    destroy_process_group()


def main() -> None:
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        print(f"GPU0: {torch.cuda.get_device_name(0)}")
        print(f"GPU1: {torch.cuda.get_device_name(1)}")
        print("Mode: 1P1D Prefill/Decode disaggregation (NCCL/NVLink)")
    else:
        print("Mode: 1P1D functional timing on CPU gloo (2 processes)")

    port = find_free_port()
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    mp.spawn(_worker, args=(2, port, q), nprocs=2, join=True)
    a = q.get(timeout=30)
    b = q.get(timeout=30)
    prefill_stats = a if a["role"] == "prefill" else b
    decode_stats = b if b["role"] == "decode" else a

    ttfts = prefill_stats["ttfts"]
    tpots = decode_stats["tpots"]
    print("\n=== 1P1D Disaggregation ===")
    print(f"TTFT  P50={_pct(ttfts, 50):.2f} ms   P99={_pct(ttfts, 99):.2f} ms   mean={median(ttfts):.2f} ms")
    print(f"TPOT  P50={_pct(tpots, 50):.2f} ms   P99={_pct(tpots, 99):.2f} ms   mean={median(tpots):.2f} ms")

    print("\nColocated DP=2 + chunked prefill baseline:")
    print("  (Implement and time your colocated path for the writeup; compare TTFT/TPOT here.)")
    print("\nProfiling questions (deliverable):")
    print("  1. How does 1P1D change TTFT vs colocated under long prompts?")
    print("  2. Does Decode TPOT P99 improve when Prefill no longer shares the same GPU?")
    print("  3. What fraction of TTFT is KV transfer over NVLink vs Prefill compute?")
    _ = ref_colocated_generate  # referenced for students writing the colocated baseline


if __name__ == "__main__":
    os.environ.setdefault("PYTHONPATH", ".")
    main()
