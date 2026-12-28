"""Deliverable 5 Benchmark: Eager vs CUDA Graph decode step latency.

Run from ``assignment1-inference/``:
    uv run python -m benchmarks.bench_cuda_graph

Or on Modal H100/A100:
    modal run modal_run.py --gpu H100 --cmd "python -m benchmarks.bench_cuda_graph"
"""

from __future__ import annotations

import math

import torch

from infra2027.gpu_model import TinyGPULM
from infra2027.reference import ref_paged_decode_attention
from infra2027.types import ModelConfig
from tests.adapters import get_graph_runner, get_page_table, get_paged_kv_cache_tensor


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


def _ref_attn(q, k_cache, v_cache, block_table, context_lens, scale=None):
    return ref_paged_decode_attention(q, k_cache, v_cache, block_table, context_lens, scale=scale)


def _slot(page_id: int, offset: int, page_size: int) -> int:
    return page_id * page_size + offset


def main() -> None:
    assert torch.cuda.is_available(), "Run this benchmark on an NVIDIA GPU (Modal / RunPod)."
    device = torch.device("cuda")
    cfg = ModelConfig(
        vocab_size=256,
        hidden_size=256,
        num_layers=4,
        num_q_heads=8,
        num_kv_heads=4,
        head_dim=32,
        intermediate_size=512,
        max_position_embeddings=2048,
    )
    model = TinyGPULM(cfg, seed=0).to(device).eval()
    page_size = 16
    batch_sizes = [1, 2, 4, 8, 16, 32]
    max_bs = max(batch_sizes)
    ctx_len = 128
    max_pages = math.ceil((ctx_len + 1) / page_size)
    num_pages = max_bs * max_pages + 8

    kv = get_paged_kv_cache_tensor(
        num_layers=cfg.num_layers,
        num_pages=num_pages,
        num_kv_heads=cfg.num_kv_heads,
        page_size=page_size,
        head_dim=cfg.head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    pt = get_page_table(
        max_running_reqs=max_bs,
        max_pages_per_seq=max_pages,
        num_pages=num_pages,
        page_size=page_size,
        device=device,
    )

    rows = []
    page_cursor = 0
    for b in range(max_bs):
        row = pt.allocate_row()
        pages = list(range(page_cursor, page_cursor + max_pages))
        page_cursor += max_pages
        pt.write_pages(row, pages)
        slots = torch.tensor(
            [_slot(pages[i // page_size], i % page_size, page_size) for i in range(ctx_len)],
            dtype=torch.int32,
            device=device,
        )
        toks = torch.randint(0, cfg.vocab_size, (ctx_len,), device=device)
        pos = torch.arange(ctx_len, device=device)
        model.prefill_forward(toks, pos, kv, slots)
        rows.append(row)

    runner = get_graph_runner(
        model,
        kv,
        pt,
        max_bs=max_bs,
        graph_bs_list=batch_sizes,
        device=device,
        attn_fn=_ref_attn,
    )

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"ctx_len={ctx_len}  layers={cfg.num_layers}  hidden={cfg.hidden_size}")
    print(f"{'BS':>4} {'Eager(ms)':>10} {'Graph(ms)':>10} {'Speedup':>8} {'Eager tok/s':>12} {'Graph tok/s':>12}")
    print("-" * 62)

    for bs in batch_sizes:
        input_ids = torch.randint(0, cfg.vocab_size, (bs,), dtype=torch.int32, device=device)
        positions = torch.full((bs,), ctx_len, dtype=torch.int32, device=device)
        block_table = pt.get_block_table(rows[:bs])
        context_lens = torch.full((bs,), ctx_len + 1, dtype=torch.int32, device=device)
        out_slots = torch.tensor(
            [
                _slot(
                    int(block_table[i, ctx_len // page_size].item()),
                    ctx_len % page_size,
                    page_size,
                )
                for i in range(bs)
            ],
            dtype=torch.int32,
            device=device,
        )

        def eager_step(
            _ids=input_ids,
            _pos=positions,
            _bt=block_table,
            _cl=context_lens,
            _os=out_slots,
        ):
            model.decode_forward(
                _ids.long(),
                _pos.long(),
                kv,
                _bt,
                _cl,
                _os,
                attn_fn=_ref_attn,
            )

        def graph_step(
            _ids=input_ids,
            _pos=positions,
            _bt=block_table,
            _cl=context_lens,
            _os=out_slots,
        ):
            runner.replay(_ids, _pos, _bt, _cl, _os)

        eager_ms = benchmark_ms(eager_step)
        graph_ms = benchmark_ms(graph_step)
        speedup = eager_ms / max(graph_ms, 1e-9)
        eager_tps = bs / (eager_ms / 1e3)
        graph_tps = bs / (graph_ms / 1e3)
        print(
            f"{bs:>4} {eager_ms:>10.3f} {graph_ms:>10.3f} {speedup:>8.2f}x "
            f"{eager_tps:>12.1f} {graph_tps:>12.1f}"
        )

    runner.destroy()


if __name__ == "__main__":
    main()
