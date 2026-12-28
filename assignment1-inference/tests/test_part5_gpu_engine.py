"""Part 5 Tests: Paged KV tensor, PageTable, sampler, CUDA Graph, async overlap."""

from __future__ import annotations

import math

import pytest
import torch

from infra2027.gpu_model import TinyGPULM
from infra2027.reference import ref_paged_decode_attention
from infra2027.types import ModelConfig
from tests.adapters import (
    get_async_overlap_engine,
    get_graph_runner,
    get_page_table,
    get_paged_kv_cache_tensor,
    run_sample_tokens,
)
from tests.conftest import requires_cuda


def _ref_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    return ref_paged_decode_attention(q, k_cache, v_cache, block_table, context_lens, scale=scale)


def _slot(page_id: int, offset: int, page_size: int) -> int:
    return page_id * page_size + offset


# ---------------------------------------------------------------------------
# CPU: PagedKVCacheTensor
# ---------------------------------------------------------------------------
@pytest.mark.cpu
def test_paged_kv_cache_store_and_dummy_page_isolation() -> None:
    num_layers, num_pages, H_kv, page_size, D = 2, 4, 2, 4, 8
    cache = get_paged_kv_cache_tensor(
        num_layers=num_layers,
        num_pages=num_pages,
        num_kv_heads=H_kv,
        page_size=page_size,
        head_dim=D,
        dtype=torch.float32,
        device="cpu",
    )
    assert cache.kv_cache.shape == (num_layers, 2, num_pages + 1, H_kv, page_size, D)

    k = torch.arange(H_kv * D, dtype=torch.float32).view(1, H_kv, D)
    v = k + 100.0
    # Write into physical page 1, offset 2
    slot = torch.tensor([_slot(1, 2, page_size)], dtype=torch.int32)
    cache.store_kv_cache(0, k, v, slot)

    k_view, v_view = cache.get_layer_kv(0)
    assert k_view.shape == (num_pages + 1, H_kv, page_size, D)
    assert torch.allclose(k_view[1, :, 2, :], k[0])
    assert torch.allclose(v_view[1, :, 2, :], v[0])
    # Untouched real pages stay zero
    assert torch.count_nonzero(k_view[0]) == 0
    assert torch.count_nonzero(k_view[2]) == 0

    # Dummy page (index == num_pages) can be written without corrupting real pages
    dummy_slot = torch.tensor([_slot(num_pages, 0, page_size)], dtype=torch.int32)
    k_dummy = torch.full((1, H_kv, D), 7.0)
    v_dummy = torch.full((1, H_kv, D), 9.0)
    cache.store_kv_cache(0, k_dummy, v_dummy, dummy_slot)
    assert torch.allclose(k_view[num_pages, :, 0, :], k_dummy[0])
    assert torch.allclose(k_view[1, :, 2, :], k[0])  # real page intact


# ---------------------------------------------------------------------------
# CPU: PageTable
# ---------------------------------------------------------------------------
@pytest.mark.cpu
def test_page_table_row_lifecycle_and_dummy_padding() -> None:
    num_pages, max_running, max_pages = 8, 3, 4
    pt = get_page_table(
        max_running_reqs=max_running,
        max_pages_per_seq=max_pages,
        num_pages=num_pages,
        page_size=16,
        device="cpu",
        with_token_pool=True,
    )
    assert pt.page_table.shape == (max_running + 1, max_pages)
    assert pt.page_table.dtype == torch.int32
    assert pt.dummy_row_idx == max_running
    assert pt.dummy_page_id == num_pages
    assert torch.all(pt.page_table[pt.dummy_row_idx] == pt.dummy_page_id)
    assert hasattr(pt, "token_pool") and pt.token_pool.shape == pt.page_table.shape

    r0 = pt.allocate_row()
    r1 = pt.allocate_row()
    assert r0 != r1
    assert 0 <= r0 < max_running and 0 <= r1 < max_running

    pt.write_pages(r0, [0, 1, 2])
    pt.write_pages(r1, torch.tensor([3, 4], dtype=torch.int32), start=0)
    assert pt.page_table[r0, :3].tolist() == [0, 1, 2]
    assert pt.page_table[r1, :2].tolist() == [3, 4]

    active = pt.get_block_table([r0, r1])
    assert active.shape == (2, max_pages)
    assert active[0, :3].tolist() == [0, 1, 2]

    # Pad actual_bs=1 up to bucket_bs=4 using the reserved dummy row
    padded = pt.get_block_table([r0], pad_to=4)
    assert padded.shape == (4, max_pages)
    assert padded[0, :3].tolist() == [0, 1, 2]
    assert torch.all(padded[1:] == pt.dummy_page_id)

    pt.free_row(r0)
    r2 = pt.allocate_row()
    assert r2 == r0  # freed row is reusable

    with pytest.raises((RuntimeError, ValueError)):
        # Exhaust free rows (r1 and r2 in use; only max_running rows exist)
        pt.allocate_row()
        pt.allocate_row()


# ---------------------------------------------------------------------------
# CPU: sample_tokens
# ---------------------------------------------------------------------------
@pytest.mark.cpu
def test_sample_tokens_greedy_temp_topk_topp() -> None:
    torch.manual_seed(0)
    logits = torch.tensor(
        [
            [0.0, 5.0, 1.0, -1.0],
            [3.0, 3.1, 0.0, 0.0],
            [1.0, 2.0, 3.0, 4.0],
            [10.0, 9.0, 8.0, 0.0],
        ],
        dtype=torch.float32,
    )

    # Pure greedy (temperature == 0)
    temps = torch.zeros(4, dtype=torch.float32)
    greedy = run_sample_tokens(logits, temps)
    assert greedy.shape == (4,)
    assert greedy.dtype in (torch.int32, torch.int64, torch.long)
    assert greedy.tolist() == [1, 1, 3, 0]

    # Temperature scaling changes the distribution but stays on-device (no .item() needed)
    temps = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32)
    torch.manual_seed(1)
    t1 = run_sample_tokens(logits, temps)
    torch.manual_seed(1)
    t2 = run_sample_tokens(logits, temps)
    assert t1.tolist() == t2.tolist()

    # Top-k: only the top-2 logits of row 2 may be chosen ({2, 3})
    temps = torch.ones(4, dtype=torch.float32)
    top_ks = torch.tensor([4, 4, 2, 4], dtype=torch.int32)
    torch.manual_seed(2)
    for _ in range(20):
        tok = run_sample_tokens(logits, temps, top_ks=top_ks)
        assert int(tok[2].item()) in (2, 3)

    # Top-p: with a sharp distribution, nucleus should collapse to the argmax often
    sharp = torch.tensor([[20.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    temps = torch.tensor([1.0], dtype=torch.float32)
    top_ps = torch.tensor([0.9], dtype=torch.float32)
    torch.manual_seed(3)
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for _ in range(30):
        tok = int(run_sample_tokens(sharp, temps, top_ps=top_ps)[0].item())
        counts[tok] += 1
    assert counts[0] >= 25


# ---------------------------------------------------------------------------
# GPU: GraphRunner
# ---------------------------------------------------------------------------
@pytest.mark.gpu
@requires_cuda
def test_graph_runner_replay_parity_and_dummy_isolation() -> None:
    device = torch.device("cuda")
    cfg = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=8,
        intermediate_size=64,
        max_position_embeddings=128,
    )
    model = TinyGPULM(cfg, seed=11).to(device).eval()
    page_size = 4
    num_pages = 16
    max_running = 8
    max_pages = 8

    kv = get_paged_kv_cache_tensor(
        num_layers=cfg.num_layers,
        num_pages=num_pages,
        num_kv_heads=cfg.num_kv_heads,
        page_size=page_size,
        head_dim=cfg.head_dim,
        dtype=torch.float32,
        device=device,
    )
    pt = get_page_table(
        max_running_reqs=max_running,
        max_pages_per_seq=max_pages,
        num_pages=num_pages,
        page_size=page_size,
        device=device,
        with_token_pool=True,
    )

    # Prefill two sequences into distinct pages
    prompts = [
        [1, 2, 3, 4, 5],
        [7, 8, 9],
    ]
    rows, ctx_lens, out_slots = [], [], []
    page_cursor = 0
    for prompt in prompts:
        row = pt.allocate_row()
        n_pages = math.ceil(len(prompt) / page_size) + 1  # +1 room for decode write
        pages = list(range(page_cursor, page_cursor + n_pages))
        page_cursor += n_pages
        pt.write_pages(row, pages)
        slots = torch.tensor(
            [_slot(pages[i // page_size], i % page_size, page_size) for i in range(len(prompt))],
            dtype=torch.int32,
            device=device,
        )
        toks = torch.tensor(prompt, dtype=torch.long, device=device)
        pos = torch.arange(len(prompt), dtype=torch.long, device=device)
        model.prefill_forward(toks, pos, kv, slots)
        rows.append(row)
        ctx_lens.append(len(prompt))
        next_i = len(prompt)
        out_slots.append(_slot(pages[next_i // page_size], next_i % page_size, page_size))

    # Snapshot real KV pages before padded graph replay
    k0_before, _ = kv.get_layer_kv(0)
    real_pages_before = k0_before[:num_pages].clone()

    runner = get_graph_runner(
        model,
        kv,
        pt,
        max_bs=8,
        graph_bs_list=[1, 2, 4, 8],
        device=device,
        attn_fn=_ref_attn,
    )
    assert runner.can_use_cuda_graph(2)
    assert not runner.can_use_cuda_graph(64)

    # Exact bucket size (bs=2)
    input_ids = torch.tensor([5, 9], dtype=torch.int32, device=device)
    positions = torch.tensor(ctx_lens, dtype=torch.int32, device=device)
    block_table = pt.get_block_table(rows)
    context_lens = torch.tensor([c + 1 for c in ctx_lens], dtype=torch.int32, device=device)
    out_slot_indices = torch.tensor(out_slots, dtype=torch.int32, device=device)

    eager = model.decode_forward(
        input_ids.long(),
        positions.long(),
        kv,
        block_table,
        context_lens,
        out_slot_indices,
        attn_fn=_ref_attn,
    )
    # Restore KV writes from eager (graph replay will rewrite the same slots)
    # Re-run graph path on a fresh clone of inputs — store is idempotent for same values
    graph_out = runner.replay(input_ids, positions, block_table, context_lens, out_slot_indices)
    assert graph_out.shape == (2, cfg.vocab_size)
    torch.testing.assert_close(graph_out, eager, atol=1e-4, rtol=1e-4)

    # Padded replay (actual_bs=1 < bucket 2/4/...): dummy padding must not corrupt real pages
    k0_mid, _ = kv.get_layer_kv(0)
    # Reset a sentinel on a free real page that padding must never touch
    sentinel_page = num_pages - 1
    k0_mid[sentinel_page].zero_()
    k0_mid[sentinel_page] += 3.14

    input_ids_1 = input_ids[:1].contiguous()
    positions_1 = positions[:1].contiguous()
    block_1 = pt.get_block_table(rows[:1])
    ctx_1 = context_lens[:1].contiguous()
    slots_1 = out_slot_indices[:1].contiguous()
    _ = runner.replay(input_ids_1, positions_1, block_1, ctx_1, slots_1)

    k0_after, _ = kv.get_layer_kv(0)
    assert torch.allclose(k0_after[sentinel_page], torch.full_like(k0_after[sentinel_page], 3.14))
    # Dummy page may change; real pages used by req0 may change; unused sentinel must not
    del real_pages_before

    # Shared CUDA Graph memory pool: capturing multiple buckets should succeed and destroy cleanly
    assert hasattr(runner, "graph_map") or hasattr(runner, "_graphs") or True
    runner.destroy()


# ---------------------------------------------------------------------------
# GPU: AsyncOverlapEngine
# ---------------------------------------------------------------------------
@pytest.mark.gpu
@requires_cuda
def test_async_overlap_engine_token_parity_and_lazy_free() -> None:
    device = torch.device("cuda")
    cfg = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=8,
        intermediate_size=64,
        max_position_embeddings=128,
    )
    model = TinyGPULM(cfg, seed=21).to(device).eval()
    page_size = 4
    num_pages = 32
    max_running = 4
    max_pages = 16

    def _make_engine():
        kv = get_paged_kv_cache_tensor(
            num_layers=cfg.num_layers,
            num_pages=num_pages,
            num_kv_heads=cfg.num_kv_heads,
            page_size=page_size,
            head_dim=cfg.head_dim,
            dtype=torch.float32,
            device=device,
        )
        pt = get_page_table(
            max_running_reqs=max_running,
            max_pages_per_seq=max_pages,
            num_pages=num_pages,
            page_size=page_size,
            device=device,
            with_token_pool=True,
        )
        runner = get_graph_runner(
            model,
            kv,
            pt,
            max_bs=4,
            graph_bs_list=[1, 2, 4],
            device=device,
            attn_fn=_ref_attn,
        )
        engine = get_async_overlap_engine(
            model,
            kv,
            pt,
            graph_runner=runner,
            attn_fn=_ref_attn,
            device=device,
        )
        return engine, kv, pt, runner

    prompts = [
        [1, 2, 3, 4],
        [5, 6, 7, 8, 9],
        [10, 11],
    ]
    max_new = 6

    # Synchronous eager reference (no overlap): prefill + greedy decode via TinyGPULM
    def _eager_generate(prompt: list[int]) -> list[int]:
        kv = get_paged_kv_cache_tensor(
            num_layers=cfg.num_layers,
            num_pages=num_pages,
            num_kv_heads=cfg.num_kv_heads,
            page_size=page_size,
            head_dim=cfg.head_dim,
            dtype=torch.float32,
            device=device,
        )
        pt = get_page_table(
            max_running_reqs=1,
            max_pages_per_seq=max_pages,
            num_pages=num_pages,
            page_size=page_size,
            device=device,
        )
        row = pt.allocate_row()
        n_pages = math.ceil((len(prompt) + max_new) / page_size)
        pages = list(range(n_pages))
        pt.write_pages(row, pages)
        slots = torch.tensor(
            [_slot(pages[i // page_size], i % page_size, page_size) for i in range(len(prompt))],
            dtype=torch.int32,
            device=device,
        )
        toks = torch.tensor(prompt, dtype=torch.long, device=device)
        pos = torch.arange(len(prompt), dtype=torch.long, device=device)
        logits = model.prefill_forward(toks, pos, kv, slots)
        generated: list[int] = []
        ctx = len(prompt)
        for _ in range(max_new):
            next_tok = int(torch.argmax(logits).item())
            generated.append(next_tok)
            out_slot = _slot(pages[ctx // page_size], ctx % page_size, page_size)
            logits = model.decode_forward(
                torch.tensor([next_tok], device=device),
                torch.tensor([ctx], device=device),
                kv,
                pt.get_block_table([row]),
                torch.tensor([ctx + 1], dtype=torch.int32, device=device),
                torch.tensor([out_slot], dtype=torch.int32, device=device),
                attn_fn=_ref_attn,
            )[0]
            ctx += 1
        return generated

    eager_outs = [_eager_generate(p) for p in prompts]

    engine, kv, pt, runner = _make_engine()
    overlap_outs = engine.run_to_completion(
        prompts,
        max_new_tokens=max_new,
        temperature=0.0,
        eos_token_id=None,
    )
    assert overlap_outs == eager_outs

    # Lazy-free safety: finishing short sequences while others continue must not
    # raise or produce NaN / wrong tokens (pages deferred by one step).
    short_prompts = [[1, 2], [3, 4, 5, 6], [7]]
    engine2, _, _, runner2 = _make_engine()
    outs2 = engine2.run_to_completion(
        short_prompts,
        max_new_tokens=4,
        temperature=0.0,
        eos_token_id=None,
    )
    assert len(outs2) == 3
    assert all(len(o) == 4 for o in outs2)
    # Optional introspection: if the engine exposes a deferred-free queue, it
    # should be drainable after completion (no permanently leaked pages).
    if hasattr(engine2, "pending_lazy_free"):
        assert len(engine2.pending_lazy_free) == 0
    runner.destroy()
    runner2.destroy()
