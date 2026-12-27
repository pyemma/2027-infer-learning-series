"""Part 2 Tests: Continuous Batching, Chunked Prefill, Preemption & Overlap."""

from __future__ import annotations

import pytest

from infra2027.types import Request, SamplingParams
from tests.adapters import get_kv_cache_pool, get_overlap_executor, get_radix_cache, get_scheduler


@pytest.mark.cpu
def test_scheduler_token_budget_and_chunked_prefill() -> None:
    pool = get_kv_cache_pool(num_pages=64, block_size=16)
    radix = get_radix_cache(kv_pool=pool, block_size=16)
    sched = get_scheduler(
        kv_pool=pool,
        radix_cache=radix,
        max_num_batched_tokens=64,
        chunked_prefill_size=32,
    )

    r1 = Request(req_id="r1", prompt_ids=list(range(10, 90)), sampling_params=SamplingParams(max_new_tokens=4))
    r2 = Request(req_id="r2", prompt_ids=list(range(20, 70)), sampling_params=SamplingParams(max_new_tokens=4))
    sched.add_request(r1)
    sched.add_request(r2)

    steps = 0
    while sched.has_unfinished_requests() and steps < 50:
        batch = sched.schedule()
        assert batch.total_tokens <= 64
        for clen in batch.prefill_chunk_lens:
            assert 1 <= clen <= 32
        next_tokens: dict[str, int] = {}
        for req, clen in zip(batch.prefill_reqs, batch.prefill_chunk_lens):
            if req.computed_tokens + clen >= req.prompt_len:
                next_tokens[req.req_id] = 7
        for req in batch.decode_reqs:
            next_tokens[req.req_id] = 7
        sched.update_after_step(batch, next_tokens)
        steps += 1

    assert not sched.has_unfinished_requests()
    assert len(r1.output_ids) == 4
    assert len(r2.output_ids) == 4


@pytest.mark.cpu
def test_scheduler_preemption_on_kv_exhaustion() -> None:
    # Tight KV pool: 4 pages of 16 tokens = 64 tokens total.
    # Two requests of 32 prompt tokens + 16 decode tokens = 96 > 64 -> forces preemption!
    pool = get_kv_cache_pool(num_pages=4, block_size=16)
    sched = get_scheduler(
        kv_pool=pool,
        radix_cache=None,
        max_num_batched_tokens=64,
        chunked_prefill_size=32,
    )

    r1 = Request(req_id="r1", prompt_ids=[1] * 32, sampling_params=SamplingParams(max_new_tokens=16, eos_token_id=None))
    r2 = Request(req_id="r2", prompt_ids=[2] * 32, sampling_params=SamplingParams(max_new_tokens=16, eos_token_id=None))
    sched.add_request(r1)
    sched.add_request(r2)

    steps = 0
    while sched.has_unfinished_requests() and steps < 100:
        batch = sched.schedule()
        next_tokens = {}
        for req, clen in zip(batch.prefill_reqs, batch.prefill_chunk_lens):
            if req.computed_tokens + clen >= req.prompt_len:
                next_tokens[req.req_id] = 5
        for req in batch.decode_reqs:
            next_tokens[req.req_id] = 5
        sched.update_after_step(batch, next_tokens)
        steps += 1

    assert not sched.has_unfinished_requests()
    assert len(r1.output_ids) == 16
    assert len(r2.output_ids) == 16
    assert pool.num_free_pages() == 4


@pytest.mark.cpu
def test_overlap_executor_exact_stop_semantics() -> None:
    pool = get_kv_cache_pool(num_pages=32, block_size=16)
    sched = get_scheduler(kv_pool=pool, radix_cache=None, max_num_batched_tokens=64, chunked_prefill_size=32)
    req = Request(req_id="ov1", prompt_ids=[3, 4, 5, 6], sampling_params=SamplingParams(max_new_tokens=10, eos_token_id=99))
    sched.add_request(req)

    counter = {"n": 0}

    def fake_step(batch):
        out = {}
        for r, clen in zip(batch.prefill_reqs, batch.prefill_chunk_lens):
            if r.computed_tokens + clen >= r.prompt_len:
                counter["n"] += 1
                out[r.req_id] = 99 if counter["n"] == 3 else 10 + counter["n"]
        for r in batch.decode_reqs:
            counter["n"] += 1
            out[r.req_id] = 99 if counter["n"] == 3 else 10 + counter["n"]
        return out

    executor = get_overlap_executor(sched, fake_step)
    results = executor.run_to_completion()
    assert results["ov1"] == [11, 12, 99]
