"""Part 2 Tests: Continuous Batching, Chunked Prefill, Preemption & Overlap."""

from __future__ import annotations

import pytest

from infra2027.types import Request, SamplingParams
from tests.adapters import get_kv_cache_pool, get_overlap_executor, get_radix_cache, get_scheduler


def _token_at(req: Request, next_pos: int) -> int:
    """Position-dependent fake token so duplicates/gaps show up in assertions."""
    salt = sum(ord(c) for c in req.req_id) * 17
    return 50 + (salt + next_pos) % 180


def _fake_next_tokens(batch) -> dict[str, int]:
    """Executor contract: sample on prefill only when output_ids is empty."""
    next_tokens: dict[str, int] = {}
    for req, clen in zip(batch.prefill_reqs, batch.prefill_chunk_lens):
        if req.computed_tokens + clen >= req.prefill_len and not req.output_ids:
            next_tokens[req.req_id] = _token_at(req, req.prefill_len)
    for req in batch.decode_reqs:
        next_tokens[req.req_id] = _token_at(req, req.total_len)
    return next_tokens


def _expected_outputs(req: Request, max_new: int) -> list[int]:
    return [_token_at(req, req.prompt_len + i) for i in range(max_new)]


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

    r1 = Request(req_id="r1", prompt_ids=list(range(10, 90)), sampling_params=SamplingParams(max_new_tokens=4, eos_token_id=None))
    r2 = Request(req_id="r2", prompt_ids=list(range(20, 70)), sampling_params=SamplingParams(max_new_tokens=4, eos_token_id=None))
    sched.add_request(r1)
    sched.add_request(r2)

    steps = 0
    while sched.has_unfinished_requests() and steps < 50:
        batch = sched.schedule()
        assert batch.total_tokens <= 64
        for clen in batch.prefill_chunk_lens:
            assert 1 <= clen <= 32
        sched.update_after_step(batch, _fake_next_tokens(batch))
        steps += 1

    assert not sched.has_unfinished_requests()
    assert r1.output_ids == _expected_outputs(r1, 4)
    assert r2.output_ids == _expected_outputs(r2, 4)


@pytest.mark.cpu
def test_scheduler_preemption_on_kv_exhaustion() -> None:
    """Force LIFO preemption only after several decode steps.

    Prompts end mid-page (24 tokens, block_size=16) so each request keeps 8 free
    slots in its last page after prefill. With 4 pages total, both requests can
    run concurrently (2 pages each) and decode for a while before either needs a
    3rd page — at which point the pool is empty and a correct decode-first
    scheduler must preempt a request that already has >= 2 outputs.
    """
    block_size = 16
    pool = get_kv_cache_pool(num_pages=4, block_size=block_size)
    sched = get_scheduler(
        kv_pool=pool,
        radix_cache=None,
        max_num_batched_tokens=64,
        chunked_prefill_size=32,
    )

    prompt_len = 24  # mid-page: 8 decode tokens fit before needing a new page
    max_new = 12  # 24+12=36 -> 3 pages each -> 6 > 4, so preemption is required
    r1 = Request(
        req_id="r1",
        prompt_ids=[1] * prompt_len,
        sampling_params=SamplingParams(max_new_tokens=max_new, eos_token_id=None),
    )
    r2 = Request(
        req_id="r2",
        prompt_ids=[2] * prompt_len,
        sampling_params=SamplingParams(max_new_tokens=max_new, eos_token_id=None),
    )
    sched.add_request(r1)
    sched.add_request(r2)

    saw_preemption = False
    recompute_covered_prior_outputs = False
    min_outputs_at_preempt = None

    steps = 0
    while sched.has_unfinished_requests() and steps < 200:
        batch = sched.schedule()
        for req, clen in zip(batch.prefill_reqs, batch.prefill_chunk_lens):
            # Preemption leaves output_ids intact and resets computed_tokens.
            if req.output_ids and req.computed_tokens == 0:
                saw_preemption = True
                min_outputs_at_preempt = (
                    len(req.output_ids)
                    if min_outputs_at_preempt is None
                    else min(min_outputs_at_preempt, len(req.output_ids))
                )
                assert len(req.output_ids) >= 2, (
                    "preemption should happen only after mid-page decode slack; "
                    f"got {len(req.output_ids)} output(s)"
                )

            chunk_start = req.computed_tokens
            chunk_end = req.computed_tokens + clen
            # Recompute must cover previously generated tokens (all but the last).
            if req.output_ids:
                lo = max(chunk_start, req.prompt_len)
                hi = min(chunk_end, req.prefill_len)
                if lo < hi:
                    segment = req.all_token_ids[lo:hi]
                    out_lo = lo - req.prompt_len
                    out_hi = hi - req.prompt_len
                    assert segment == req.output_ids[out_lo:out_hi]
                    recompute_covered_prior_outputs = True

        sched.update_after_step(batch, _fake_next_tokens(batch))
        steps += 1

    assert saw_preemption, "expected at least one preemption under the tight KV pool"
    assert min_outputs_at_preempt is not None and min_outputs_at_preempt >= 2
    assert recompute_covered_prior_outputs, "recompute prefill must cover prior output tokens"
    assert not sched.has_unfinished_requests()
    assert r1.output_ids == _expected_outputs(r1, max_new)
    assert r2.output_ids == _expected_outputs(r2, max_new)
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
            if r.computed_tokens + clen >= r.prefill_len and not r.output_ids:
                counter["n"] += 1
                out[r.req_id] = 99 if counter["n"] == 3 else 10 + counter["n"]
        for r in batch.decode_reqs:
            counter["n"] += 1
            out[r.req_id] = 99 if counter["n"] == 3 else 10 + counter["n"]
        return out

    executor = get_overlap_executor(sched, fake_step)
    results = executor.run_to_completion()
    assert results["ov1"] == [11, 12, 99]
