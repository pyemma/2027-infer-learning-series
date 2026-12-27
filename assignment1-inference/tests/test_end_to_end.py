"""End-to-End Integration Test: MiniSGLangEngine greedy equivalence vs sequential baseline."""

from __future__ import annotations

import pytest

from infra2027.engine import MiniSGLangEngine
from infra2027.model import ToyMiniLM
from infra2027.types import ModelConfig, Request, RequestStatus, SamplingParams, ScheduleBatch
from tests.adapters import get_kv_cache_pool, get_radix_cache, get_scheduler


@pytest.mark.cpu
def test_end_to_end_greedy_equivalence_with_shared_prefixes() -> None:
    model = ToyMiniLM(ModelConfig(), seed=123)
    pool = get_kv_cache_pool(num_pages=128, block_size=16)
    radix = get_radix_cache(kv_pool=pool, block_size=16)
    sched = get_scheduler(
        kv_pool=pool,
        radix_cache=radix,
        max_num_batched_tokens=64,
        chunked_prefill_size=16,
    )
    engine = MiniSGLangEngine(model=model, scheduler=sched, device="cpu")

    shared_sys = list(range(10, 42))  # 32-token shared system prompt
    prompts = {
        "req_0": shared_sys + [50, 51, 52, 53, 54],
        "req_1": shared_sys + [60, 61, 62, 63, 64, 65, 66],
        "req_2": list(range(70, 115)),  # completely distinct prompt
    }

    max_new = 12
    for rid, p in prompts.items():
        engine.add_request(rid, p, SamplingParams(temperature=0.0, max_new_tokens=max_new, eos_token_id=None))

    batched_out = engine.run_to_completion()

    for rid, p in prompts.items():
        seq_ref = model.generate_sequential_greedy(p, max_new_tokens=max_new, eos_token_id=None, device="cpu")
        assert batched_out[rid] == seq_ref, f"Mismatch for {rid}: {batched_out[rid]} != {seq_ref}"


class _PreemptRecomputeScheduler:
    """Test-double scheduler that forces one preemption + recompute cycle.

    Does not implement the student Scheduler. Used only to verify MiniSGLangEngine
    discards stale KV and follows the prefill_len sampling contract.
    """

    def __init__(self, chunk_size: int = 4) -> None:
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.chunk_size = chunk_size
        self._preempted_once = False
        self._decode_steps_before_preempt = 2

    def add_request(self, req: Request) -> None:
        req.status = RequestStatus.WAITING
        self.waiting.append(req)

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> ScheduleBatch:
        if self.waiting and not self.running:
            req = self.waiting.pop(0)
            req.status = RequestStatus.RUNNING
            self.running.append(req)

        if not self.running:
            return ScheduleBatch()

        req = self.running[0]
        if req.is_prefill:
            clen = min(self.chunk_size, req.remaining_prefill_tokens)
            return ScheduleBatch(prefill_reqs=[req], prefill_chunk_lens=[clen])
        return ScheduleBatch(decode_reqs=[req])

    def update_after_step(self, batch: ScheduleBatch, next_tokens: dict[str, int]) -> None:
        for req, clen in zip(batch.prefill_reqs, batch.prefill_chunk_lens):
            req.computed_tokens += clen
            if req.req_id in next_tokens:
                req.output_ids.append(next_tokens[req.req_id])
            if req.is_finished:
                req.status = RequestStatus.FINISHED
                self.running.remove(req)

        for req in batch.decode_reqs:
            if req.req_id in next_tokens:
                req.output_ids.append(next_tokens[req.req_id])
            # After a few decode steps, simulate preemption: free KV (engine-side
            # stale) by resetting computed_tokens while keeping output_ids.
            if (
                not self._preempted_once
                and len(req.output_ids) >= self._decode_steps_before_preempt
                and not req.is_finished
            ):
                self._preempted_once = True
                req.computed_tokens = 0
                req.status = RequestStatus.WAITING
                self.running.remove(req)
                self.waiting.append(req)
                continue
            if req.is_finished:
                req.status = RequestStatus.FINISHED
                self.running.remove(req)


@pytest.mark.cpu
def test_engine_handles_preempted_recompute_with_stale_kv() -> None:
    """Scaffolding check: MiniSGLangEngine recovers after preemption without student Scheduler."""
    model = ToyMiniLM(ModelConfig(), seed=7)
    prompt = list(range(20, 36))  # 16 tokens
    max_new = 6
    sched = _PreemptRecomputeScheduler(chunk_size=4)
    engine = MiniSGLangEngine(model=model, scheduler=sched, device="cpu")
    engine.add_request("p1", prompt, SamplingParams(temperature=0.0, max_new_tokens=max_new, eos_token_id=None))

    out = engine.run_to_completion()
    assert sched._preempted_once
    ref = model.generate_sequential_greedy(prompt, max_new_tokens=max_new, eos_token_id=None, device="cpu")
    assert out["p1"] == ref
    assert len(out["p1"]) == max_new
