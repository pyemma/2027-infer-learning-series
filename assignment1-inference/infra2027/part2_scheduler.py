"""Part 2: Continuous Batching, Chunked Prefill & Overlap Scheduling.

Fill in the methods marked with `raise NotImplementedError`.
See docs/assignment1_handout.md (Section 3) for invariants and hints.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from infra2027.part1_kv_cache import KVCachePool, RadixCache
from infra2027.types import Request, ScheduleBatch


class Scheduler:
    """Token-budgeted continuous batching scheduler with chunked prefill and preemption.

    Invariants:
        - Every scheduled batch obeys:
          batch.num_prefill_tokens + batch.num_decode_tokens <= max_num_batched_tokens
        - Running decode requests are prioritized first (1 token each); remaining token
          budget is split across waiting/in-progress prefill chunks.
        - On KV page exhaustion (after attempting `radix_cache.evict`), preempt a running
          request (LIFO), free its KV pages, and re-queue it into `waiting`.
        - Prefill / preemption contract (see ``Request.prefill_len``):
          keep ``output_ids`` on preemption, reset ``computed_tokens`` to 0, and
          recompute through ``prefill_len``. A prefill chunk is
          ``all_token_ids[computed_tokens : computed_tokens + chunk_len]``.
          When the chunk reaches ``prefill_len``, emit a sampled token only if
          ``output_ids`` is empty; otherwise the next step decodes the last
          existing output token (no sample on the recompute boundary).
    """

    def __init__(
        self,
        kv_pool: KVCachePool,
        radix_cache: RadixCache | None = None,
        max_num_batched_tokens: int = 512,
        chunked_prefill_size: int = 256,
        max_running_requests: int = 64,
    ) -> None:
        self.kv_pool = kv_pool
        self.radix_cache = radix_cache
        self.max_num_batched_tokens = max_num_batched_tokens
        self.chunked_prefill_size = chunked_prefill_size
        self.max_running_requests = max_running_requests
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        raise NotImplementedError("Part 2A: Initialize Scheduler state")

    def add_request(self, req: Request) -> None:
        """Enqueue a newly arrived request into the waiting queue."""
        raise NotImplementedError("Part 2A: Implement Scheduler.add_request")

    def has_unfinished_requests(self) -> bool:
        """Return True if any request remains in waiting or running."""
        return bool(self.waiting or self.running)

    def schedule(self) -> ScheduleBatch:
        """Produce the next ScheduleBatch respecting token budget and KV capacity."""
        raise NotImplementedError("Part 2A: Implement Scheduler.schedule")

    def update_after_step(self, batch: ScheduleBatch, next_tokens: dict[str, int]) -> None:
        """Advance request states (`computed_tokens`, `output_ids`, finished/RadixCache insert)."""
        raise NotImplementedError("Part 2A: Implement Scheduler.update_after_step")


class OverlapExecutor:
    """Overlaps step (t+1) CPU scheduling with step (t) GPU execution.

    Must guarantee exact stop-condition semantics (no extra tokens past EOS or max_new_tokens).
    """

    def __init__(
        self,
        scheduler: Scheduler,
        step_fn: Callable[[ScheduleBatch], dict[str, int]],
    ) -> None:
        self.scheduler = scheduler
        self.step_fn = step_fn
        raise NotImplementedError("Part 2B: Initialize OverlapExecutor (stream / double buffer)")

    def run_to_completion(self, max_steps: int = 10_000) -> dict[str, list[int]]:
        """Execute scheduled batches with 1-step-ahead CPU/GPU overlap until done."""
        raise NotImplementedError("Part 2B: Implement OverlapExecutor.run_to_completion")
