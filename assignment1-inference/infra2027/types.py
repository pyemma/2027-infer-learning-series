"""Core data structures shared across the inference engine, scheduler, and tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RequestStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    PREEMPTED = "preempted"


@dataclass
class SamplingParams:
    temperature: float = 0.0  # 0.0 = greedy decoding
    max_new_tokens: int = 32
    eos_token_id: int | None = 2


@dataclass
class Request:
    """Represents one inference request managed by the Scheduler."""

    req_id: str
    prompt_ids: list[int]
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    status: RequestStatus = RequestStatus.WAITING

    # Generation & KV state
    output_ids: list[int] = field(default_factory=list)
    computed_tokens: int = 0
    block_table: list[int] = field(default_factory=list)
    prefix_node: Any = None  # RadixNode handle locked while running

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    @property
    def total_len(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def prefill_len(self) -> int:
        """Tokens that must be (re)computed before the next decode step.

        Equals ``prompt_len`` when no outputs exist yet. After preemption with
        existing ``output_ids``, equals ``total_len - 1`` so recompute covers
        ``all_token_ids[:-1]`` and the next step decodes the last output token.
        """
        if not self.output_ids:
            return self.prompt_len
        return self.total_len - 1

    @property
    def is_prefill(self) -> bool:
        return self.computed_tokens < self.prefill_len

    @property
    def remaining_prefill_tokens(self) -> int:
        return max(0, self.prefill_len - self.computed_tokens)

    @property
    def is_finished(self) -> bool:
        if len(self.output_ids) >= self.sampling_params.max_new_tokens:
            return True
        eos = self.sampling_params.eos_token_id
        if eos is not None and self.output_ids and self.output_ids[-1] == eos:
            return True
        return False


@dataclass
class ScheduleBatch:
    """Unified metadata produced by Scheduler.schedule() for one forward step."""

    prefill_reqs: list[Request] = field(default_factory=list)
    prefill_chunk_lens: list[int] = field(default_factory=list)
    decode_reqs: list[Request] = field(default_factory=list)

    # Flattened step inputs (optional helpers populated by Scheduler)
    input_ids: list[int] = field(default_factory=list)
    positions: list[int] = field(default_factory=list)
    is_prefill_mask: list[bool] = field(default_factory=list)

    @property
    def num_prefill_tokens(self) -> int:
        return sum(self.prefill_chunk_lens)

    @property
    def num_decode_tokens(self) -> int:
        return len(self.decode_reqs)

    @property
    def total_tokens(self) -> int:
        return self.num_prefill_tokens + self.num_decode_tokens

    @property
    def is_empty(self) -> bool:
        return self.total_tokens == 0


@dataclass
class StepOutput:
    """Output emitted after executing one scheduled step."""

    req_id: str
    next_token_id: int
    finished: bool


@dataclass
class ModelConfig:
    """Lightweight Transformer/MoE configuration for unit & end-to-end testing."""

    vocab_size: int = 256
    hidden_size: int = 64
    num_layers: int = 2
    num_q_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int = 16
    intermediate_size: int = 128
    num_experts: int = 4
    top_k: int = 2
    max_position_embeddings: int = 2048
