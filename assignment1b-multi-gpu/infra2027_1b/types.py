"""Shared dataclasses for TP, DP-Attention + EP-MoE, and PD disaggregation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TPInfo:
    """Tensor-parallel rank identity inside a 2-rank (or N-rank) TP group.

    Attributes:
        rank: Local rank in ``[0, world_size)``.
        world_size: Number of ranks in the TP process group (Assignment 1B uses 2).
        group: Optional ``torch.distributed.ProcessGroup``. When ``None``,
            collective ops should use the default process group.
    """

    rank: int
    world_size: int
    group: Any = None

    def __post_init__(self) -> None:
        if self.world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {self.world_size}")
        if not (0 <= self.rank < self.world_size):
            raise ValueError(f"rank {self.rank} out of range for world_size={self.world_size}")


@dataclass
class BatchMeta:
    """Minimal batch metadata broadcast by the SPMD scheduler (rank 0 -> all).

    Attributes:
        batch_size: Number of sequences in this step (before dummy padding).
        seq_lens: Per-sequence context lengths (decode) or prefill chunk lengths.
        request_ids: Stable request identifiers used for bookkeeping.
        is_prefill: Whether this step is a (chunked) prefill vs pure decode.
    """

    batch_size: int
    seq_lens: list[int] = field(default_factory=list)
    request_ids: list[str] = field(default_factory=list)
    is_prefill: bool = False


@dataclass
class SPMDStepMeta:
    """Per-step SPMD metadata after broadcast + local padding for CUDA Graph.

    Attributes:
        batch_meta: The broadcast ``BatchMeta`` (unpadded).
        padded_batch_size: Bucket size used for CUDA Graph capture / replay
            (``padded_batch_size >= batch_meta.batch_size``).
        pad_mask: Boolean mask of length ``padded_batch_size`` where ``True``
            marks real (non-dummy) rows.
    """

    batch_meta: BatchMeta
    padded_batch_size: int
    pad_mask: list[bool] = field(default_factory=list)


@dataclass
class EPDispatchMeta:
    """Routing / all-to-all metadata for EP MoE dispatch and combine.

    Attributes:
        num_experts: Global expert count (must be divisible by ``ep_size``).
        ep_size: Number of expert-parallel ranks (Assignment 1B uses 2).
        top_k: Experts selected per token.
        tokens_per_rank: Length-``ep_size`` list: how many tokens each rank
            sends into the all-to-all (after top-k expansion, before padding).
        tokens_per_expert: Length-``num_experts`` list: tokens assigned to each
            expert globally for this step (used by redundant expert placement).
        expert_ids: Selected expert ids for the local batch,
            shape ``[num_local_tokens, top_k]``.
        recv_expert_ids: Expert id per row of the post-dispatch buffer on this
            rank, shape ``[T_recv]`` (int64). Required by local grouped GEMM.
        send_splits / recv_splits: Per-peer token counts for
            ``all_to_all_single`` (length ``ep_size``).
        restore_index: Optional inverse permutation used by ``combine`` to
            scatter results back to ``[T_local, top_k, hidden]`` then reduce.
    """

    num_experts: int
    ep_size: int
    top_k: int
    tokens_per_rank: list[int] = field(default_factory=list)
    tokens_per_expert: list[int] = field(default_factory=list)
    expert_ids: Any = None
    recv_expert_ids: Any = None
    send_splits: list[int] = field(default_factory=list)
    recv_splits: list[int] = field(default_factory=list)
    restore_index: Any = None


@dataclass
class KVPageSlice:
    """One contiguous KV page region transferred from Prefill to Decode.

    Attributes:
        layer_id: Transformer layer index.
        page_ids: Physical page ids in the Prefill (source) paged KV pool.
        num_tokens: Valid tokens packed into these pages (may be < pages * block_size).
        block_size: Tokens per physical page.
    """

    layer_id: int
    page_ids: list[int]
    num_tokens: int
    block_size: int = 16


@dataclass
class KVTransferRequest:
    """Descriptor for a Prefill -> Decode KV (+ first-token) push.

    Attributes:
        request_id: Stable request identifier.
        num_layers: Number of transformer layers whose KV pages are transferred.
        page_slices: Ordered list of ``KVPageSlice`` covering all layers.
        first_token_id: Greedy / sampled first decode token computed on Prefill.
        prompt_len: Original prompt length (for Decode-side bookkeeping).
    """

    request_id: str
    num_layers: int
    page_slices: list[KVPageSlice] = field(default_factory=list)
    first_token_id: int = 0
    prompt_len: int = 0


@dataclass
class DisaggMetrics:
    """Lightweight timing / correctness counters for 1P1D disaggregation.

    Attributes:
        ttft_ms: Time-to-first-token in milliseconds (Prefill compute + KV push
            until Decode can emit / schedule the first token).
        tpot_ms: List of time-per-output-token samples on the Decode worker.
        kv_bytes_transferred: Total KV bytes moved Prefill -> Decode.
        num_pages_transferred: Total physical pages moved.
        stalled_decode_steps: Decode steps that blocked waiting on KV arrival.
    """

    ttft_ms: float = 0.0
    tpot_ms: list[float] = field(default_factory=list)
    kv_bytes_transferred: int = 0
    num_pages_transferred: int = 0
    stalled_decode_steps: int = 0
