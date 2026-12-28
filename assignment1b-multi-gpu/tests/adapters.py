"""CS336-style adapter interface connecting tests/ to your implementation.

Every pytest/benchmark entry point is defined here with a fixed signature.
Until you wire your code, each adapter raises ``NotImplementedError``.

After implementing the names listed in ``infra2027_1b/part{1,2,3}_*.py``
(signatures and contracts are in ``docs/assignment1b_handout.md``), import your
classes/functions and return them from the corresponding adapters below.
"""

from __future__ import annotations

from typing import Any

import torch

from infra2027_1b.types import BatchMeta, TPInfo


# ---------------------------------------------------------------------------
# Part 1: TP=2 & Multi-GPU Decode CUDA Graph
# ---------------------------------------------------------------------------
def get_column_parallel_linear(
    in_features: int,
    out_features: int,
    tp_info: TPInfo,
    bias: bool = False,
) -> Any:
    raise NotImplementedError(
        "Wire your ColumnParallelLinear into tests/adapters.get_column_parallel_linear "
        "(see docs/assignment1b_handout.md Section 2)."
    )


def get_row_parallel_linear(
    in_features: int,
    out_features: int,
    tp_info: TPInfo,
    bias: bool = False,
    reduce_output: bool = True,
) -> Any:
    raise NotImplementedError(
        "Wire your RowParallelLinear into tests/adapters.get_row_parallel_linear "
        "(see docs/assignment1b_handout.md Section 2)."
    )


def get_vocab_parallel_embedding(
    num_embeddings: int,
    embedding_dim: int,
    tp_info: TPInfo,
) -> Any:
    raise NotImplementedError(
        "Wire your VocabParallelEmbedding into tests/adapters.get_vocab_parallel_embedding "
        "(see docs/assignment1b_handout.md Section 2)."
    )


def get_tp_transformer_layer(
    hidden_size: int,
    intermediate_size: int,
    num_heads: int,
    head_dim: int,
    tp_info: TPInfo,
) -> Any:
    raise NotImplementedError(
        "Wire your TPTransformerLayer into tests/adapters.get_tp_transformer_layer "
        "(see docs/assignment1b_handout.md Section 2)."
    )


def get_spmd_scheduler_sync(tp_info: TPInfo) -> Any:
    raise NotImplementedError(
        "Wire your SPMDSchedulerSync into tests/adapters.get_spmd_scheduler_sync "
        "(see docs/assignment1b_handout.md Section 2)."
    )


def get_tp_graph_runner(
    layer: Any,
    tp_info: TPInfo,
    batch_buckets: list[int] | None = None,
) -> Any:
    raise NotImplementedError(
        "Wire your TPGraphRunner into tests/adapters.get_tp_graph_runner "
        "(see docs/assignment1b_handout.md Section 2)."
    )


# ---------------------------------------------------------------------------
# Part 2: DP=2 Attention + EP=2 MoE All-to-All & Two-Batch Overlap
# ---------------------------------------------------------------------------
def get_ep_dispatcher(
    num_experts: int,
    ep_size: int,
    top_k: int,
    hidden_size: int,
    rank: int,
) -> Any:
    raise NotImplementedError(
        "Wire your EPDispatcher into tests/adapters.get_ep_dispatcher "
        "(see docs/assignment1b_handout.md Section 3)."
    )


def get_dpa_ep_transformer_layer(
    hidden_size: int,
    intermediate_size: int,
    num_heads: int,
    head_dim: int,
    num_experts: int,
    top_k: int,
    rank: int,
    world_size: int,
) -> Any:
    raise NotImplementedError(
        "Wire your DPAEPTransformerLayer into tests/adapters.get_dpa_ep_transformer_layer "
        "(see docs/assignment1b_handout.md Section 3)."
    )


def get_two_batch_overlap_runner(layer: Any, rank: int) -> Any:
    raise NotImplementedError(
        "Wire your TwoBatchOverlapRunner into tests/adapters.get_two_batch_overlap_runner "
        "(see docs/assignment1b_handout.md Section 3)."
    )


def get_redundant_expert_router(
    num_experts: int,
    ep_size: int,
    num_redundant_slots: int,
) -> Any:
    raise NotImplementedError(
        "Wire your RedundantExpertRouter into tests/adapters.get_redundant_expert_router "
        "(see docs/assignment1b_handout.md Section 3)."
    )


# ---------------------------------------------------------------------------
# Part 3: 1P1D Prefill-Decode Disaggregation
# ---------------------------------------------------------------------------
def get_kv_transfer_channel(
    rank: int,
    peer_rank: int,
    dtype: torch.dtype = torch.float32,
) -> Any:
    raise NotImplementedError(
        "Wire your KVTransferChannel into tests/adapters.get_kv_transfer_channel "
        "(see docs/assignment1b_handout.md Section 4)."
    )


def get_prefill_worker(
    rank: int,
    decode_rank: int,
    hidden_size: int,
    num_heads: int,
    head_dim: int,
    num_layers: int = 1,
    block_size: int = 16,
) -> Any:
    raise NotImplementedError(
        "Wire your PrefillWorker into tests/adapters.get_prefill_worker "
        "(see docs/assignment1b_handout.md Section 4)."
    )


def get_decode_worker(
    rank: int,
    prefill_rank: int,
    hidden_size: int,
    num_heads: int,
    head_dim: int,
    num_layers: int = 1,
    block_size: int = 16,
    num_pages: int = 64,
) -> Any:
    raise NotImplementedError(
        "Wire your DecodeWorker into tests/adapters.get_decode_worker "
        "(see docs/assignment1b_handout.md Section 4)."
    )


# Re-export BatchMeta for adapter consumers that construct metadata inline.
__all__ = [
    "get_column_parallel_linear",
    "get_row_parallel_linear",
    "get_vocab_parallel_embedding",
    "get_tp_transformer_layer",
    "get_spmd_scheduler_sync",
    "get_tp_graph_runner",
    "get_ep_dispatcher",
    "get_dpa_ep_transformer_layer",
    "get_two_batch_overlap_runner",
    "get_redundant_expert_router",
    "get_kv_transfer_channel",
    "get_prefill_worker",
    "get_decode_worker",
    "BatchMeta",
]
