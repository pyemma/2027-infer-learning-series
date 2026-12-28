"""Part 1 Tests: Tensor Parallel layers, SPMD sync, and multi-GPU CUDA Graph."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from infra2027_1b.dist_utils import spawn_workers
from infra2027_1b.reference import (
    ref_column_parallel_linear,
    ref_row_parallel_linear,
    ref_tp_transformer_layer,
    ref_vocab_parallel_embedding,
    shard_column_weight,
    shard_row_weight,
    shard_vocab_weight,
)
from infra2027_1b.types import BatchMeta, TPInfo
from tests.adapters import (
    get_column_parallel_linear,
    get_row_parallel_linear,
    get_spmd_scheduler_sync,
    get_tp_graph_runner,
    get_tp_transformer_layer,
    get_vocab_parallel_embedding,
)


def _worker_column_parallel(rank: int, world_size: int) -> bool:
    torch.manual_seed(0)
    B, in_f, out_f = 4, 32, 64
    assert out_f % world_size == 0
    x = torch.randn(B, in_f)
    dist.broadcast(x, src=0)
    w_full = torch.randn(out_f, in_f)
    dist.broadcast(w_full, src=0)

    tp = TPInfo(rank=rank, world_size=world_size)
    layer = get_column_parallel_linear(in_f, out_f, tp_info=tp, bias=False)
    layer.load_full_weight(w_full)
    y_local = layer.forward(x)

    # Gather shards and compare to reference full output.
    gather_list = [torch.empty_like(y_local) for _ in range(world_size)] if rank == 0 else None
    dist.gather(y_local.contiguous(), gather_list=gather_list, dst=0)
    if rank == 0:
        y_full = torch.cat(gather_list, dim=-1)
        y_ref = ref_column_parallel_linear(x, w_full)
        return torch.allclose(y_full.float(), y_ref.float(), rtol=1e-4, atol=1e-5)
    return True


@pytest.mark.cpu
def test_column_parallel_linear_parity() -> None:
    results = spawn_workers(_worker_column_parallel, world_size=2, backend="gloo")
    assert results[0] is True


def _worker_row_parallel(rank: int, world_size: int) -> bool:
    torch.manual_seed(1)
    B, in_f, out_f = 4, 64, 32
    assert in_f % world_size == 0
    x_full = torch.randn(B, in_f)
    dist.broadcast(x_full, src=0)
    w_full = torch.randn(out_f, in_f)
    dist.broadcast(w_full, src=0)

    per = in_f // world_size
    x_local = x_full[:, rank * per : (rank + 1) * per].contiguous()

    tp = TPInfo(rank=rank, world_size=world_size)
    layer = get_row_parallel_linear(in_f, out_f, tp_info=tp, bias=False, reduce_output=True)
    layer.load_full_weight(w_full)
    y = layer.forward(x_local)

    y_ref = ref_row_parallel_linear(x_full, w_full)
    ok = torch.allclose(y.float(), y_ref.float(), rtol=1e-4, atol=1e-5)
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item()) if rank == 0 else True


@pytest.mark.cpu
def test_row_parallel_linear_parity() -> None:
    results = spawn_workers(_worker_row_parallel, world_size=2, backend="gloo")
    assert results[0] is True


def _worker_vocab_parallel(rank: int, world_size: int) -> bool:
    torch.manual_seed(2)
    vocab, dim = 128, 32
    assert vocab % world_size == 0
    ids = torch.randint(0, vocab, (8,), dtype=torch.int64)
    dist.broadcast(ids, src=0)
    w_full = torch.randn(vocab, dim)
    dist.broadcast(w_full, src=0)

    tp = TPInfo(rank=rank, world_size=world_size)
    emb = get_vocab_parallel_embedding(vocab, dim, tp_info=tp)
    emb.load_full_weight(w_full)
    y = emb.forward(ids)

    y_ref = ref_vocab_parallel_embedding(ids, w_full)
    ok = torch.allclose(y.float(), y_ref.float(), rtol=1e-4, atol=1e-5)
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item()) if rank == 0 else True


@pytest.mark.cpu
def test_vocab_parallel_embedding_parity() -> None:
    results = spawn_workers(_worker_vocab_parallel, world_size=2, backend="gloo")
    assert results[0] is True


def _worker_tp_transformer_layer(rank: int, world_size: int) -> bool:
    torch.manual_seed(3)
    B, hidden, inter = 3, 64, 128
    num_heads, head_dim = 8, 8
    assert hidden == num_heads * head_dim
    assert num_heads % world_size == 0
    assert inter % world_size == 0

    x = torch.randn(B, hidden)
    dist.broadcast(x, src=0)
    w_qkv = torch.randn(3 * hidden, hidden)
    w_o = torch.randn(hidden, hidden)
    w_up = torch.randn(inter, hidden)
    w_down = torch.randn(hidden, inter)
    for t in (w_qkv, w_o, w_up, w_down):
        dist.broadcast(t, src=0)

    tp = TPInfo(rank=rank, world_size=world_size)
    layer = get_tp_transformer_layer(hidden, inter, num_heads, head_dim, tp_info=tp)
    layer.load_full_weights(w_qkv=w_qkv, w_o=w_o, w_up=w_up, w_down=w_down)
    y, _kv = layer.forward(x, kv_cache=None)

    y_ref, _ = ref_tp_transformer_layer(x, w_qkv, w_o, w_up, w_down, num_heads, head_dim)
    ok = torch.allclose(y.float(), y_ref.float(), rtol=1e-3, atol=1e-4)
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item()) if rank == 0 else True


@pytest.mark.cpu
def test_tp_transformer_layer_parity() -> None:
    results = spawn_workers(_worker_tp_transformer_layer, world_size=2, backend="gloo")
    assert results[0] is True


def _worker_spmd_sync(rank: int, world_size: int) -> bool:
    tp = TPInfo(rank=rank, world_size=world_size)
    sync = get_spmd_scheduler_sync(tp_info=tp)
    meta_in = None
    if rank == 0:
        meta_in = BatchMeta(
            batch_size=3,
            seq_lens=[10, 20, 30],
            request_ids=["a", "b", "c"],
            is_prefill=False,
        )
    meta_out = sync.broadcast_batch_meta(meta_in)
    ok = (
        meta_out.batch_size == 3
        and meta_out.seq_lens == [10, 20, 30]
        and meta_out.request_ids == ["a", "b", "c"]
        and meta_out.is_prefill is False
    )
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item()) if rank == 0 else True


@pytest.mark.cpu
def test_spmd_scheduler_sync_broadcast() -> None:
    results = spawn_workers(_worker_spmd_sync, world_size=2, backend="gloo")
    assert results[0] is True


def _worker_tp_graph_runner(rank: int, world_size: int) -> bool:
    """NCCL + CUDA Graph: replay must match eager TP forward."""
    torch.manual_seed(4)
    device = torch.device(f"cuda:{rank}")
    B, hidden, inter = 4, 64, 128
    num_heads, head_dim = 8, 8

    x = torch.randn(B, hidden, device=device, dtype=torch.bfloat16)
    dist.broadcast(x, src=0)
    w_qkv = torch.randn(3 * hidden, hidden, device=device, dtype=torch.bfloat16)
    w_o = torch.randn(hidden, hidden, device=device, dtype=torch.bfloat16)
    w_up = torch.randn(inter, hidden, device=device, dtype=torch.bfloat16)
    w_down = torch.randn(hidden, inter, device=device, dtype=torch.bfloat16)
    for t in (w_qkv, w_o, w_up, w_down):
        dist.broadcast(t, src=0)

    tp = TPInfo(rank=rank, world_size=world_size)
    layer = get_tp_transformer_layer(hidden, inter, num_heads, head_dim, tp_info=tp)
    layer.load_full_weights(w_qkv=w_qkv, w_o=w_o, w_up=w_up, w_down=w_down)

    eager_out, _ = layer.forward(x, kv_cache=None)
    torch.cuda.synchronize()

    runner = get_tp_graph_runner(layer, tp_info=tp, batch_buckets=[1, 2, 4, 8])
    runner.capture()
    graph_out = runner.replay(x)
    torch.cuda.synchronize()

    ok = torch.allclose(graph_out.float(), eager_out.float(), rtol=1e-2, atol=1e-2)
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item()) if rank == 0 else True


@pytest.mark.multi_gpu
def test_tp_graph_runner_nccl_parity() -> None:
    results = spawn_workers(_worker_tp_graph_runner, world_size=2, backend="nccl")
    assert results[0] is True


# Silence unused import warnings for shard helpers (used by reference wiring docs / students).
_ = (shard_column_weight, shard_row_weight, shard_vocab_weight)
