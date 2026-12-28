"""Part 2 Tests: EP dispatcher, DP+EP layer, TBO, redundant expert router."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from infra2027_1b.dist_utils import spawn_workers
from infra2027_1b.reference import (
    load_imbalance_ratio,
    make_uniform_expert_ids,
    make_zipf_expert_ids,
    ref_dpa_ep_transformer_layer,
    ref_moe_grouped_mlp,
    ref_redundant_placement,
)
from tests.adapters import (
    get_dpa_ep_transformer_layer,
    get_ep_dispatcher,
    get_redundant_expert_router,
    get_two_batch_overlap_runner,
)


def _worker_ep_dispatch_combine(rank: int, world_size: int, skewed: bool) -> bool:
    torch.manual_seed(10 + int(skewed))
    num_experts, top_k, hidden = 8, 2, 32
    assert num_experts % world_size == 0
    T_local = 6

    tokens = torch.randn(T_local, hidden)
    dist.broadcast(tokens, src=0)
    # Give each rank a distinct local batch (rank offset) while keeping determinism.
    tokens = tokens + float(rank)

    if skewed:
        expert_ids = make_zipf_expert_ids(T_local, num_experts, top_k, seed=20 + rank)
    else:
        expert_ids = make_uniform_expert_ids(T_local, num_experts, top_k, seed=20 + rank)

    dispatcher = get_ep_dispatcher(
        num_experts=num_experts,
        ep_size=world_size,
        top_k=top_k,
        hidden_size=hidden,
        rank=rank,
    )
    dispatched, meta = dispatcher.dispatch(tokens, expert_ids)
    combined = dispatcher.combine(dispatched, meta)

    # Round-trip: combine(dispatch(x)) must reconstruct the top-k-expanded sum layout.
    # Contract: combine returns [T_local, hidden] matching sum over top-k of the
    # per-expert processed tokens. Here we use identity expert compute (dispatcher only),
    # so combined should equal tokens * top_k if dispatch/combine are pure permutations
    # that sum replicas — OR equal tokens if the dispatcher tracks routing weights of 1/top_k.
    # Handout contract: with identity expert fn, combine(dispatch(x)) == x (routing weights
    # normalized / restored). We check that.
    ok = torch.allclose(combined.float(), tokens.float(), rtol=1e-4, atol=1e-5)
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item()) if rank == 0 else True


@pytest.mark.cpu
def test_ep_dispatcher_roundtrip_uniform() -> None:
    results = spawn_workers(
        _worker_ep_dispatch_combine, world_size=2, backend="gloo", args=(False,)
    )
    assert results[0] is True


@pytest.mark.cpu
def test_ep_dispatcher_roundtrip_zipf() -> None:
    results = spawn_workers(
        _worker_ep_dispatch_combine, world_size=2, backend="gloo", args=(True,)
    )
    assert results[0] is True


def _worker_ep_moe_parity(rank: int, world_size: int, skewed: bool) -> bool:
    torch.manual_seed(11)
    num_experts, top_k, hidden, inter = 8, 2, 32, 64
    T_local = 5

    tokens = torch.randn(T_local, hidden) + float(rank)
    if skewed:
        expert_ids = make_zipf_expert_ids(T_local, num_experts, top_k, seed=30 + rank)
    else:
        expert_ids = make_uniform_expert_ids(T_local, num_experts, top_k, seed=30 + rank)

    w_up = torch.randn(num_experts, inter, hidden)
    w_down = torch.randn(num_experts, hidden, inter)
    dist.broadcast(w_up, src=0)
    dist.broadcast(w_down, src=0)

    dispatcher = get_ep_dispatcher(num_experts, world_size, top_k, hidden, rank)
    dispatched, meta = dispatcher.dispatch(tokens, expert_ids)

    # Local expert compute on received tokens. ``meta`` must expose per-token expert ids
    # for the dispatched buffer (see handout). We require ``meta.recv_expert_ids``.
    recv_ids = meta.recv_expert_ids  # [T_recv]
    local_experts = [e for e in range(num_experts) if e % world_size == rank]
    out_local = torch.zeros_like(dispatched)
    for e in local_experts:
        mask = recv_ids == e
        if mask.any():
            h = torch.nn.functional.gelu(
                dispatched[mask].float() @ w_up[e].float().T, approximate="tanh"
            )
            out_local[mask] = (h @ w_down[e].float().T).to(dispatched.dtype)
    combined = dispatcher.combine(out_local, meta)

    y_ref = ref_moe_grouped_mlp(tokens, w_up, w_down, expert_ids, top_k)
    ok = torch.allclose(combined.float(), y_ref.float(), rtol=1e-3, atol=1e-4)
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item()) if rank == 0 else True


@pytest.mark.cpu
def test_ep_moe_parity_uniform() -> None:
    results = spawn_workers(_worker_ep_moe_parity, world_size=2, backend="gloo", args=(False,))
    assert results[0] is True


@pytest.mark.cpu
def test_ep_moe_parity_zipf() -> None:
    results = spawn_workers(_worker_ep_moe_parity, world_size=2, backend="gloo", args=(True,))
    assert results[0] is True


def _worker_dpa_ep_layer(rank: int, world_size: int) -> bool:
    torch.manual_seed(12)
    hidden, inter, num_heads, head_dim = 64, 128, 8, 8
    num_experts, top_k = 8, 2
    T_local = 4

    x = torch.randn(T_local, hidden) + 0.1 * rank
    expert_ids = make_uniform_expert_ids(T_local, num_experts, top_k, seed=40 + rank)
    w_qkv = torch.randn(3 * hidden, hidden)
    w_o = torch.randn(hidden, hidden)
    w_up = torch.randn(num_experts, inter, hidden)
    w_down = torch.randn(num_experts, hidden, inter)
    for t in (w_qkv, w_o, w_up, w_down):
        dist.broadcast(t, src=0)

    layer = get_dpa_ep_transformer_layer(
        hidden, inter, num_heads, head_dim, num_experts, top_k, rank, world_size
    )
    layer.load_weights(w_qkv=w_qkv, w_o=w_o, expert_up=w_up, expert_down=w_down)
    y = layer.forward(x, expert_ids=expert_ids)

    y_ref = ref_dpa_ep_transformer_layer(
        x, w_qkv, w_o, w_up, w_down, expert_ids, num_heads, head_dim, top_k
    )
    ok = torch.allclose(y.float(), y_ref.float(), rtol=1e-3, atol=1e-4)
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item()) if rank == 0 else True


@pytest.mark.cpu
def test_dpa_ep_transformer_layer_parity() -> None:
    results = spawn_workers(_worker_dpa_ep_layer, world_size=2, backend="gloo")
    assert results[0] is True


def _worker_tbo(rank: int, world_size: int) -> bool:
    torch.manual_seed(13)
    hidden, inter, num_heads, head_dim = 64, 128, 8, 8
    num_experts, top_k = 8, 2
    T_local = 8  # split into two micro-batches of 4

    x = torch.randn(T_local, hidden) + 0.05 * rank
    expert_ids = make_uniform_expert_ids(T_local, num_experts, top_k, seed=50 + rank)
    w_qkv = torch.randn(3 * hidden, hidden)
    w_o = torch.randn(hidden, hidden)
    w_up = torch.randn(num_experts, inter, hidden)
    w_down = torch.randn(num_experts, hidden, inter)
    for t in (w_qkv, w_o, w_up, w_down):
        dist.broadcast(t, src=0)

    layer = get_dpa_ep_transformer_layer(
        hidden, inter, num_heads, head_dim, num_experts, top_k, rank, world_size
    )
    layer.load_weights(w_qkv=w_qkv, w_o=w_o, expert_up=w_up, expert_down=w_down)

    baseline = layer.forward(x, expert_ids=expert_ids)
    runner = get_two_batch_overlap_runner(layer, rank=rank)
    tbo_out = runner.run_tbo_step(x, expert_ids=expert_ids)

    ok = torch.allclose(tbo_out.float(), baseline.float(), rtol=1e-3, atol=1e-4)
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item()) if rank == 0 else True


@pytest.mark.cpu
def test_two_batch_overlap_exact_parity() -> None:
    results = spawn_workers(_worker_tbo, world_size=2, backend="gloo")
    assert results[0] is True


@pytest.mark.cpu
def test_redundant_expert_router_reduces_imbalance() -> None:
    num_experts, ep_size, slots = 16, 2, 4
    # Highly skewed load: first 2 experts take most tokens.
    tokens_per_expert = [100, 80] + [5] * (num_experts - 2)
    router = get_redundant_expert_router(num_experts, ep_size, num_redundant_slots=slots)
    placement = router.place_redundant_experts(tokens_per_expert)

    # Baseline imbalance without redundancy.
    base_load = [0] * ep_size
    for e, n in enumerate(tokens_per_expert):
        base_load[e % ep_size] += n
    base_ratio = load_imbalance_ratio(base_load)

    # With replicas, route_with_replicas should assign each token's expert hit to a
    # replica that balances rank load. Measure resulting per-rank dispatch counts.
    T = 200
    expert_ids = make_zipf_expert_ids(T, num_experts, top_k=1, alpha=1.8, seed=7)
    routed = router.route_with_replicas(expert_ids, placement)  # [T, 1] rank targets
    rank_load = [0] * ep_size
    for t in range(T):
        r = int(routed[t, 0].item())
        rank_load[r] += 1
    new_ratio = load_imbalance_ratio(rank_load)

    # Placement must host all base experts plus extras; imbalance must drop.
    assert len(placement) == ep_size
    all_hosted = set()
    for plist in placement:
        all_hosted.update(plist)
    assert set(range(num_experts)).issubset(all_hosted)
    # Redundant slots should add replicas.
    total_slots = sum(len(p) for p in placement)
    assert total_slots >= num_experts + 1
    assert new_ratio <= base_ratio + 1e-6 or new_ratio < 1.5

    # Cross-check greedy reference placement shape.
    ref_place = ref_redundant_placement(tokens_per_expert, ep_size, slots)
    assert len(ref_place) == ep_size


def _worker_ep_nccl(rank: int, world_size: int) -> bool:
    torch.manual_seed(14)
    device = torch.device(f"cuda:{rank}")
    num_experts, top_k, hidden = 8, 2, 32
    T_local = 6
    tokens = torch.randn(T_local, hidden, device=device) + float(rank)
    expert_ids = make_uniform_expert_ids(T_local, num_experts, top_k, seed=60 + rank).to(device)

    dispatcher = get_ep_dispatcher(num_experts, world_size, top_k, hidden, rank)
    dispatched, meta = dispatcher.dispatch(tokens, expert_ids)
    combined = dispatcher.combine(dispatched, meta)
    ok = torch.allclose(combined.float(), tokens.float(), rtol=1e-3, atol=1e-3)
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item()) if rank == 0 else True


@pytest.mark.multi_gpu
def test_ep_dispatcher_nccl_roundtrip() -> None:
    results = spawn_workers(_worker_ep_nccl, world_size=2, backend="nccl")
    assert results[0] is True
