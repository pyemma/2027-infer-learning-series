"""Part 3 Tests: KV transfer channel and 1P1D Prefill/Decode workers."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from infra2027_1b.dist_utils import spawn_workers
from infra2027_1b.reference import (
    ref_colocated_generate,
    ref_pack_kv_pages,
    ref_unpack_kv_pages,
)
from tests.adapters import (
    get_decode_worker,
    get_kv_transfer_channel,
    get_prefill_worker,
)


def _worker_kv_channel(rank: int, world_size: int) -> bool:
    assert world_size == 2
    torch.manual_seed(100)
    block_size, H, D = 4, 2, 8
    T = 10
    k = torch.randn(T, H, D)
    v = torch.randn(T, H, D)
    dist.broadcast(k, src=0)
    dist.broadcast(v, src=0)
    k_pages, v_pages, num_tokens = ref_pack_kv_pages(k, v, block_size)

    peer = 1 - rank
    channel = get_kv_transfer_channel(rank=rank, peer_rank=peer, dtype=k_pages.dtype)

    if rank == 0:
        # Prefill side: async send
        handle = channel.send_kv_pages(k_pages, v_pages, num_tokens=num_tokens)
        # handle may be a work list / event; wait for completion if needed
        if hasattr(handle, "wait"):
            handle.wait()
        elif isinstance(handle, (list, tuple)):
            for h in handle:
                if hasattr(h, "wait"):
                    h.wait()
        ok = True
    else:
        num_pages = k_pages.shape[0]
        k_buf = torch.zeros(num_pages, H, block_size, D)
        v_buf = torch.zeros(num_pages, H, block_size, D)
        handle = channel.recv_kv_pages(k_buf, v_buf, num_tokens=num_tokens)
        if hasattr(handle, "wait"):
            handle.wait()
        elif isinstance(handle, (list, tuple)):
            for h in handle:
                if hasattr(h, "wait"):
                    h.wait()
        k_got, v_got = ref_unpack_kv_pages(k_buf, v_buf, num_tokens)
        ok = torch.allclose(k_got, k) and torch.allclose(v_got, v)

    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item()) if rank == 0 else True


@pytest.mark.cpu
def test_kv_transfer_channel_page_accurate() -> None:
    results = spawn_workers(_worker_kv_channel, world_size=2, backend="gloo")
    assert results[0] is True


def _worker_1p1d_e2e(rank: int, world_size: int) -> bool:
    assert world_size == 2
    torch.manual_seed(101)
    hidden, num_heads, head_dim = 32, 4, 8
    vocab, prompt_len, max_new = 64, 12, 5
    assert hidden == num_heads * head_dim

    embed = torch.randn(vocab, hidden)
    w_qkv = torch.randn(3 * hidden, hidden)
    w_o = torch.randn(hidden, hidden)
    lm_head = torch.randn(vocab, hidden)
    for t in (embed, w_qkv, w_o, lm_head):
        dist.broadcast(t, src=0)

    prompt_ids = torch.randint(0, vocab, (prompt_len,), dtype=torch.int64)
    dist.broadcast(prompt_ids, src=0)
    prompt_hidden = embed[prompt_ids]  # [T, hidden]

    ref_tokens = ref_colocated_generate(
        prompt_hidden, w_qkv, w_o, lm_head, embed, num_heads, head_dim, max_new
    )

    if rank == 0:
        worker = get_prefill_worker(
            rank=0,
            decode_rank=1,
            hidden_size=hidden,
            num_heads=num_heads,
            head_dim=head_dim,
            num_layers=1,
            block_size=4,
        )
        worker.load_weights(w_qkv=w_qkv, w_o=w_o, lm_head=lm_head, embed=embed)
        first_token = worker.run_prefill_and_push_kv(
            request_id="req0",
            prompt_hidden=prompt_hidden,
            prompt_ids=prompt_ids.tolist(),
        )
        # Prefill returns the first token id that was also pushed to Decode.
        ok = int(first_token) == ref_tokens[0]
    else:
        worker = get_decode_worker(
            rank=1,
            prefill_rank=0,
            hidden_size=hidden,
            num_heads=num_heads,
            head_dim=head_dim,
            num_layers=1,
            block_size=4,
            num_pages=64,
        )
        worker.load_weights(w_qkv=w_qkv, w_o=w_o, lm_head=lm_head, embed=embed)
        # Prefill isend pairs with Decode irecv inside poll/recv — no barrier in between.
        ready = False
        for _ in range(200):
            ready = worker.poll_incoming_kv()
            if ready:
                break
        assert ready, "DecodeWorker never received KV pages"
        tokens = [worker.first_token_id("req0")]
        for _ in range(max_new - 1):
            tok = worker.run_decode_step(request_id="req0")
            tokens.append(int(tok))
        ok = tokens == ref_tokens

    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item()) if rank == 0 else True


@pytest.mark.cpu
def test_1p1d_prefill_decode_token_parity() -> None:
    results = spawn_workers(_worker_1p1d_e2e, world_size=2, backend="gloo")
    assert results[0] is True


def _worker_kv_nvlink(rank: int, world_size: int) -> bool:
    assert world_size == 2
    torch.manual_seed(102)
    device = torch.device(f"cuda:{rank}")
    block_size, H, D = 4, 2, 8
    T = 10
    k = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
    v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
    dist.broadcast(k, src=0)
    dist.broadcast(v, src=0)
    k_pages, v_pages, num_tokens = ref_pack_kv_pages(k.float(), v.float(), block_size)
    k_pages = k_pages.to(device=device, dtype=torch.bfloat16)
    v_pages = v_pages.to(device=device, dtype=torch.bfloat16)

    peer = 1 - rank
    channel = get_kv_transfer_channel(rank=rank, peer_rank=peer, dtype=torch.bfloat16)

    if rank == 0:
        handle = channel.send_kv_pages(k_pages, v_pages, num_tokens=num_tokens)
        if hasattr(handle, "wait"):
            handle.wait()
        elif isinstance(handle, (list, tuple)):
            for h in handle:
                if hasattr(h, "wait"):
                    h.wait()
        torch.cuda.synchronize()
        ok = True
    else:
        num_pages = k_pages.shape[0]
        k_buf = torch.zeros(num_pages, H, block_size, D, device=device, dtype=torch.bfloat16)
        v_buf = torch.zeros(num_pages, H, block_size, D, device=device, dtype=torch.bfloat16)
        handle = channel.recv_kv_pages(k_buf, v_buf, num_tokens=num_tokens)
        if hasattr(handle, "wait"):
            handle.wait()
        elif isinstance(handle, (list, tuple)):
            for h in handle:
                if hasattr(h, "wait"):
                    h.wait()
        torch.cuda.synchronize()
        k_got, v_got = ref_unpack_kv_pages(k_buf.float(), v_buf.float(), num_tokens)
        ok = torch.allclose(k_got, k.float(), rtol=1e-2, atol=1e-2) and torch.allclose(
            v_got, v.float(), rtol=1e-2, atol=1e-2
        )

    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item()) if rank == 0 else True


@pytest.mark.multi_gpu
def test_kv_transfer_channel_nvlink() -> None:
    results = spawn_workers(_worker_kv_nvlink, world_size=2, backend="nccl")
    assert results[0] is True
