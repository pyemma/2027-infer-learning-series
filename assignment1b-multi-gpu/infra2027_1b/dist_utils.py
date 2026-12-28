"""Helpers to spawn 2-process gloo (CPU) or nccl (2-GPU) workers for pytest.

Uses ``torch.multiprocessing.spawn`` with an ephemeral free TCP port so
parallel / repeated test runs never collide on ``MASTER_PORT``.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def find_free_port() -> int:
    """Bind an ephemeral port on localhost and return its number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def init_process_group(
    rank: int,
    world_size: int,
    backend: str,
    master_port: int,
    master_addr: str = "127.0.0.1",
) -> None:
    """Initialize the default process group for one worker."""
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)

    if backend == "nccl":
        if not torch.cuda.is_available():
            raise RuntimeError("nccl backend requires CUDA")
        if torch.cuda.device_count() < world_size:
            raise RuntimeError(
                f"nccl needs >= {world_size} GPUs, found {torch.cuda.device_count()}"
            )
        torch.cuda.set_device(rank)

    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
        init_method=f"tcp://{master_addr}:{master_port}",
    )


def destroy_process_group() -> None:
    """Tear down the default process group if initialized."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _worker_entry(
    rank: int,
    world_size: int,
    backend: str,
    master_port: int,
    worker_fn: Callable[..., Any],
    worker_args: tuple[Any, ...],
    result_queue: mp.Queue,
) -> None:
    """Spawn entry: init PG, run worker, put ``(rank, ok, payload_or_exc)`` on queue."""
    try:
        init_process_group(rank, world_size, backend, master_port)
        if backend == "nccl":
            torch.cuda.set_device(rank)
        payload = worker_fn(rank, world_size, *worker_args)
        # Ensure collectives complete before teardown.
        if dist.is_initialized():
            dist.barrier()
        result_queue.put((rank, True, payload))
    except Exception as exc:  # noqa: BLE001 — surface any worker failure to parent
        result_queue.put((rank, False, repr(exc)))
        raise
    finally:
        destroy_process_group()


def spawn_workers(
    worker_fn: Callable[..., Any],
    world_size: int = 2,
    backend: str = "gloo",
    args: tuple[Any, ...] = (),
    join: bool = True,
) -> list[Any]:
    """Spawn ``world_size`` processes, each calling ``worker_fn(rank, world_size, *args)``.

    Args:
        worker_fn: Callable with signature ``(rank, world_size, *args) -> Any``.
            Return values are collected (in rank order) and returned to the parent.
        world_size: Number of processes (Assignment 1B defaults to 2).
        backend: ``"gloo"`` for CPU / Mac local tests, ``"nccl"`` for 2-GPU tests.
        args: Extra positional args forwarded to ``worker_fn``.
        join: Must be ``True``; kept for API clarity with ``torch.multiprocessing.spawn``.

    Returns:
        List of length ``world_size`` with each rank's return value (rank order).

    Raises:
        RuntimeError: If any worker fails or returns unexpectedly.
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not join:
        raise ValueError("spawn_workers requires join=True so results can be collected")

    if backend == "nccl" and (
        not torch.cuda.is_available() or torch.cuda.device_count() < world_size
    ):
        raise RuntimeError(
            f"backend=nccl requires >= {world_size} CUDA devices "
            f"(found {torch.cuda.device_count() if torch.cuda.is_available() else 0})"
        )

    master_port = find_free_port()
    # "spawn" is required for CUDA; also safe for gloo CPU tests.
    ctx = mp.get_context("spawn")
    result_queue: mp.Queue = ctx.Queue()

    mp.spawn(
        _worker_entry,
        args=(world_size, backend, master_port, worker_fn, args, result_queue),
        nprocs=world_size,
        join=True,
        daemon=False,
    )

    results: dict[int, Any] = {}
    errors: list[str] = []
    for _ in range(world_size):
        rank, ok, payload = result_queue.get(timeout=30)
        if ok:
            results[rank] = payload
        else:
            errors.append(f"rank {rank}: {payload}")

    if errors:
        raise RuntimeError("Distributed worker(s) failed:\n" + "\n".join(errors))
    if len(results) != world_size:
        raise RuntimeError(
            f"Expected {world_size} worker results, got {len(results)}: {sorted(results)}"
        )
    return [results[r] for r in range(world_size)]


def all_close_rank0(
    local: torch.Tensor,
    reference: torch.Tensor,
    rank: int,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> bool:
    """Compare ``local`` vs ``reference`` on every rank; return AND-reduced bool on rank 0.

    Useful inside spawned workers: each rank checks its shard / full tensor, then
    ``all_reduce`` with MIN (False wins) so rank 0 can return a single pass/fail.
    """
    if local.shape != reference.shape:
        ok = torch.tensor([0], dtype=torch.int32, device=local.device if local.is_cuda else "cpu")
    else:
        match = torch.allclose(local.float(), reference.float(), rtol=rtol, atol=atol)
        ok = torch.tensor(
            [1 if match else 0],
            dtype=torch.int32,
            device=local.device if local.is_cuda else "cpu",
        )
    if dist.is_initialized():
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    return bool(ok.item()) if rank == 0 else True
