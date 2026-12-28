"""Pytest fixtures and hardware guards (CPU gloo / 2-GPU NCCL)."""

from __future__ import annotations

import pytest
import torch


def has_cuda() -> bool:
    return torch.cuda.is_available()


def cuda_device_count() -> int:
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.device_count())


requires_cuda = pytest.mark.skipif(
    not has_cuda(),
    reason="Requires CUDA GPU (RunPod / Modal A100 or H100)",
)
requires_multi_gpu = pytest.mark.skipif(
    cuda_device_count() < 2,
    reason="Requires at least 2 CUDA GPUs with NCCL (2x H100 or 2x A100)",
)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Auto-skip ``multi_gpu`` tests when fewer than 2 CUDA devices are visible."""
    if cuda_device_count() >= 2:
        return
    skip_mg = pytest.mark.skip(reason="Requires at least 2 CUDA GPUs (device_count < 2)")
    for item in items:
        if "multi_gpu" in item.keywords:
            item.add_marker(skip_mg)


@pytest.fixture(autouse=True)
def _deterministic_seed() -> None:
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
