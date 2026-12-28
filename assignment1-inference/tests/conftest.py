"""Pytest fixtures and hardware guards (CPU / A100 SM80 / H100 SM90)."""

from __future__ import annotations

import pytest
import torch


def has_cuda() -> bool:
    return torch.cuda.is_available()


def compute_capability() -> tuple[int, int]:
    if not torch.cuda.is_available():
        return (0, 0)
    return torch.cuda.get_device_capability()


requires_cuda = pytest.mark.skipif(not has_cuda(), reason="Requires CUDA GPU (RunPod / Modal A100 or H100)")
requires_sm90 = pytest.mark.skipif(
    compute_capability() < (9, 0),
    reason="Requires NVIDIA Hopper SM90+ (H100) for native FP8 Tensor Core tests",
)


@pytest.fixture(autouse=True)
def _deterministic_seed() -> None:
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
