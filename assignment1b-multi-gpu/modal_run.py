"""Run Assignment 1B tests and benchmarks on Modal (2x H100 or 2x A100-80GB).

Usage:
    # Run full test suite on 2x H100 (default)
    modal run modal_run.py

    # Run specific pytest target on 2x A100-80GB
    modal run modal_run.py --gpu A100 --pytest-args "-m multi_gpu -v"

    # Run a benchmark script
    modal run modal_run.py --gpu H100 --cmd "python -m benchmarks.bench_tp_cuda_graph"
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

APP_NAME = "infra2027-assignment1b"
REMOTE_ROOT = "/root/assignment1b"

IGNORE_PATTERNS = [
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "*.pyc",
    "*.pdf",
    "dist",
    "build",
]

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11"
    )
    .pip_install(
        "torch>=2.5.0",
        "triton>=3.1.0",
        "pytest>=8.0.0",
        "numpy>=1.26.0",
        "einops>=0.8.0",
        "pyyaml>=6.0",
        "rich>=13.0",
    )
    .add_local_dir(
        Path(__file__).resolve().parent,
        remote_path=REMOTE_ROOT,
        ignore=IGNORE_PATTERNS,
    )
)

app = modal.App(APP_NAME, image=image)


def _run_remote(cmd: str) -> int:
    os.chdir(REMOTE_ROOT)
    print(f"[modal] Running on remote multi-GPU: {cmd}", flush=True)
    subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"],
        check=False,
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REMOTE_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(cmd, shell=True, env=env)
    return proc.returncode


@app.function(gpu="H100:2", timeout=3600)
def run_on_h100x2(cmd: str) -> int:
    return _run_remote(cmd)


@app.function(gpu="A100-80GB:2", timeout=3600)
def run_on_a100x2(cmd: str) -> int:
    return _run_remote(cmd)


@app.local_entrypoint()
def main(
    gpu: str = "H100",
    pytest_args: str = "-v",
    cmd: str = "",
) -> None:
    target_cmd = cmd.strip() if cmd.strip() else f"pytest {pytest_args}"
    gpu_norm = gpu.strip().upper()
    if gpu_norm == "H100":
        rc = run_on_h100x2.remote(target_cmd)
    elif gpu_norm in {"A100", "A100-80GB"}:
        rc = run_on_a100x2.remote(target_cmd)
    else:
        raise ValueError(f"Unsupported --gpu={gpu!r}. Use 'H100' or 'A100'.")
    if rc != 0:
        raise SystemExit(rc)
