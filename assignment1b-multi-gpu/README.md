# Infra2027 Assignment 1B: Multi-GPU Inference & Communication (2-GPU Edition)

CS336-style starter repository and companion handout (`docs/infra2027_assignment1b.pdf`) for **Q1B** of the 2027 Systems & Kernel Learning Plan.

Student files under `infra2027_1b/part{1,2,3}_*.py` list only the **names** to implement. Exact signatures, tensor shapes, and behavioral contracts live in the handout (Markdown + PDF). Tests import solely through `tests/adapters.py`, which raises `NotImplementedError` until you wire your implementation.

**Focus**: 2× H100 or 2× A100 on RunPod / Modal, with local **2-process CPU (`gloo`)** unit tests so you can develop and verify all distributed logic on a laptop (including Mac/CPU) before renting 2 GPUs for CUDA Graph, NCCL, and NVLink benchmarks.

## Repository Layout

```text
infra2027-assignment1b/
├── docs/
│   ├── assignment1b_handout.md       # Handout source (Markdown + LaTeX math; canonical signatures)
│   └── infra2027_assignment1b.pdf    # Compiled companion PDF handout
├── infra2027_1b/
│   ├── types.py                      # [Provided] TPInfo, BatchMeta, EPDispatchMeta, KVTransferRequest, ...
│   ├── dist_utils.py                 # [Provided] 2-process gloo/nccl spawn helpers for pytest
│   ├── reference.py                  # [Provided] Single-process FP32/BF16 references
│   ├── part1_tensor_parallel.py      # [TODO] names only — TP layers, SPMD sync, CUDA Graph runner
│   ├── part2_dp_attn_ep_moe.py       # [TODO] names only — EP dispatcher, DP+EP layer, TBO, redundant experts
│   └── part3_pd_disaggregation.py    # [TODO] names only — KV transfer channel, Prefill/Decode workers
├── tests/
│   ├── adapters.py                   # CS336-style adapters (wire your impl here)
│   ├── conftest.py                   # Markers + auto-skip multi_gpu when < 2 CUDA devices
│   ├── test_part1_tp.py              # Part 1 CPU (gloo) + multi_gpu tests
│   ├── test_part2_ep_moe.py          # Part 2 CPU (gloo) + multi_gpu tests
│   └── test_part3_pd_disagg.py       # Part 3 CPU (gloo) + multi_gpu tests
├── benchmarks/
│   ├── bench_tp_cuda_graph.py        # TP=2 vs 1-GPU latency/throughput + CUDA Graph speedup
│   ├── bench_ep_overlap.py           # EP baseline vs Two-Batch Overlap + Zipf redundant experts
│   └── bench_1p1d_disagg.py          # Colocated vs 1P1D TTFT & TPOT P50/P99
├── modal_run.py                      # Remote runner for Modal (2x H100 / 2x A100-80GB)
├── scripts/setup_runpod.sh           # Environment bootstrap for RunPod 2-GPU pods
└── pyproject.toml
```

## How to implement

1. Read `docs/assignment1b_handout.md` (or the PDF) for the exact class/function signatures and contracts.
2. Implement the listed names in the corresponding `infra2027_1b/part*.py` file (start from an empty module body if you prefer).
3. Wire your code in `tests/adapters.py`: import your classes/functions and return/call them from `get_*` / `run_*` (keep the adapter signatures unchanged).
4. Run tests from inside this directory.

## Quick Start

Run the commands below from inside the `assignment1b-multi-gpu/` directory (`cd assignment1b-multi-gpu`).

### 1. Local 2-Process CPU Logic Tests (Mac / Laptop)

```bash
uv sync --extra dev
uv run pytest -v -m cpu
```

Until adapters are wired, CPU tests fail with `NotImplementedError` (not import errors). These tests spawn 2 processes with the `gloo` backend so you can validate all distributed logic without a GPU.

### 2. Remote 2× H100 / 2× A100 via Modal

```bash
pip install modal
modal setup   # one-time auth

# Run full test suite on 2x H100 (default)
modal run modal_run.py

# Run multi-GPU tests on 2x A100-80GB
modal run modal_run.py --gpu A100 --pytest-args "-m multi_gpu -v"

# Run benchmarks on 2x H100
modal run modal_run.py --gpu H100 --cmd "python -m benchmarks.bench_tp_cuda_graph"
```

### 3. RunPod 2× H100 / 2× A100 Pod

```bash
bash scripts/setup_runpod.sh
uv run pytest -v
uv run pytest -v -m multi_gpu
uv run python -m benchmarks.bench_ep_overlap
```
