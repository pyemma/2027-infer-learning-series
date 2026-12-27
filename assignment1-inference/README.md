# Infra2027 Assignment 1: Mini-SGLang Inference Engine & MoE/FP8 GPU Kernels

CS336-style starter repository and companion handout (`docs/infra2027_assignment1.pdf`) for **Q1** of the 2027 Systems & Kernel Learning Plan.

## Repository Layout

```text
infra2027-assignment1/
├── docs/
│   ├── assignment1_handout.md       # Handout source (Markdown + LaTeX math)
│   └── infra2027_assignment1.pdf    # Compiled companion PDF handout
├── infra2027/
│   ├── types.py                     # [Provided] Request, ScheduleBatch, ModelConfig
│   ├── model.py                     # [Provided] ToyMiniLM deterministic reference model
│   ├── engine.py                    # [Provided] MiniSGLangEngine end-to-end harness
│   ├── reference.py                 # [Provided] FP32 reference implementations for Parts 3 & 4
│   ├── part1_kv_cache.py            # [TODO] Part 1: KVCachePool & RadixCache
│   ├── part2_scheduler.py           # [TODO] Part 2: Scheduler & OverlapExecutor
│   ├── part3_paged_attention.py     # [TODO] Part 3: Triton Paged Decode Attention (GQA + Split-K)
│   └── part4_grouped_gemm.py        # [TODO] Part 4: Contiguous/Masked Grouped GEMM + Block-Scaled FP8
├── tests/
│   ├── adapters.py                  # CS336-style adapter interface (tests import only from here)
│   ├── conftest.py                  # Hardware guards (CPU / CUDA A100 SM80 / Hopper H100 SM90)
│   ├── test_part1_kv_radix.py       # Part 1 CPU tests
│   ├── test_part2_scheduler.py      # Part 2 CPU tests
│   ├── test_part3_paged_attention.py# Part 3 GPU tests
│   ├── test_part4_grouped_gemm.py   # Part 4 GPU + SM90 FP8 tests
│   └── test_end_to_end.py           # End-to-end MiniSGLangEngine equivalence test
├── benchmarks/
│   ├── bench_paged_attention.py     # Deliverable 3: HBM bandwidth & Split-K sweep
│   └── bench_grouped_gemm.py        # Deliverable 4: Uniform vs Skewed routing & CUDA Graph speedup
├── modal_run.py                     # One-command remote runner for Modal (single H100 / A100)
├── scripts/setup_runpod.sh          # Environment bootstrap script for RunPod pods
└── pyproject.toml
```

## Quick Start

Run the commands below from inside the `assignment1-inference/` directory (`cd assignment1-inference`).

### 1. Local CPU Logic Tests (Mac / Laptop)

```bash
uv sync --extra dev
uv run pytest -v -m cpu
```

### 2. Remote Single H100 / A100 via Modal

```bash
pip install modal
modal setup   # one-time auth

# Run full test suite on H100 (default)
modal run modal_run.py

# Run specific tests on A100
modal run modal_run.py --gpu A100 --pytest-args "-k paged_attention -v"

# Run benchmarks on H100
modal run modal_run.py --gpu H100 --cmd "python benchmarks/bench_grouped_gemm.py"
```

### 3. RunPod Single H100 / A100 Pod

```bash
bash scripts/setup_runpod.sh
uv run pytest -v
uv run python -m benchmarks.bench_grouped_gemm
```
