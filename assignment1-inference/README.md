# Infra2027 Assignment 1: Mini-SGLang Inference Engine & MoE/FP8 GPU Kernels

CS336-style starter repository and companion handout (`docs/infra2027_assignment1.pdf`) for **Q1** of the 2027 Systems & Kernel Learning Plan.

Student files under `infra2027/part{1,2,3,4,5}_*.py` list only the **names** to implement. Exact signatures, tensor shapes, and behavioral contracts live in the handout (Markdown + PDF). Tests import solely through `tests/adapters.py`, which raises `NotImplementedError` until you wire your implementation.

## Repository Layout

```text
infra2027-assignment1/
├── docs/
│   ├── assignment1_handout.md       # Handout source (Markdown + LaTeX math; canonical signatures)
│   └── infra2027_assignment1.pdf    # Compiled companion PDF handout
├── infra2027/
│   ├── types.py                     # [Provided] Request, ScheduleBatch, ModelConfig
│   ├── model.py                     # [Provided] ToyMiniLM deterministic reference model
│   ├── gpu_model.py                 # [Provided] TinyGPULM paged-KV decode model (Part 5)
│   ├── engine.py                    # [Provided] MiniSGLangEngine end-to-end harness
│   ├── reference.py                 # [Provided] FP32 reference implementations for Parts 3 & 4
│   ├── part1_kv_cache.py            # [TODO] names only — implement KVCachePool & RadixCache
│   ├── part2_scheduler.py           # [TODO] names only — implement Scheduler & OverlapExecutor
│   ├── part3_paged_attention.py     # [TODO] names only — implement paged_decode_attention
│   ├── part4_grouped_gemm.py        # [TODO] names only — implement Grouped GEMM & FP8 kernels
│   └── part5_gpu_engine.py          # [TODO] names only — implement PagedKV, GraphRunner, AsyncOverlap
├── tests/
│   ├── adapters.py                  # CS336-style adapters (wire your impl here)
│   ├── conftest.py                  # Hardware guards (CPU / CUDA A100 SM80 / Hopper H100 SM90)
│   ├── test_part1_kv_radix.py       # Part 1 CPU tests
│   ├── test_part2_scheduler.py      # Part 2 CPU tests
│   ├── test_part3_paged_attention.py# Part 3 GPU tests
│   ├── test_part4_grouped_gemm.py   # Part 4 GPU + SM90 FP8 tests
│   ├── test_part5_gpu_engine.py     # Part 5 CPU + GPU (CUDA Graph / overlap) tests
│   └── test_end_to_end.py           # End-to-end MiniSGLangEngine equivalence test
├── benchmarks/
│   ├── bench_paged_attention.py     # Deliverable 3: HBM bandwidth & Split-K sweep
│   ├── bench_grouped_gemm.py        # Deliverable 4: Uniform vs Skewed routing & CUDA Graph speedup
│   └── bench_cuda_graph.py          # Deliverable 5: Eager vs CUDA Graph decode latency
├── modal_run.py                     # One-command remote runner for Modal (single H100 / A100)
├── scripts/setup_runpod.sh          # Environment bootstrap script for RunPod pods
└── pyproject.toml
```

## How to implement

1. Read `docs/assignment1_handout.md` (or the PDF) for the exact class/function signatures and contracts.
2. Implement the listed names in the corresponding `infra2027/part*.py` file (start from an empty module body if you prefer).
3. Wire your code in `tests/adapters.py`: import your classes/functions and return/call them from `get_*` / `run_*` (keep the adapter signatures unchanged).
4. Run tests from inside this directory.

## Quick Start

Run the commands below from inside the `assignment1-inference/` directory (`cd assignment1-inference`).

### 1. Local CPU Logic Tests (Mac / Laptop)

```bash
uv sync --extra dev
uv run pytest -v -m cpu
```

Until adapters are wired, CPU tests fail with `NotImplementedError` (not import errors). The scaffolding-only end-to-end preemption test still passes without student code.

### 2. Remote Single H100 / A100 via Modal

```bash
pip install modal
modal setup   # one-time auth

# Run full test suite on H100 (default)
modal run modal_run.py

# Run specific tests on A100
modal run modal_run.py --gpu A100 --pytest-args "-k paged_attention -v"

# Run benchmarks on H100
modal run modal_run.py --gpu H100 --cmd "python -m benchmarks.bench_cuda_graph"
```

### 3. RunPod Single H100 / A100 Pod

```bash
bash scripts/setup_runpod.sh
uv run pytest -v
uv run python -m benchmarks.bench_cuda_graph
```
