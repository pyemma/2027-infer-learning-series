# 2027 Infra Learning Series

This repository collects systems and inference-infrastructure learning assignments for 2027. Each assignment lives in its own directory so you can work through them in order and compare solutions side by side.

Current assignment:

- [**Assignment 1: Inference Engine & GPU Kernels**](assignment1-inference/) — Mini-SGLang inference engine, MoE/FP8 GPU kernels, and decode CUDA Graph / stream overlap (CS336-style starter)
  - Handout PDF: [assignment1-inference/docs/infra2027_assignment1.pdf](assignment1-inference/docs/infra2027_assignment1.pdf) (canonical interface signatures and contracts)
  - Markdown handout: [assignment1-inference/docs/assignment1_handout.md](assignment1-inference/docs/assignment1_handout.md)
  - Student files list only the names to implement; wire your implementation in `tests/adapters.py` before running tests
  - Parts 1–5: KV/Radix → Scheduler → Paged Attention → Grouped GEMM/FP8 → GPU Paged KV + CUDA Graph + Async Overlap

Install dependencies and run commands from inside the corresponding assignment directory, for example:

```bash
cd assignment1-inference
uv sync --extra dev
uv run pytest -v -m cpu
```
