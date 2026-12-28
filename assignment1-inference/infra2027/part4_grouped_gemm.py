"""Part 4: MoE Grouped GEMM (Contiguous & Masked) & Block-Scaled FP8 Kernel.

Implement the following names in this module. Exact signatures, tensor layouts,
CUDA Graph constraints, and hints are defined in ``docs/assignment1_handout.md``
(Section 5) and the compiled PDF. Wire your functions into ``tests/adapters.py``
when ready.

Names to implement:
  - m_grouped_gemm_contiguous
  - m_grouped_gemm_masked
  - quantize_fp8_1x128
  - quantize_fp8_128x128
  - fp8_block_scaled_gemm_nt
"""
