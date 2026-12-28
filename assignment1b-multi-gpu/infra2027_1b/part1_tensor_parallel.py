"""Part 1: TP=2 & Multi-GPU Decode CUDA Graph.

Implement the following names in this module. Exact signatures, return types,
tensor shapes/dtypes, invariants, and hints are defined in
``docs/assignment1b_handout.md`` (Section 2) and the compiled PDF. Wire your
classes into ``tests/adapters.py`` when ready.

Names to implement:
  - ColumnParallelLinear
      - __init__
      - load_full_weight
      - forward
  - RowParallelLinear
      - __init__
      - load_full_weight
      - forward
  - VocabParallelEmbedding
      - __init__
      - load_full_weight
      - forward
  - TPTransformerLayer
      - __init__
      - load_full_weights
      - forward
  - SPMDSchedulerSync
      - __init__
      - broadcast_batch_meta
  - TPGraphRunner
      - __init__
      - capture
      - replay
"""
