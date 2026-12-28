"""Part 2: DP=2 Attention + EP=2 MoE All-to-All & Two-Batch Overlap.

Implement the following names in this module. Exact signatures, return types,
tensor shapes/dtypes, invariants, and hints are defined in
``docs/assignment1b_handout.md`` (Section 3) and the compiled PDF. Wire your
classes into ``tests/adapters.py`` when ready.

Names to implement:
  - EPDispatcher
      - __init__
      - dispatch
      - combine
  - DPAEPTransformerLayer
      - __init__
      - load_weights
      - forward
  - TwoBatchOverlapRunner
      - __init__
      - run_tbo_step
  - RedundantExpertRouter
      - __init__
      - place_redundant_experts
      - route_with_replicas
"""
