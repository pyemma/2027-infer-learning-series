"""Part 2: Continuous Batching, Chunked Prefill & Overlap Scheduling.

Implement the following names in this module. Exact signatures, return types,
invariants, and hints are defined in ``docs/assignment1_handout.md`` (Section 3)
and the compiled PDF. Wire your classes into ``tests/adapters.py`` when ready.

Names to implement:
  - Scheduler
      - __init__
      - add_request
      - has_unfinished_requests
      - schedule
      - update_after_step
  - OverlapExecutor
      - __init__
      - run_to_completion
"""
