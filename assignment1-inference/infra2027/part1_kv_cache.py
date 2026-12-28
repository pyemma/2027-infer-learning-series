"""Part 1: Paged KV Cache Pool & RadixAttention Prefix Tree.

Implement the following names in this module. Exact signatures, return types,
invariants, and hints are defined in ``docs/assignment1_handout.md`` (Section 2)
and the compiled PDF. Wire your classes into ``tests/adapters.py`` when ready.

Names to implement:
  - KVCachePool
      - __init__
      - allocate
      - free
      - num_free_pages
      - num_allocated_pages
  - RadixCache  (RadixNode is a suggested helper design in the handout)
      - __init__
      - match_prefix
      - insert
      - inc_lock_ref
      - dec_lock_ref
      - evict
      - total_cached_tokens
"""
