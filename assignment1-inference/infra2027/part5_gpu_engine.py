"""Part 5: GPU Paged KV Engine, Decode CUDA Graph & Async Stream Overlap.

Implement the following names in this module. Exact signatures, tensor shapes,
dtypes, invariants, and hints are defined in ``docs/assignment1_handout.md``
(Section 6) and the compiled PDF. Wire your classes/functions into
``tests/adapters.py`` when ready.

Names to implement:
  - PagedKVCacheTensor
      - __init__
      - get_layer_kv
      - store_kv_cache
  - PageTable
      - __init__
      - allocate_row
      - free_row
      - write_pages
      - get_block_table
      - dummy_row_idx  (property)
      - dummy_page_id  (property)
  - sample_tokens
  - GraphRunner
      - __init__
      - can_use_cuda_graph
      - replay
      - destroy
  - AsyncOverlapEngine
      - __init__
      - run_to_completion
"""
