"""Part 3: 1P1D Prefill-Decode Disaggregation.

Implement the following names in this module. Exact signatures, return types,
tensor shapes/dtypes, invariants, and hints are defined in
``docs/assignment1b_handout.md`` (Section 4) and the compiled PDF. Wire your
classes into ``tests/adapters.py`` when ready.

Names to implement:
  - KVTransferChannel
      - __init__
      - send_kv_pages
      - recv_kv_pages
  - PrefillWorker
      - __init__
      - load_weights
      - run_prefill_and_push_kv
  - DecodeWorker
      - __init__
      - load_weights
      - poll_incoming_kv
      - first_token_id
      - run_decode_step
"""
