"""End-to-End Integration Test: MiniSGLangEngine greedy equivalence vs sequential baseline."""

from __future__ import annotations

import pytest

from infra2027.engine import MiniSGLangEngine
from infra2027.model import ToyMiniLM
from infra2027.types import ModelConfig, SamplingParams
from tests.adapters import get_kv_cache_pool, get_radix_cache, get_scheduler


@pytest.mark.cpu
def test_end_to_end_greedy_equivalence_with_shared_prefixes() -> None:
    model = ToyMiniLM(ModelConfig(), seed=123)
    pool = get_kv_cache_pool(num_pages=128, block_size=16)
    radix = get_radix_cache(kv_pool=pool, block_size=16)
    sched = get_scheduler(
        kv_pool=pool,
        radix_cache=radix,
        max_num_batched_tokens=64,
        chunked_prefill_size=16,
    )
    engine = MiniSGLangEngine(model=model, scheduler=sched, device="cpu")

    shared_sys = list(range(10, 42))  # 32-token shared system prompt
    prompts = {
        "req_0": shared_sys + [50, 51, 52, 53, 54],
        "req_1": shared_sys + [60, 61, 62, 63, 64, 65, 66],
        "req_2": list(range(70, 115)),  # completely distinct prompt
    }

    max_new = 12
    for rid, p in prompts.items():
        engine.add_request(rid, p, SamplingParams(temperature=0.0, max_new_tokens=max_new, eos_token_id=None))

    batched_out = engine.run_to_completion()

    for rid, p in prompts.items():
        seq_ref = model.generate_sequential_greedy(p, max_new_tokens=max_new, eos_token_id=None, device="cpu")
        assert batched_out[rid] == seq_ref, f"Mismatch for {rid}: {batched_out[rid]} != {seq_ref}"
