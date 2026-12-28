"""Part 1 Tests: KVCachePool & RadixCache (pure CPU, fast local verification)."""

from __future__ import annotations

import pytest

from tests.adapters import get_kv_cache_pool, get_radix_cache


@pytest.mark.cpu
def test_kv_pool_allocate_free_invariants() -> None:
    pool = get_kv_cache_pool(num_pages=16, block_size=16)
    assert pool.num_free_pages() == 16
    assert pool.num_allocated_pages() == 0

    p1 = pool.allocate(5)
    p2 = pool.allocate(11)
    assert len(p1) == 5 and len(p2) == 11
    assert len(set(p1) | set(p2)) == 16
    assert pool.num_free_pages() == 0

    with pytest.raises((RuntimeError, ValueError)):
        pool.allocate(1)

    pool.free(p1)
    assert pool.num_free_pages() == 5
    assert pool.num_allocated_pages() + pool.num_free_pages() == 16

    # Double-free must raise ValueError
    with pytest.raises(ValueError):
        pool.free([p1[0]])

    # Out-of-bounds free must raise ValueError
    with pytest.raises(ValueError):
        pool.free([999])


@pytest.mark.cpu
def test_radix_insert_match_and_node_split_lock_inheritance() -> None:
    cache = get_radix_cache(kv_pool=None, block_size=1)

    cache.insert([10, 20, 30, 40], [0, 1, 2, 3])
    matched, node_a = cache.match_prefix([10, 20, 30, 40])
    assert matched == [0, 1, 2, 3]

    # Lock full path before splitting
    cache.inc_lock_ref(node_a)

    # Partial match forces a split at [10, 20]
    cache.insert([10, 20, 99, 100], [0, 1, 4, 5])
    matched_b, node_b = cache.match_prefix([10, 20, 99, 100])
    assert matched_b == [0, 1, 4, 5]

    # Original sequence must still match intact
    matched_a2, _ = cache.match_prefix([10, 20, 30, 40])
    assert matched_a2 == [0, 1, 2, 3]

    # Evicting should NOT touch locked prefix [10, 20] or locked branch [30, 40]
    evicted = cache.evict(100)
    assert evicted == 2  # only unlocked [99, 100] can be evicted
    matched_after, _ = cache.match_prefix([10, 20, 30, 40])
    assert matched_after == [0, 1, 2, 3]

    # After unlocking, everything becomes evictable
    cache.dec_lock_ref(node_a)
    evicted2 = cache.evict(100)
    assert evicted2 == 4
    assert cache.total_cached_tokens() == 0


@pytest.mark.cpu
def test_radix_lru_eviction_order() -> None:
    pool = get_kv_cache_pool(num_pages=10, block_size=1)
    cache = get_radix_cache(kv_pool=pool, block_size=1)

    p1 = pool.allocate(3)
    p2 = pool.allocate(3)
    p3 = pool.allocate(3)
    cache.insert([1, 2, 3], p1)
    cache.insert([4, 5, 6], p2)
    cache.insert([7, 8, 9], p3)

    # Touch [1, 2, 3] so [4, 5, 6] becomes the least-recently-used leaf
    cache.match_prefix([1, 2, 3])

    evicted = cache.evict(3)
    assert evicted >= 3
    assert pool.num_free_pages() >= 4  # 1 initially free + 3 evicted

    # [4, 5, 6] should have been evicted first; [1, 2, 3] and [7, 8, 9] remain
    m2, _ = cache.match_prefix([4, 5, 6])
    m1, _ = cache.match_prefix([1, 2, 3])
    assert m2 == []
    assert len(m1) == 3
