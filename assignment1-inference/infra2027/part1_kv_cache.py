"""Part 1: Paged KV Cache Pool & RadixAttention Prefix Tree.

Fill in the methods marked with `raise NotImplementedError`.
See docs/assignment1_handout.md (Section 2) for invariants and hints.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class KVCachePool:
    """Manages a fixed pool of physical KV pages [0, num_pages - 1].

    Invariants:
        - At all times: num_allocated_pages() + num_free_pages() == num_pages
        - Allocating more pages than available raises RuntimeError or ValueError.
        - Freeing an invalid page id or double-freeing an unallocated page raises ValueError.
    """

    def __init__(self, num_pages: int, block_size: int = 16) -> None:
        self.num_pages = num_pages
        self.block_size = block_size
        raise NotImplementedError("Part 1A: Initialize KVCachePool free list / metadata")

    def allocate(self, num_pages: int) -> list[int]:
        """Allocate `num_pages` distinct physical page IDs."""
        raise NotImplementedError("Part 1A: Implement KVCachePool.allocate")

    def free(self, page_ids: list[int]) -> None:
        """Release `page_ids` back to the free pool. Raise ValueError on invalid/double free."""
        raise NotImplementedError("Part 1A: Implement KVCachePool.free")

    def num_free_pages(self) -> int:
        """Return the number of currently free physical pages."""
        raise NotImplementedError("Part 1A: Implement KVCachePool.num_free_pages")

    def num_allocated_pages(self) -> int:
        """Return the number of currently allocated physical pages."""
        return self.num_pages - self.num_free_pages()


@dataclass
class RadixNode:
    """One node in the compressed RadixAttention prefix tree.

    ``children`` is keyed by the full token tuple of the child's first page
    (length ``block_size``; a 1-tuple when ``block_size=1``). Using the whole
    first-page key avoids collisions when two pages share the same first token.
    """

    key: tuple[int, ...] = field(default_factory=tuple)
    value: list[int] = field(default_factory=list)  # KV slot / physical page indices
    parent: RadixNode | None = None
    children: dict[tuple[int, ...], RadixNode] = field(default_factory=dict)
    lock_ref: int = 0
    last_access_time: int = 0


class RadixCache:
    """Compressed prefix tree (Radix Tree) with lock_ref protection and LRU eviction."""

    def __init__(self, kv_pool: KVCachePool | None = None, block_size: int = 1) -> None:
        self.kv_pool = kv_pool
        self.block_size = block_size
        self.root = RadixNode()
        self._clock = 0
        raise NotImplementedError("Part 1B: Initialize RadixCache state")

    def match_prefix(self, token_ids: list[int]) -> tuple[list[int], RadixNode]:
        """Find the longest cached prefix for `token_ids`.

        Returns:
            (matched_kv_indices, last_matched_node)
            Also updates `last_access_time` along the matched path.
        """
        raise NotImplementedError("Part 1B: Implement RadixCache.match_prefix")

    def insert(self, token_ids: list[int], kv_indices: list[int]) -> int:
        """Insert `(token_ids, kv_indices)` into the tree, splitting edges if needed.

        Returns:
            The length of the prefix that was already cached before this insert.
        """
        raise NotImplementedError("Part 1B: Implement RadixCache.insert (including node split)")

    def inc_lock_ref(self, node: RadixNode) -> None:
        """Increment `lock_ref` on `node` and all its ancestors up to (excluding) root."""
        raise NotImplementedError("Part 1B: Implement RadixCache.inc_lock_ref")

    def dec_lock_ref(self, node: RadixNode) -> None:
        """Decrement `lock_ref` on `node` and all its ancestors up to (excluding) root."""
        raise NotImplementedError("Part 1B: Implement RadixCache.dec_lock_ref")

    def evict(self, num_tokens: int) -> int:
        """Evict at least `num_tokens` unlocked KV slots in LRU order (leaves first).

        Never evict any node with `lock_ref > 0`. If `self.kv_pool` is set, return
        freed page IDs back to `self.kv_pool`.

        Returns:
            Actual number of KV slots evicted.
        """
        raise NotImplementedError("Part 1B: Implement RadixCache.evict (LRU leaf eviction)")

    def total_cached_tokens(self) -> int:
        """Return total number of KV slots currently stored in the tree."""
        raise NotImplementedError("Part 1B: Implement RadixCache.total_cached_tokens")
