"""Admit-all LRU edge cache at the WiFi AP (Section IV)."""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional

from .models import ChunkKey


class LRUCache:
    """Least-Recently-Used cache with bit capacity constraint S."""

    def __init__(self, capacity_bits: float) -> None:
        self.capacity_bits = float(capacity_bits)
        self.used_bits: float = 0.0
        self._items: OrderedDict[ChunkKey, float] = OrderedDict()

    def contains(self, key: ChunkKey) -> bool:
        """Return x_{j,k,m} == 1 without modifying recency."""
        return key in self._items

    def touch(self, key: ChunkKey) -> bool:
        """Mark key as most recently used if present. Returns True if cached."""
        if key in self._items:
            self._items.move_to_end(key, last=True)
            return True
        return False

    def put(self, key: ChunkKey, size_bits: float) -> bool:
        """Admit chunk into cache with LRU eviction if needed.

        Returns True if the chunk is stored, False if it exceeds total capacity.
        """
        size_bits = float(size_bits)
        if size_bits > self.capacity_bits:
            return False

        if key in self._items:
            old_size = self._items.pop(key)
            self.used_bits -= old_size

        while self._items and (self.used_bits + size_bits > self.capacity_bits):
            _, evicted_size = self._items.popitem(last=False)
            self.used_bits -= evicted_size

        self._items[key] = size_bits
        self.used_bits += size_bits
        return True

    def get(self, key: ChunkKey) -> Optional[float]:
        """Return cached chunk size (bits) and mark as most recently used, or None."""
        size = self._items.get(key)
        if size is not None:
            self._items.move_to_end(key, last=True)
        return size

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: object) -> bool:
        return key in self._items
