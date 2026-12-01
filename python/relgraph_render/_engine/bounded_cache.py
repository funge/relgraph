# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Owner-local LRU storage; callers own keys, values and correctness rules."""

from collections import OrderedDict


class BoundedCache:
    def __init__(self, *, max_entries: int, max_weight: int):
        if max_entries < 0 or max_weight < 0:
            raise ValueError("cache limits must be nonnegative")
        self.max_entries = max_entries
        self.max_weight = max_weight
        self.weight = 0
        self._items = OrderedDict()

    def get(self, key, default=None):
        item = self._items.get(key)
        if item is None:
            return default
        self._items.move_to_end(key)
        return item[0]

    def put(self, key, value, *, weight: int = 1):
        if weight < 1:
            raise ValueError("cache weight must be positive")
        old = self._items.pop(key, None)
        if old is not None:
            self.weight -= old[1]
        if not self.max_entries or weight > self.max_weight:
            return
        self._items[key] = (value, weight)
        self.weight += weight
        while len(self._items) > self.max_entries or self.weight > self.max_weight:
            _, (_, removed) = self._items.popitem(last=False)
            self.weight -= removed

    def clear(self):
        self._items.clear()
        self.weight = 0

    def __len__(self):
        return len(self._items)
