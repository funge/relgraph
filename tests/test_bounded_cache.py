# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import unittest
from relgraph_render._engine.bounded_cache import BoundedCache


class BoundedCacheTests(unittest.TestCase):
    def test_lru_and_weight_limits(self):
        cache = BoundedCache(max_entries=2, max_weight=4)
        cache.put("a", (), weight=1)
        cache.put("b", "b", weight=2)
        self.assertEqual(cache.get("a"), ())
        cache.put("c", "c", weight=2)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.weight, 3)
        cache.put("a", "large", weight=5)
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.weight, 2)
        cache.clear()
        self.assertEqual((len(cache), cache.weight), (0, 0))

    def test_disabled_and_owner_isolation(self):
        a = BoundedCache(max_entries=0, max_weight=10)
        b = BoundedCache(max_entries=2, max_weight=10)
        a.put(1, "a")
        b.put(1, "b")
        self.assertIsNone(a.get(1))
        self.assertEqual(b.get(1), "b")
        with self.assertRaises(ValueError):
            b.put(2, "bad", weight=0)

    def test_eviction_releases_values(self):
        import weakref

        class Value:
            pass

        cache = BoundedCache(max_entries=1, max_weight=1)
        value = Value()
        reference = weakref.ref(value)
        cache.put("a", value)
        del value
        self.assertIsNotNone(reference())
        cache.put("b", Value())
        self.assertIsNone(reference())
