# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Original-grid cache parity, ownership and threshold-boundary controls."""

import unittest
from fractions import Fraction
from types import SimpleNamespace
from relgraph_render._engine.rendering.geometry import _axis_edges, _Region
from relgraph_render._engine.rendering.gcd_raster import (
    _GcdRayCandidateCache,
    _gcd_primitive_ray_region_states,
)


class Ops:
    @staticmethod
    def make(lo, hi):
        return SimpleNamespace(lo=lo, hi=hi)


class RayCacheTests(unittest.TestCase):
    def test_same_grid_all_cells_and_strict_boundaries(self):
        import math

        for size in (3, 8, 19):
            bounds = (0.0, 2.0, 0.0, 2.0)
            x = _axis_edges(0.0, 2.0, size)
            y = _axis_edges(0.0, 2.0, size)
            directions = tuple(
                (m, n) for m in range(3) for n in range(3) if math.gcd(m, n) == 1
            )
            for threshold in (Fraction(1), Fraction(4, 3)):
                plan = (threshold, directions)
                cache = _GcdRayCandidateCache(x, y, Ops(), plan)
                cache.storage.max_entries = 1  # Force eviction across original blocks.
                for row in range(size):
                    for col in range(size):
                        tile = _Region(col, col + 1, row, row + 1)
                        expected = _gcd_primitive_ray_region_states(
                            bounds, x, y, Ops(), plan, tile
                        )
                        actual = _gcd_primitive_ray_region_states(
                            bounds, x, y, Ops(), plan, tile, candidate_cache=cache
                        )
                        self.assertEqual(actual, expected)
                        # Independent exact rational cell/ray feasibility, not a
                        # rounded interval or the implementation's box helper.
                        axes = (
                            (Fraction(2 * col, size), Fraction(2 * (col + 1), size)),
                            (Fraction(2 * row, size), Fraction(2 * (row + 1), size)),
                        )
                        possible = False
                        for m, n in directions:
                            lower, upper = threshold, None
                            for coefficient, (lo, hi) in zip((m, n), axes):
                                if coefficient == 0:
                                    if not lo <= 0 <= hi:
                                        break
                                else:
                                    lower = max(lower, lo / coefficient)
                                    upper = (
                                        hi / coefficient
                                        if upper is None
                                        else min(upper, hi / coefficient)
                                    )
                            else:
                                possible |= (
                                    upper is not None
                                    and upper >= lower
                                    and upper > threshold
                                )
                        if actual[0] != 2:
                            self.assertEqual(actual[0] == 1, possible)

                with self.assertRaises(ValueError):
                    _gcd_primitive_ray_region_states(
                        bounds,
                        tuple(list(x)),
                        y,
                        Ops(),
                        plan,
                        tile,
                        candidate_cache=cache,
                    )
                self.assertLessEqual(cache.storage.weight, 16384)
                self.assertLessEqual(len(cache.storage), 256)

    def test_empty_candidates_cached_without_truth_promotion(self):
        x = _axis_edges(10.0, 11.0, 3)
        y = _axis_edges(10.0, 11.0, 3)
        cache = _GcdRayCandidateCache(x, y, Ops(), (Fraction(1), ((1, 0),)))
        self.assertEqual(cache.candidates(_Region(0, 1, 0, 1)), ())
        self.assertEqual(len(cache.storage), 1)
        self.assertEqual(cache.candidates(_Region(1, 2, 1, 2)), ())
        self.assertEqual(len(cache.storage), 1)
