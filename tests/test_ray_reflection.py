# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
from fractions import Fraction
import unittest
from unittest.mock import patch

from relgraph_render import renderer as r
from relgraph_render._engine.rendering.gcd_raster import _gcd_primitive_ray_region_states
from relgraph_render._engine.rendering.geometry import _Region, _axis_edges
from relgraph_render._engine.rendering.reflection import _SignReflection


class BoxOps:
    @staticmethod
    def make(lo, hi):
        from types import SimpleNamespace
        return SimpleNamespace(lo=lo, hi=hi)


class RayReflectionTests(unittest.TestCase):
    def test_one_axis_preserves_spread_order_and_pending_count(self):
        for width, height in ((1, 1), (37, 51), (81, 63), (1024, 1025)):
            for rx, ry in ((True, False), (False, True)):
                tiles = _SignReflection(width, height, rx, ry).representative_tiles()
                xs = range(width // 2 if rx else 0, width, 16)
                ys = range(height // 2 if ry else 0, height, 16)
                grid = [(x, y) for y in ys for x in xs]
                bits = (len(grid) - 1).bit_length()
                indices = sorted(range(len(grid)), key=lambda i: int(f"{i:0{bits}b}"[::-1], 2))
                for remaining, index in zip(range(len(grid), 0, -1), indices, strict=True):
                    self.assertEqual(len(tiles), remaining)
                    tile = next(tiles)
                    self.assertEqual((tile.x0, tile.y0), grid[index])
                self.assertEqual(len(tiles), 0)
                self.assertIsNone(next(tiles, None))

    def test_centered_stream_increases_radius_and_covers_truncated_edges(self):
        for width, height in ((2, 2), (81, 63), (37, 91), (256, 256)):
            tiles = _SignReflection(width, height, True, True).representative_tiles()
            left, bottom = width // 2, height // 2
            expected = {(x, y) for x in range(left, width, 4) for y in range(bottom, height, 4)}
            previous = 0
            for tile in tiles:
                expected.remove((tile.x0, tile.y0))
                self.assertEqual(len(tiles), len(expected))
                self.assertEqual(tile.x1, min(tile.x0 + 4, width))
                self.assertEqual(tile.y1, min(tile.y0 + 4, height))
                radius = (tile.x0 + 2 - left)**2 + (tile.y0 + 2 - bottom)**2
                self.assertGreaterEqual(radius, previous)
                previous = radius
            self.assertFalse(expected)

    def test_orbits_partition_odd_rectangular_original_lattice(self):
        x, y = _axis_edges(-10., 10., 35), _axis_edges(-5., 5., 18)
        m = _SignReflection.for_edges(x, y)
        cells = []
        for region in m.representative_tiles():
            for row in range(region.y0, region.y1):
                for col in range(region.x0, region.x1):
                    cells.extend(m.orbit(col, row))
        self.assertEqual(sorted(cells), sorted((i,j) for i in range(35) for j in range(18)))
        changed = list(x)
        lo, hi = changed[0]
        changed[0] = (math.nextafter(lo, math.inf), hi)
        m = _SignReflection.for_edges(tuple(changed), y)
        self.assertFalse(m.reflect_x)
        self.assertTrue(m.reflect_y)

    @unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "requires built native library")
    def test_high_resolution_proof_queues_only_the_current_tile(self):
        a = r.ProgressiveRenderer(
            "gcd(x,y)>1", bounds=(-4., 4., -4., 4.), width=1024, height=1024,
            preview=True, library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        self.assertEqual(a._refine_gcd_primitive_ray_raster(1), 1)
        self.assertIsNotNone(a._gcd_ray_reflection)
        self.assertEqual(len(a._gcd_ray_tiles), 128 * 128 - 1)
        self.assertLessEqual(len(a._pending_regions), 2)
        data = a.snapshot().data
        pixels = (512 * 1024 + 512, 512 * 1024 + 511,
                  511 * 1024 + 512, 511 * 1024 + 511)
        self.assertTrue(all(data[i] == r.Ternary.ABSENT for i in pixels))

    @unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "requires built native library")
    def test_centered_preview_uses_original_pixel_budget(self):
        a = r.ProgressiveRenderer(
            "gcd(x,y)>1", bounds=(-4., 4., -4., 4.), width=64, height=64,
            preview=True, library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        total = 0
        for budget in (0, 1, 3, 5, 16, 27, 32):
            data = a.refine_budget(
                max_regions=32, max_boxes=0, max_work_quanta=budget, time_budget_seconds=1.,
            ).data
            total += budget
            self.assertEqual(len(data) - data.count(r.Ternary.UNDECIDED), 4 * total)
            self.assertEqual(data[0], r.Ternary.UNDECIDED)

    def test_boundary_only_and_strict_threshold(self):
        for bounds, direction, perturbed, state in (
            ((1.75, 2., 2., 2.25), (1, 1), False, r.Ternary.PRESENT),
            ((-2., -1.75, 2., 2.25), (-1, 1), False, r.Ternary.PRESENT),
            ((0.75, 1., 1., 1.25), (1, 1), False, r.Ternary.ABSENT),
            ((1.75, 2., 2., 2.25), (1, 1), True, r.Ternary.UNDECIDED),
        ):
            x = _axis_edges(*bounds[:2], 1)
            y = _axis_edges(*bounds[2:], 1)
            if perturbed:
                x = (x[0], (math.nextafter(x[1][0], -math.inf), x[1][1]))
            got = _gcd_primitive_ray_region_states(
                bounds, x, y, BoxOps(), (Fraction(1), (direction,)), _Region(0, 1, 0, 1)
            )
            self.assertEqual(got, bytes((state,)))

    @unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "requires built native library")
    def test_interrupted_proof_does_not_consume_an_orbit(self):
        a = r.ProgressiveRenderer(
            "gcd(x,y)>1", bounds=(-4., 4., -4., 4.), width=32, height=32,
            preview=True, library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        a._refine_gcd_primitive_ray_raster(1)
        owners = tuple(a._pending_regions)
        data = a.snapshot().data
        counts = tuple(a._pixel_counts)
        with patch.object(r, "_gcd_primitive_ray_region_states", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                a._refine_gcd_primitive_ray_raster(1)
        self.assertEqual(tuple(a._pending_regions), owners)
        self.assertEqual(a.snapshot().data, data)
        self.assertEqual(tuple(a._pixel_counts), counts)
        self.assertEqual(a._refine_gcd_primitive_ray_raster(1), 1)
        self.assertNotEqual(tuple(a._pending_regions), owners)

    @unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "requires built native library")
    def test_progressive_sweep_matches_non_reflected_final_states(self):
        for bounds, w, h in [
            ((-4., 4., -4., 4.), 32, 32),
            ((-4., 4., -5., 5.), 35, 18),
            ((-3., 4., -5., 5.), 35, 18),
        ]:
            args=dict(bounds=bounds, width=w, height=h, preview=True,
                      library_path=os.environ["RELGRAPH_TEST_LIBRARY"])
            ref=r.ProgressiveRenderer("gcd(x,y)>1",**args)
            cand=r.ProgressiveRenderer("gcd(x,y)>1",**args)
            for arm in (ref,cand):
                result=arm.snapshot()
                for _ in range(1000):
                    if arm.complete:
                        break
                    if arm is ref:
                        with patch.object(_SignReflection,"for_edges",return_value=None):
                            result=arm.refine_budget(max_work_quanta=32,time_budget_seconds=1.)
                    else:
                        result=arm.refine_budget(max_work_quanta=32,time_budget_seconds=1.)
                self.assertTrue(arm.complete)
                if arm is ref:
                    expected=result.data
            self.assertEqual(result.data, expected)
            self.assertLess(cand._direct_absent_classifications, ref._direct_absent_classifications)
            if w==32:
                self.assertEqual(result.data.count(r.Ternary.PRESENT),456)
                self.assertEqual(result.data.count(r.Ternary.UNDECIDED),0)
