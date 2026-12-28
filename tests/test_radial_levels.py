# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.proofs.radial_levels import _radial_levels
from relgraph_render.backend import PythonProgressiveSessionBackend
from relgraph_render.contract import (
    ProgressiveSessionRequest,
    ProgressiveSessionScheduling,
)

_A = "cos(pi/6*sqrt(x^2+y^2))"
_B = "cos(pi/16*sqrt((x-2)^2+y^2))"
_PRODUCT = f"{_A}*{_B}"


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class LevelTests(unittest.TestCase):
    def setUp(self):
        self.lib = os.environ["RELGRAPH_TEST_LIBRARY"]
        self.ops = _IntervalOps(self.lib)
        self.point = self.ops.point
        self.box = self.ops.make
        self.pos = self.compile(_PRODUCT + ">0")
        self.eq = self.compile(_PRODUCT + "=0")

    def compile(self, source):
        formula = parse_formula(source, optimize_for_rendering=True)
        return _radial_levels(formula, self.ops)

    def test_complete_closed_contact_only_proves_equality(self):
        x, y = self.box(3, 4), self.box(-1, 1)
        self.assertEqual(self.eq.classify(x, y), Ternary.UNDECIDED)
        self.assertEqual(self.eq.classify(x, y, x, y), Ternary.PRESENT)
        self.assertEqual(self.pos.classify(x, y, x, y), Ternary.UNDECIDED)
        self.assertEqual(
            self.pos.classify(x, y, self.point(3), self.point(0)), Ternary.UNDECIDED
        )
        self.assertEqual(self.eq.classify(x, y, self.box(3.5, 4), y), Ternary.UNDECIDED)
        self.assertEqual(self.eq.classify(x, y, self.box(2, 3), y), Ternary.UNDECIDED)
        self.assertEqual(self.eq.classify(self.box(3.5, 4), y), Ternary.ABSENT)

    def test_arc_with_four_negative_corners(self):
        x, y = self.box(2.99, 3.01), self.box(-0.5, 0.5)
        for a in (x.lo, x.hi):
            for b in (y.lo, y.hi):
                self.assertEqual(
                    self.pos.classify(self.point(a), self.point(b)), Ternary.ABSENT
                )
        for plan in (self.eq, self.pos):
            self.assertEqual(plan.classify(x, y), Ternary.UNDECIDED)
            self.assertEqual(plan.classify(x, y, x, y), Ternary.PRESENT)
        self.assertEqual(self.pos.classify(x, y, self.point(3), y), Ternary.UNDECIDED)

    def test_shifted_radii_and_signs(self):
        # The first sine vanishes at 4, 10, ... and the cosine at 2, 10, ...
        a = "sin(pi/6*sqrt(x^2+y^2)+pi/3)"
        b = "cos(pi/8*sqrt((x+1)^2+(y-2)^2)+pi/4)"
        for factor, distances, center, other in (
            (a, (4, 10), (0, 0), "cos(pi/64*sqrt((x+5)^2+y^2))"),
            (b, (2, 10), (-1, 2), "cos(pi/64*sqrt(x^2+y^2))"),
        ):
            pos = self.compile(f"{factor}*{other}>0")
            eq = self.compile(f"{factor}*{other}=0")
            for r in range(13):
                x, y = self.point(center[0] + r), self.point(center[1])
                expected = r < distances[0] or r > distances[1]
                self.assertEqual(
                    eq.classify(x, y, x, y) == Ternary.PRESENT, r in distances
                )
                self.assertEqual(pos.classify(x, y, x, y) == Ternary.PRESENT, expected)

    def test_isolated_zero_and_thin_witness(self):
        p = self.compile(f"sin(pi/4*sqrt(x^2+y^2))*{_B}=0")
        z = self.point(0)
        self.assertEqual(p.classify(z, z, z, z), Ternary.PRESENT)
        tiny = self.point(math.nextafter(3, 4))
        self.assertIsNone(self.eq.classify(tiny, z, tiny, z))
        self.assertIsNone(self.eq.classify(self.point(1025), z))

    def test_decline(self):
        for source in (
            _PRODUCT + ">1",
            _PRODUCT + ">=0",
            _PRODUCT + ">0;x>1",
            _PRODUCT + "=0 or y=0",
            _A + ">0",
            f"{_A}*{_A}>0",
            _PRODUCT.replace("x-2", "x-2.0000000000000001") + ">0",
            _PRODUCT.replace("x^2", "x^3") + ">0",
            _PRODUCT.replace("+y^2", "-y^2") + "=0",
            _PRODUCT.replace("pi/6", "pi/7") + ">0",
            _PRODUCT.replace("+y^2))", "+y^2)+pi/5)", 1) + "=0",
            _PRODUCT.replace("pi/6", "1/x") + ">0",
        ):
            with self.subTest(source=source):
                self.assertIsNone(self.compile(source))

    def test_batch_preserves_misses_and_owner(self):
        data = bytearray([2] * 16)
        data[0] = 0
        self.assertIsNone(self.pos.batches((0, 1, 0, 1), 3, 4, data))
        tiles = self.pos.batches((2, 4, -1, 1), 4, 4, data)
        cells = {(x, y): s for x, y, s in next(tiles).pixels}
        self.assertNotIn((0, 0), cells)
        self.assertNotIn((2, 2), cells)  # tangent only
        self.assertEqual(cells[1, 2], Ternary.PRESENT)
        self.assertEqual(cells[3, 2], Ternary.ABSENT)
        self.assertEqual(data.count(2), 15)

    def test_interrupt_before_batch_publication(self):
        def stop():
            raise InterruptedError

        self.ops._cooperative_control = stop
        data = bytearray([2] * 64)
        with self.assertRaises(InterruptedError):
            next(self.eq.batches((0, 8, 0, 8), 8, 8, data))
        self.assertEqual(data.count(2), 64)

    def test_cache_ownership_and_separate_conclusions(self):
        backend = PythonProgressiveSessionBackend(self.lib)

        def open_layer(owner, source, depth=None):
            session = owner.create(
                ProgressiveSessionRequest(
                    source,
                    width=8,
                    height=8,
                    max_subdivision_depth=depth,
                    scheduling=ProgressiveSessionScheduling.PREVIEW_THEN_REFINE,
                )
            )
            self.addCleanup(session.close)
            return session._renderer._radial_levels

        pos = open_layer(backend, _PRODUCT + ">0")
        eq = open_layer(backend, _PRODUCT + "=0")
        self.assertIs(pos.sign, eq.sign)
        x, y = self.point(0), self.point(0)
        self.assertEqual(pos.classify(x, y), Ternary.PRESENT)
        self.assertEqual(eq.classify(x, y), Ternary.ABSENT)
        self.assertEqual(pos.sign.cache_info().hits, 1)
        other = open_layer(PythonProgressiveSessionBackend(self.lib), _PRODUCT + "=0")
        changed = open_layer(backend, _PRODUCT.replace("x-2", "x-3") + "=0")
        self.assertIsNot(other.sign, eq.sign)
        self.assertIsNot(changed.sign, eq.sign)
        self.assertIsNone(open_layer(backend, _PRODUCT + ">0", 1))
