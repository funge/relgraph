# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest
from unittest.mock import Mock

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.proofs.polar_remainder import _band, _polar_remainder
from relgraph_render.renderer import ProgressiveRenderer

_FORMULA = "mod(sqrt(x^2+y^2)-3/2*atan2(y,x)+cos(x)+sin(y),3*pi)<pi/2"


class BandTests(unittest.TestCase):
    def test_strict_edges_and_negative_quotients(self):
        for start in (-12, -3, 0, 6):
            edge = start + 0.5
            self.assertEqual(
                _band(start, math.nextafter(edge, start), 3), Ternary.PRESENT
            )
            self.assertEqual(_band(edge, edge, 3), Ternary.ABSENT)
            self.assertEqual(_band(edge, start + 3, 3), Ternary.UNDECIDED)
            self.assertEqual(
                _band(math.nextafter(start, -math.inf), start, 3), Ternary.UNDECIDED
            )
            self.assertEqual(_band(start, edge, 3), Ternary.UNDECIDED)
        self.assertEqual(_band(-0.001, -0.001, 1), Ternary.ABSENT)
        self.assertEqual(_band(-math.inf, 1, 1), Ternary.UNDECIDED)
        self.assertEqual(_band(0, math.nan, 1), Ternary.UNDECIDED)


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class PolarRemainderTests(unittest.TestCase):
    def setUp(self):
        self.ops = _IntervalOps(os.environ["RELGRAPH_TEST_LIBRARY"])
        self.point, self.box = self.ops.point, self.ops.make
        self.plan = self.compile(_FORMULA)
        self.assertIsNotNone(self.plan)

    def compile(self, source):
        return _polar_remainder(
            parse_formula(source, optimize_for_rendering=True), self.ops
        )

    def test_origin_is_excluded(self):
        zero = self.point(0)
        x = self.box(0, 0.125)
        self.assertEqual(self.plan.classify(zero, zero, zero, zero), Ternary.ABSENT)
        self.assertEqual(self.plan.classify(x, zero), Ternary.UNDECIDED)
        self.assertEqual(self.plan.classify(x, zero, zero, zero), Ternary.UNDECIDED)
        self.assertEqual(self.plan.classify(x, zero, x, zero), Ternary.PRESENT)

    def test_cut_limit_is_not_a_witness(self):
        plan = self.compile(_FORMULA.replace("3*pi", "4*pi"))
        x, y = self.point(-10), self.box(-0.001, 0)
        self.assertEqual(plan.classify(x, y), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(x, y, x, y), Ternary.PRESENT)
        for signed in (0.0, -0.0):
            zero = self.point(signed)
            self.assertEqual(plan.classify(x, zero), Ternary.ABSENT)
            self.assertEqual(plan.classify(x, y, x, zero), Ternary.UNDECIDED)

    def test_interior_hit_with_four_absent_corners(self):
        # The residual has to cover an interior minimum between endpoints.
        for a in (2, 3):
            for b in (-1, 0):
                self.assertEqual(
                    self.plan.classify(self.point(a), self.point(b)), Ternary.ABSENT
                )
        self.assertEqual(
            self.plan.classify(self.point(2.5), self.point(-0.5)), Ternary.PRESENT
        )
        x, y = self.box(2, 3), self.box(-1, 0)
        self.assertEqual(self.plan.classify(x, y), Ternary.UNDECIDED)
        self.assertEqual(self.plan.classify(x, y, x, y), Ternary.PRESENT)
        self.assertEqual(self.plan.classify(x, y, self.point(1), y), Ternary.UNDECIDED)

    def test_curvature_admission(self):
        for n, admitted in [(8, True), (9, False)]:
            plan = self.compile(_FORMULA.replace("3/2", f"{n}/2"))
            plan._cell = Mock(return_value=Ternary.UNDECIDED)
            x, y = self.box(2, 3), self.box(-1, 0)
            plan.classify(x, y, x, y)
            self.assertEqual(plan._cell.called, admitted)
            plan._cell.reset_mock()
            plan.classify(x, y, self.point(2.5), y)
            self.assertFalse(plan._cell.called)
            x = self.box(-4, -3)
            plan.classify(x, y, x, y)
            self.assertFalse(plan._cell.called)
            x = self.box(1, 2)
            plan.classify(x, y, x, y)
            self.assertFalse(plan._cell.called)

    def test_declines(self):
        for old, new in (
            ("x^2", "x^3"),
            ("+y^2", "-y^2"),
            ("3/2", "3/0"),
            ("3/2", "3/x"),
            ("3/2", "3.00000000000000001/2"),
            ("3*pi", "0*pi"),
            ("3*pi", "pi*3"),
            ("atan2(y,x)", "atan2(x,y)"),
            ("sin(y)", "sin(x)"),
            ("cos(x)", "cos(x+1)"),
            ("pi/2", "pi/3"),
            ("<", "<="),
            ("mod", "fmod"),
        ):
            with self.subTest(new=new):
                self.assertIsNone(self.compile(_FORMULA.replace(old, new)))
        self.assertIsNone(self.compile(_FORMULA + ";x>0"))
        self.assertIsNone(self.compile(_FORMULA + " or y=0"))
        self.assertIsNone(self.plan.classify(self.point(1025), self.point(0)))

    def test_sub_ulp_inner_box_and_interruption(self):
        x = math.nextafter(0.125, 1)
        xs = ((0.125, 0.125), (0.125, x), (0.125, x), (x, x))
        ys = ((0.0, 0.0), (0.01, 0.01))
        data = bytearray([2, 2, 2])
        batch = next(self.plan.batches(xs, ys, data))
        self.assertNotIn((1, 0, Ternary.PRESENT), batch.pixels)
        self.ops._cooperative_control = Mock(side_effect=[None, InterruptedError])
        with self.assertRaises(InterruptedError):
            next(self.plan.batches(xs, ys, data))
        self.assertEqual(data, bytearray([2, 2, 2]))

    def test_preview_depth_and_grid_limits(self):
        for preview, depth, limit, enabled in (
            (True, None, 5, True),
            (False, None, 5, False),
            (True, 2, 5, False),
            (True, None, 1025, False),
        ):
            renderer = ProgressiveRenderer(
                _FORMULA,
                bounds=(-limit, limit, -limit, limit),
                width=8,
                height=8,
                preview=preview,
                max_subdivision_depth=depth,
                library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
            )
            self.assertEqual(renderer._polar_remainder is not None, enabled)
