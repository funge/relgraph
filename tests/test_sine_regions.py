# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest
from fractions import Fraction

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.core import _bool_is_false, _bool_is_true
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.proofs.monotonic import (
    _sine_region_bound,
    _sine_region_plan,
)
from relgraph_render.renderer import ProgressiveRenderer


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class SineRegionTests(unittest.TestCase):
    def setUp(self):
        self.library = os.environ["RELGRAPH_TEST_LIBRARY"]
        self.ops = _IntervalOps(self.library)

    def plan(self, source):
        return _sine_region_plan(parse_formula(source))

    def test_total_product_grammar(self):
        for source in (
            "sin(x*y)>sin(y*y)",
            "sin(x*cos(y))<sin(cos(y)*y)",
            "sin((sin(x)-y)*x)>sin(y*(y-sin(x)))",
        ):
            self.assertIsNotNone(self.plan(source), source)
        for source in (
            "sin(x*y)>=sin(y*y)",
            "sin(x*y)=sin(y*y)",
            "sin(x*y)>sin(y*y); x<0",
            "sin(x*y)>sin(y*y) or x=y",
            "sin(x*y)>sin(x/y*y)",
            "sin(x*y)>sin(sqrt(x)*y)",
            "sin(x*y)>sin(floor(x)*y)",
            "sin(x*y)>sin(x^2*y)",
            "sin(x*y)>sin(2.5*y)",
            "sin(x*y)>cos(y*y)",
            "sin((x-y)*x)>sin((y+x)*y)",
            "sin(x*y)>sin((" + "+".join(["x"] * 20) + ")*y)",
        ):
            self.assertIsNone(self.plan(source), source)

    def test_reversed_factor_on_exact_rectangles(self):
        # On this square, sine is increasing on both phase ranges.
        # Thus the original strict comparison is equivalent to x² > y².
        plan = self.plan("sin((x-y)*x)>sin(y*(y-x))")
        counts = [0, 0, 0]
        for i in range(-8, 8):
            for j in range(-8, 8):
                a, b = Fraction(i, 16), Fraction(i + 1, 16)
                c, d = Fraction(j, 16), Fraction(j + 1, 16)
                result = _sine_region_bound(
                    plan, self.ops.make(a, b), self.ops.make(c, d), self.ops
                )
                if _bool_is_true(result):
                    self.assertGreater(min(a * a, b * b), max(c * c, d * d))
                    counts[0] += 1
                elif _bool_is_false(result):
                    self.assertLessEqual(max(a * a, b * b), min(c * c, d * d))
                    counts[1] += 1
                else:
                    counts[2] += 1
        self.assertTrue(all(counts))

    def test_strict_ties_and_orientation(self):
        for op in ("<", ">"):
            plan = self.plan(f"sin(x*y){op}sin(y*y)")
            for t in (-1, 0, 1):
                v = self.ops.point(t)
                self.assertTrue(
                    _bool_is_false(_sine_region_bound(plan, v, v, self.ops))
                )
            x, y = self.ops.point(0.5), self.ops.point(0.25)
            self.assertEqual(
                _bool_is_true(_sine_region_bound(plan, x, y, self.ops)), op == ">"
            )

    def test_nonmonotone_phases(self):
        # sin(3) < sin(1) although 3 > 1. The cosine factor is negative.
        plan = self.plan("sin(x*y)>sin(y*y)")
        result = _sine_region_bound(
            plan, self.ops.point(3), self.ops.point(1), self.ops
        )
        self.assertTrue(_bool_is_false(result))
        # The same range includes sin(1.5) > sin(1).
        result = _sine_region_bound(
            plan, self.ops.make(1.5, 3), self.ops.point(1), self.ops
        )
        self.assertFalse(_bool_is_true(result) or _bool_is_false(result))

    def test_large_or_empty_range_declines(self):
        plan = self.plan("sin(x*y)>sin(y*y)")
        for x in (self.ops.empty(), self.ops.point(1.7e308)):
            result = _sine_region_bound(plan, x, self.ops.point(1.7e308), self.ops)
            self.assertFalse(_bool_is_true(result) or _bool_is_false(result))

    def test_no_contained_point_is_not_a_witness(self):
        renderer = ProgressiveRenderer(
            "sin(x*y)>sin(y*y)",
            width=8,
            height=8,
            preview=True,
            library_path=self.library,
        )
        self.assertIsNotNone(renderer._sine_region_plan)
        x = renderer.ops.make(0.5, math.nextafter(0.5, 1))
        y = renderer.ops.point(0.25)
        state = renderer._classify_box(
            x,
            y,
            allow_existence_proof=False,
            witness_x=renderer.ops.empty(),
            profile_source="region_pixel",
        )
        self.assertEqual(state, Ternary.UNDECIDED)

    def test_cooperative_interruption(self):
        plan = self.plan("sin(x*y)>sin(y*y)")

        def stop():
            raise InterruptedError

        self.ops._cooperative_control = stop
        with self.assertRaises(InterruptedError):
            _sine_region_bound(plan, self.ops.point(1), self.ops.point(0), self.ops)
