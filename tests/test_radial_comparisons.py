# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest
from fractions import Fraction

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.proofs.radial_comparisons import _radial_comparison
from relgraph_render._engine.proofs.wave_regions import _wave_region_plan


def _periodic():
    phases = ("4*x", "2*(x+sqrt(4)*y)", "2*(x-sqrt(4)*y)")
    total = "+".join(f"(abs(mod({p},4)-2)-1)" for p in phases)
    m = f"mod({total},4)"
    return f"2/pi*atan(y/abs(x)*sin(3/5*sqrt(x**2+y**2))**(1/9))<max(min({m},2-{m}),{m}-4)"


def _signed():
    def sign(s):
        return f"(ceil(min(1,max(0,{s})))-ceil(min(1,max(0,-{s}))))"

    factors = sign("sin(7*(x-y))") + "*" + sign("sin(11*x)")
    return f"tan(sqrt(x**2+y**2))*{factors}<max(sin(x*cos(y)),cos(y*sin(x)))"


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class RadialComparisonTests(unittest.TestCase):
    def setUp(self):
        self.ops = _IntervalOps(os.environ["RELGRAPH_TEST_LIBRARY"])
        self.periodic = self.compile(_periodic())
        self.signed = self.compile(_signed())
        self.assertIsNotNone(self.periodic)
        self.assertIsNotNone(self.signed)

    def compile(self, source):
        formula = parse_formula(source, optimize_for_rendering=True)
        return _radial_comparison(formula, _wave_region_plan(formula), self.ops)

    def test_require_strict_single_comparison_and_exact_radius(self):
        for source in (_periodic(), _signed()):
            for other in (
                source + ";x>0", source + " or y=0", source.replace("<", "<="),
                source.replace("x**2", "x**3"), source.replace("y**2", "y**2.0000000000000001"),
                source.replace("sqrt(x", "sqrt(1/x"),
            ):
                self.assertIsNone(self.compile(other))

    def test_require_exact_periods_sign_pairs_and_thresholds(self):
        for original, changes in (
            (_periodic(), (
                ("4*x", "5*x"), ("sqrt(4)*y", "sqrt(4)*x"), ("1/9", "1/8"),
                ("3/5", "3/5.000000000000001"), ("abs(x)", "x"),
                ("x-sqrt(4)", "x-sqrt(9)"), ("mod(", "fmod("),
            )),
            (_signed(), (
                ("7*", "7.00000000000000001*"), ("11*", "0*"), ("x-y", "x+y"),
                ("-sin(7", "-sin(8"), ("y*sin(x)", "y*cos(x)"), ("max(sin", "min(sin"),
            )),
        ):
            for old, new in changes:
                with self.subTest(old=old):
                    self.assertIn(old, original)
                    self.assertIsNone(self.compile(original.replace(old, new)))

    def test_perimeter_includes_exact_remainders_and_cuts(self):
        for i in range(-16, 17):
            for j in range(-12, 13):
                x, y = Fraction(i, 8), Fraction(j, 8)
                phases = (4*x, 2*(x+2*y), 2*(x-2*y))
                m = sum(abs(t % 4 - 2) - 1 for t in phases) % 4
                expected = max(min(m, 2 - m), m - 4)
                a, b = float(x), float(y)
                box = self.periodic.right(self.ops.make(a, a + 1/32), self.ops.make(b - 1/32, b))
                self.assertTrue(box.lo <= expected <= box.hi)

    def test_undefined_axis_and_strict_tie(self):
        zero = self.ops.point(0)
        self.assertEqual(self.periodic.classify(zero, zero), Ternary.ABSENT)
        # x=1/8, y=0: perimeter 1 and both sides are exactly zero.
        x = self.ops.point(.125)
        self.assertEqual(self.periodic.classify(x, zero, x, zero), Ternary.ABSENT)
        axis = self.ops.make(-.001, .001)
        self.assertEqual(self.periodic.classify(axis, self.ops.point(1)), Ternary.ABSENT)
        self.assertNotEqual(self.periodic.classify(axis, self.ops.point(-.125)), Ternary.PRESENT)

    def test_negative_ninth_root_keeps_its_sign(self):
        # At x=49/8 the right side is zero. The radial sine is negative.
        x, y = self.ops.point(6.125), self.ops.point(1)
        self.assertEqual(self.periodic.classify(x, y), Ternary.PRESENT)
        self.assertEqual(self.periodic.classify(x, self.ops.neg(y)), Ternary.ABSENT)

    def test_tangent_pole_is_not_cancelled_by_a_zero_factor(self):
        zero = self.ops.point(0)
        pole = self.ops.make(1.57, 1.58)
        self.assertEqual(self.signed.classify(zero, pole), Ternary.UNDECIDED)
        self.assertEqual(self.signed.classify(zero, self.ops.point(1)), Ternary.PRESENT)
        self.assertEqual(self.signed.classify(zero, pole, zero, pole), Ternary.PRESENT)
        x = self.ops.point(1)
        self.assertEqual(self.signed.classify(x, x), Ternary.PRESENT)

    def test_no_sample_without_owned_rectangle(self):
        zero, pole = self.ops.point(0), self.ops.make(1.57, 1.58)
        for invalid in (self.ops.point(1.6), self.ops.make(math.nextafter(1.57, 2), 1.57)):
            self.assertEqual(self.signed.classify(zero, pole, zero, invalid), Ternary.UNDECIDED)
        self.assertIsNone(self.periodic.classify(self.ops.point(1025), zero))

    def test_interrupted_call_keeps_plan_reusable(self):
        def interrupt():
            raise InterruptedError

        self.ops._cooperative_control = interrupt
        zero = self.ops.point(0)
        for plan in (self.periodic, self.signed):
            with self.assertRaises(InterruptedError):
                plan.classify(zero, zero)
        self.ops._cooperative_control = None
        self.assertEqual(self.signed.classify(zero, zero), Ternary.PRESENT)
