# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest
from fractions import Fraction

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.proofs.radial_comparisons import _radial_comparison, _strict
from relgraph_render._engine.proofs.wave_regions import _wave_region_plan


def _periodic():
    phases = ("4*x", "2*(x+sqrt(4)*y)", "2*(x-sqrt(4)*y)")
    total = "+".join(f"(abs(mod({p},4)-2)-1)" for p in phases)
    m = f"mod({total},4)"
    return f"2/pi*atan(y/abs(x)*sin(3/5*sqrt(x**2+y**2))**(1/9))<max(min({m},2-{m}),{m}-4)"


def _divisor(right="2*gcd(x-y+3,3)-2"):
    return f"2/pi*atan(y/abs(x)*sin(3/5*sqrt(x**2+y**2))**(1/9))<{right}"


def _cosines():
    left = "2/pi*atan(y/abs(x)*sin(3/5*sqrt(x**2+y**2))**(1/9))"
    a, b, c = "cos(7*x)", "cos(2*(x-sqrt(4)*y))", "cos(2*(x+sqrt(4)*y))"
    return (
        f"{left}<2*max({a},{b},{c})-1",
        f"{left}<max(min({a},{b}),min({a},{c}),min({b},{c}))",
        f"{left}<1/2*({a}+{c}+{b})-1/2",
    )


def _steps(modular=False):
    left = ("2/pi*atan(floor(y)/abs(floor(x)+1/2)"
            "*sin(3/5*sqrt(floor(x)**2+floor(y)**2))**(1/9))")
    u, v = "floor(4*mod(x,1))", "floor(4*mod(y,1))"
    right = f"2/9*mod(5*{u}+2*{v},10)-1" if modular else f"1/2*{u}+1/2*{v}-1"
    return f"{left}<{right}"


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
        for source in (_periodic(), _signed(), _divisor(), *_cosines()):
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

    def test_affine_divisor_structure(self):
        source = _divisor()
        self.assertIsNotNone(self.compile(source))
        for other in (
            source.replace("x-y", "x+y"), source.replace("gcd", "lcm"),
            source.replace("3,3", "3,y"), source.replace("3,3", "3,0"),
            source.replace("3,3", "3,3.00000000000000001"),
            source.replace("3,3", "3,80"), source.replace("-2", "-1"),
            source.replace("1/9", "1/8"), source.replace("abs(x)", "x"),
        ):
            self.assertNotEqual(source, other)
            self.assertIsNone(self.compile(other), other)

    def test_affine_divisor_exact_sections(self):
        # Independently enumerate reduced fractions, including negative
        # indices and singleton intersections with the excluded axis.
        plan = self.compile(_divisor())
        values = {Fraction(n, q) for q in range(1, 6) for n in range(-4*q, 6*q)}
        for i in range(-10, 11, 2):
            for j in range(-8, 9, 2):
                for w, h in ((0, 0), (1, 0), (0, 2), (1, 2), (5, 6)):
                    x = self.ops.make(i/2, (i+w)/2)
                    y = self.ops.make(j/2, (j+h)/2)
                    best = None
                    for v in values:
                        shift = 3*v - 3
                        lo = max(x.lo, Fraction(y.lo) + shift)
                        hi = min(x.hi, Fraction(y.hi) + shift)
                        if lo <= hi and not lo == hi == 0:
                            threshold = Fraction(6, v.denominator) - 2
                            best = threshold if best is None else max(best, threshold)
                    result = plan.maximum(x, y)
                    if best is None:
                        self.assertIsNone(result)
                    else:
                        self.assertLessEqual(result.lo, best)
                        self.assertGreaterEqual(result.hi, best)
                        self.assertLess(result.hi - result.lo, 1e-12)

    def test_nonrepresentable_section_needs_inward_ownership(self):
        plan = self.compile(_divisor("5*gcd(x-y+5,2)-2"))
        # The line x-y = 1/3 gives a threshold of 4/3. Neither of
        # the adjacent binary64 coordinates is itself a witness.
        a = 1/3
        b = math.nextafter(a, 1)
        x, y = self.ops.make(a, b), self.ops.point(0)
        self.assertEqual(plan.classify(x, y), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(x, y, x, y), Ternary.PRESENT)
        for bad in (self.ops.point(a), self.ops.point(b), self.ops.make(b, a), self.ops.point(2)):
            self.assertEqual(plan.classify(x, y, bad, y), Ternary.UNDECIDED)
        for single in (self.ops.point(a), self.ops.point(b)):
            self.assertEqual(plan.classify(single, y, single, y), Ternary.ABSENT)

    def test_divisor_axis_and_strict_tie(self):
        plan = self.compile(_divisor())
        zero, one = self.ops.point(0), self.ops.point(1)
        # gcd(4,3) = 1 and atan(0) = 0.
        self.assertEqual(plan.classify(one, zero, one, zero), Ternary.ABSENT)
        small = self.ops.make(0, 1/16)
        self.assertEqual(plan.classify(zero, small, zero, small), Ternary.ABSENT)
        self.assertEqual(plan.classify(small, zero, small, zero), Ternary.ABSENT)
        self.assertEqual(plan.classify(small, small, small, small), Ternary.PRESENT)
        # Only the corner x=y=1 supplies the maximum.
        x = self.ops.make(1, 1.01)
        y = self.ops.make(0.99, 1)
        self.assertEqual(plan.classify(x, y, x, y), Ternary.PRESENT)
        self.assertEqual(plan.classify(x, y, self.ops.point(1.01), y), Ternary.UNDECIDED)

    def test_cosine_structure_and_repeated_terms(self):
        peak, median, total = _cosines()
        for source, old, new in (
            (peak, "1/9", "1/8"), (peak, "abs(x)", "x"),
            (peak, "2*max", "3*max"), (peak, "cos(7*x)", "sin(7*x)"),
            (peak, "2*(x-", "3*(x-"), (median, "min(", "max("),
            (median, "7*x", "8*x"), (median, "4)", "4.00000000000000001)"),
            (median, "x+sqrt", "x-sqrt"), (total, "1/2*", "1/3*"),
            (total, "x+sqrt", "x-sqrt"), (total, "sqrt(4)", "sqrt(5)"),
        ):
            self.assertIn(old, source)
            self.assertIsNone(self.compile(source.replace(old, new, 1)))

    def test_cosine_bounds_at_extrema_and_ties(self):
        ops = self.ops
        zero = ops.point(0)
        for source in _cosines():
            plan = self.compile(source)
            self.assertIsNotNone(plan)
            peak = plan.right(zero, zero)
            self.assertEqual((peak.lo, peak.hi), (1, 1))
            self.assertEqual(_strict(peak, peak), Ternary.ABSENT)
            # All arguments go through zero inside the rectangle.
            self.assertGreaterEqual(plan.right(ops.make(-1, 2), ops.make(-1, 1)).hi, 1)
            self.assertEqual(plan.cover(zero, ops.make(-1, 1)), Ternary.ABSENT)
            tiny = ops.make(0, math.nextafter(0, 1))
            self.assertEqual(plan.classify(tiny, zero), Ternary.UNDECIDED)
            self.assertEqual(plan.classify(tiny, zero, zero, zero), Ternary.UNDECIDED)
            self.assertEqual(plan.classify(tiny, zero, tiny, zero), Ternary.PRESENT)
            for bad in (ops.make(tiny.hi, 0), ops.point(0.1)):
                self.assertEqual(plan.classify(tiny, zero, bad, zero), Ternary.UNDECIDED)

    def test_cosines_against_original_pairwise_minima(self):
        plans = [self.compile(source) for source in _cosines()]
        for i in range(-16, 17):
            for j in range(-13, 14):
                x, y = (i + 0.25) / 2, j / 2
                sine = math.sin(3/5 * math.hypot(x, y))
                root = math.copysign(abs(sine)**(1/9), sine)
                left = 2/math.pi * math.atan(y/abs(x) * root)
                a, b, c = (math.cos(u) for u in (7*x, 2*(x-2*y), 2*(x+2*y)))
                for plan, right in zip(plans, (
                    2*max(a, b, c)-1,
                    max(min(a, b), min(a, c), min(b, c)),
                    (a+c+b)/2 - 0.5,
                )):
                    self.assertGreater(abs(left - right), 1e-9)
                    expected = Ternary.PRESENT if left < right else Ternary.ABSENT
                    self.assertEqual(plan.cover(self.ops.point(x), self.ops.point(y)), expected)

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

    def test_wave_sums_require_exact_phases_and_bounded_terms(self):
        t = "max(min(mod(3*x,4),2-mod(3*x,4)),mod(3*x,4)-4)"
        source = _divisor(f"1/2*({t}+sin(2*y))")
        self.assertIsNotNone(self.compile(source))
        for bad in (
            source.replace("3*x", "3*y", 1), source.replace(",4)", ",5)", 1),
            source.replace(",4)", ",4.00000000000000001)"),
            source.replace("3*x", "3/x"), source.replace("sin(", "tan("),
            source.replace("1/2", "1/0"), source.replace("2*y", "129*y"),
            source.replace("1/9", "1/7"), source.replace("x**2", "x**3"),
            source.replace("abs(x)", "x"), source.replace("<", "<="),
            source + ";x>0", source + " or x=1", source + "-1/2",
            _divisor("1/3*(" + "+".join(["cos(3*x)"] * 5) + ")"),
        ):
            self.assertIsNone(self.compile(bad), bad)

    def test_folded_projections_cover_wraps_cuts_and_plateaus(self):
        t = "max(min(mod(3*x,4),2-mod(3*x,4)),mod(3*x,4)-4)"
        u = "max(min(mod(2*y,8),1,4-mod(2*y,8)),-1,mod(2*y,8)-8)"
        plan = self.compile(_divisor(f"1/2*({t}+{u})"))
        self.assertIsNotNone(plan)
        for i in range(-32, 33):
            for j in range(-24, 25):
                x, y = Fraction(i, 4), Fraction(j, 4)
                m, n = 3*x % 4, 2*y % 8
                value = (max(min(m, 2-m), m-4) + max(min(n, 1, 4-n), -1, n-8)) / 2
                box = plan.right(
                    self.ops.make(float(x)-1/8, float(x)+1/16),
                    self.ops.make(float(y)-1/16, float(y)+1/8),
                )
                self.assertLessEqual(box.lo, value)
                self.assertGreaterEqual(box.hi, value)
                at = plan.right(self.ops.point(float(x)), self.ops.point(float(y)))
                self.assertEqual((at.lo, at.hi), (value, value))

    def test_wave_sum_strict_contact_and_pixel_ownership(self):
        wave = "(abs(mod(4*x,4)-2)-1)+(abs(mod(3*y,4)-2)-1)"
        plan = self.compile(_divisor(f"1/2*({wave})-1/2"))
        zero, tie = self.ops.point(0), self.ops.point(0.25)
        self.assertEqual(plan.classify(tie, zero, tie, zero), Ternary.ABSENT)
        self.assertEqual(plan.classify(zero, self.ops.make(-2, 2)), Ternary.ABSENT)
        tiny = self.ops.make(0, math.nextafter(0, 1))
        for invalid in (zero, tie, self.ops.make(tiny.hi, 0)):
            self.assertEqual(plan.classify(tiny, zero, invalid, zero), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(tiny, zero, tiny, zero), Ternary.PRESENT)
        self.assertIsNone(plan.classify(self.ops.point(-1025), zero))

    def test_projected_sums_with_signed_root_and_both_diagonals(self):
        rhs = "1/5*(cos(3*x)+sin(2*sqrt(4)*(x-y))+sin(3*y)+cos(5*(x+sqrt(9)*y)))"
        plan = self.compile(_divisor(rhs))
        for i in range(-12, 13):
            for j in range(-10, 11):
                x, y = i + 0.375, j / 2
                s = math.sin(3/5 * math.hypot(x, y))
                lhs = 2/math.pi * math.atan(y/abs(x) * math.copysign(abs(s)**(1/9), s))
                real = (math.cos(3*x) + math.sin(4*(x-y))
                        + math.sin(3*y) + math.cos(5*(x+3*y))) / 5
                self.assertGreater(abs(lhs - real), 1e-9)
                state = Ternary.PRESENT if lhs < real else Ternary.ABSENT
                self.assertEqual(plan.cover(self.ops.point(x), self.ops.point(y)), state)

    def test_coupled_distances_against_exact_original_sum(self):
        phases = ("4*x", "2*(x+sqrt(4)*y)", "2*(x-sqrt(4)*y)")
        total = "+".join(f"(abs(mod({p},4)-2)-1)" for p in phases)
        source = _divisor(f"1/2*({total})-1/2")
        plan = self.compile(source)
        self.assertTrue(plan.coupled)
        strip = self.ops.make(-0.5, 0.5)
        self.assertEqual(plan.cover(strip, self.ops.point(1)), Ternary.ABSENT)
        # Small and negative numerators admit genuine hits near the axis.
        for y in (0, -1):
            line = self.ops.point(y)
            self.assertEqual(plan.classify(strip, line, self.ops.point(0.0625), line),
                             Ternary.PRESENT)
        wide = self.ops.make(0, 1)
        one = self.ops.point(1)
        self.assertEqual(plan.classify(wide, self.ops.point(0.5), one, self.ops.point(0.5)), Ternary.PRESENT)
        for other in (
            source.replace("4*x", "3*x"), source.replace("1/2*", "1/3*"),
            source.replace("x-sqrt", "x+sqrt"), source.replace("sqrt(4)", "sqrt(9)", 1),
        ):
            self.assertFalse(self.compile(other).coupled)
        for i in range(-36, 37):
            for j in range(-20, 21):
                x, y = Fraction(i, 16), Fraction(j, 16)
                args = (4*x, 2*(x+2*y), 2*(x-2*y))
                expected = (sum(abs(t % 4 - 2) - 1 for t in args) - 1) / 2
                a, b = self.ops.point(float(x)), self.ops.point(float(y))
                value = plan.right(a, b)
                self.assertEqual((value.lo, value.hi), (expected, expected))
                box = plan.right(self.ops.make(a.lo-1/16, a.hi+1/8), b)
                self.assertTrue(box.lo <= expected <= box.hi)

    def test_floor_cells_require_total_exact_steps(self):
        source = _steps(True)
        self.assertIsNotNone(self.compile(source))
        for other in (
            source.replace("floor(x)", "x", 1), source.replace("floor(y)", "ceil(y)", 1),
            source.replace("1/2", "1/1"), source.replace("1/9", "1/8"),
            source.replace("**2", "**3", 1), source.replace("mod(", "fmod(", 1),
            source.replace("4*mod", "5*mod", 1), source.replace("4*mod", "17*mod"),
            source.replace("4*mod", "4.00000000000000001*mod"),
            source.replace("5*floor", "x*floor"), source.replace("y,1", "x,1"),
            source.replace(",10)", ",0)"), source.replace("2/9", "2/x"),
            source.replace("<", "<="), source + ";x>0", source + " or y=0",
            _steps().replace("mod(x,1)", "mod(x,2)"),
        ):
            self.assertNotEqual(source, other)
            self.assertIsNone(self.compile(other), other)

    def test_floor_cells_closed_edges_and_strict_contacts(self):
        plan = self.compile(_steps())
        zero = self.ops.point(0)
        for start in (-2, -1, 0, 1):
            cut = start + 0.75
            below = math.nextafter(cut, -math.inf)
            tied = self.ops.make(start + 0.5, below)
            mixed = self.ops.make(below, cut)
            # floor(y)=0. The threshold jumps from exactly 0 to 1/2.
            self.assertEqual(plan.classify(tied, zero), Ternary.ABSENT)
            self.assertEqual(plan.classify(mixed, zero), Ternary.UNDECIDED)
            self.assertEqual(plan.classify(mixed, zero, mixed, zero), Ternary.PRESENT)
            for bad in (
                self.ops.point(below), self.ops.make(cut, below),
                self.ops.point(math.nextafter(cut, math.inf)),
            ):
                self.assertEqual(plan.classify(mixed, zero, bad, zero), Ternary.UNDECIDED)
            self.assertEqual(plan.classify(self.ops.point(start+1), zero), Ternary.ABSENT)
        self.assertEqual(plan.classify(zero, zero), Ternary.ABSENT)
        self.assertIsNone(plan.classify(self.ops.point(2048), zero))

    def test_floor_cells_exact_nonbinary_cut(self):
        plan = self.compile(_steps().replace("4*mod", "3*mod").replace("1/2*floor", "2/1*floor"))
        third = 1/3
        self.assertLess(Fraction(third), Fraction(1, 3))
        self.assertEqual(third * 3, 1)
        zero = self.ops.point(0)
        self.assertEqual(plan.classify(self.ops.point(third), zero), Ternary.ABSENT)
        above = self.ops.point(math.nextafter(third, math.inf))
        self.assertEqual(plan.classify(above, zero), Ternary.PRESENT)

    def test_floor_cells_match_original_signed_angle(self):
        plans = (self.compile(_steps()), self.compile(_steps(True)))
        for i in range(-8, 9):
            for j in range(-7, 8):
                sine = math.sin(3/5 * math.hypot(i, j))
                z = math.copysign(abs(sine)**(1/9), sine)
                lhs = 2/math.pi * math.atan(j/abs(i+0.5) * z)
                for u in range(4):
                    for v in range(4):
                        x = self.ops.make(i + u/4, i + u/4 + 1/8)
                        y = self.ops.make(j + v/4, j + v/4 + 1/8)
                        for plan, rhs in zip(plans, ((u+v)/2-1, 2*((5*u+2*v)%10)/9-1)):
                            if lhs == rhs:
                                self.assertEqual(j, 0)
                            else:
                                self.assertGreater(abs(lhs-rhs), 1e-9)
                            expected = Ternary.PRESENT if lhs < rhs else Ternary.ABSENT
                            self.assertEqual(plan.classify(x, y), expected)

    def test_floor_cells_cooperate_and_bound_work(self):
        plan = self.compile(_steps())
        wide = self.ops.make(-20, 20)
        self.assertEqual(plan.classify(wide, wide), Ternary.UNDECIDED)
        self.assertIsNone(plan.classify(wide, wide, wide, wide))
        self.assertEqual(plan.cell.cache_info().currsize, 0)
        zero = self.ops.point(0)
        def interrupt():
            raise InterruptedError
        self.ops._cooperative_control = interrupt
        with self.assertRaises(InterruptedError):
            plan.classify(zero, zero)
        self.ops._cooperative_control = None
        self.assertEqual(plan.classify(zero, zero), Ternary.ABSENT)

    def test_interrupted_call_keeps_plan_reusable(self):
        def interrupt():
            raise InterruptedError

        self.ops._cooperative_control = interrupt
        zero = self.ops.point(0)
        for plan in (self.periodic, self.signed, self.compile(_divisor()), self.compile(_cosines()[1])):
            with self.assertRaises(InterruptedError):
                plan.classify(zero, zero)
        self.ops._cooperative_control = None
        self.assertEqual(self.signed.classify(zero, zero), Ternary.PRESENT)
