# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest
from fractions import Fraction

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.core import _bool_is_false, _bool_is_true
from relgraph_render._engine.proofs.radial_comparisons import _radial_comparison, _strict
from relgraph_render._engine.proofs.staggered import (
    _grid_distance,
    _grid_region_bound,
    _staggered_grid,
)
from relgraph_render.renderer import ProgressiveRenderer, Ternary


def grid(k):
    q = f"{k}*y"
    p = f"{k}*(x-(floor({q}/2)-1/2*floor({q}))/{k})"
    return f"(({p}-floor({p})-1/2)^2+({q}-floor({q})-1/2)^2)"


def wave(reverse=False):
    r = "sqrt(x^2+y^2)"
    shift = f"floor({r}/pi)*pi" if reverse else f"pi*floor({r}/pi)"
    return f"mod(2*{r},2*pi)+pi*sin(atan2(y,x)+{shift})+pi"


def sections(lo, hi):
    for i in range(math.floor(lo), math.floor(hi) + 1):
        a = max(lo, i) - i - Fraction(1, 2)
        b = min(hi, i + 1) - i - Fraction(1, 2)
        yield i, 0 if a <= 0 <= b else min(a * a, b * b), max(a * a, b * b)


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class StaggeredTests(unittest.TestCase):
    def setUp(self):
        self.ops = _IntervalOps(os.environ["RELGRAPH_TEST_LIBRARY"])

    def radial(self, source):
        formula = parse_formula(source, optimize_for_rendering=True)
        return _radial_comparison(formula, None, self.ops, _staggered_grid(formula))

    def test_radial_admission(self):
        source = f"{wave()}>6*pi*{grid(4)}"
        self.assertIsNotNone(self.radial(source))
        for other in (
            source.replace(">", ">="),
            source + ";1/x=1/x",
            source + " or y=1",
            source.replace("atan2(y,x)", "atan2(x,y)"),
            source.replace("2*pi", "3*pi"),
            source.replace("mod(", "fmod("),
            source.replace("x^2", "x^3", 1),
            source.replace("y^2", "y^2.00000000000000001"),
            source.replace("floor(sqrt", "ceil(sqrt"),
            source.replace("6*pi", "6"),
            source.replace("6*pi", "6.00000000000000001*pi"),
            source.replace("4*y", "3*y", 1),
            f"1/(3.00000000000000001*pi)*({wave()})>2*{grid(4)}",
        ):
            self.assertIsNone(self.radial(other), other)

    def test_radial_domain_and_cuts(self):
        ops = self.ops
        p = self.radial(f"{wave()}>6*pi*{grid(4)}")
        zero = ops.point(0)
        self.assertEqual(p.cover(zero, zero), Ternary.ABSENT)
        self.assertEqual(p.cover(zero, ops.make(0, 0.25)), Ternary.UNDECIDED)
        self.assertEqual(_strict(ops.point(2), ops.point(2)), Ternary.ABSENT)
        self.assertIsNone(p.classify(ops.point(1025), zero))
        both = p.wave(ops.make(3.14, 3.15), zero)
        self.assertLessEqual(both.lo, 1)
        self.assertGreaterEqual(both.hi, 3)
        wide = p.wave(ops.make(0, 10), zero)
        self.assertEqual((wide.lo, wide.hi), (0, 4))
        span = ops.make(-0.01, 0.01)
        across = p.wave(p.radius(ops.point(-1), span), span)
        self.assertLess(across.lo, 1.63)
        self.assertGreater(across.hi, 1.64)
        self.assertLess(across.hi - across.lo, 0.03)

    def test_radial_owned_row_edge(self):
        ops = self.ops
        p = self.radial(f"{wave()}>6*pi*{grid(4)}")
        x = ops.point(0)
        y = ops.make(math.nextafter(0.25, 0), 0.25)
        self.assertEqual(p.cover(x, ops.point(y.lo)), Ternary.ABSENT)
        self.assertEqual(p.cover(x, ops.point(y.hi)), Ternary.PRESENT)
        self.assertEqual(p.classify(x, y), Ternary.UNDECIDED)
        for owned in (ops.point(y.lo), ops.make(y.hi, y.lo), ops.point(0.26)):
            self.assertEqual(p.classify(x, y, x, owned), Ternary.UNDECIDED)
        self.assertEqual(p.classify(x, y, x, y), Ternary.PRESENT)

    def test_radial_phase_and_scale(self):
        plans = (
            self.radial(f"{wave()}>10*pi*{grid(5)}"),
            self.radial(f"1/(5*pi)*({wave(reverse=True)})>2*{grid(5)}"),
        )
        for i in range(-25, 26):
            for j in range(-17, 18):
                x, y = (i + 0.25) / 3, (j - 0.125) / 2
                r = math.hypot(x, y)
                phase = math.atan2(y, x) + math.pi * math.floor(r / math.pi)
                left = (2*r) % math.tau + math.pi * (1 + math.sin(phase))
                v = 5*y
                u = 5*x - (math.floor(v/2) - math.floor(v)/2)
                right = 10*math.pi * ((u%1 - 0.5)**2 + (v%1 - 0.5)**2)
                self.assertGreater(abs(left - right), 1e-9)
                expected = Ternary.PRESENT if left > right else Ternary.ABSENT
                for plan in plans:
                    self.assertEqual(
                        plan.cover(self.ops.point(x), self.ops.point(y)), expected
                    )

    def test_all_section_extrema(self):
        for k in (1, 5):
            for i in range(-13, 14):
                for j in range(-13, 14):
                    for w in (0, 1, 5, 17):
                        x = self.ops.make(i / 8, (i + w) / 8)
                        y = self.ops.make(j / 8, (j + w) / 8)
                        r = _grid_distance(k, x, y, self.ops)
                        for row, v, V in sections(
                            k * Fraction(y.lo), k * Fraction(y.hi)
                        ):
                            shift = row // 2 - Fraction(row, 2)
                            for _, u, U in sections(
                                k * Fraction(x.lo) - shift, k * Fraction(x.hi) - shift
                            ):
                                self.assertLessEqual(Fraction(r.lo), v + u)
                                self.assertGreaterEqual(Fraction(r.hi), V + U)

    def test_both_limits_and_large_coordinates(self):
        ops = self.ops
        for j in (-3, 0, 3):
            v = ops.make(math.nextafter(j, -math.inf), math.nextafter(j, math.inf))
            r = _grid_distance(1, ops.point(0), v, ops)
            self.assertLessEqual(r.lo, 0.25)
            self.assertGreaterEqual(r.hi, 0.5)
            self.assertGreater(r.lo, 0.249)
        for x in (ops.empty(), ops.point(2**52), ops.make(0, math.inf)):
            self.assertIsNone(_grid_distance(1, x, ops.point(0), ops))

    def test_exact_strict_ties(self):
        ops = self.ops
        for i in range(-6, 7):
            for j in range(-6, 7):
                x, y = Fraction(i, 4), Fraction(j, 4)
                p = x - (math.floor(y / 2) - Fraction(math.floor(y), 2))
                d = (p % 1 - Fraction(1, 2)) ** 2 + (y % 1 - Fraction(1, 2)) ** 2
                for delta in (0, 1):
                    plan = _staggered_grid(
                        parse_formula(f"{16 * d + delta}>16*" + grid(1))
                    )
                    r = _grid_region_bound(plan, ops.point(x), ops.point(y), ops)
                    self.assertTrue((_bool_is_true if delta else _bool_is_false)(r))

    def test_domain(self):
        ops = self.ops
        p = _staggered_grid(parse_formula("1/y>1*" + grid(1)))
        self.assertFalse(
            _bool_is_true(_grid_region_bound(p, ops.point(0), ops.make(0, 1), ops))
        )
        self.assertTrue(
            _bool_is_true(_grid_region_bound(p, ops.point(0), ops.point(1), ops))
        )

    def test_exact_structure(self):
        s = "x>5*pi*" + grid(5)
        for optimize in (False, True):

            def plan(expr, optimize=optimize):
                return _staggered_grid(
                    parse_formula(expr, optimize_for_rendering=optimize)
                )

            self.assertIsNotNone(plan(s))
            for expr in (
                s + ";y<0",
                s + " or x<0",
                s.replace(">", ">="),
                s.replace("^2", "^3"),
                s.replace("^2", "^2.00000000000000001"),
                s.replace("5*y", "4*y", 1),
                s.replace("1/2", "1/3"),
                s.replace("/5", "/4"),
                s.replace("x-", "x/y-"),
                s.replace("x-", "x+"),
                "x>5*" + grid(0),
            ):
                self.assertIsNone(plan(expr), expr)

    def test_interruptible(self):
        def stop():
            raise InterruptedError

        self.ops._cooperative_control = stop
        p = self.ops.make(0, 1)
        with self.assertRaises(InterruptedError):
            _grid_distance(1, p, p, self.ops)

    def test_uniform_truth_needs_an_owned_point(self):
        renderer = ProgressiveRenderer(
            "x>1*" + grid(1),
            width=4,
            height=4,
            preview=True,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        self.assertIsNotNone(renderer._staggered_grid)
        hi = math.nextafter(1, 2)
        ops = renderer.ops
        for witness, expected in (
            (ops.make(hi, 1), Ternary.UNDECIDED),
            (ops.make(2, 3), Ternary.UNDECIDED),
            (ops.point(1), Ternary.PRESENT),
        ):
            result = renderer._classify_box(
                ops.make(1, hi),
                ops.point(0),
                profile_source="region_pixel",
                allow_existence_proof=False,
                witness_x=witness,
            )
            self.assertEqual(result, expected)
