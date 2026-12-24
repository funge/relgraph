# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest
from fractions import Fraction

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.core import _bool_is_true, _bool_is_false
from relgraph_render._engine.proofs.wave_regions import (
    _quarter_wave,
    _wave_region_bound,
    _wave_region_plan,
)
from relgraph_render._engine.proofs.witnesses import (
    _diagonal_product_witness,
    _formula_has_subpixel_sample_solution,
)


def wave(phase):
    u = f"(abs(mod({phase},4)-2)-1)"
    return f"max(1-abs({u}-1),1-abs({u}+3))"


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class ProductWaveTests(unittest.TestCase):
    def setUp(self):
        self.ops = _IntervalOps(os.environ["RELGRAPH_TEST_LIBRARY"])

    def test_narrow_common_witness(self):
        # Only |x-y| < 1/1024 works. The ordinary grid misses the overlap.
        x, y = self.ops.make(0, 1), self.ops.make(0.99, 2)
        formula = parse_formula("(x-y+1/1024)*(y-x+1/1024)>0")
        self.assertTrue(_diagonal_product_witness(formula, x, y, self.ops))
        self.assertTrue(_formula_has_subpixel_sample_solution(formula, x, y, self.ops))
        self.assertTrue(
            _diagonal_product_witness(parse_formula("0<x*y"), x, y, self.ops)
        )

    def test_no_inferred_point(self):
        a = self.ops.make(-1, 1)
        for expr in (
            "(x-y)*(y-x)>0",
            "(1/(x-y))*x>0",
            "x*y>0;x<0",
            "x*y>0 or y>0",
            "x*y>=0",
            "x+y>0",
            "(x-y)*(x-y)>0",
        ):
            self.assertFalse(
                _diagonal_product_witness(parse_formula(expr), a, a, self.ops), expr
            )
        # Both comparisons would be true at the diagonal midpoint. Keep
        # guarded and disjunctive requests with their original consumers.
        for expr in ("x*y>-1;x<1", "x*y>-1 or y>0"):
            self.assertFalse(
                _diagonal_product_witness(parse_formula(expr), a, a, self.ops), expr
            )
        f = parse_formula("x*y>-1")
        for b in (
            self.ops.empty(),
            self.ops.make(1, 2),
            self.ops.make(math.nextafter(1, 2), 2),
            self.ops.make(0, math.inf),
        ):
            self.assertFalse(_diagonal_product_witness(f, a, b, self.ops))
        # An inward bracket for a pixel strictly between adjacent floats is empty.
        empty = self.ops.make(math.nextafter(1, 2), 1)
        self.assertFalse(_diagonal_product_witness(f, empty, a, self.ops))

    def test_all_piece_extrema(self):
        for i in range(-40, 41):
            for width in (0, 1, 3, 7, 12, 19):
                a, b = Fraction(i, 4), Fraction(i + width, 4)
                result = _quarter_wave(self.ops.make(a, b), self.ops)
                for p in [a, b] + [
                    Fraction(k) for k in range(math.ceil(a), math.floor(b) + 1, 1)
                ]:
                    v = abs(p % 4 - 2) - 1
                    self.assertLessEqual(Fraction(result.lo), v)
                    self.assertGreaterEqual(Fraction(result.hi), v)
        for cut in (-8, -2, 0, 2, 8):
            r = _quarter_wave(
                self.ops.make(
                    math.nextafter(cut, -math.inf), math.nextafter(cut, math.inf)
                ),
                self.ops,
            )
            peak = abs(cut % 4 - 2) - 1
            self.assertTrue(r.lo <= peak <= r.hi)
            self.assertLess(r.hi - r.lo, 1e-12)
        r = _quarter_wave(self.ops.point(2**53), self.ops)
        self.assertEqual((r.lo, r.hi), (-1, 1))

    def test_admission(self):
        w = wave("x+y")
        for expr in ("x<" + w, "x<" + wave("x-sqrt(2)*y")):
            self.assertIsNotNone(_wave_region_plan(parse_formula(expr)), expr)
        for expr in (
            "x<" + wave("x/y"),
            "x<" + wave("sqrt(x)"),
            "x<" + w + ";x>0",
            "x<" + w + " or y>0",
            "x<=" + w,
            "x<" + w.replace("4", "5", 1),
            "x<" + w.replace("x+y", "y+x", 1),
            "x<" + w.replace("+3", "+3.00000000000000001"),
        ):
            self.assertIsNone(_wave_region_plan(parse_formula(expr)), expr)

    def test_simplified_sum_matches_exact_original(self):
        def term(p):
            return f"(abs(mod({p},4)-2)-1)"

        u = "+".join(map(term, ("x", "y", "x+y")))
        rem = f"mod({u},4)"
        source = f"x<max(min({rem},2-{rem}),{rem}-4)"
        plan = _wave_region_plan(parse_formula(source, optimize_for_rendering=True))
        self.assertIsNotNone(plan)
        for i in range(-8, 9):
            for j in range(-16, 17):
                x, y = Fraction(i, 8), Fraction(j, 4)
                r = sum(abs(p % 4 - 2) - 1 for p in (x, y, x + y)) % 4
                expected = x < max(min(r, 2 - r), r - 4)
                result = _wave_region_bound(
                    plan, self.ops.point(x), self.ops.point(y), self.ops
                )
                self.assertTrue((_bool_is_true if expected else _bool_is_false)(result))

    def test_ties_and_partial_left(self):
        ops = self.ops
        for x in (-4, -2, 0, 2, 4):
            plan = _wave_region_plan(
                parse_formula(f"{abs(x % 4 - 2) - 1}<" + wave("x"))
            )
            bound = _wave_region_bound(plan, ops.point(x), ops.point(1), ops)
            self.assertTrue(_bool_is_false(bound))
        plan = _wave_region_plan(parse_formula("1/y<" + wave("x")))
        self.assertFalse(
            _bool_is_true(_wave_region_bound(plan, ops.point(0), ops.make(-1, 0), ops))
        )
        self.assertTrue(
            _bool_is_true(_wave_region_bound(plan, ops.point(0), ops.point(-1), ops))
        )

    def test_interruptible(self):
        ops = self.ops

        def stop():
            raise InterruptedError

        ops._cooperative_control = stop
        p = ops.make(1, 2)
        with self.assertRaises(InterruptedError):
            _diagonal_product_witness(parse_formula("x*y>0"), p, p, ops)
        with self.assertRaises(InterruptedError):
            _wave_region_bound(
                _wave_region_plan(parse_formula("x<" + wave("y"))), p, p, ops
            )
