# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Independent signed-ratio checks and polar proof domain controls."""

import ast
from fractions import Fraction
from itertools import product
import math
import os
import random
import unittest

from relgraph_eval.numeric import _bool_is_true
from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.evaluation.functions.core import _eval_expr_set
from relgraph_render._engine.evaluation.polar_projection import (
    _evaluate_polar_projection,
    _polar_projection,
)
from relgraph_render._engine.formulas.model import parse_formula


def _ratio_le(a, bound, square_radius):
    """Compare a/sqrt(square_radius) to a rational without rounding."""
    if a >= 0 and bound >= 0:
        return a*a <= bound*bound*square_radius
    if a < 0 and bound < 0:
        return a*a >= bound*bound*square_radius
    return a < 0


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class PolarProjectionTests(unittest.TestCase):
    def setUp(self):
        self.ops = _IntervalOps(os.environ["RELGRAPH_TEST_LIBRARY"])

    def try_projection(self, source, bounds):
        node = ast.parse(source, mode="eval").body
        plan = _polar_projection(node)
        if plan is None:
            return None
        x, y = self.ops.make(*bounds[:2]), self.ops.make(*bounds[2:])
        return _evaluate_polar_projection(
            plan, x, y, self.ops, lambda phase: _eval_expr_set(phase, x, y, self.ops)
        )

    def test_exact_signed_ratio_samples(self):
        rng = random.Random(17549)
        for trig, suffix in product(
            ("sin", "cos"), ("+floor(x)*pi", "+pi*ceil(y)")
        ):
            admitted = 0
            for _ in range(120):
                ax = sorted(rng.randint(-150, 150)/16 for _ in range(2))
                ay = sorted(rng.randint(-150, 150)/16 for _ in range(2))
                result = self.try_projection(f"{trig}(atan2(y,x){suffix})", ax+ay)
                if result is None:
                    continue
                admitted += 1
                self.assertTrue(_bool_is_true(result.defined))
                self.assertTrue(result.continuous)
                (branch,) = result.branches
                lo, hi = map(Fraction, (branch.interval.lo, branch.interval.hi))
                for x, y in product((*ax, sum(ax)/2), (*ay, sum(ay)/2)):
                    x, y = Fraction(x), Fraction(y)
                    r2 = x*x + y*y
                    k = math.floor(x) if "floor" in suffix else (
                        math.ceil(y) if "ceil" in suffix else 0
                    )
                    a = (y if trig == "sin" else x)*(-1 if k%2 else 1)
                    self.assertTrue(r2 > 0)
                    self.assertTrue(_ratio_le(a, hi, r2) and _ratio_le(-a, -lo, r2))
            self.assertGreater(admitted, 0, (trig, suffix))

    def test_declines_where_denominator_or_phase_is_not_certified(self):
        for source, bounds in (
            ("sin(atan2(y,x)+floor(0)*pi)", (-1, 1, -1, 1)),
            ("cos(atan2(y,x)+floor(0)*pi)", (0, 0, 0, 0)),
            ("sin(atan2(y,x))", (-2, -1, -0.125, 0.125)),
            ("sin(atan2(y,x)+floor(0)*pi)", (0, 0, 5e-324, 5e-324)),
            ("sin(atan2(y,x)+floor(0)*pi)", (1e305, 1e306, 1e305, 1e306)),
            ("sin(atan2(y,x)+floor(1/x)*pi)", (-1, 1, 1, 2)),
            ("sin(atan2(y,x)+pi*floor(x))", (-2.1, -1.9, 1, 2)),
            ("sin(atan2(y,x)+x*pi)", (1, 2, 1, 2)),
            ("sin(atan2(x,y))", (1, 2, 1, 2)),
        ):
            with self.subTest(source=source, bounds=bounds):
                self.assertIsNone(self.try_projection(source, bounds))

    def test_branch_cut_and_formula_owned_admission(self):
        source = "cos(atan2(y,x)+floor(0)*pi) < -0.5"
        formula = parse_formula(source)
        node = formula.constraints[0].left
        self.assertFalse(self.ops._polar_projections)
        self.ops.configure_repeated_evaluation(formula)
        self.assertIn(node, self.ops._polar_projections)
        x, y = self.ops.make(-2, -1), self.ops.make(-0.125, 0.125)
        (branch,) = _eval_expr_set(node, x, y, self.ops).branches
        self.assertLessEqual(branch.interval.lo, -1)
        self.assertTrue(branch.continuous)
        self.ops.configure_repeated_evaluation(parse_formula("sin(x+y)>0"))
        self.assertFalse(self.ops._polar_projections)
