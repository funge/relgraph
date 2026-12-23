# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from fractions import Fraction
import math
import os
import unittest

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.proofs.core import _formula_relation
from relgraph_render._engine.proofs.decimal_digits import (
    _decimal_digit_relation,
    _decimal_digit_scale_guard_relation,
)


def source(scale="10", power="3", mask=85):
    digit = f"floor(mod(floor(y)^({power})/({scale}),10))"
    phase = f"{mask}*2^(-{digit})" if mask is not None else f"5-{digit}"
    return f"mod({phase},2)>=1"


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class DecimalDigitTests(unittest.TestCase):
    def setUp(self):
        self.ops = _IntervalOps(
            os.environ["RELGRAPH_TEST_LIBRARY"], track_section_search_stats=True
        )
        self.x = self.ops.make(-0.25, 0.25)

    def test_signed_cubes_and_closed_floor_boundaries(self):
        for scale in (1, 7, 100, 2**53):
            for mask in (85, 1023, None):
                formula = parse_formula(source(scale, mask=mask))
                for n in (*range(-12, 13), -(2**17) + 1, 2**17):
                    for lo in (n, math.nextafter(n, -math.inf)):
                        y = self.ops.make(lo, n)
                        digits = [
                            math.floor(Fraction(k**3, scale) % 10)
                            for k in range(math.floor(lo), n + 1)
                        ]
                        truths = [
                            (5 - d if mask is None else Fraction(mask, 2**d)) % 2 >= 1
                            for d in digits
                        ]
                        result = _formula_relation(formula, self.x, y, self.ops)
                        self.assertEqual(
                            (result.lo, result.hi),
                            (all(truths), any(truths)),
                            (scale, mask, n, lo),
                        )
        self.assertFalse(self.ops.section_search_stats())

    def test_scale_guard_requires_same_power_and_scale(self):
        y = self.ops.make(2, 2.5)
        for power, truth in ((2, False), (3, True)):
            digit = parse_formula(source(8, power)).constraints[0]
            for k, scale in ((2, 8), (3, 8), (power, 9)):
                guard = parse_formula(f"floor(y)^{k}>={scale}").constraints[0]
                result = _decimal_digit_scale_guard_relation(
                    guard, digit, self.x, y, self.ops
                )
                if (k, scale) == (power, 8):
                    self.assertEqual((result.lo, result.hi), (truth, truth))
                else:
                    self.assertIsNone(result)

    def test_unsupported_cubes_retain_ordinary_evaluation(self):
        for scale, lo, hi in (
            ("0.5", 1, 1.25),
            ("x+2", 1, 1.25),
            ("0", 1, 1.25),
            ("1", 2**17 + 1, 2**17 + 1.25),
            ("1", 0, 128),
        ):
            formula = parse_formula(source(scale, mask=1023))
            y = self.ops.make(lo, hi)
            self.assertIsNone(
                _decimal_digit_relation(formula.constraints, self.x, y, self.ops)
            )
            if hi - lo < 1:
                value = _formula_relation(formula, self.x, y, self.ops)
                self.assertEqual((value.lo, value.hi), (scale != "0", scale != "0"))
        y = self.ops.make(1, 1.25)
        for exponent in ("3.00000000000000001", "4", "-3", "1/3", "x"):
            self.assertIsNone(
                _decimal_digit_relation(
                    parse_formula(source(power=exponent)).constraints,
                    self.x,
                    y,
                    self.ops,
                )
            )

    def test_mixed_domain_guards_and_disjunction(self):
        scale = "floor(sqrt(floor(x))+1)"
        digit = source(scale, mask=1023)
        y = self.ops.make(2, 2.5)
        formula = parse_formula(digit)
        self.assertIsNone(
            _decimal_digit_relation(formula.constraints, self.x, y, self.ops)
        )
        guard = parse_formula(f"floor(y)^3>={scale}").constraints[0]
        value = _decimal_digit_scale_guard_relation(
            guard, formula.constraints[0], self.x, y, self.ops
        )
        self.assertEqual((value.lo, value.hi), (False, True))
        for suffix, truth in (("; x>1", False), ("; x>1 or y>1", True)):
            v = _formula_relation(
                parse_formula(source(1, mask=1023) + suffix), self.x, y, self.ops
            )
            self.assertEqual((v.lo, v.hi), (truth, truth))

    def test_discrete_scale_and_exact_decade(self):
        for scale, y, mask, expected in (
            ("10^(-ceil(2*x))", self.ops.make(10, 10.5), 2, False),
            ("floor(x)+2", self.ops.make(1, 1.5), 3, True),
        ):
            x = self.ops.make(-1.4, -1.1) if scale.startswith("10") else self.x
            formula = parse_formula(
                source(scale, mask=mask), optimize_for_rendering=True
            )
            self.assertIsNotNone(
                _decimal_digit_relation(formula.constraints, x, y, self.ops)
            )
            result = _formula_relation(formula, x, y, self.ops)
            self.assertEqual((result.lo, result.hi), (expected, expected))
        self.assertFalse(self.ops.section_search_stats())
