# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.core import _bool_is_false, _bool_is_true
from relgraph_render._engine.proofs.sign_union import (
    _magnitude,
    _sign_union,
    _union_region_bound,
)


def branches(a="sin", b="cos", c="sin"):
    return [
        f"x/{a}(x){s}y/{b}(y)={t}(x*y/{c}(x*y))" for s in ("+", "-") for t in ("", "-")
    ]


def plan(terms):
    return _sign_union(parse_formula(" or ".join(terms), optimize_for_rendering=True))


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class SignUnionTests(unittest.TestCase):
    def setUp(self):
        self.ops = _IntervalOps(os.environ["RELGRAPH_TEST_LIBRARY"])

    def test_all_signs_same_quotients(self):
        terms = branches()
        self.assertEqual(plan(reversed(terms)), ("sin", "cos", "sin"))
        for t in (
            terms[0],
            terms[1].replace("cos", "sin"),
            terms[1] + ";x>0",
            terms[1].replace("=", "<"),
            terms[1].replace("x*y", "x+y"),
            terms[1].replace("sin(x)", "sin(y)"),
            terms[1].replace("sin", "tan"),
        ):
            self.assertIsNone(plan([terms[0], t, *terms[2:]]))
        self.assertIsNone(plan(terms[:-1]))
        self.assertIsNone(plan(terms + terms[:1]))

    def test_poles_and_holes(self):
        ops = self.ops
        for name, cut in (("cos", math.pi / 2), ("sin", -math.pi)):
            r = _magnitude(ops.make(cut - 0.01, cut + 0.01), name, ops)
            self.assertEqual(r.hi, math.inf)
            self.assertGreater(r.lo, 100)
        z = ops.point(0)
        p = plan(branches("sin", "sin", "sin"))
        self.assertFalse(_bool_is_true(_union_region_bound(p, z, z, ops)))
        self.assertIsNone(_union_region_bound(p, ops.make(1, math.inf), z, ops))

    def test_signed_roots_and_exclusion(self):
        ops = self.ops
        p = plan(branches("cos", "cos", "cos"))
        for t in (-1, 0, 1):
            # x = y = 0 is a root. In the surrounding square the three
            # denominators stay positive, but signs can change.
            r = _union_region_bound(
                p, ops.make(min(0, t), max(0, t)), ops.point(0), ops
            )
            self.assertFalse(_bool_is_false(r))
            self.assertFalse(_bool_is_true(r))
        self.assertTrue(
            _bool_is_false(_union_region_bound(p, ops.make(1, 1.25), ops.point(0), ops))
        )
        # With y=1, the x and xy terms cancel on one choice of signs,
        # and a root of another occurs where 2*x/cos(x) = 1/cos(1).
        for x in (ops.make(0.5, 1), ops.make(-1, -0.5)):
            for y in (-1, 1):
                self.assertFalse(
                    _bool_is_false(_union_region_bound(p, x, ops.point(y), ops))
                )

    def test_interruptible(self):
        def stop():
            raise InterruptedError

        self.ops._cooperative_control = stop
        p = self.ops.point(1)
        with self.assertRaises(InterruptedError):
            _union_region_bound(plan(branches()), p, p, self.ops)

    def test_all_four_signs_and_mixed_denominators(self):
        ops = self.ops
        # Fix y at ±1. At x = ±1, the terms have magnitudes
        # sec(1), csc(1), sec(1). The equality with matching magnitudes
        # crosses for some |x| between 1/4 and 3/4 because 2x/cos(x)
        # brackets csc(1). Reflections change which signs can work.
        p = plan(branches("cos", "sin", "cos"))
        for x in (ops.make(0.25, 0.75), ops.make(-0.75, -0.25)):
            for y in (-1, 1):
                r = _union_region_bound(p, x, ops.point(y), ops)
                self.assertFalse(_bool_is_true(r))
                self.assertFalse(_bool_is_false(r))
        # Across a possible cosine pole, |A| still dominates |B|+|C|.
        r = _union_region_bound(p, ops.make(1.56, 1.58), ops.point(0.25), ops)
        self.assertTrue(_bool_is_false(r))
