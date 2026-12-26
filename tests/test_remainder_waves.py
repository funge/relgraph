# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.proofs.remainder_waves import _remainder_waves
from relgraph_render.backend import PythonProgressiveSessionBackend
from relgraph_render.contract import ProgressiveSessionRequest, ProgressiveSessionScheduling


_SOURCE = "3*mod(cos(x*cos(y)),sin(x*sin(y)))<sin(5*x)+sin(7*y)"


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class RemainderWaveTests(unittest.TestCase):
    def setUp(self):
        self.library = os.environ["RELGRAPH_TEST_LIBRARY"]
        self.ops = _IntervalOps(self.library)
        self.plan = self.compile(_SOURCE)
        self.assertIsNotNone(self.plan)

    def compile(self, source):
        return _remainder_waves(parse_formula(source, optimize_for_rendering=True), self.ops)

    def test_admission_requires_total_operands_and_a_single_strict_relation(self):
        for source in (
            _SOURCE.replace("3*", "3.00000000000000001*"),
            _SOURCE.replace("5*", "5.00000000000000001*"),
            _SOURCE.replace("7*", "1025*"),
            _SOURCE.replace("mod", "fmod"),
            _SOURCE.replace("x*cos", "x/cos"),
            _SOURCE.replace("sin(y)", "sqrt(y)"),
            _SOURCE.replace("7*y", "7*x"),
            _SOURCE.replace("<", "<="),
            _SOURCE.replace("<", "="),
            _SOURCE + "; x<0",
            _SOURCE + " or y=0",
        ):
            with self.subTest(source=source):
                self.assertIsNone(self.compile(source))

    def test_both_divisor_signs_and_dividend_signs(self):
        seen = set()
        for i in range(-12, 13):
            for j in range(-9, 10):
                x, y = i / 3, j / 4
                a, b = math.cos(x * math.cos(y)), math.sin(x * math.sin(y))
                if abs(b) < 0.01 or abs(a / abs(b) - round(a / abs(b))) < 0.001:
                    continue
                delta = 3 * (a % abs(b)) - math.sin(5 * x) - math.sin(7 * y)
                if abs(delta) < 0.001:
                    continue
                seen.add((a < 0, b < 0, delta < 0))
                self.assertEqual(
                    self.plan.classify(self.ops.point(x), self.ops.point(y)),
                    Ternary.PRESENT if delta < 0 else Ternary.ABSENT,
                )
        self.assertEqual(len(seen), 8)

    def test_zero_divisor_and_nonpositive_threshold(self):
        zero = self.ops.point(0)
        positive = self.ops.point(0.2)
        mixed = self.ops.make(-0.01, 0.01)
        self.assertEqual(self.plan.classify(zero, positive, zero, positive), Ternary.UNDECIDED)
        self.assertEqual(self.plan.classify(mixed, positive), Ternary.UNDECIDED)
        self.assertEqual(self.plan.classify(zero, zero), Ternary.ABSENT)
        self.assertEqual(self.plan.classify(mixed, self.ops.point(-0.2)), Ternary.ABSENT)
        self.assertIsNone(self.plan.classify(self.ops.point(1025), positive))

    def test_defined_zero_remainder_is_not_a_strict_witness_at_a_tie(self):
        plan = self.compile("3*mod(sin(x*sin(y)),cos(x*sin(y)))<sin(5*x)+sin(7*y)")
        zero = self.ops.point(0)
        # The dividend and threshold are exactly zero, the divisor is one.
        self.assertEqual(plan.classify(zero, zero, zero, zero), Ternary.ABSENT)

    def test_wrap_cannot_be_excluded_or_painted_from_one_point(self):
        # At y=0 the operands here are 1 and sin(x). The quotient
        # changes from 2 to 1 at pi/6. The right side is positive.
        plan = self.compile("3*mod(cos(x*sin(y)),sin(x*cos(y)))<sin(2*x)+sin(4*y)")
        x, y = self.ops.make(0.50, 0.55), self.ops.point(0)
        self.assertEqual(plan.classify(x, y), Ternary.UNDECIDED)
        low, high = self.ops.point(0.50), self.ops.point(0.55)
        self.assertEqual(plan.classify(low, y), Ternary.PRESENT)
        self.assertEqual(plan.classify(high, y), Ternary.ABSENT)
        self.assertEqual(plan.classify(x, y, low, y), Ternary.PRESENT)
        for invalid in (high, self.ops.point(0.49), self.ops.make(math.nextafter(0.5, 1), 0.5)):
            self.assertEqual(plan.classify(x, y, invalid, y), Ternary.UNDECIDED)

    def test_proposals_are_bounded_and_session_local(self):
        for lo, hi in ((-4, -3), (1, 1), (1, 4), (0.25, 0.250001)):
            self.assertTrue(lo <= self.plan.propose(5, lo, hi) <= hi)
        other = self.compile(_SOURCE)
        self.assertEqual(other.propose.cache_info().currsize, 0)
        for f in (self.plan.propose, self.plan.wave, self.plan.factors):
            self.assertIsNotNone(f.cache_info().maxsize)

    def test_strict_interactive_dispatch(self):
        for source, expected in ((_SOURCE, True), (_SOURCE + ";x>1", False)):
            session = PythonProgressiveSessionBackend(self.library).create(
                ProgressiveSessionRequest(
                    source, bounds=(-3, 3, -3, 3), width=16, height=16,
                    scheduling=ProgressiveSessionScheduling.PREVIEW_THEN_REFINE,
                )
            )
            self.addCleanup(session.close)
            session.request_refinement()
            self.assertEqual(session._renderer._remainder_waves is not None, expected)
