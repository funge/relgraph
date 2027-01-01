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

    def test_crossed_admission(self):
        source = "mod(cos(x),sin(y))=mod(cos(y),sin(x))"
        for text in (
            source.replace("cos", "sin"),
            source.replace("sin", "cos"),
            source.replace("cos(x)", "cos(y)"),
            source.replace("sin(x)", "cos(x)"),
            source.replace("sin(y)", "sin(2*y)"),
            source.replace("mod", "fmod"),
            source.replace("=", "<="),
            source + "; x>1", source + " or x=y",
        ):
            with self.subTest(text=text):
                self.assertIsNone(self.compile(text))
        plan = self.compile(source)
        self.assertIsNotNone(plan)
        self.assertIsNot(plan.axis, self.compile(source).axis)
        self.assertEqual(plan.axis.cache_info().maxsize, 4096)

    def test_crossed_sections_and_poles(self):
        plan = self.compile("mod(cos(x),sin(y))=mod(cos(y),sin(x))")
        point, box = self.ops.point, self.ops.make
        one, zero = point(1), point(0)
        for n in (-2, -1, 0, 1, 2):
            cells = plan._sections(box(math.nextafter(n, -math.inf), n), one)
            self.assertIn(n, [q for q, _ in cells])
            self.assertIn(n - 1, [q for q, _ in cells])
        for d in (box(0, 1), point(2**-60), box(0.01, 1)):
            [(q, r)] = plan._sections(one, d)
            self.assertIsNone(q)
            self.assertEqual((r.lo, r.hi), (0, d.hi))
        self.assertEqual(plan.classify(zero, one, zero, one), Ternary.ABSENT)
        near = box(-0.01, 0.01)
        self.assertEqual(plan.classify(near, near, near, near), Ternary.PRESENT)
        self.assertEqual(plan.classify(near, near, zero, zero), Ternary.UNDECIDED)
        self.assertIsNone(plan.classify(point(1025), one))

    def test_crossed_jump_is_not_a_continuous_crossing(self):
        plan = self.compile("mod(sin(y),cos(x))=mod(sin(x),cos(y))")
        # One residue jumps from near cos(y) to zero. The other stays
        # near sin(y), strictly between the two separate ranges.
        x, y = self.ops.make(-0.001, 0.001), self.ops.point(0.4)
        self.assertEqual(plan.classify(x, y, x, y), Ternary.ABSENT)
        t = self.ops.make(0.8, 0.82)
        self.assertTrue(plan._off_lattice(t, self.ops.make(0.83, 0.84)))
        self.assertFalse(plan._off_lattice(t, t))

    def test_crossed_inward_ownership_and_cuts(self):
        box = self.ops.make
        plan = self.compile("mod(cos(x),sin(y))=mod(cos(y),sin(x))")
        x, y = box(0.3, 0.4), box(1.2, 1.3)
        self.assertEqual(plan.classify(x, y), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(x, y, x, y), Ternary.PRESENT)
        for wx in (box(0.2, 0.4), self.ops.empty(), self.ops.point(0.3)):
            self.assertNotEqual(plan.classify(x, y, wx, y), Ternary.PRESENT)
        a = self.ops.point(math.pi / 2)
        self.assertFalse(plan._identity(a, a))

    def test_crossed_smooth_chord_and_cooperation(self):
        plan = self.compile("mod(cos(x),sin(y))=mod(cos(y),sin(x))")
        x, y = self.ops.make(1.1, 1.2), self.ops.point(1.15)
        self.assertFalse(plan._identity(x, y))
        self.assertEqual(plan.classify(x, y, x, y), Ternary.PRESENT)

        def interrupt():
            raise InterruptedError

        self.ops._cooperative_control = interrupt
        with self.assertRaises(InterruptedError):
            plan.classify(x, y, x, y)
