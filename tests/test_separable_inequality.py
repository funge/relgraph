# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest
from fractions import Fraction

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.proofs.separable_inequality import (
    _scaled_sum,
    _separable_batches,
    _separable_inequality,
)
from relgraph_render._engine.rendering.geometry import _axis_edges
from relgraph_render.backend import PythonProgressiveSessionBackend
from relgraph_render.contract import (
    ProgressiveSessionRequest,
    ProgressiveSessionScheduling,
)


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class SeparableInequalityTests(unittest.TestCase):
    def setUp(self):
        self.library = os.environ["RELGRAPH_TEST_LIBRARY"]
        self.ops = _IntervalOps(self.library)

    def plan(self, source):
        formula = parse_formula(source)
        r = formula.constraints[0]
        return _separable_inequality(r.left, r.right, r.operator, self.ops)

    def test_admission_is_structural(self):
        for formula in (
            "x*y>x+y",
            "sin(x+y)>2*(sin(3*x)+cos(4*y))",
            "x*y>2*(y+x)",
            "x*y<max(x^2,y^2)",
            "x*y<max(y^2,x^2)",
        ):
            self.assertIsNotNone(self.plan(formula), formula)
        for formula in (
            "x*y>=x+y",
            "x*y>x^2+y",
            "(x+y)^2>x+y",
            "x*y<max(x^2.1,y)",
            "x*y<max(1/x,y)",
            "x*y<=max(x^2,y^2)",
            "x*y<max(x,y,x+y)",
            "x*y<max(x^(-2),y)",
            "x*y<max(x^3,y^2)",
            "x*y<max(x+y,y)",
            "x*y<min(x^2,y^2)",
            "x*y>x+sin(x+y)",
            "x*y>-(x+y)",
            "x*y>sin(1/x)+sin(y)",
            "x*y>17*(x+y)",
        ):
            self.assertIsNone(self.plan(formula), formula)

    def test_sparse_bounds_against_exact_bilinear_oracle(self):
        for width, height in ((49, 35), (65, 64), (16, 23)):
            plan = self.plan("x*y>2*(x+y)")
            xedges = _axis_edges(-3, 3, width)
            yedges = _axis_edges(-4, 4, height)
            data = bytearray([Ternary.UNDECIDED]) * (width * height)
            seen = set()
            states = set()
            for batch in _separable_batches(plan, xedges, yedges, self.ops, data):
                self.assertLessEqual(len(batch.pixels), 64)
                for x, y, state in batch.pixels:
                    self.assertNotIn((x, y), seen)
                    seen.add((x, y))
                    states.add(state)
                    corners = [
                        a * b - 2 * (a + b)
                        for a in (
                            Fraction(6 * x, width) - 3,
                            Fraction(6 * (x + 1), width) - 3,
                        )
                        for b in (
                            Fraction(8 * y, height) - 4,
                            Fraction(8 * (y + 1), height) - 4,
                        )
                    ]
                    self.assertEqual(state == Ternary.PRESENT, max(corners) > 0)
            self.assertGreater(len(seen), width * height // 10)
            self.assertEqual(states, {Ternary.ABSENT, Ternary.PRESENT})

    def test_maximum_exact_quadratic_oracle(self):
        # A-L and B-L are quadratic in one coordinate, affine in the
        # other. Each maximum occurs at an endpoint of the affine axis
        # and at an endpoint or concave vertex of the quadratic axis.
        for width, height in ((49, 35), (65, 64), (16, 23)):
            plan = self.plan("x*y+1<max(2-x^2,3-y^2)")
            xedges = _axis_edges(-3, 3, width)
            yedges = _axis_edges(-4, 4, height)
            data = bytearray([Ternary.UNDECIDED]) * (width * height)
            seen = set()
            states = set()
            for batch in _separable_batches(plan, xedges, yedges, self.ops, data):
                for x, y, state in batch.pixels:
                    self.assertNotIn((x, y), seen)
                    seen.add((x, y))
                    states.add(state)
                    xl, xh = (Fraction(6 * i, width) - 3 for i in (x, x + 1))
                    yl, yh = (Fraction(8 * i, height) - 4 for i in (y, y + 1))
                    maxima = []
                    for b in (yl, yh):
                        verts = [xl, xh]
                        if xl <= -b / 2 <= xh:
                            verts.append(-b / 2)
                        maxima.extend(1 - a * a - a * b for a in verts)
                    for a in (xl, xh):
                        verts = [yl, yh]
                        if yl <= -a / 2 <= yh:
                            verts.append(-a / 2)
                        maxima.extend(2 - b * b - a * b for b in verts)
                    self.assertEqual(state == Ternary.PRESENT, max(maxima) > 0)
            self.assertEqual(states, {Ternary.ABSENT, Ternary.PRESENT})
            self.assertGreater(len(seen), width * height // 10)

    def test_maximum_strict_tie_and_partial_domain(self):
        def decisions(source, x, y):
            return [
                state
                for batch in _separable_batches(
                    self.plan(source), x, y, self.ops, [Ternary.UNDECIDED]
                )
                for _, _, state in batch.pixels
            ]

        positive = _axis_edges(1, 2, 1)
        crossing = _axis_edges(-1, 1, 1)
        # Lower bound of x+y equals the outer upper bound of max(x,y).
        self.assertEqual(
            decisions("x+y<max(x,y)", positive, positive), [Ternary.ABSENT]
        )
        # All sampled values tie at zero. An interior maximum between
        # samples rules out using point bounds for exclusion.
        self.assertEqual(
            decisions("0*x+0*y<max(0*x,0*y)", positive, positive), [Ternary.ABSENT]
        )
        self.assertEqual(
            decisions("0*x+0*y<max(1-(4*x-5)^2,0*y)", positive, positive), []
        )
        for source in ("x+y<max(sqrt(x),y+10)", "sqrt(x+y)<max(x+10,y)"):
            self.assertEqual(decisions(source, crossing, crossing), [], source)

    def test_maximum_joint_point(self):
        plan = self.plan("x*y<max(x,y)")
        # y has only two representable endpoints spread over 32 cells.
        # An x witness alone must not certify the intervening y cells.
        xedges = _axis_edges(-2, -1, 32)
        yedges = _axis_edges(4, 4 + 2**-50, 32)
        data = bytearray([Ternary.UNDECIDED]) * 1024
        seen = 0
        for batch in _separable_batches(plan, xedges, yedges, self.ops, data):
            for x, y, state in batch.pixels:
                self.assertEqual(state, Ternary.PRESENT)
                self.assertLessEqual(yedges[y][1], yedges[y + 1][0])
                seen += 1
        self.assertGreater(seen, 0)
        self.assertLess(seen, 1024)

    def test_partial_domain_and_subulp_witnesses(self):
        # A coupled expression undefined on the lower half must produce no
        # sparse classification in those tiles, even where the RHS is large.
        plan = self.plan("sqrt(x+y)>x+y")
        edges = _axis_edges(-2, 2, 16)
        data = bytearray([Ternary.UNDECIDED]) * 256
        for batch in _separable_batches(plan, edges, edges, self.ops, data):
            for x, y, _ in batch.pixels:
                self.assertGreaterEqual(x + y, 16)
        # A raster with no representable point inside most cells cannot use
        # endpoint samples from outside their exact inward bracket.
        plan = self.plan("x*y>x+y")
        edges = _axis_edges(2, 2 + 2**-51, 32)
        yedges = _axis_edges(4, 4 + 2**-50, 32)
        data = bytearray([Ternary.UNDECIDED]) * 1024
        seen = 0
        for batch in _separable_batches(plan, edges, yedges, self.ops, data):
            for x, y, state in batch.pixels:
                self.assertEqual(state, Ternary.PRESENT)
                self.assertLessEqual(edges[x][1], edges[x + 1][0])
                self.assertLessEqual(yedges[y][1], yedges[y + 1][0])
                seen += 1
        self.assertGreater(seen, 0)
        self.assertLess(seen, 1024)

    def test_directed_sum_including_overflow_and_subnormals(self):
        tiny = math.ulp(0.0)
        largest = float.fromhex("0x1.fffffffffffffp+1023")
        values = [
            0.0,
            -0.0,
            tiny,
            -tiny,
            tiny * 3,
            1.0,
            -1.0,
            math.nextafter(1.0, math.inf),
            -1e200,
            1e200,
            largest,
            -largest,
        ]
        for a in values:
            for b in values:
                for k in (1, 2, 3, 16):
                    exact = k * (Fraction(a) + Fraction(b))
                    lo = _scaled_sum(a, b, k, -math.inf)
                    hi = _scaled_sum(a, b, k, math.inf)
                    self.assertTrue(lo == -math.inf or Fraction(lo) <= exact)
                    self.assertTrue(hi == math.inf or Fraction(hi) >= exact)

    def test_guard_and_disjunction_decline_at_dispatch(self):
        backend = PythonProgressiveSessionBackend(self.library)
        base = "sin(x+y)>2*(sin(3*x)+cos(4*y))"
        for source, expected in (
            ("x*y<max(x^2,y^2)", True),
            ("x*y<max(x^2,y^2); x<0", False),
            ("x*y<max(x^2,y^2) or x=y", False),
            (base, True),
            (base + "; x<0", False),
            (base + " or x=y", False),
        ):
            session = backend.create(
                ProgressiveSessionRequest(
                    source,
                    bounds=(-2, 2, -2, 2),
                    width=64,
                    height=64,
                    scheduling=ProgressiveSessionScheduling.PREVIEW_THEN_REFINE,
                )
            )
            try:
                session.request_refinement()
                self.assertEqual(session._renderer._separable_search, expected)
            finally:
                session.close()
