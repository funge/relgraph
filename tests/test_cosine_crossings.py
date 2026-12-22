# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest
from fractions import Fraction

from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.proofs.cosine_crossings import (
    _certifies_crossing,
    _crossing_witness_batches,
    _root_brackets,
    _strict_cosine_product,
)
from relgraph_render._engine.rendering.geometry import _axis_edges
from relgraph_render.backend import PythonProgressiveSessionBackend
from relgraph_render.contract import (
    ProgressiveSessionRequest,
    ProgressiveSessionScheduling,
)


def _plan(source):
    r = parse_formula(source).constraints[0]
    return _strict_cosine_product(r.left, r.right, r.operator)


class CosineCrossingTests(unittest.TestCase):
    def test_requires_total_bounded_structural_factors_and_strict_sign(self):
        self.assertIsNotNone(_plan("cos(3*x)*cos(2*sqrt(2)*(x-y))>0"))
        for source in (
            "cos(3*x)>0",
            "cos(3*x)*cos(2*y)>=0",
            "cos(3*x)*cos(2*y)>1",
            "cos(3*x)*cos(2/y)>0",
            "cos(3*x)*cos(32*sqrt(y)*(x-y))>0",
            "cos(3*x)*cos(33*y)>0",
            "*".join(["cos(3*x)"] * 9) + ">0",
        ):
            with self.subTest(source=source):
                self.assertIsNone(_plan(source))

    def test_simple_zero_strictly_inside_and_no_other_factor_zero(self):
        roots = _root_brackets(3, 1, 2)
        factors = [(0, roots), (1, _root_brackets(2, 1, 2))]
        cell = (0.5, 0.6, -0.1, 0.1)
        self.assertTrue(_certifies_crossing(factors, cell, cell))
        self.assertFalse(_certifies_crossing(factors, cell, (0.55, 0.6, -0.1, 0.1)))
        self.assertFalse(_certifies_crossing(factors, cell, (0.55, 0.55, -0.1, 0.1)))
        for edge in (math.pi / 6, math.nextafter(math.pi / 6, math.inf)):
            self.assertFalse(_certifies_crossing(factors, cell, (edge, 0.6, -0.1, 0.1)))
            self.assertFalse(_certifies_crossing(factors, cell, (0.5, edge, -0.1, 0.1)))
        for candidate, region in (
            (factors, (0.5, 0.6, 0.7, 0.9)),
            ([(0, roots), (0, _root_brackets(9, 1, 2))], cell),
            (factors, (-30, 30, -1, 1)),
        ):
            self.assertFalse(_certifies_crossing(candidate, region, region))

    def test_guides_candidates_but_does_not_use_grid_size_as_admission(self):
        # A rational bracket independent of production's binary64 constants.
        pi_lo = Fraction("3.14159265358979323846264338327950288")
        pi_hi = Fraction("3.14159265358979323846264338327950289")
        factors = _plan("cos(3*x)*cos(2*y)>0")
        for columns, rows in ((63, 25), (1024, 1024)):
            xedges = _axis_edges(-1.0, 1.0, columns)
            yedges = _axis_edges(-1.0, 1.0, rows)
            unknown = bytearray([2]) * (columns * rows)
            batches = _crossing_witness_batches(factors, xedges, yedges, unknown)
            hits = set()
            for _, batch in zip(range(120), batches):
                self.assertLessEqual(len(batch), 24)
                hits.update(batch)
            self.assertGreater(len(hits), 20)
            for i, j in hits:
                xlo, xhi = (
                    Fraction(2 * i, columns) - 1,
                    Fraction(2 * (i + 1), columns) - 1,
                )
                ylo, yhi = Fraction(2 * j, rows) - 1, Fraction(2 * (j + 1), rows) - 1
                x = any(
                    xlo * 6 < lo <= hi < xhi * 6
                    for lo, hi in ((pi_lo, pi_hi), (-pi_hi, -pi_lo))
                )
                y = any(
                    ylo * 4 < lo <= hi < yhi * 4
                    for lo, hi in ((pi_lo, pi_hi), (-pi_hi, -pi_lo))
                )
                self.assertNotEqual(x, y, (columns, rows, i, j))


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class CosineCrossingDispatchTests(unittest.TestCase):
    def test_mixed_and_guarded_formulas_cannot_use_unguarded_crossings(self):
        base = "cos(3*x)*cos(2*y)>0"
        for source, expected in (
            (base, True),
            (base + "; x < 0", False),
            (base + " or x=y", False),
        ):
            with self.subTest(source=source):
                session = PythonProgressiveSessionBackend(
                    os.environ["RELGRAPH_TEST_LIBRARY"]
                ).create(
                    ProgressiveSessionRequest(
                        source,
                        bounds=(-1, 1, -1, 1),
                        width=64,
                        height=64,
                        scheduling=ProgressiveSessionScheduling.PREVIEW_THEN_REFINE,
                    )
                )
                self.addCleanup(session.close)
                session.request_refinement()
                self.assertEqual(session._renderer._crossing_foreground, expected)
