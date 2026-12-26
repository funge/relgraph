# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest
from fractions import Fraction

from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.proofs.cosine_crossings import (
    _certifies_crossing,
    _CosineSections,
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


def _sections(source, low=-4, high=4):
    sections = _CosineSections()
    edges = _axis_edges(low, high, 3)
    probes = _crossing_witness_batches(
        _plan(source), edges, edges, bytearray([2] * 9), sections
    )
    list(probes)
    return sections


class CosineSectionTests(unittest.TestCase):
    def test_setup_is_atomic_and_requires_distinct_directions(self):
        plan = _plan("cos(2*x)*cos(3*y)>0")
        edges = _axis_edges(-1, 1, 4)
        sections = _CosineSections()
        iterator = _crossing_witness_batches(
            plan, edges, edges, bytearray([2] * 16), sections
        )
        for _ in plan:
            next(iterator)
            self.assertFalse(sections.tables)
        list(iterator)
        self.assertEqual(len(sections.tables), 2)
        for expr in ("cos(2*x)*cos(2*x)>0", "cos(2*y)*cos(6*y)>0"):
            self.assertFalse(_sections(expr).tables)
        self.assertFalse(_sections("cos(2*x)*cos(3*y)>0", -65, 1).tables)
        self.assertIsNone(_plan("cos(2.00000000000000001*x)*cos(3*y)>0"))
        self.assertIsNone(_plan("cos(2*x)*cos(3*y)>1e-100"))

    def test_sign_is_relative_to_central_gap(self):
        sections = _sections("cos(2*x)*cos(3*y)>0")
        # Both even and odd counts of root pairs on either side.
        for axis, (lows, highs) in sections.tables:
            self.assertLess(highs[len(highs) // 2 - 1], 0)
            self.assertGreater(lows[len(lows) // 2], 0)
        for i in range(-8, 9):
            for j in range(-8, 9):
                x, y = i / 4, j / 4
                value = math.cos(2 * x) * math.cos(3 * y)
                self.assertGreater(abs(value), 0.001)
                self.assertEqual(
                    sections.classify((x, x, y, y)),
                    Ternary.PRESENT if value > 0 else Ternary.ABSENT,
                )
        # An exact zero bracket endpoint is never a gap certificate.
        for axis, (lows, highs) in sections.tables:
            for edge in (lows[len(lows) // 2], highs[len(highs) // 2]):
                point = [0.0, 0.0, 0.0, 0.0]
                point[axis * 2 : axis * 2 + 2] = [edge, edge]
                self.assertEqual(sections.classify(tuple(point)), Ternary.UNDECIDED)

    def test_several_crossings_require_an_owned_open_rectangle(self):
        s = _sections("cos(2*x)*cos(2*y)*cos(3*sqrt(2)*(x-y))>0")
        box = (0.7, 0.9, 0.7, 0.9)
        self.assertEqual(s.classify(box), Ternary.UNDECIDED)
        self.assertEqual(s.classify(box, box), Ternary.PRESENT)
        for inner in (
            (0.71, 0.72, 0.71, 0.72),
            (0.7, 0.9, 0.7, 0.7),
            (0.8, 0.79, 0.71, 0.72),
            (0.7, 0.9, 1.0, 2.0),
            (0.7, math.pi / 4, 0.71, 0.72),
        ):
            self.assertEqual(s.classify(box, inner), Ternary.UNDECIDED)
        diagonal = _sections("cos(3*sqrt(2)*(x+y))*cos(2*(x-y))>0")
        box = (-1.0, 1.0, -1.0, 1.0)
        self.assertEqual(diagonal.classify(box, box), Ternary.PRESENT)

    def test_no_extrapolation_outside_table(self):
        s = _sections("cos(32*sqrt(32)*x)*cos(2*y)>0", -64, 64)
        for x in (-64.0, 64.0):
            self.assertIsNone(s.classify((x, x, 0.0, 0.0)))
        self.assertIsNone(s.classify((1.0, 0.0, 0.0, 0.0)))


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

    def test_region_cannot_spend_a_single_pixel_witness(self):
        session = PythonProgressiveSessionBackend(
            os.environ["RELGRAPH_TEST_LIBRARY"]
        ).create(
            ProgressiveSessionRequest(
                "cos(2*x)*cos(2*y)>0",
                bounds=(-1, 1, -1, 1),
                width=8,
                height=8,
                scheduling=ProgressiveSessionScheduling.PREVIEW_THEN_REFINE,
            )
        )
        self.addCleanup(session.close)
        session.request_refinement()
        r = session._renderer
        self.assertIsNotNone(r._cosine_sections)
        list(r._foreground_search)
        outer = r.ops.make(0.7, 0.9)
        for witness, allow, expected in (
            (outer, False, Ternary.UNDECIDED),
            (r.ops.make(math.nextafter(0.7, 1), 0.7), True, Ternary.UNDECIDED),
            (r.ops.make(2, 3), True, Ternary.UNDECIDED),
            (outer, True, Ternary.PRESENT),
        ):
            actual = r._classify_box(
                outer,
                outer,
                allow_existence_proof=allow,
                witness_x=witness,
                witness_y=witness,
                profile_source="region_pixel",
            )
            self.assertEqual(actual, expected)
