# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest
from unittest.mock import patch

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.proofs.projected_sum import (
    _ProjectedSum,
    _projected_sum_directions,
)
from relgraph_render.backend import PythonProgressiveSessionBackend
from relgraph_render.contract import ProgressiveSessionRequest, ProgressiveSessionScheduling


def _wave(d):
    return f"cos(x*cos({d}*(pi/180))+y*sin({d}*(pi/180)))"


_EXPR = "cos(x)+" + _wave(60) + "+" + _wave(300)
_SOURCE = _EXPR + ">0"


class DirectionTests(unittest.TestCase):
    def test_requires_matching_integer_directions(self):
        def plan(source):
            return _projected_sum_directions(parse_formula(source, optimize_for_rendering=True))

        self.assertCountEqual(plan(_SOURCE), (0, 60, 300))
        self.assertEqual(plan("+".join([_wave(45)] * 8) + ">0"), (45,) * 8)
        for source in (
            _SOURCE.replace("cos(60*", "cos(59*"),
            _SOURCE.replace("60*", "60.00000000000000001*"),
            _SOURCE.replace("pi/180", "pi/179"),
            _SOURCE.replace("300*", "361*"),
            _SOURCE.replace("y*sin", "x*sin"),
            _SOURCE.replace("y*sin", "y/sin"),
            _SOURCE.replace("y*sin", "sqrt(y)*sin"),
            _SOURCE.replace("cos(x)", "cos(y)"),
            _SOURCE.replace(">", ">="),
            _SOURCE.replace(">", "="),
            _SOURCE + ".00000000000000001",
            _SOURCE + " or x=0",
            _SOURCE + ";y<0",
            "+".join([_wave(45)] * 9) + ">0",
            _wave(45) + "+cos(x)>0",
            "cos(x)+cos(x)+cos(x)>0",
        ):
            with self.subTest(source=source):
                self.assertIsNone(plan(source))


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class ProjectedSumTests(unittest.TestCase):
    def setUp(self):
        self.library = os.environ["RELGRAPH_TEST_LIBRARY"]
        self.ops = _IntervalOps(self.library)
        self.plan = _ProjectedSum((0, 60, 300), self.ops)

    def test_region_requires_full_enclosure(self):
        narrow = self.ops.make(-0.1, 0.1)
        negative = self.ops.make(3.0, 3.1)
        self.assertEqual(self.plan.classify(narrow, narrow), Ternary.PRESENT)
        self.assertEqual(self.plan.classify(negative, narrow), Ternary.ABSENT)
        # Both ends are negative but the middle is positive.
        wide = self.ops.make(-3.0, 3.0)
        self.assertEqual(self.plan.classify(wide, narrow), Ternary.UNDECIDED)
        self.assertEqual(self.plan.classify(wide, narrow, narrow, narrow), Ternary.PRESENT)
        self.assertIsNone(self.plan.classify(self.ops.point(1025), narrow))

    def test_a_strict_point_cannot_use_zero_or_an_unowned_corner(self):
        x, y = self.ops.make(0, 3), self.ops.point(0)
        self.assertEqual(self.plan.classify(x, y, x, y), Ternary.PRESENT)
        for invalid in (
            self.ops.make(math.nextafter(1, 2), 1),
            self.ops.make(-1, 0),
            self.ops.make(2.99, 3),
        ):
            self.assertEqual(self.plan.classify(x, y, invalid, y), Ternary.UNDECIDED)
        with patch.object(self.plan, "corner", return_value=(0.0, 0.0)):
            self.assertEqual(self.plan.classify(x, y, x, y), Ternary.UNDECIDED)

    def test_session_caches_are_independent_and_bounded(self):
        other = _ProjectedSum((0, 45, 45), self.ops)
        self.assertNotEqual(other.corner(2, 3), self.plan.corner(2, 3))
        self.assertEqual(self.plan.corner.cache_info().currsize, 1)
        self.assertIsNotNone(self.plan.corner.cache_info().maxsize)

    def test_renderer_preserves_empty_inward_intervals_and_finite_depth(self):
        session = PythonProgressiveSessionBackend(self.library).create(
            ProgressiveSessionRequest(
                _SOURCE, bounds=(-4, 4, -4, 4), width=16, height=16,
                max_subdivision_depth=0,
                scheduling=ProgressiveSessionScheduling.PREVIEW_THEN_REFINE,
            )
        )
        self.addCleanup(session.close)
        session.request_refinement()
        r = session._renderer
        self.assertIsNotNone(r._projected_sum)
        narrow = r.ops.make(-0.1, 0.1)
        state = r._classify_box(
            narrow, narrow, witness_x=r.ops.make(math.nextafter(0, 1), 0),
            witness_y=narrow, allow_existence_proof=True, profile_source="region_pixel",
        )
        self.assertEqual(state, Ternary.UNDECIDED)
        mixed = r.ops.make(1.5, 2.5)
        with patch.object(r._projected_sum, "classify", return_value=Ternary.UNDECIDED):
            state = r._classify_box(
                narrow, narrow, allow_existence_proof=True, profile_source="pixel_box",
            )
            self.assertEqual(state, Ternary.PRESENT)
        self.assertEqual(
            r._classify_box(mixed, narrow, allow_existence_proof=False, profile_source="region"),
            Ternary.UNDECIDED,
        )
