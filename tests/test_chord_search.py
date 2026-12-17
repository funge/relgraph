# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest
from fractions import Fraction

from relgraph_render.renderer import ProgressiveRenderer

from relgraph_render._engine.rendering.chord_search import _chord_probes
from relgraph_render.backend import PythonProgressiveSessionBackend
from relgraph_render.contract import (
    ProgressiveSessionAdvance,
    ProgressiveSessionRequest,
    ProgressiveSessionScheduling,
    ProgressiveSessionState,
)

_EQUALITY = "sin(sin(x+y))=1/4"


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class ChordSearchTests(unittest.TestCase):
    def session(self, expression, bounds=(0, 1, 0, 1), size=63):
        session = PythonProgressiveSessionBackend(
            os.environ["RELGRAPH_TEST_LIBRARY"]
        ).create(
            ProgressiveSessionRequest(
                expression,
                bounds=bounds,
                width=size,
                height=size,
                scheduling=ProgressiveSessionScheduling.PREVIEW_THEN_REFINE,
            )
        )
        self.addCleanup(session.close)
        return session

    def probes(self, expression, bounds=(0, 1, 0, 1), size=63):
        r = self.session(expression, bounds, size)._renderer
        relation = r.formula.alternatives[0][0]
        return _chord_probes(relation, r.ops, r._x_edges, r._y_edges)

    def test_discontinuities_tangencies_and_shared_edges_are_not_witnesses(self):
        for expression, bounds in (
            ("tan(x)=0", (1, 2, 0, 1)),
            ("1/(x-1/3)=0", (0, 1, 0, 1)),
            ("(x-1/3)^2=0", (0, 1, 0, 1)),
            ("x=1/3", (0, 1, 0, 1)),
        ):
            with self.subTest(expression=expression):
                self.assertFalse(any(p is not None for p in self.probes(expression, bounds)))

    def test_staggered_recovery_checks_between_same_sign_samples(self):
        pixels = {
            p
            for p in self.probes("cos(2*pi*x/8)=1/2", (-0.5, 63.5, -0.5, 63.5), 64)
            if p is not None
        }
        self.assertTrue(pixels)
        self.assertTrue(all(x % 8 in (1, 7) for x, _ in pixels))

    def test_session_publishes_only_analytic_owners_under_one_probe_budget(self):
        session = self.session(_EQUALITY)
        self.assertIsNotNone(session._renderer._foreground_search)
        session.request_refinement()
        before = session.snapshot()
        noop = session.advance(ProgressiveSessionAdvance(0))
        self.assertEqual(noop.raster, before.raster)
        self.assertEqual(noop.counts.classification_attempts, before.counts.classification_attempts)
        for _ in range(512):
            after = session.advance(ProgressiveSessionAdvance(1))
            delta = (
                after.counts.classification_attempts
                - before.counts.classification_attempts
            )
            self.assertEqual(delta, 1)
            self.assertTrue(all(
                a == b or a == 2 for a, b in zip(before.raster.data, after.raster.data)
            ))
            before = after
        root = math.asin(math.asin(0.25))
        pixels = [
            (i % 63, i // 63) for i, value in enumerate(after.raster.data) if value == 1
        ]
        self.assertGreaterEqual(len(pixels), 4)
        self.assertTrue(all((x+y)/63 < root < (x+y+2)/63 for x, y in pixels))
        self.assertNotIn(0, after.raster.data)
        cancelled = session.cancel()
        self.assertEqual(cancelled.state, ProgressiveSessionState.CANCELLED)
        self.assertEqual(session.advance(ProgressiveSessionAdvance(1024)), cancelled)

    def test_specialized_and_mixed_relations_remain_on_existing_routes(self):
        for expression in (
            "y=sin(sin(x))",
            "sin(x)=cos(y)",
            "sin(sin(x+y))>1/4",
            "sin(sin(x+y))=1/4 or x=y",
            "sin(sin(x+y))=1/4;x<0 or sin(sin(x+y))=1/2",
            "gcd(x-y,4)>1",
            " or ".join([_EQUALITY] * 9),
        ):
            with self.subTest(expression=expression):
                self.assertIsNone(self.session(expression)._renderer._foreground_search)

    def test_each_alternative_can_supply_its_own_root_under_one_budget(self):
        session = self.session(_EQUALITY + " or sin(sin(x+y))=1/2")
        session.request_refinement()
        roots = [math.asin(math.asin(c)) for c in (0.25, 0.5)]
        found = set()
        for step in range(1, 257):
            result = session.advance(ProgressiveSessionAdvance(1))
            self.assertEqual(result.counts.classification_attempts, step)
            self.assertEqual(session._renderer._foreground_steps, step)
        for index, value in enumerate(result.raster.data):
            if value == 2:
                continue
            self.assertEqual(value, 1)
            row, col = divmod(index, 63)
            matches = {r for r in roots if row + col < 63 * r < row + col + 2}
            self.assertTrue(matches)
            found.update(matches)
        self.assertEqual(found, set(roots))

    def test_no_cross_branch_or_cross_pole_witness(self):
        for source in (
            "sin(sin(x+y))=2 or sin(sin(x+y))=-2",
            "1/sin(sin(x+y))=0 or -1/sin(sin(x+y))=0",
        ):
            session = self.session(source, (-1, 1, -1, 1))
            session.request_refinement()
            result = session.advance(ProgressiveSessionAdvance(2048))
            self.assertEqual(session._renderer._foreground_steps, 2048)
            self.assertIsNone(session._renderer._foreground_search)
            self.assertEqual(set(result.raster.data), {2})

    def renderer(self, source, width=63, height=45, **options):
        return ProgressiveRenderer(
            source, bounds=(-2., 2., -2., 2.), width=width, height=height,
            max_subdivision_depth=0, preview=True, region_lookahead=True,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"], **options,
        )

    def advance(self, r, count):
        return r.refine_budget(
            max_regions=count, max_boxes=count, max_work_quanta=count,
            time_budget_seconds=10,
        )

    def test_no_paint_into_private_region_during_interleaved_work(self):
        for source in (
            "sin(sin(3*x*y))=1/3",
            _EQUALITY + " or sin(sin(x-y))=1/2",
        ):
            r = self.renderer(source, 64, 64)
            for _ in range(128):
                self.advance(r, 64)
                held = r._pending_polygon
                if held is not None:
                    self.assertTrue(r._cheap_region_locally_available(held.region))
                if r._foreground_search is None:
                    break
            self.assertIsNone(r._foreground_search)
            self.assertGreater(r._foreground_steps, 2048)
            self.assertGreater(r._foreground_witnesses, 0)

    def test_affine_witnesses_respect_original_domain_and_exact_owner(self):
        for source, a, b in (
            ("gcd(x-y,4)>0.9+0/(x-y)", 1, -1),
            ("0.9+0/(x+2*y)<gcd(-4,x+2*y)", 1, 2),
        ):
            r = self.renderer(source)
            r.request_refinement()
            for step in range(1, 65):
                data = self.advance(r, 1).data
                self.assertEqual(r._foreground_steps, step)
                self.assertLessEqual(data.count(1), step)
            self.assertGreater(data.count(1), 0)
            self.assertNotIn(0, data)
            for i, value in enumerate(data):
                if value != 1:
                    continue
                y, x = divmod(i, r.width)
                # The search aims for integers. Zero is excluded by the pole.
                x0 = Fraction(4*x, r.width) - 2
                y0 = Fraction(4*y, r.height) - 2
                low = a*x0 + b*y0 + min(0, Fraction(4*b, r.height))
                high = low + Fraction(4*a, r.width) + Fraction(4*abs(b), r.height)
                self.assertTrue(any(low < k < high and k for k in range(-6, 7)))

    def test_affine_misses_decline_and_real_jobs_keep_ownership(self):
        r = self.renderer("gcd(x-y,4)>5")
        r.request_refinement()
        self.assertEqual(set(self.advance(r, 64).data), {2})
        self.assertEqual(r._foreground_steps, 64)
        self.assertIsNone(r._foreground_search)
        self.assertEqual(set(self.advance(r, 1).data), {0})
        for source in ("gcd(x-y,4)>1;x>0", "gcd(x-y,4)>1 or x>0", "gcd(x*y,4)>1"):
            self.assertIsNone(self.renderer(source)._foreground_search)
        traced = self.renderer("gcd(x-y,4)>1", record_classification_boxes=True)
        self.assertIsNone(traced._foreground_search)

    def test_whole_mask_with_and_without_the_foreground_search(self):
        # gcd(x-y,4)>1.9 iff x-y is an even integer.
        w, h = 33, 29
        expected = bytes(
            int(any(
                4*(x*h - (y+1)*w) <= k*w*h <= 4*((x+1)*h - y*w)
                for k in range(-4, 5, 2)
            ))
            for y in range(h) for x in range(w)
        )
        for trace in (True, False):
            r = self.renderer("gcd(x-y,4)>1.9", w, h, record_classification_boxes=trace)
            self.advance(r, 1024)
            r.request_refinement()
            actual = self.advance(r, 4096)
            self.assertEqual(r._foreground_steps, 0 if trace else w*h//16)
            self.assertEqual(bytes(actual.data), expected)
