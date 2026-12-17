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

    def test_guarded_chords_certify_the_exact_owner_after_preview_timeout(self):
        # Equal angles cancel only on their common domain. Use exact
        # roots x=k/2+1/12 or k/2+1/6 on an odd grid.
        source = "atan2(y,x)+sin(4*pi*x)=atan2(y,x)+sqrt(3)/2;sqrt(x+2)=sqrt(x+2)"
        r = self.renderer(source, 257, 257)
        self.advance(r, 85)
        self.assertEqual(r._render_phase, "preview")
        self.assertFalse(r._preview_deferred)
        self.assertIsNone(r._foreground_search)
        r._preview_active_seconds = 1
        self.advance(r, 1)
        self.assertEqual(r._render_phase, "preview_ready")
        self.assertFalse(r._preview_deferred)
        r.request_refinement()
        before = bytes(r.snapshot().data)
        after = self.advance(r, 512)
        self.assertIsNone(r._foreground_search)
        self.assertEqual(r._foreground_steps, 512)
        self.assertGreater(r._foreground_witnesses, 0)
        for i, (a, b) in enumerate(zip(before, after.data, strict=True)):
            if a == b:
                continue
            self.assertEqual((a, b), (2, 1))
            x = i % 257
            self.assertTrue(any(
                -2 + Fraction(4*x, 257) < Fraction(k, 2) + root < -2 + Fraction(4*(x+1), 257)
                for k in range(-4, 4) for root in (Fraction(1, 12), Fraction(1, 6))
            ))

    def test_guarded_chords_do_not_bridge_domains_or_borrow_guards(self):
        angle = "atan2(y,x)"
        base = f"{angle}+x={angle}+1/3"
        for expression in (
            base + ";x<1/3",
            base + ";sqrt(-x)=sqrt(-x)",
            base + ";x=1/2",
            f"{angle}+1/(x-1/3)={angle};y<3",
            f"{angle}+{angle}=0;x<0",
            f"{angle}+floor(x-1/3)={angle}-1/2;y<3",
            f"{angle}+gcd(floor(x-1/3),2)={angle}+1.5;y<3",
        ):
            with self.subTest(expression=expression):
                r = self.renderer(expression, 33, 33)
                t = r.formula.constraints[0]
                self.assertFalse(any(p is not None for p in _chord_probes(
                    t, r.ops, r._x_edges, r._y_edges, guarded=r.formula
                )))

    def test_guarded_chords_require_sparse_finished_preview_and_one_equation(self):
        eq = "atan2(y,x)+sin(13*x)=atan2(y,x)+0.25"
        for tail, budget, options in (
            (";y<3", 1, {}),
            (";x<0", 4096, {}),
            (";y<3", 4096, {"record_classification_boxes": True}),
            (";x=y", 4096, {}),
        ):
            with self.subTest(tail=tail, budget=budget, options=options):
                r = self.renderer(eq + tail, 65, 65, **options)
                self.advance(r, budget)
                r.request_refinement()
                self.assertIsNone(r._foreground_search)

    def test_guarded_chords_yield_to_an_already_productive_preview(self):
        eq = "atan2(y,x)+sin(31*x)=atan2(y,x)+0.25"
        for edge, excluded in (("1.75", 1024), ("1.75001", 0)):
            r = self.renderer(eq + ";x<" + edge, 128, 128)
            self.assertEqual(bytes(self.advance(r, 4096).data).count(0), excluded)
            r.request_refinement()
            self.assertEqual(r._foreground_search is None, bool(excluded))
            if not excluded:
                self.assertEqual(r._foreground_limit, 256)

    def test_guarded_chord_misses_return_control_without_painting(self):
        r = self.renderer("atan2(y,x)+sin(31*x)=atan2(y,x)+0.25;sin(31*x)<0", 129, 129)
        self.advance(r, 4096)
        before = bytes(r.snapshot().data)
        r.request_refinement()
        self.assertIsNotNone(r._foreground_search)
        self.assertEqual(bytes(self.advance(r, 64).data), before)
        self.assertEqual(r._foreground_steps, 64)
        self.assertIsNone(r._foreground_search)

    def test_two_sided_chords_check_original_residual_after_blank_preview(self):
        # Over [-2, 2]² the absolute value has a strictly negative operand.
        # The equation reduces to y=0.123, strictly inside row 33.
        r = self.renderer("abs(sin(12*x)+y-4)=4-sin(12*x)-2*y+0.123", 64, 64)
        self.assertEqual(set(self.advance(r, 4096).data), {2})
        self.assertIsNone(r._foreground_search)
        r.request_refinement()
        self.advance(r, 1)
        self.assertEqual(r._foreground_steps, 1)
        actual = self.advance(r, 2047)
        self.assertEqual(r._foreground_steps, 2048)
        self.assertGreater(r._foreground_witnesses, 0)
        self.assertEqual({i // 64 for i, x in enumerate(actual.data) if x == 1}, {33})
        self.assertNotIn(0, actual.data)

    def test_two_sided_chords_stop_without_witnesses(self):
        r = self.renderer("sin(12*x)+y=sin(12*x)+y+0.1", 64, 64)
        self.advance(r, 4096)
        r.request_refinement()
        self.assertEqual(set(self.advance(r, 2048).data), {2})
        self.assertEqual(r._foreground_steps, 2048)
        self.assertIsNone(r._foreground_search)

    def test_two_sided_chords_decline_other_routes(self):
        source = "sin(12*x)+y=sin(12*x)+2*y-0.123"
        early = self.renderer(source, 64, 64)
        early.request_refinement()
        self.assertIsNone(early._foreground_search)
        for expression in (
            "sin(x)+y=cos(y)+x",  # short deferred queue
            "sin(12*x)=cos(12*y)",
            "sin(12*x)+y=x+y",
            "sin(12*x)+y=abs(sin(12*x)+y)",
            "sin(12*x)+1/y=cos(12*y)+x",
            "sin(12*x)+atan2(y,x)=cos(12*y)+x",
            source + ";x>0",
            source + " or x=y",
        ):
            with self.subTest(expression=expression):
                r = self.renderer(expression, 64, 64)
                self.advance(r, 4096)
                r.request_refinement()
                self.assertIsNone(r._foreground_search)

    def test_deferred_union_points_respect_guards_on_an_odd_grid(self):
        w, h = 73, 67
        r = self.renderer(
            "sin(30*x+cos(y))>0.5;sqrt(y)>0 or sin(30*x+cos(y))<-0.5;atan2(y,x)<0",
            w, h,
        )
        before = self.advance(r, 4096)
        self.assertEqual(set(before.data), {2})
        leaves = list(r._preview_deferred)
        original = list(r._pending_regions)
        r.request_refinement()
        self.assertEqual(r._preview_deferred, [])
        self.advance(r, 0)
        self.assertEqual(r._foreground_steps, 0)
        for step in range(1, 65):
            data = self.advance(r, 1).data
            self.assertEqual(r._foreground_steps, step)
            self.assertLessEqual(data.count(1), step)
        self.assertEqual(list(r._pending_regions), original)
        self.assertNotIn(0, data)
        owners = set()
        for i, value in enumerate(data):
            if value != 1:
                continue
            row, col = divmod(i, w)
            owner, = [j for j, t in enumerate(leaves)
                      if t.x0 <= col < t.x1 and t.y0 <= row < t.y1]
            self.assertNotIn(owner, owners)
            owners.add(owner)
            x, y = -2 + (4*col + 2)/w, -2 + (4*row + 2)/h
            z = math.sin(30*x + math.cos(y))
            self.assertTrue((z > 0.5 and y > 0) or (z < -0.5 and y < 0))
        self.assertTrue(owners)

    def test_disjoint_inequalities_stop_after_misses_without_painting(self):
        r = self.renderer(
            "sin(30*x+cos(y))>0.5;sin(30*x+cos(y))<-0.5 or "
            "cos(30*y+sin(x))>0.5;cos(30*y+sin(x))<-0.5",
            73, 67,
        )
        self.advance(r, 4096)
        self.assertGreater(len(r._preview_deferred), 64)
        r.request_refinement()
        self.assertEqual(set(self.advance(r, 64).data), {2})
        self.assertEqual(r._foreground_steps, 64)
        self.assertIsNone(r._foreground_search)
        self.assertTrue(r._pending_regions)

    def test_union_points_require_finished_blank_preview_and_no_early_scan(self):
        source = "sin(30*x+cos(y))>0.5;y>0 or sin(30*x+cos(y))<-0.5;y<0"
        for f, budget, trace in (
            (source, 180, False),
            (source, 4096, True),
            ("sin(30*x+cos(y))>0.5 or y>0", 4096, False),
            ("sin(30*x)>0.5;y>0 or sin(30*x)<-0.5;y<0", 4096, False),
        ):
            with self.subTest(f=f, budget=budget, trace=trace):
                r = self.renderer(f, 73, 67, record_classification_boxes=trace)
                self.advance(r, budget)
                self.assertGreaterEqual(len(r._preview_deferred), 64)
                r.request_refinement()
                self.assertIsNone(r._foreground_search)
