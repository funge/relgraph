# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Original production-render controls; bounded regression plus circle oracle."""

import hashlib
import json
import math
import os
import unittest
from contextlib import nullcontext
from fractions import Fraction
from unittest.mock import patch
from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.proofs import core, residuals, sign_change
from relgraph_render._engine.rendering import relation_unions
from relgraph_render.renderer import ProgressiveRenderer
from relgraph_render.logic import Ternary
from relgraph_render.backend import PythonProgressiveSessionBackend
from relgraph_render.contract import (
    ProgressiveSessionAdvance,
    ProgressiveSessionRequest,
    progressive_session_snapshot_document,
)


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class PreviewCutTests(unittest.TestCase):
    def renderer(self, source="sin(100*x)+cos(100*y)<0", **overrides):
        options = dict(
            bounds=(-1., 1., -1., 1.),
            width=49, height=37,
            max_subdivision_depth=0,
            preview=True, region_lookahead=True,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        return ProgressiveRenderer(source, **(options | overrides))

    def advance(self, r, count=1):
        return r.refine_budget(
            max_regions=count, max_boxes=count, max_work_quanta=count,
            time_budget_seconds=10,
        )

    def test_repeat_only_completed_empty_levels_with_exact_ownership(self):
        r = self.renderer()
        # Root, its four children, then one grandchild. Depth two is
        # incomplete, even though the first grandchild was inconclusive.
        before = bytes(self.advance(r, 6).data)
        self.assertEqual(before, bytes([Ternary.UNDECIDED]) * (49 * 37))
        self.assertEqual(r._preview_cut_depth, 2)
        r.request_refinement()
        with patch.object(r, "_classify_box", wraps=r._classify_box) as classify:
            self.advance(r)
            self.assertEqual(classify.call_count, 1)  # rich root
            previous = r._region_subdivisions
            for i in range(1, 5):
                self.advance(r)
                self.assertEqual(r._region_subdivisions, previous + i)
                self.assertEqual(classify.call_count, 1)
                self.assertEqual(bytes(r.snapshot().data), before)
            owners = [*r._pending_regions, *r._next_regions]
            self.assertEqual(len(owners), 16)
            self.assertTrue(all(b.depth == 2 for b in owners))
            cells = [
                y * r.width + x
                for b in owners
                for y in range(b.y0, b.y1)
                for x in range(b.x0, b.x1)
            ]
            self.assertEqual(sorted(cells), list(range(49 * 37)))
            self.advance(r)
            self.assertEqual(classify.call_count, 2)  # first unconfirmed level

    def test_first_paint_or_early_handoff_limits_reuse(self):
        r = self.renderer("x+y<0")
        self.advance(r, 256)
        self.assertGreater(r._preview_classifications, 5)
        self.assertLess(r._pixel_counts[Ternary.UNDECIDED], r.width * r.height)
        self.assertEqual(r._preview_cut_depth, 1)
        # On y < 0, 1/y <= -1 so the preview settles a half immediately.
        pole = self.renderer("sin(100*x)<1/y", width=29, height=23)
        self.advance(pole, 128)
        self.assertEqual(pole._preview_cut_depth, 1)
        self.assertEqual(pole._pixel_counts[Ternary.ABSENT], 11 * 29)
        r = self.renderer()
        self.advance(r, 3)
        r.request_refinement()
        with patch.object(r, "_classify_box", wraps=r._classify_box) as classify:
            self.advance(r, 5)
            self.assertEqual(classify.call_count, 5)

    def test_distinct_schedulers_and_proof_families_stay_out(self):
        for source, options in (
            ("x+y>0", {"preview": False}),
            ("x+y>0", {"region_lookahead": False}),
            ("x+y>0", {"record_classification_boxes": True}),
            ("x+y>0", {"width": 513, "height": 512}),
            ("x+y=0", {}), ("x+y>=0", {}), ("x>0", {}),
            ("x>0;y>0", {}), ("x>0 or y>0", {}), ("gcd(x,y)>1", {}),
        ):
            with self.subTest(source=source, options=options):
                self.assertIsNone(self.renderer(source, **options)._preview_cut_depth)

    def test_guarded_angles_reuse_only_completed_coarse_cuts(self):
        equation = "sin(4*atan2(y,x))=cos(7*atan2(y,x))"
        guard = ";x*x+y*y>0"
        r = self.renderer(equation + guard)
        self.advance(r, 6)
        self.assertEqual(r._preview_cut_depth, 2)
        r.request_refinement()
        with patch.object(r, "_classify_box", wraps=r._classify_box) as classify:
            before = r._region_subdivisions
            self.advance(r, 5)
            self.assertEqual(classify.call_count, 1)
            self.assertEqual(r._region_subdivisions, before + 5)
            self.assertEqual(set(r.snapshot().data), {Ternary.UNDECIDED})
        for source in (
            equation,
            equation + guard * 8,
            equation + guard + " or y=0",
            "sin(4*atan2(y,x))=cos(7*atan2(x,y))" + guard,
        ):
            with self.subTest(source=source):
                self.assertIsNone(self.renderer(source)._preview_cut_depth)

    def test_guarded_angle_cut_preserves_partial_domain_and_uncertainty(self):
        # Every width spans over a period, and the sine roots are nonzero.
        # The first two columns fail sqrt's guard. Column 2 straddles it.
        source = "atan2(y,x)+sin(100*x)=atan2(y,x)+0.25;sqrt(x+0.8)>0"
        masks = []
        for trace in (False, True):
            r = self.renderer(source, width=29, height=23, record_classification_boxes=trace)
            self.advance(r, 128)
            self.assertEqual(r._preview_cut_depth, None if trace else 2)
            r.request_refinement()
            for _ in range(64):
                if r.complete:
                    break
                self.advance(r, 256)
            self.assertTrue(r.complete)
            masks.append(bytes(r.snapshot().data))
        self.assertEqual(masks[0], masks[1])
        self.assertIn(Ternary.PRESENT, masks[0])
        for i, value in enumerate(masks[0]):
            if i % 29 < 2:
                self.assertEqual(value, Ternary.ABSENT)
            elif i % 29 == 2:
                # On the defined part, -80 < 100*x <= -2300/29.
                # Sine decreases from 0.99 to 0.69, safely above 0.25.
                self.assertNotEqual(value, Ternary.PRESENT)
            else:
                self.assertNotEqual(value, Ternary.ABSENT)

    def test_partial_domains_and_branch_cuts_match_traced_rich_pass(self):
        for source in (
            "sin(100*x)<sqrt(cos(100*y))",
            "atan2(sin(100*y),cos(100*x))>0",
            "sin(100*x)<1/(10*y)",
        ):
            with self.subTest(source=source):
                masks = []
                for trace in (False, True):
                    r = self.renderer(
                        source, width=29, height=23, record_classification_boxes=trace,
                    )
                    self.advance(r, 128)
                    if not trace:
                        self.assertGreaterEqual(r._preview_cut_depth, 2)
                    for _ in range(40):
                        if r.complete:
                            break
                        self.advance(r, 128)
                    self.assertTrue(r.complete)
                    masks.append(bytes(r.snapshot().data))
                self.assertEqual(masks[0], masks[1])
                self.assertIn(Ternary.PRESENT, masks[0])


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class ResidualBoxCacheTests(unittest.TestCase):
    def relation(self, source):
        return parse_formula(source).constraints[0]

    def test_repeated_angle_requires_identical_operands_and_decimal_annotations(self):
        for source, expected in (
            ("atan2(y,x)+atan2(y,x)^2=1", True),
            ("atan2(y,x)=sin(atan2(y,x))", True),
            ("atan2(y,x)+atan2(x,y)^2=1", False),
            ("atan2(y,x+0.1)=sin(atan2(y,x+0.10000000000000001))", False),
            ("sin(x)+sin(x)=0", False),
        ):
            with self.subTest(source=source):
                self.assertIs(
                    self.relation(source).repeats_angular_expression, expected
                )

    def test_identical_residuals_and_less_work_without_reuse_across_boxes(self):
        original = residuals._relation_residual
        angle = _IntervalOps.atan2
        for source, bounds in (
            ("atan2(y,x)+atan2(y,x)^2=1", (1, 2, 0.25, 2)),
            ("atan2(y,x)+atan2(y,x)^2=1", (-2, -1, -0.25, 0.25)),
            ("atan2(y,x)+atan2(y,x)^2=1", (-1, 1, -1, 1)),
            ("(atan2(y,x)+atan2(y,x)^2)/y=1", (1, 2, -0.25, 0.25)),
        ):
            with self.subTest(source=source, bounds=bounds):
                relation = self.relation(source)
                counts = []
                outcomes = []
                for enabled in (False, True):
                    ops = _IntervalOps(os.environ["RELGRAPH_TEST_LIBRARY"])
                    x, y = ops.make(*bounds[:2]), ops.make(*bounds[2:])
                    calls = 0
                    caches = []
                    boxes = []

                    def counted(owner, y, x):
                        nonlocal calls
                        calls += 1
                        return angle(owner, y, x)

                    def observe(rel, x, y, owner, *, local_cache):
                        self.assertEqual(len(local_cache), 0)
                        caches.append(local_cache)
                        value = original(
                            rel,
                            x,
                            y,
                            owner,
                            local_cache=local_cache if enabled else None,
                        )
                        boxes.append(
                            (
                                bytes(x),
                                bytes(y),
                                bytes(value.interval),
                                value.defined.lo,
                                value.defined.hi,
                                value.continuous,
                            )
                        )
                        return value

                    with (
                        patch.object(_IntervalOps, "atan2", counted),
                        patch.object(residuals, "_relation_residual", observe),
                    ):
                        charts = sign_change._continuous_residual_chart_search(
                            relation, x, y, ops
                        )
                    self.assertEqual(len({id(c) for c in caches}), len(boxes))
                    counts.append(calls)
                    outcomes.append((boxes, charts.subdivisions, len(charts.charts)))
                self.assertEqual(*outcomes)
                self.assertLess(counts[1], counts[0])

    def test_chart_search_stops_at_decisive_signs_without_changing_proof_kind(self):
        ops = _IntervalOps(os.environ["RELGRAPH_TEST_LIBRARY"])
        relation = self.relation("x+y=0")
        axis = ops.make(-1, 1)
        (chart,) = sign_change._semantic_residual_charts(relation, axis, axis, ops)
        kind = sign_change._SignChangeProofKind
        edges = len(sign_change._geometry._edge_samples(axis, axis))
        inside = len(sign_change._geometry._interior_samples(axis)) ** 2
        for signs, expected in (
            ([0], kind.STANDARD_SAMPLE),
            ([-1, None, 1], kind.STANDARD_SAMPLE),
            ([1]*edges + [0, -1], kind.STANDARD_SAMPLE),
            ([None]*edges + [1, -1], kind.STANDARD_SAMPLE),
            ([1]*(edges + inside) + [-1], kind.SALIENT_SAMPLE),
            ([1]*edges + [0]*inside + [0, None], kind.NONE),
            ([None]*(edges + inside) + [1, -1], kind.SALIENT_SAMPLE),
        ):
            with (
                self.subTest(signs=signs),
                patch.object(sign_change, "_sample_residual_sign", side_effect=signs) as sample,
                patch.object(
                    sign_change, "_salient_residual_sample_points",
                    return_value=((0.1, 0.2), (0.2, 0.1)),
                ),
            ):
                actual = sign_change._chart_sign_change_proof_kind(relation, ops, chart)
                self.assertEqual(actual, expected)
                self.assertEqual(sample.call_count, len(signs))

    def test_gcd_sites_include_nested_calls_and_recheck_each_box(self):
        ops = _IntervalOps(os.environ["RELGRAPH_TEST_LIBRARY"])
        relation = self.relation("gcd(floor(x),2)+gcd(floor(x),3)=gcd(gcd(floor(y),4),5)")
        self.assertEqual(len(relation.gcd_arguments), 8)
        singleton = ops.make(0.1, 0.2)
        jump = ops.make(0.9, 1.1)
        check = sign_change._relation_has_noncontinuous_gcd
        with patch.object(sign_change, "_eval_expr", wraps=sign_change._eval_expr) as evaluate:
            self.assertFalse(check(relation, singleton, singleton, ops))
            caches = [call.kwargs["cache"] for call in evaluate.call_args_list]
            self.assertTrue(caches[0])
            self.assertTrue(all(c is caches[0] for c in caches))
            self.assertTrue(check(relation, singleton, jump, ops))
            self.assertIsNot(evaluate.call_args.kwargs["cache"], caches[0])
            self.assertTrue(check(relation, jump, singleton, ops))
            with ops.bind_eval_sets({}):
                check(relation, singleton, singleton, ops)
                self.assertIsNone(evaluate.call_args.kwargs["cache"])
        self.assertEqual(ops._point_eval_cache, {})

    def test_sign_change_requires_a_defined_connected_chart(self):
        relation = self.relation("atan2(y,x)+atan2(y,x)=0")
        ops = _IntervalOps(os.environ["RELGRAPH_TEST_LIBRARY"])
        for bounds, present in (
            ((1, 2, -1, 1), True),
            ((-2, -1, -1, 1), False),  # opposite signs across the cut
            ((0, 0, 0, 0), False),  # undefined
            ((-2, -1, 0, 0), False),  # angle pi, not zero
        ):
            with self.subTest(bounds=bounds):
                result = sign_change._continuous_residual_sign_change_search(
                    relation, ops.make(*bounds[:2]), ops.make(*bounds[2:]), ops
                )
                self.assertEqual(
                    result.proof != sign_change._SignChangeProofKind.NONE, present
                )

    def test_bindings_and_custom_evaluators_use_uncached_call(self):
        class CustomOps(_IntervalOps):
            pass

        repeated = self.relation("atan2(y,x)+atan2(y,x)^2=1")
        original = residuals._relation_residual
        for cls, rel, bound in (
            (_IntervalOps, repeated, True),
            (CustomOps, repeated, False),
            (_IntervalOps, self.relation("atan2(y,x)=0"), False),
        ):
            ops = cls(os.environ["RELGRAPH_TEST_LIBRARY"])
            x, y = ops.make(1, 2), ops.make(2, 3)
            search = sign_change._ContinuousResidualCharts(rel, x, y, ops)
            # The binding can change after iterator construction.
            with (
                ops.bind_eval_sets({}) if bound else nullcontext(),
                patch.object(
                    residuals, "_relation_residual", wraps=original
                ) as evaluate,
            ):
                next(search)
                evaluate.assert_called_once_with(rel, x, y, ops)


SOURCES = (
    "x*x+y*y = 1",
    "1/x = y",
    "x > 0",
    "x >= 0",
    "x/x = 1",
    "floor(x) = y",
    "sqrt(x) = y",
    "sin(x) = y",
)


def capture(library):
    records = []
    for source in SOURCES:
        session = PythonProgressiveSessionBackend(library).create(
            ProgressiveSessionRequest(
                source, width=16, height=16, max_subdivision_depth=3
            )
        )
        snapshots = [progressive_session_snapshot_document(session.snapshot())]
        for budget in (0, 1, 7, 31, 128, 512):
            snapshots.append(
                progressive_session_snapshot_document(
                    session.advance(ProgressiveSessionAdvance(budget))
                )
            )
        snapshots.append(progressive_session_snapshot_document(session.cancel()))
        snapshots.append(
            progressive_session_snapshot_document(
                session.advance(ProgressiveSessionAdvance(10))
            )
        )
        session.close()
        records.append(dict(source=source, snapshots=snapshots))
    return records


@unittest.skipUnless(
    os.environ.get("RELGRAPH_TEST_LIBRARY"), "explicit public kernel required"
)
class AxisCoverAdmissionTests(unittest.TestCase):
    def test_no_axis_in_first_eight_short_circuits_tree_scan(self):
        from unittest.mock import patch

        from relgraph_render._engine.formulas.model import parse_formula
        from relgraph_render._engine.proofs import core

        diagonal = parse_formula("x+y<1/3").constraints[0]
        nonlinear = parse_formula("sin(x)+y<1/3").constraints[0]
        axis_x = parse_formula("x<1/3").constraints[0]
        axis_y = parse_formula("y<1/3").constraints[0]
        with patch.object(core.ast, "iter_child_nodes", side_effect=AssertionError):
            self.assertFalse(core._bounded_axis_partition_constraints((nonlinear,)))
            self.assertFalse(
                core._bounded_axis_partition_constraints((diagonal,) * 8 + (axis_x,))
            )
        for axis in (axis_x, axis_y):
            self.assertTrue(
                core._bounded_axis_partition_constraints((diagonal,) * 7 + (axis,))
            )


@unittest.skipUnless(
    os.environ.get("RELGRAPH_TEST_LIBRARY"), "explicit public kernel required"
)
class ExplicitExtremumTests(unittest.TestCase):
    def render(self, source, bounds, width=1, height=1):
        renderer = ProgressiveRenderer(
            source,
            bounds=bounds,
            width=width,
            height=height,
            max_subdivision_depth=0,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        return renderer.refine().data

    def test_shared_edge_contacts_on_both_axes(self):
        # The closed cells on BOTH sides of ±1 contain the same extremum.
        # ±pi/2 lies strictly inside the input strip, never at a sample.
        for source, width, height in (("y=sin(x)", 32, 16), ("x=sin(y)", 16, 32)):
            with self.subTest(source=source):
                data = self.render(source, (-2, 2, -2, 2), width, height)
                for i, j in ((3, 3), (3, 4), (28, 11), (28, 12)):
                    col, row = (i, j) if width == 32 else (j, i)
                    self.assertEqual(data[row * width + col], Ternary.PRESENT)
                self.assertNotIn(Ternary.UNDECIDED, data)

    def test_decreasing_shifted_rational_and_multiple_periods(self):
        for source, bounds in (
            ("y=sin(-3*x)", (0.5, 0.6, -1.2, -1.0)),
            ("y=cos(2*x+1)", (1.0, 1.25, -1.2, -1.0)),
            ("x=cos(y-1/3)", (1.0, 1.2, 0.25, 0.5)),
            ("y=sin(3*x)", (-2.0, 2.0, 1.0, 1.25)),
        ):
            with self.subTest(source=source):
                self.assertEqual(self.render(source, bounds)[0], Ternary.PRESENT)

    def test_outer_overlap_and_excluded_extrema_are_not_witnesses(self):
        # The nearest binary64 to pi/2 lies just below it. Outward sine
        # rounding can still include 1 on the wrong side of the target.
        below = math.pi / 2
        above = math.nextafter(below, math.inf)
        for source, bounds in (
            ("y=sin(x)", (1.5, below, 1.0, 1.25)),
            ("y=sin(x)", (above, 1.75, 1.0, 1.25)),
            ("y=sin(x)", (1.5, 1.75, math.nextafter(1.0, math.inf), 1.25)),
            ("y=sin(x); x<1.55", (1.5, 1.75, 1.0, 1.25)),
            ("y=cos(floor(x)+0.5)", (-0.25, 0.25, 1.0, 1.25)),
            ("y=cos(x-1/3+0/(x-1/3))", (0.25, 0.5, 1.0, 1.25)),
        ):
            with self.subTest(source=source):
                self.assertNotEqual(self.render(source, bounds)[0], Ternary.PRESENT)

    def test_partial_phase_uses_only_a_total_connected_piece(self):
        # The upper half of [0, 1/n] covers phases [n, 2n].
        # It attains both peaks and all intervening values. The pole
        # invalidates any IVT argument on the whole closed strip.
        for source in ("y=sin(1/x)", "x=cos(1/y)"):
            for n in (32, 1024):
                with self.subTest(source=source, n=n):
                    d, v = (0, 1 / n), (-1.25, 1.25)
                    row = source.startswith("x=")
                    bounds = v + d if row else d + v
                    width, height = (20, 1) if row else (1, 20)
                    data = self.render(source, bounds, width, height)
                    self.assertEqual(
                        list(data),
                        [Ternary.ABSENT] + [Ternary.PRESENT] * 18 + [Ternary.ABSENT],
                    )

    def test_phase_crossing_requires_totality_and_continuity(self):
        # Endpoint signs straddle zero on one half, but zero is never
        # reached. Even a forced outer range of [-1, 1] cannot prove a peak.
        from relgraph_render._engine.proofs.periodic_extrema import (
            _attained_strip_extrema,
        )

        for source, lo, hi in (
            ("y=cos(floor(x)+0.5)", -0.25, 0.75),
            ("y=cos(x-1/3+0/(x-1/3))", 0.25, 0.5),
            ("y=cos(atan(1/x))", -0.25, 0.75),
            ("y=cos(atan(tan(x)))", 1.5, 1.75),
            ("y=sin(x*x)", 1.25, 1.2533),
        ):
            with self.subTest(source=source):
                r = ProgressiveRenderer(
                    source, width=1, height=1,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                self.assertIsNotNone(r._explicit_expression)
                self.assertEqual(
                    _attained_strip_extrema(
                        r._explicit_expression, "x", r.ops.make(lo, hi),
                        (r.ops.make(-1, 1),), r.ops,
                    ),
                    (),
                )
                self.assertNotEqual(
                    self.render(source, (lo, hi, 1.0, 1.25))[0], Ternary.PRESENT
                )

    def test_only_the_inward_strip_can_certify_the_contact(self):
        from relgraph_render._engine.rendering.explicit_columns import (
            _explicit_column_enclosures,
            _explicit_column_state,
        )

        renderer = ProgressiveRenderer(
            "y=sin(x)", width=1, height=1,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        ops = renderer.ops
        outer = ops.make(1.5, 1.625)
        output = ops.make(1.0, 1.25)
        for inward, expected in (
            (outer, Ternary.PRESENT),
            (ops.make(1.5, math.pi / 2), Ternary.UNDECIDED),
            (ops.empty(), Ternary.UNDECIDED),
        ):
            column = _explicit_column_enclosures(
                renderer._explicit_expression, outer, inward, ops
            )
            self.assertEqual(
                _explicit_column_state(column, output, output, ops), expected
            )


@unittest.skipUnless(
    os.environ.get("RELGRAPH_TEST_LIBRARY"), "explicit public kernel required"
)
class ExplicitEqualityOrderTests(unittest.TestCase):
    def renderer(self, source, **kwargs):
        return ProgressiveRenderer(
            source,
            bounds=(-2, 2, -2, 2),
            width=17,
            height=13,
            max_subdivision_depth=1,
            preview=True,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
            **kwargs,
        )

    def test_exact_axis_strips_cover_whole_rows_and_columns(self):
        from dataclasses import replace

        for axis in ("x", "y"):
            along = (-8 / 3, 8 / 3)
            other = (-2, 2)
            width, height = (256, 192) if axis == "x" else (192, 256)
            r = ProgressiveRenderer(
                f"sin(({axis}^3-{axis})/8)=0",
                bounds=along + other if axis == "x" else other + along,
                width=width,
                height=height,
                preview=True,
                record_classification_boxes=True,
                library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
            )
            for _ in range(128):
                if r.complete:
                    break
                r.refine_budget(max_regions=128, max_work_quanta=128, time_budget_seconds=1)
            expected = bytes(
                int((x if axis == "x" else y) in (79, 127, 128, 176))
                for y in range(height) for x in range(width)
            )
            self.assertEqual(r.snapshot().data, expected)
            cleared = set()
            for rec in r.recorded_classification_boxes():
                if rec.source != "exact_axis_strip":
                    continue
                self.assertEqual(rec.proof_path, "exact_axis_strip_absent")
                self.assertEqual(r.classify_recorded_box(rec), Ternary.ABSENT)
                if axis == "x":
                    self.assertEqual((rec.screen_y0, rec.screen_y1), (0, height))
                    cleared.add(rec.screen_x0)
                else:
                    self.assertEqual((rec.screen_x0, rec.screen_x1), (0, width))
                    cleared.add(height - rec.screen_y1)
                self.assertEqual(rec.cleared_pixels, 192)
                for forged in (
                    replace(rec, source="exact_pixel"),
                    replace(rec, proof_path="exact_pixel_absent"),
                    replace(rec, screen_x0=-1),
                    replace(rec, screen_x1=rec.screen_x0 + 2),
                    replace(rec, screen_y0=0.5),
                    replace(rec, allow_existence_proof=True),
                    replace(rec, x_lo=rec.x_hi),
                ):
                    self.assertEqual(r.classify_recorded_box(forged), Ternary.UNDECIDED)
            self.assertTrue({80, 175} <= cleared)

    def test_exact_strip_keeps_original_owner_on_interrupt_and_replay(self):
        from relgraph_render._engine.proofs import exact_pixel
        from relgraph_render.traversal import _Region

        r = ProgressiveRenderer(
            "y=1 or y=-1",
            bounds=(-2, 2, -8 / 3, 8 / 3),
            width=192,
            height=256,
            preview=True,
            record_classification_boxes=True,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        # Shift the queue representative away from the left edge. The exact
        # proof must cover this entire partial row, including the last column.
        strip = _Region(12, 163, 175, 176)
        r._paint(_Region(12, 13, 175, 176), Ternary.ABSENT)
        self.assertTrue(r._activate_pixel_job(12, 175, owner=strip))
        index = 175 * r.width + 13
        before = r.snapshot().data

        def step():
            self.assertEqual(r._active_pixels.popleft(), index)
            return r._process_pixel_job(
                index, max_boxes=1, job_position=0, active_queue_length=1
            )

        with patch.object(exact_pixel, "_constraint_check", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                step()
        self.assertEqual(r.snapshot().data, before)
        self.assertNotIn(index, r._exact_pixel_attempted)
        self.assertEqual(r._pixel_job_regions[index], strip)
        self.assertEqual(step(), 1)
        self.assertNotIn(index, r._pixel_jobs)
        self.assertNotIn(index, r._pixel_job_regions)
        expected = bytearray(before)
        expected[index:index + 150] = bytes(150)
        self.assertEqual(r.snapshot().data, expected)
        rec = r.recorded_classification_boxes()[-1]
        self.assertEqual((rec.screen_x0, rec.screen_x1, rec.cleared_pixels), (12, 163, 150))
        self.assertEqual(r.classify_recorded_box(rec), Ternary.ABSENT)
        # A live alternative has a witness at the far end of the original
        # rectangle, outside the representative pixel and its transect.
        r.formula = parse_formula("y=1 or x=1")
        self.assertEqual(r.classify_recorded_box(rec), Ternary.UNDECIDED)

    def test_exact_strip_declines_shared_contacts_partial_domains_and_wrong_axes(self):
        from relgraph_render.traversal import _Region

        for formula, strip in (
            ("sin((y^3-y)/8)=0", _Region(1, 16, 95, 96)),
            ("sin((y^3-y)/8)=0", _Region(1, 16, 96, 97)),
            ("sin((y^3-y)/8)=0", _Region(1, 16, 94, 96)),
            ("sin(1/y)=0", _Region(1, 16, 64, 65)),
            ("y=1 or x=0", _Region(1, 16, 42, 43)),
            ("y=1", _Region(0, 1, 12, 14)),
        ):
            r = ProgressiveRenderer(
                formula, bounds=(-2, 2, -2, 2), width=17, height=128,
                library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
            )
            x, y = r._region_intervals(strip)
            wx, wy = r._region_witness_intervals(strip)
            self.assertFalse(r._try_exact_pixel_absence(strip, x, y, wx, wy))

    def test_periodic_exact_edge_is_absence_only_on_the_original_pixel(self):
        from dataclasses import replace

        bounds = (-2.0, 2.0, -8 / 3, 8 / 3)
        r = ProgressiveRenderer(
            "cos(1/y)=x;0=sin((y^3-y)/8)",
            bounds=bounds,
            width=192,
            height=256,
            preview=True,
            record_classification_boxes=True,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        self.assertEqual(1 - Fraction(bounds[3]) * 48 / 128, Fraction(1, 2**54))
        for _ in range(128):
            if r.complete:
                break
            r.refine_budget(max_regions=128, max_work_quanta=128, time_budget_seconds=1)
        data = r.snapshot().data
        self.assertEqual(data.count(Ternary.UNDECIDED), 0)
        self.assertEqual(
            {divmod(i, 192) for i, v in enumerate(data) if v == Ternary.PRESENT},
            {(79, 121), (176, 121)},
        )
        records = [
            rec for rec in r.recorded_classification_boxes()
            if rec.proof_path == "exact_pixel_absent"
        ]
        self.assertEqual(
            {(rec.screen_x0, 256 - rec.screen_y1) for rec in records},
            {(121, 80), (121, 175)},
        )
        for rec in records:
            self.assertEqual(r.classify_recorded_box(rec), Ternary.ABSENT)
            for forged in (
                replace(rec, screen_x0=0, screen_x1=1),
                replace(rec, allow_existence_proof=True),
                replace(rec, y_lo=rec.y_hi),
            ):
                self.assertEqual(r.classify_recorded_box(forged), Ternary.UNDECIDED)
        r.formula = parse_formula("y=0 or x=cos(1/y)")
        self.assertEqual(r.classify_recorded_box(records[0]), Ternary.UNDECIDED)

    def test_interrupted_periodic_edge_proof_retries_the_same_owner(self):
        from relgraph_render._engine.proofs import exact_pixel

        r = ProgressiveRenderer(
            "cos(1/y)=x;0=sin((y^3-y)/8)",
            bounds=(-2, 2, -8 / 3, 8 / 3),
            width=192,
            height=256,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        index = 80 * r.width + 121
        self.assertTrue(r._activate_pixel_job(121, 80))

        def step():
            self.assertEqual(r._active_pixels.popleft(), index)
            r._process_pixel_job(index, max_boxes=1, job_position=0, active_queue_length=1)

        with patch.object(exact_pixel, "_range_product", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                step()
        self.assertEqual(r.snapshot().data[index], Ternary.UNDECIDED)
        self.assertNotIn(index, r._exact_pixel_attempted)
        step()
        self.assertEqual(r.snapshot().data[index], Ternary.ABSENT)

    def test_periodic_zero_requires_a_strict_gap_on_both_axes(self):
        from relgraph_render._engine.proofs.exact_pixel import _exact_pixel_absent

        ops = self.renderer("y=x").ops
        gap = Fraction(1, 2**54)
        for axis in ("x", "y"):
            for sign in (-1, 1):
                for delta in (-gap, 0, gap):
                    edge = sorted((sign * Fraction(7, 8), sign * (1 + delta)))
                    other = (Fraction(-1), Fraction(1))
                    box = (*edge, *other) if axis == "x" else (*other, *edge)
                    t = axis
                    for text in (
                        f"sin(({t}^3-{t})/8)=0",
                        f"0=tan({t}*({t}-1)*({t}+1))",
                        f"sin({t}^8-{t}^6)=0",
                    ):
                        with self.subTest(source=text, box=box):
                            self.assertEqual(
                                _exact_pixel_absent(parse_formula(text), box, ops),
                                delta < 0,
                            )

    def test_periodic_exact_edge_preserves_domain_periods_and_alternatives(self):
        from relgraph_render._engine.proofs.exact_pixel import _exact_pixel_absent

        ops = self.renderer("y=x").ops
        box = tuple(map(Fraction, (1, 2, -1, 1)))
        for source, expected in (
            ("sin(x)=0", True),
            ("tan(x)=0", True),  # A pole is not a zero.
            ("cos(x)=0", False),
            ("sin(2*x)=0", False),
            ("0=tan(-2*x)", False),
            ("sin(x)>=0", False),
            ("sin(x)=1e-400", False),
            ("sin(x+0/x)=0", False),
            ("sin(x+y)=0", False),
            ("sin(x)=0 or y=0", False),
            ("sin(x)=0 or y=2", True),
            ("sin(x^8*x/512)=0", False),
            ("sin((x-1)+1e-400)=0", True),
            ("sin((x-1)-1e-400)=0", False),
            ("sin(1/x)=0", False),
            ("sin(2*x-2)=0", False),
        ):
            with self.subTest(source=source):
                self.assertEqual(
                    _exact_pixel_absent(parse_formula(source), box, ops), expected
                )

    def test_periodic_exact_edge_rechecks_the_call_after_cooperation(self):
        from relgraph_render._engine.proofs.exact_pixel import _exact_pixel_absent

        ops = self.renderer("y=x").ops
        box = tuple(map(Fraction, (1, 2, -1, 1)))
        formula = parse_formula("sin(x)=0")
        calls = 0

        def count():
            nonlocal calls
            calls += 1

        ops._cooperative_control = count
        self.assertTrue(_exact_pixel_absent(formula, box, ops))
        remaining = calls

        def mutate():
            nonlocal remaining
            remaining -= 1
            if not remaining:
                formula.constraints[0].left.func.id = "cos"

        ops._cooperative_control = mutate
        self.assertFalse(_exact_pixel_absent(formula, box, ops))
        self.assertEqual(remaining, 0)

    def test_original_expression_and_unchanged_coordinate_tie(self):
        for source, column, side in (
            ("sin(x)+0.1=y", True, "left"),
            ("1/y==x", False, "left"),
            ("y=x", True, "right"),
            ("x=y", False, "right"),
        ):
            with self.subTest(source=source):
                r = self.renderer(source)
                relation = r.formula.alternatives[0][0]
                self.assertIs(
                    r._explicit_expression if column else r._explicit_row_expression,
                    getattr(relation, side),
                )
                self.assertIsNone(
                    r._explicit_row_expression if column else r._explicit_expression
                )

    def test_no_new_operators_dependencies_or_domain_modes(self):
        for source in (
            "1=y",
            "x^2<y",
            "x^2!=y",
            "x*y=y",
            "x=y+x",
            "sin(x)=y*y",
            "atan2(x,-1)=y",
            "x^x=y",
            "mod(y,1)=x",
        ):
            with self.subTest(source=source):
                r = self.renderer(source)
                self.assertIsNone(r._explicit_expression)
                self.assertIsNone(r._explicit_row_expression)
        r = self.renderer("sin(x)/x=y", undefined_point_mode="removable_limits")
        self.assertIsNone(r._explicit_expression)

    def test_floor_contacts_on_closed_edges_without_bridging_a_jump(self):
        r = ProgressiveRenderer(
            "floor(y)=x",
            bounds=(-2, 2, -2, 2),
            width=17,
            height=16,
            max_subdivision_depth=1,
            preview=True,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        for _ in range(512):
            if r.complete:
                break
            r.refine_budget(max_work_quanta=79, time_budget_seconds=1)
        self.assertTrue(r.complete)
        data = r.snapshot().data
        # Each row reaches a new integer only at its upper endpoint.
        # Intermediate x values across the jump are never attained.
        for row, column in ((3, 4), (11, 12)):
            self.assertEqual(data[row * 17 + column], Ternary.PRESENT)
            self.assertEqual(data[row * 17 + column - 2], Ternary.ABSENT)

    def test_no_new_pixel_sweep_for_guards_or_mixed_branches(self):
        for source, axis in (("x>0;1/x=y", "x"), ("y>=0;sqrt(y)==x", "y")):
            r = self.renderer(source)
            self.assertIsNone(r._guarded_explicit_plan)
            guard, anchor = r.formula.alternatives[0]
            self.assertEqual(r._guarded_pixel_plan.input_axis, axis)
            self.assertIs(r._guarded_pixel_plan.expression, anchor.left)
            self.assertIs(r._guarded_pixel_plan.guards[0], guard)
        r = self.renderer("x^2=y;y=sin(x)")
        self.assertIsNone(r._guarded_pixel_plan)
        guard, anchor = r.formula.alternatives[0]
        self.assertIs(r._guarded_explicit_plan.expression, anchor.right)
        self.assertEqual(r._guarded_explicit_plan.guards, (guard,))
        for source in ("x^2=y or x*y=1", "x^2=y or sin(y)=x"):
            self.assertIsNone(self.renderer(source)._relation_union_plan)
        r = self.renderer("y=x^2 or sin(y)=x")
        plan = r._relation_union_plan
        self.assertIsNone(plan.input_axis)
        self.assertIs(
            plan.alternatives[0].expression, r.formula.alternatives[0][0].right
        )
        self.assertIsNone(plan.alternatives[1])

    def test_reversed_guard_admission_stays_local_and_unambiguous(self):
        for source in (
            "x^2=y;x^3=y",
            "y=x;y=sin(x);x^2=y",
            "sin(x)<y;x>=0",
            "atan2(x,-1)=y;x>0",
            "x*y=y;x>0",
            "x^2=y;x>0 or x^3=y;x<0",
        ):
            with self.subTest(source=source):
                r = self.renderer(source)
                self.assertIsNone(r._guarded_pixel_plan)
                self.assertIsNone(r._relation_union_plan)
        source = "sin(x)+0.1=y;x>=0"
        extended = self.renderer(source, undefined_point_mode="removable_limits")
        self.assertIsNone(extended._guarded_pixel_plan)
        full = ProgressiveRenderer(
            source, width=16, height=16, library_path=os.environ["RELGRAPH_TEST_LIBRARY"]
        )
        self.assertIsNone(full._guarded_pixel_plan)

    def test_singleton_proof_before_polygon_retries_and_replays(self):
        from relgraph_render import renderer as driver

        for source, bounds, expected in (
            ("sin(1/x)=y;x>0", (0, 1 / 32, 1, 1.125), Ternary.PRESENT),
            ("cos(1/y)=x;y>0", (1, 1.125, 0, 1 / 32), Ternary.PRESENT),
            ("x*x=y;x>0", (0, 1 / 32, -1 / 32, 0), Ternary.ABSENT),
        ):
            with self.subTest(source=source):
                r = ProgressiveRenderer(
                    source,
                    bounds=bounds,
                    width=1,
                    height=1,
                    preview=True,
                    record_classification_boxes=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                r.request_refinement()
                (owner,) = r._pending_regions
                with patch.object(
                    driver, "_guarded_explicit_enclosures", side_effect=RuntimeError
                ):
                    with self.assertRaises(RuntimeError):
                        r._interactive_region_quantum()
                self.assertEqual(list(r._pending_regions), [owner])
                self.assertIsNone(r._inflight_region)
                self.assertEqual(r.snapshot().data[0], Ternary.UNDECIDED)
                with patch.object(
                    r, "_try_linear_polygon_region", side_effect=AssertionError
                ):
                    r._interactive_region_quantum()
                self.assertEqual(r.snapshot().data[0], expected)
                self.assertFalse(r._pending_regions)
                self.assertFalse(r._pixel_jobs)
                record = r.recorded_classification_boxes()[-1]
                self.assertEqual(record.source, "cheap_pixel")
                self.assertEqual(
                    record.proof_path, f"guarded_explicit_{expected.name.lower()}"
                )
                self.assertEqual(record.cleared_pixels, int(expected == Ternary.ABSENT))
                self.assertEqual(r.classify_recorded_box(record), expected)

    def test_guard_forced_pole_clears_preview_and_retries_interrupted_proof(self):
        from relgraph_render._engine.rendering import guarded_explicit

        for source in (
            "sin(1/x)=y;x=0",
            "sin(1/x)=y;x*x=0",
            "sin(1/x)=y;sin(x)=0",
            "sin(1/x)=y;sin(x)<=0;sin(x)>=0",
            "sin(1/x)=y;sin(x)>=0;sin(x)<=0",
            "sin(1/(x^3-x))=y;sin((x^3-x)/4)=0",
            "sin(1/x)=y;sin((x^3+x)/4)=0",
            "x=cos(1/(y^3-y));tan(y*(y-1)*(y+1)/4)=0",
            "sin(1/x)=y;sin(x*x*x/4)=0",
            "sin(1/x)=y;sin(x^4/8)=0",
            "sin(1/(x*x-1))=y;sin((x^4-1)/8)=0",
            "sin(1/(x-1))=y;sin(0.1*(x-1)^3)=0",
            "sin(1/x)=y;sin(x*x/2)=0",
            "sin(1/(x*x-1))=y;sin(x*x-1)=0",
            "sin(1/(x-1))=y;sin(0.1*x*x-0.2*x+0.1)=0",
            "sin(1/x)=y;tan(x)=0",
            "cos(1/y)=x;0=sin(y)",
            "sin(1/x)=y;x^4=0",
            "sin(1/x)=y;abs(x)=0",
            "cos(1/y)=x;0>=abs(y^3)",
            "sin(1/(x*x-1))=y;abs(x*x-1)=0",
            "cos(1/(y-0.5))=x;4*y*y-4*y<=-1",
            "sin(1/(x*x-1))=y;x*x=1",
            "sin(1/(x-1))=y;x*x=1;x>=0",
            "sin(1/(x*x-1))=y;x*x>=1;x*x<=1",
            "y=sin(1/x);x<=0;x>=0",
            "cos(1/(y-0.5))=x;-2*y=-1",
        ):
            with self.subTest(source=source):
                r = ProgressiveRenderer(
                    source,
                    bounds=(-2, 2, -2, 2),
                    width=16,
                    height=8,
                    preview=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                owner = r._preview_pending[0]
                with patch.object(
                    guarded_explicit, "_eval_expr_set", side_effect=InterruptedError
                ):
                    with self.assertRaises(InterruptedError):
                        r._refine_preview(1, 1)
                self.assertIs(r._preview_pending[0], owner)
                self.assertEqual(r.snapshot().data, bytes([Ternary.UNDECIDED]) * 128)
                r._refine_preview(1, 1)
                self.assertEqual(r.snapshot().data, bytes([Ternary.ABSENT]) * 128)

    def test_guard_forced_pole_replays_on_original_outer_pixel(self):
        for source, domain, row in (
            ("sin(1/x)=y;x=0", (0, 1 / 32), False),
            ("sin(1/x)=y;x*x=0", (0, 1 / 32), False),
            ("sin(1/x)=y;sin(x)<=0", (0, 1 / 32), False),
            ("x=cos(1/y);0<=tan(y)", (-1 / 32, 0), True),
            ("sin(1/x)=y;sin((x^3-x)/4)=0", (0, 1 / 32), False),
            ("x=cos(1/y);tan(y^2*(y+1))=0", (-1 / 32, 0), True),
            ("sin(1/x)=y;sin(x^3)=0", (0, 1 / 32), False),
            ("x=cos(1/y);tan(y^8)=0", (-1 / 32, 0), True),
            ("sin(1/x)=y;sin(x*x/2)=0", (0, 1 / 32), False),
            ("sin(1/x)=y;sin(x)=0", (0, 1 / 32), False),
            ("sin(1/x)=y;x^4=0", (0, 1 / 32), False),
            ("x=cos(1/y);abs(y)=0", (0, 1 / 32), True),
            ("sin(1/(x-1))=y;x*x<=1", (1, 1 + 1 / 32), False),
            ("x=cos(1/y);-y*y+2*y<=0", (0, 1 / 32), True),
            ("sin(1/x)=y;x>=0", (-1 / 32, 0), False),
            ("sin(1/x)=y;-2*x>=0", (0, 1 / 32), False),
            ("x=cos(1/y);0<=y", (-1 / 32, 0), True),
        ):
            with self.subTest(source=source):
                output = (1, 1.125)
                r = ProgressiveRenderer(
                    source,
                    bounds=output + domain if row else domain + output,
                    width=1,
                    height=1,
                    preview=True,
                    record_classification_boxes=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                r.request_refinement()
                r._interactive_region_quantum()
                self.assertEqual(r.snapshot().data[0], Ternary.ABSENT)
                record = r.recorded_classification_boxes()[-1]
                self.assertEqual(record.proof_path, "guarded_explicit_absent")
                self.assertEqual(r.classify_recorded_box(record), Ternary.ABSENT)

    def test_guard_exclusion_requires_a_proven_undefined_singleton(self):
        from relgraph_render._engine.rendering.guarded_explicit import (
            _guarded_input_undefined,
        )

        for source, hi in (
            ("sqrt(x)=y;x=0", 0),
            ("sin(1/x)=y;x=1", 1),
            ("sin(1/x)=y;x>=0", math.nextafter(0, math.inf)),
            ("sin(1/x)=y;x+y>=0", 0),
            ("sin(1/x)=y;x/x=0", 0),
            ("sin(1/x)=y;10*x=1", 1),
            ("sin(1/x)=y;x>0", 0),
            ("sin(1/x)=y;x=0 or y=x", 0),
        ):
            with self.subTest(source=source):
                r = ProgressiveRenderer(
                    source,
                    bounds=(-1, 1, -1, 1),
                    width=1,
                    height=1,
                    preview=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                plan = r._guarded_pixel_plan or r._guarded_explicit_plan
                if " or " in source:
                    self.assertIsNone(plan)
                    continue
                self.assertIsNotNone(plan)
                if source.endswith("10*x=1"):
                    self.assertIsNone(plan.input_limits)
                self.assertFalse(
                    _guarded_input_undefined(
                        plan, r.ops.make(-1, hi), r.ops.make(-1, 1), r.ops
                    )
                )

    def test_quadratic_guard_cover_preserves_both_sides_and_defined_contacts(self):
        from relgraph_render._engine.rendering.guarded_explicit import (
            _guarded_input_undefined,
        )

        # Every row retains a possible defined input, even if one endpoint
        # or one of the two roots is a pole. Contact alone is insufficient.
        for source, lo, hi in (
            ("sin(1/(x+1))=y;x*x=1", -2, 2),
            ("sin(1/(x-1))=y;x*x=1", -2, 2),
            ("sin(1/(x-1))=y;x*x>=1", -2, 1),
            ("sin(1/(x+1))=y;1<=x*x", -1, 2),
            ("sin(1/(x-1))=y;x*x<=1", math.nextafter(1, 0), 2),
            ("sin(1/x)=y;-x*x<=0", -1, 1),
            ("sqrt(x)=y;x*x=0", -1, 1),
            ("sqrt(x)=y;abs(x)=0", -1, 1),
            ("sin(1/(x+1))=y;(x*x-1)^4=0", -2, 2),
            ("sin(1/x)=y;x^3<=0", -1, 1),
            ("sin(1/x)=y;x*x<=0.0000000000000001", -1, 1),
        ):
            with self.subTest(source=source):
                r = ProgressiveRenderer(
                    source,
                    bounds=(-2, 2, -2, 2),
                    width=1,
                    height=1,
                    preview=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                self.assertFalse(
                    _guarded_input_undefined(
                        r._guarded_pixel_plan, r.ops.make(lo, hi), r.ops.make(-2, 2), r.ops
                    )
                )

    def test_quadratic_cover_matches_exact_guard_on_both_sides_of_each_root(self):
        from relgraph_render._engine.rendering.guarded_explicit import _guard_cover

        for sign in (-1, 1):
            for operator in ("=", "<=", ">="):
                guard = f"{sign}*(4*x-1)*(2*x+1){operator}0"
                cover = _guard_cover(parse_formula(guard).constraints[0], "x")
                self.assertIsNotNone(cover)
                for root in (-0.5, 0.25):
                    for point in (
                        math.nextafter(root, -math.inf),
                        root,
                        math.nextafter(root, math.inf),
                    ):
                        x = Fraction(point)
                        value = sign * (4 * x - 1) * (2 * x + 1)
                        expected = {"=": value == 0, "<=": value <= 0, ">=": value >= 0}
                        self.assertEqual(
                            any(lo <= point <= hi for lo, hi in cover),
                            expected[operator],
                            (guard, point),
                        )

    def test_quadratic_guard_requires_exact_closed_univariate_roots(self):
        from relgraph_render._engine.rendering.guarded_explicit import _guard_cover

        for guard in (
            "x*x=2",  # irrational
            "x*(3*x-1)=0",  # only one representable root
            "x*x+1=0",
            "x*y=0",
            "x*x/y=0",
            "x*x<1",
            "x*x!=1",
            "x^4=1",
        ):
            with self.subTest(guard=guard):
                self.assertIsNone(_guard_cover(parse_formula(guard).constraints[0], "x"))

    def test_zero_guard_compositions_keep_the_original_domain_and_sign(self):
        from relgraph_render._engine.rendering.guarded_explicit import _guard_cover

        zero = ((0.0, 0.0),)
        for source, expected in (
            ("abs(x)=0", zero),
            ("x^4=0", zero),
            ("0>=abs(x^3)^2", zero),
            ("sqrt(x)<=0", zero),
            ("-abs(2*x-1)>=0", ((0.5, 0.5),)),
            ("0<=-(x+1)^6", ((-1.0, -1.0),)),
            ("(x*x-1)^4=0", ((-1.0, -1.0), (1.0, 1.0))),
            ("cbrt(-(x-1))>=0", ((-math.inf, 1.0),)),
            ("0<=(x*x-1)^3", ((-math.inf, -1.0), (1.0, math.inf))),
            ("(x*x-1)^3<=0", ((-1.0, 1.0),)),
            ("abs(x)>=0", None),
            ("0<=x^4", None),
            ("sqrt(x)>=0", None),
            ("x^0=0", None),
            ("abs(x)=1e-400", None),  # rounds to binary64 zero
            ("abs(x+0.1)=0", None),  # nonrepresentable root
            ("abs(1/x)=0", None),
            ("abs(x+y)=0", None),
            ("sin(x)=0", None),
        ):
            with self.subTest(source=source):
                guard = parse_formula(source).constraints[0]
                self.assertEqual(_guard_cover(guard, "x"), expected)

    def test_periodic_guard_witness_and_replay_keep_the_exact_root(self):
        for source, bounds in (
            ("sin(1/x)=y;sin((x^3-x)/4)=0", (1, 2, 0.8, 0.9)),
            ("sin(1/x)=y;sin((x^3-2*x)/4)=0", (-1.5, -1.4, -0.7, -0.6)),
            ("x=cos(1/y);0=tan(y^2*(3*y-1))", (-1, -0.9, 0.3, 0.4)),
            ("sin(1/x)=y;sin(x*(x-1)^2/8)=0", (0.9, 1.1, 0.8, 0.9)),
            ("sin(1/x)=y;sin(x*((x-1)^3+8)/16)=0", (-1.1, -0.9, -0.9, -0.8)),
            ("sin(1/x)=y;sin(x^3)=0", (-1.5, -1.4, -0.7, -0.6)),
            ("sin(1/x)=y;cos(-x^4/2+1)=0", (-1.6, -1.5, -0.7, -0.6)),
            ("sin(1/x)=y;tan(x^5/8)=0", (-2, -1.8, -0.55, -0.45)),
            ("x=cos(1/y);sin(y^7/32)=0", (0.8, 0.9, -2, -1.8)),
            ("sin(1/(x-1))=y;sin((x^4-1)/8)=0", (-2, 2, -1, 1)),
            ("sin(1/x)=y;sin(x*x)=0", (1.7, 1.8, 0.5, 0.6)),
            ("sin(1/x)=y;cos(-x^2)=0", (-1.3, -1.2, -0.8, -0.7)),
            ("x=cos(1/y);tan(y*y)=0", (0.8, 0.9, -1.8, -1.7)),
            ("sin(1/(x-1))=y;sin(x*x-1)=0", (-2, 2, -1, 1)),
            ("sin(1/x)=y;sin(x)=0", (3, 3.25, 0.30, 0.32)),
            ("sin(1/x)=y;0=cos(x)", (1.5, 1.6, 0.58, 0.61)),
            ("x=cos(1/y);tan(y)=0", (0.94, 0.96, -3.25, -3)),
            ("sin(1/x)=y;sin(x/3)=0", (9.4, 9.5, 0.10, 0.11)),
            ("sin(1/x)=y;abs(sin(-x))<=0;x>0", (3, 3.25, 0.30, 0.32)),
        ):
            with self.subTest(source=source):
                r = ProgressiveRenderer(
                    source,
                    bounds=bounds,
                    width=1,
                    height=1,
                    preview=True,
                    record_classification_boxes=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                r._refine_preview(1, 1)
                self.assertEqual(r.snapshot().data[0], Ternary.UNDECIDED)
                r.request_refinement()
                r._interactive_region_quantum()
                self.assertEqual(r.snapshot().data[0], Ternary.PRESENT)
                record = r.recorded_classification_boxes()[-1]
                self.assertEqual(record.proof_path, "guarded_explicit_present")
                self.assertEqual(r.classify_recorded_box(record), Ternary.PRESENT)

    def test_periodic_guard_never_rounds_a_root_into_a_witness(self):
        from relgraph_render._engine.rendering.guarded_explicit import (
            _guarded_restriction_state,
        )

        for guard, domain, inward, expected in (
            ("sin(x)=0", (-4, 4), (-4, 4), Ternary.UNDECIDED),
            ("sin(x)=0", (3, 4), (3, math.pi), Ternary.UNDECIDED),
            (
                "sin(x)=0",
                (3, 4),
                (math.nextafter(math.pi, math.inf), 4),
                Ternary.UNDECIDED,
            ),
            ("sin(x)=0", (3, 4), (3, 4), Ternary.PRESENT),
            ("sin(x)=0;y<0", (3, 4), (3, 4), Ternary.UNDECIDED),
            ("sin(x)=0;1/(x-x)>0", (3, 4), (3, 4), Ternary.UNDECIDED),
            ("tan(x)=0", (1.5, 1.6), (1.5, 1.6), Ternary.ABSENT),
            ("sin(x)=0", (1e18, 1e19), (1e18, 1e19), Ternary.UNDECIDED),
            ("sin(x)>=0", (-1, 1), (-1, 1), Ternary.UNDECIDED),
            ("sin(x)=1e-400", (-1, 1), (-1, 1), Ternary.UNDECIDED),
            ("sin(x+y)=0", (-1, 1), (-1, 1), Ternary.UNDECIDED),
            ("sin(1/x)=0", (-1, 1), (-1, 1), Ternary.UNDECIDED),
        ):
            with self.subTest(guard=guard, domain=domain, inward=inward):
                r = ProgressiveRenderer(
                    "sin(1/x)=y;" + guard,
                    bounds=(-4, 4, -2, 2),
                    width=1,
                    height=1,
                    preview=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                x, y = r.ops.make(*domain), r.ops.make(-1, 1)
                self.assertEqual(
                    _guarded_restriction_state(
                        r._guarded_pixel_plan, x, y, r.ops, r.ops.make(*inward), y
                    ),
                    expected,
                )

    def test_periodic_sign_requires_a_safe_crossing_and_preserves_contacts(self):
        from relgraph_render._engine.rendering.guarded_explicit import (
            _guarded_restriction_state,
        )

        absent, unknown = Ternary.ABSENT, Ternary.UNDECIDED
        # A sign cover can exclude. It cannot witness even a defined contact.
        for source, domain, target, expected in (
            ("sin(1/x)=y;sin(x)>=0", (-2, 0), (-1, 1), absent),
            ("sin(1/x)=y;0>=sin(x)", (0, 2), (-1, 1), absent),
            ("sin(1/x)=y;sin(-x)>=0", (0, 2), (-1, 1), absent),
            ("sin(1/x)=y;-sin(x)^3<=0", (-2, 0), (-1, 1), absent),
            ("sin(1/(x-1))=y;sin(0.1*x-0.1)>=0", (0, 1), (-1, 1), absent),
            ("sin(1/x)=y;sin(x)>=0", (-2, math.ulp(0.0)), (-1, 1), unknown),
            ("sin(1/x)=y;sin(x)>=0", (-4, 0), (-1, 1), unknown),
            ("sin(1/x)=y;tan(x)>=0", (-1, 0), (-1, 1), absent),
            ("sin(1/x)=y;tan(x)>=0", (-2, 0), (-1, 1), unknown),
            ("sin(1/x)=y;sin(x)>=0", (1, 2), (-1, 1), unknown),
            ("sin(1/x)=y;abs(sin(x))>=0", (-2, 0), (-1, 1), unknown),
            ("sin(1/x)=y;sin(x)>=-1e-400", (-2, 0), (-1, 1), unknown),
            ("sin(1/x)=y;sin(x*x)>=0", (-2, 0), (-1, 1), unknown),
            ("x*x=y;sin(x)>=0;sin(x)<=0", (-2, 2), (0, 1), unknown),
            ("x*x=y;sin(x-1)>=0;sin(x)<=0", (-1, 2), (0, 1), absent),
            ("x*x=y;sin(x)>=0", (3, 4), (11, 16), absent),
            ("x*x=y;sin(x)>=0", (3, 4), (9, 10), unknown),
            ("x*x=y;cos(x)>=0", (1, 2), (3, 4), absent),
            ("x*x=y;cos(x)>=0", (-2, -1), (3, 4), absent),
            ("x*x=y;cos(x)>=0", (-2, -1), (1, 2), unknown),
            ("x*x=y;sin(x)>=0;sin(x)=0", (3, 4), (9, 10), unknown),
        ):
            with self.subTest(source=source, domain=domain, target=target):
                r = ProgressiveRenderer(
                    source,
                    bounds=(-4, 4, -2, 16),
                    width=1,
                    height=1,
                    preview=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                plan = r._guarded_pixel_plan or r._guarded_explicit_plan
                self.assertIsNotNone(plan)
                x, y = r.ops.make(*domain), r.ops.make(*target)
                self.assertEqual(
                    _guarded_restriction_state(plan, x, y, r.ops, x, y), expected
                )

    def test_sign_cuts_cover_the_zero_and_stop_at_a_tangent_pole(self):
        from relgraph_render._engine.rendering.guarded_explicit import _periodic_cover

        def cover(guard, lo, hi):
            r = ProgressiveRenderer(
                "sin(1/x)=y;" + guard,
                bounds=(-4, 4, -2, 2),
                width=1,
                height=1,
                preview=True,
                library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
            )
            (periodic,) = r._guarded_pixel_plan.periodic_guards
            return _periodic_cover(periodic, r.ops.make(lo, hi), r.ops)

        # The exact zero is strictly between these adjacent binary64 values.
        for name, cut, lo, hi in (("sin", math.pi, 3, 4), ("cos", math.pi / 2, 1, 2)):
            with self.subTest(name=name):
                left = cover(name + "(x)>=0", lo, hi)
                right = cover(name + "(x)<=0", lo, hi)
                self.assertEqual((left.lo, right.hi), (lo, hi))
                self.assertLessEqual(right.lo, cut)
                self.assertGreaterEqual(left.hi, math.nextafter(cut, math.inf))
        pole = math.nextafter(math.pi / 2, math.inf)
        self.assertIsNone(cover("tan(x)<=0", 0, pole))
        self.assertIsNone(cover("tan(x)>=0", -pole, 0))

    def test_shifted_power_requires_an_exact_total_single_axis_identity(self):
        from relgraph_render._engine.rendering.guarded_explicit import (
            _phase_coefficients,
            _shifted_power_phase,
        )

        def phase(source):
            node = parse_formula(source + "=0").constraints[0].left
            return _shifted_power_phase(_phase_coefficients(node, "x"))

        for source in ("(x-1)^3/4", "(x^3-3*x^2+3*x-1)/4"):
            self.assertEqual(phase(source), (3, Fraction(1, 4), -1, 0))
        self.assertEqual(
            phase("-0.1*(x+0.5)^8+3"), (8, Fraction(-1, 10), Fraction(1, 2), 3)
        )
        for source in (
            "x^3-x",
            "x^3-3*x^2-1",  # missing +3*x
            "x^4-x*x",
            "x^3+1e-400*x",
            "x^3+0/x",
            "x^3+y",
            "x^8*x",
        ):
            with self.subTest(source=source):
                self.assertIsNone(phase(source))

    def test_factored_phase_retains_nonrepresentable_root_brackets(self):
        from relgraph_render._engine.rendering.guarded_explicit import (
            _guarded_restriction_state,
        )

        source = "sin(1/x)=y;sin(x^2*(3*x-1))=0"
        r = ProgressiveRenderer(
            source, bounds=(0, 0.5, -1, 1), width=1, height=1,
            preview=True, library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        lo, hi = 1 / 3, math.nextafter(1 / 3, math.inf)
        self.assertLess(Fraction(lo), Fraction(1, 3))
        self.assertGreater(Fraction(hi), Fraction(1, 3))
        x, y = r.ops.make(0, 0.5), r.ops.make(-1, 1)
        for a, b, expected in (
            (0, lo, Ternary.UNDECIDED),
            (hi, 0.5, Ternary.UNDECIDED),
            (lo, hi, Ternary.PRESENT),
        ):
            self.assertEqual(
                _guarded_restriction_state(
                    r._guarded_pixel_plan, x, y, r.ops, r.ops.make(a, b), y
                ),
                expected,
            )

    def test_power_phase_checks_all_preimages_before_exclusion(self):
        from relgraph_render._engine.rendering.guarded_explicit import (
            _guarded_restriction_state,
        )

        # At +1 the equation is undefined. At -1 it has a valid value.
        pair = "sin(1/(x-1))=y;sin(x*x-1)=0"
        # Adjacent binary64 values around the true cube root of pi.
        cube_lo = float.fromhex("0x1.76ef7e73104b7p+0")
        cube_hi = math.nextafter(cube_lo, math.inf)
        self.assertLess(Fraction(cube_lo) ** 3, Fraction("3.141592653589793"))
        self.assertGreater(Fraction(cube_hi) ** 3, Fraction("3.1415926535897933"))
        lo = math.sqrt(math.pi)
        hi = math.nextafter(lo, math.inf)
        present, absent, unknown = Ternary.PRESENT, Ternary.ABSENT, Ternary.UNDECIDED
        for source, domain, inward, target, expected in (
            (pair, (-2, 2), (-2, 2), (-1, 1), present),
            (pair, (-2, 2), (0, 2), (-1, 1), unknown),
            (pair, (-2, 2), (-2, 2), (0, 1), absent),
            (pair + ";x>0", (-2, 2), (-2, 2), (-1, 1), unknown),
            (pair + ";1/(x+1)>0", (-2, 2), (-2, 2), (-1, 1), unknown),
            ("x*x=y;sin(x*x)=0", (-1, 1), (-1, 1), (0, 1), present),
            ("x*x=y;sin(x*x+1e-400)=0", (-1, 1), (-1, 1), (0, 1), unknown),
            ("sin(1/x)=y;sin(x*x)=0", (-2, 2), (-2, 2), (-1, 1), unknown),
            ("sin(1/x)=y;sin(x*x)=0", (1, 2), (1, lo), (0, 1), unknown),
            ("sin(1/x)=y;sin(x*x)=0", (1, 2), (hi, 2), (0, 1), unknown),
            ("sin(1/x)=y;sin(x*x)=0", (1, 2), (1, 2), (0, 1), present),
            ("sin(1/x)=y;tan(x*x)=0", (1.2, 1.3), (1.2, 1.3), (-1, 1), absent),
            ("sin(1/x)=y;sin(x*x+0/x)=0", (-1, 1), (-1, 1), (-1, 1), unknown),
            ("sin(1/x)=y;sin(x*x+y)=0", (-1, 1), (-1, 1), (-1, 1), unknown),
            ("sin(1/x)=y;sin(x^3)=0", (-1, 1), (-1, 1), (-1, 1), absent),
            ("sin(1/x)=y;sin(x^3)=0", (1, 1.5), (1, cube_lo), (0, 1), unknown),
            ("sin(1/x)=y;sin(x^3)=0", (1, 1.5), (cube_hi, 1.5), (0, 1), unknown),
            ("sin(1/x)=y;sin(x^3-x)=0", (-1, 1), (-1, 1), (-1, 1), present),
            ("sin(1/x)=y;sin(x^3-x)=0", (-1, 1), (-0.9, 0.9), (-1, 1), unknown),
            ("sin(1/x)=y;sin(x^3-x)=0", (-1, 1), (-1, 1), (-0.5, 0.5), absent),
            ("x*x=y;sin(x^3-x)=0", (-1, 1), (0, 0.5), (0, 0.5), present),
            ("sin(1/x)=y;sin(x^3-x)=0;x>0", (-1, 1), (-1, 0), (-1, 1), unknown),
            ("sin(1/x)=y;sin(x^3-x)=0;x<0", (-1, 1), (-1, 0), (-1, 1), present),
            ("sin(1/x)=y;sin(x^3-x)=0;1/(x+1)>0", (-1, 0), (-1, 0), (-1, 1), unknown),
            ("sin(1/x)=y;sin((x^8-x^6)/128)=0", (-2, 2), (-2, 2), (0, 1), present),
            # t=0 is the only real root, including for a tiny exact offset.
            ("x*x=y;sin(x^3+1e-400*x)=0", (-1, 1), (0.1, 1), (0, 1), unknown),
            # The outer box reaches a nonzero multiple of pi.
            ("sin(1/x)=y;sin(x^3-x)=0", (1.5, 2), (1.5, 2), (0, 1), unknown),
            ("sin(1/x)=y;tan(x^3-x)=0", (1.5, 2), (1.5, 2), (0, 1), unknown),
            ("sin(1/x)=y;cos(x^3-x)=0", (-1, 1), (-1, 1), (-1, 1), unknown),
            ("sin(1/x)=y;sin(x^3-x+0/x)=0", (-1, 1), (-1, 1), (-1, 1), unknown),
            ("sin(1/x)=y;sin(x^3-x+y)=0", (-1, 1), (-1, 1), (-1, 1), unknown),
            ("sin(1/x)=y;sin(x^4-x^2-x)=0", (-1, 1), (-1, 1), (-1, 1), unknown),
            ("x*x=y;sin(x^6+1e-400)=0", (-1, 1), (-1, 1), (0, 1), unknown),
            ("sin(1/x)=y;sin(x^3+1)=0", (-2, 0), (-2, 0), (-1, 1), unknown),
            ("sin(1/x)=y;sin(x^3+1)=0", (-1.1, 0), (-1.1, 0), (-1, 1), present),
            ("sin(1/x)=y;tan(x^3)=0", (1.1, 1.2), (1.1, 1.2), (-1, 1), absent),
        ):
            with self.subTest(source=source, domain=domain, inward=inward, target=target):
                r = ProgressiveRenderer(
                    source,
                    bounds=(-2, 2, -1, 1),
                    width=1,
                    height=1,
                    preview=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                x, y = r.ops.make(*domain), r.ops.make(*target)
                self.assertEqual(
                    _guarded_restriction_state(
                        r._guarded_pixel_plan, x, y, r.ops, r.ops.make(*inward), y
                    ),
                    expected,
                )

    def test_nonpolynomial_phase_keeps_original_singleton_fallback(self):
        # Here sin(atan(x))=0 isolates the pole with a nonpolynomial phase.
        r = ProgressiveRenderer(
            "sin(1/x)=y;sin(atan(x))=0",
            bounds=(0, 1 / 32, 1, 1.125),
            width=1,
            height=1,
            preview=True,
            record_classification_boxes=True,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        r.request_refinement()
        (owner,) = r._pending_regions
        with patch.object(
            r, "_try_linear_polygon_region", wraps=r._try_linear_polygon_region
        ) as polygon:
            r._interactive_region_quantum()
        polygon.assert_called_once()
        self.assertIs(polygon.call_args.args[0], owner)
        self.assertEqual(
            [item.source for item in r.recorded_classification_boxes()][:2],
            ["cheap_pixel", "region_pixel"],
        )
        self.assertEqual(r.snapshot().data[0], Ternary.UNDECIDED)

    def test_guarded_tiles_share_only_the_input_strip_and_publish_atomically(self):
        from relgraph_render import renderer as driver

        # Every input strip spans a full period away from zero. Only the
        # middle two output cells intersect [-1, 1], on either axis.
        d, v = (0, 1 / 128), (-2.25, 2.25)
        for source, bounds, w, h, expected in (
            ("sin(1/x)=y;x>0", d + v, 3, 4, [0] * 3 + [1] * 6 + [0] * 3),
            ("cos(1/y)=x;y>0", v + d, 4, 3, [0, 1, 1, 0] * 3),
            # The strict guard excludes x=0, even at the shared origin.
            ("x*x=y;x>0", (-2, 2, -2, 2), 4, 4, [0] * 8 + [0, 0, 1, 1] * 2),
        ):
            with self.subTest(source=source):
                r = ProgressiveRenderer(
                    source,
                    bounds=bounds,
                    width=w,
                    height=h,
                    preview=True,
                    max_subdivision_depth=0,
                    record_classification_boxes=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                r.request_refinement()
                with patch.object(
                    driver,
                    "_guarded_explicit_enclosures",
                    wraps=driver._guarded_explicit_enclosures,
                ) as build:
                    for _ in range(2 + w * h):
                        self.assertEqual(
                            r.snapshot().data, bytes([Ternary.UNDECIDED]) * (w * h)
                        )
                        r.refine_budget(max_work_quanta=1, time_budget_seconds=1)
                    self.assertEqual(build.call_count, min(w, h))
                self.assertEqual(r.snapshot().data, bytes(expected))
                pixels = [
                    item
                    for item in r.recorded_classification_boxes()
                    if item.source == "guarded_tile_pixel"
                ]
                self.assertEqual([item.state for item in pixels], expected)
                self.assertEqual([r.classify_recorded_box(p) for p in pixels], expected)

    def test_guarded_strip_reuse_and_eviction_preserve_both_axes_and_replay(self):
        from relgraph_render import renderer as driver

        # Each strip contains a whole period strictly away from zero.
        # Only the middle eight output cells intersect [-1, 1].
        d, v = (0, 1 / 256), (-2.25, 2.25)
        for source, bounds, column in (
            ("sin(1/x)=y;x>0", d + v, True),
            ("cos(1/y)=x;y>0", v + d, False),
        ):
            expected = bytes(
                int(4 <= (row if column else col) < 12)
                for row in range(16)
                for col in range(16)
            )
            runs = []
            for capacity in (2, driver._GUARDED_STRIP_LIMIT):
                r = ProgressiveRenderer(
                    source,
                    bounds=bounds,
                    width=16,
                    height=16,
                    preview=True,
                    max_subdivision_depth=0,
                    record_classification_boxes=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                r.request_refinement()
                with (
                    patch.object(driver, "_GUARDED_STRIP_LIMIT", capacity),
                    patch.object(
                        driver,
                        "_guarded_explicit_enclosures",
                        wraps=driver._guarded_explicit_enclosures,
                    ) as build,
                ):
                    for _ in range(100):
                        if r.complete:
                            break
                        r.refine_budget(max_work_quanta=7, time_budget_seconds=1)
                        self.assertLessEqual(len(r._guarded_strips), capacity)
                    self.assertTrue(r.complete)
                    self.assertEqual(r.snapshot().data, expected)
                    records = r.recorded_classification_boxes()
                    runs.append(
                        (
                            build.call_count,
                            [
                                (
                                    p.source,
                                    p.screen_x0,
                                    p.screen_y0,
                                    p.state,
                                    p.proof_path,
                                )
                                for p in records
                            ],
                        )
                    )
                    pixels = [p for p in records if p.source == "guarded_tile_pixel"]
                    self.assertGreater(len(pixels), 16)
                    before = tuple(r._guarded_strips)
                    build.reset_mock()
                    for item in pixels:
                        self.assertEqual(r.classify_recorded_box(item), item.state)
                    self.assertEqual(build.call_count, len(pixels))
                    self.assertEqual(tuple(r._guarded_strips), before)
            self.assertLess(runs[1][0], runs[0][0])
            self.assertEqual(runs[1][1], runs[0][1])

    def test_guarded_strip_cache_is_local_and_failed_build_keeps_valid_entries(self):
        from relgraph_render import renderer as driver

        def start(left):
            r = ProgressiveRenderer(
                "x*x=y;x>0",
                bounds=(left, left + 4, -2, 2),
                width=4,
                height=4,
                preview=True,
                library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
            )
            r.request_refinement()
            return r

        def strip(r, col):
            pixel = driver._Region(col, col + 1, 0, 1)
            x, _ = r._region_intervals(pixel)
            wx, _ = r._region_witness_intervals(pixel)
            return r._guarded_tile_strip(col, x, wx)

        a, b = start(0), start(2)
        with patch.object(driver, "_GUARDED_STRIP_LIMIT", 2):
            first, second = strip(a, 0), strip(a, 1)
            self.assertLess(first.ranges[0].hi, strip(b, 0).ranges[0].lo)
            self.assertIs(strip(a, 0), first)
            with patch.object(
                driver, "_guarded_explicit_enclosures", side_effect=InterruptedError
            ):
                with self.assertRaises(InterruptedError):
                    strip(a, 2)
            self.assertIs(a._guarded_strips[1], second)
            strip(a, 2)
            self.assertEqual(tuple(a._guarded_strips), (0, 2))
            self.assertIsNot(strip(a, 1), second)

    def test_guarded_tile_retry_and_miss_keep_the_whole_joint_owner(self):
        from relgraph_render import renderer as driver

        # The only allowed input is undefined. A partial cover cannot paint
        # or crop the original region before the joint proofs run.
        r = ProgressiveRenderer(
            "sin(1/x)=y;sin(atan(x))=0",
            bounds=(-2, 2, -2, 2),
            width=4,
            height=4,
            preview=True,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        r.request_refinement()
        (owner,) = r._pending_regions
        for _ in range(3):
            r.refine_budget(max_work_quanta=1, time_budget_seconds=1)
        work = r._pending_polygon
        self.assertIs(work.region, owner)
        self.assertEqual(len(work.pixels), 1)
        with patch.object(
            driver, "_guarded_explicit_enclosures", side_effect=InterruptedError
        ):
            with self.assertRaises(InterruptedError):
                r.refine_budget(max_work_quanta=1, time_budget_seconds=1)
        self.assertIs(r._pending_polygon, work)
        self.assertEqual(len(work.pixels), 1)
        for stage in (
            driver._CheapRegionStage.RICH_REGION,
            driver._CheapRegionStage.POLYGON,
        ):
            r.refine_budget(max_work_quanta=1, time_budget_seconds=1)
            self.assertIs(r._pending_polygon, work)
            self.assertIs(work.region, owner)
            self.assertEqual(work.stage, stage)
            self.assertEqual(r.snapshot().data, bytes([Ternary.UNDECIDED]) * 16)

    def test_guarded_partial_phase_replay_on_both_axes(self):
        # The inward half [1/64, 1/32] attains every value in [-1, 1].
        # No single binary sample proves all of these narrow rows.
        for source in ("y=sin(1/x);x>0", "x=cos(1/y);y>0"):
            with self.subTest(source=source):
                row = source.startswith("x=")
                d, v = (0, 1 / 32), (-1.125, 1.125)
                r = ProgressiveRenderer(
                    source,
                    bounds=v + d if row else d + v,
                    width=18 if row else 1,
                    height=1 if row else 18,
                    max_subdivision_depth=0,
                    preview=True,
                    record_classification_boxes=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                for _ in range(64):
                    if r.complete:
                        break
                    r.refine_budget(max_work_quanta=7, time_budget_seconds=1)
                self.assertTrue(r.complete)
                self.assertEqual(list(r.snapshot().data), [Ternary.PRESENT] * 18)
                records = [
                    item for item in r.recorded_classification_boxes()
                    if item.proof_path == "guarded_explicit_present"
                ]
                self.assertTrue(records)
                for item in records:
                    self.assertEqual(r.classify_recorded_box(item), Ternary.PRESENT)

    def test_guarded_closed_edge_contact_and_replay_on_both_axes(self):
        for source, col, row in (
            ("sin(x)+0.1=y;x>=0", 63, 67),
            ("y>=0;sin(y)+0.1=x", 67, 63),
        ):
            with self.subTest(source=source):
                r = ProgressiveRenderer(
                    source,
                    bounds=(-2, 2, -2, 2),
                    width=128,
                    height=128,
                    preview=True,
                    max_subdivision_depth=1,
                    record_classification_boxes=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                for _ in range(512):
                    if r.complete:
                        break
                    r.refine_budget(max_work_quanta=19, time_budget_seconds=1)
                # Input [-1/32, 0] meets the guard only at zero.
                # Its output 1/10 lies in [3/32, 4/32].
                self.assertEqual(r.snapshot().data[row * 128 + col], Ternary.PRESENT)
                records = [
                    item
                    for item in r.recorded_classification_boxes()
                    if item.proof_path == "guarded_explicit_present"
                    and (item.screen_x0, item.screen_y0) == (col, 127 - row)
                ]
                self.assertEqual(len(records), 1)
                self.assertEqual(r.classify_recorded_box(records[0]), Ternary.PRESENT)

    def test_failed_contact_keeps_owner_for_retry_and_strict_guard_excludes_it(self):
        from relgraph_render import renderer as driver

        for guard in ("x>=0", "x>0"):
            r = ProgressiveRenderer(
                f"sin(x)+0.1=y;{guard}",
                bounds=(-1 / 32, 0, 3 / 32, 4 / 32),
                width=1,
                height=1,
                preview=True,
                library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
            )
            r.request_refinement()
            r._pending_regions.clear()
            r._activate_pixel_job(0, 0)
            if guard == "x>=0":
                with patch.object(
                    driver, "_guarded_explicit_enclosures", side_effect=RuntimeError
                ):
                    with self.assertRaises(RuntimeError):
                        r.refine_budget(max_work_quanta=1, time_budget_seconds=1)
                self.assertEqual(list(r._active_pixels), [0])
                self.assertNotIn(0, r._cheap_pixel_attempted)
                self.assertEqual(r.snapshot().data[0], Ternary.UNDECIDED)
            r.refine_budget(max_work_quanta=1, time_budget_seconds=1)
            expected = Ternary.PRESENT if guard == "x>=0" else Ternary.ABSENT
            self.assertEqual(r.snapshot().data[0], expected)

    def test_strict_contacts_excluded_and_replayed_across_axes(self):
        for source, col, row in (
            ("x*x=y;x>0", 64, 63),
            ("y*y=x;y>0", 63, 64),
            ("y=x^2;x<0", 63, 63),
            ("x^3=y;x>0", 64, 63),
            ("sqrt(x)=y;x<1", 95, 96),
            ("y=abs(x);x!=0", 64, 63),
            ("y=1-(2*x+1)^2;x>-0.5", 48, 96),
            ("x=y;x>0", 64, 63),
            ("y=sin(x);x>0", 64, 63),
            ("cos(x)=y;x>0", 64, 96),
            ("exp(x)=y;x>0", 64, 95),
            ("y=ln(x);x>1", 96, 63),
            ("log2(x)=y;x>1", 96, 63),
            ("log10(x)=y;x>1", 96, 63),
        ):
            with self.subTest(source=source):
                r = ProgressiveRenderer(
                    source,
                    bounds=(-2, 2, -2, 2),
                    width=128,
                    height=128,
                    preview=True,
                    max_subdivision_depth=0,
                    record_classification_boxes=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                for _ in range(512):
                    if r.complete:
                        break
                    r.refine_budget(max_work_quanta=19, time_budget_seconds=1)
                self.assertTrue(r.complete)
                self.assertEqual(r.snapshot().data[row * 128 + col], Ternary.ABSENT)
                proofs = [
                    item
                    for item in r.recorded_classification_boxes()
                    if item.proof_path == "guarded_explicit_absent"
                    and (item.screen_x0, item.screen_y0) == (col, 127 - row)
                ]
                self.assertEqual(len(proofs), 1)
                self.assertEqual(r.classify_recorded_box(proofs[0]), Ternary.ABSENT)

    def test_input_cover_retains_both_roots_and_directed_endpoints(self):
        from relgraph_render._engine.rendering.guarded_explicit import _guarded_preimage

        for expression, output, inputs in (
            ("x*x", 1, (-1, 1)),
            ("x*(x+1)", 0, (-1, 0)),
            ("1-(2*x+1)^2", 0, (-1, 0)),
            ("(x-0.1)^2", 0, (Fraction(1, 10),)),
            ("abs(1-3*x)", 1, (0, Fraction(2, 3))),
            ("sqrt(1-3*x)", 2, (-1,)),
            ("cbrt(x-1)", -2, (-7,)),
            ("x^3", -8, (-2,)),
            ("x^4", 16, (-2, 2)),
            ("x^5", -32, (-2,)),
            ("x*3", 1, (Fraction(1, 3),)),
            ("x/3", math.nextafter(0.0, 1.0), (3 * math.nextafter(0.0, 1.0),)),
        ):
            with self.subTest(expression=expression):
                r = self.renderer(f"y={expression};x!=0")
                cover = _guarded_preimage(
                    r._guarded_explicit_plan,
                    r.ops.make(-10, 10),
                    r.ops.point(output),
                    r.ops,
                )
                self.assertIsNotNone(cover)
                for value in inputs:
                    self.assertTrue(any(c.lo <= value <= c.hi for c in cover))
        for expression in (
            "1/x",
            "x/x",
            "sqrt(x*x-1)",
            "tan(x)",
            "floor(x)",
            "sin(x)",
            "cos(x)",
            "cos(4*x)",
        ):
            with self.subTest(expression=expression):
                r = self.renderer(f"y={expression};x>0")
                self.assertIsNone(
                    _guarded_preimage(
                        r._guarded_explicit_plan,
                        r.ops.make(-4, 4),
                        r.ops.point(0),
                        r.ops,
                    )
                )

    def test_projection_never_excludes_a_surviving_witness(self):
        for source, bounds in (
            ("y=x^2;x>=0", (0, 1, -1, 0)),
            ("y=x*x;x<0", (-2, 2, 1, 2)),
            ("y=x*x;x>0", (0, 1, -1, math.nextafter(0.0, 1.0))),
            ("y=sqrt(x);x<=1", (0, 1, 1, 2)),
            ("y=1/x;y<0", (-1, 1, -2, 2)),
            ("y=x*(x-1);x>0", (0, 1, -0.25, 0)),
            ("y=cos(x);x<0", (-2, 1, 0, 0.25)),
            ("y=sin(x);x>3", (3, 4, -0.1, 0.1)),
            ("y=cos(x);x>6", (6, 7, 1, 2)),
            ("y=ln(x);x<=1", (-1, 1, 0, 1)),
            ("y=exp(x);x>=0", (-1, 0, 1, 2)),
            ("y=x^2;x>0 or y=x;x<=0", (0, 1, -1, 0)),
        ):
            with self.subTest(source=source):
                r = ProgressiveRenderer(
                    source,
                    bounds=bounds,
                    width=1,
                    height=1,
                    preview=True,
                    max_subdivision_depth=0,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                for _ in range(30):
                    if r.complete:
                        break
                    r.refine_budget(max_work_quanta=8, time_budget_seconds=1)
                self.assertTrue(r.complete)
                self.assertNotEqual(r.snapshot().data[0], Ternary.ABSENT)

    def test_guarded_extrema_need_a_common_witness_on_the_inward_strip(self):
        from relgraph_render._engine.rendering.guarded_explicit import (
            _guarded_explicit_enclosures,
            _guarded_explicit_state,
        )

        for source, domain, output, expected in (
            ("y=sin(x);x>0", (1.5, 1.6), (1, 2), True),
            ("cos(y+0.1)=x;y<0", (-0.2, -0.01), (1, 2), True),
            ("y=sin(-x);x>0", (1.5, 1.6), (-2, -1), True),
            ("sin(x)=y;x<1.55", (1.5, 1.6), (1, 2), False),
            ("y=sin(x);x<1.55;x>1.58", (1.5, 1.6), (1, 2), False),
            ("y=sin(x);y<1", (1.5, 1.6), (1, 2), False),
            ("y=sin(x);x>0", (1.5, 1.57), (1, 2), False),
            ("y=sin(1/x);x>0", (-0.1, 0.1), (1, 2), False),
            ("sin(1/x)=y;x>0", (0, 1 / 32), (1, 2), True),
            ("x=cos(1/y);y<0", (-1 / 32, 0), (-2, -1), True),
            ("y=sin(1/x);x>0", (0, 1 / 32), (-0.01, 0.01), True),
            ("y=sin(1/x);x=0", (0, 1 / 32), (-0.01, 0.01), False),
            ("y=sin(1/x);y>0", (0, 1 / 32), (-0.01, 0), False),
            ("y=sin(1/x);x>0;y<1", (0, 1 / 32), (1, 2), False),
            ("y=sin(x*x);x>0", (1.2, 1.28), (1, 2), True),
            ("y=sin(exp(x));x>0", (0.4, 0.6), (1, 2), True),
            ("y=cos(atan(1/x));x!=0", (-0.25, 0.75), (1, 2), False),
        ):
            with self.subTest(source=source):
                r = self.renderer(source)
                plan = r._guarded_explicit_plan or r._guarded_pixel_plan
                d, v = r.ops.make(*domain), r.ops.make(*output)
                x, y = (d, v) if plan.input_axis == "x" else (v, d)
                certificate = _guarded_explicit_enclosures(plan, d, d, r.ops)
                state = _guarded_explicit_state(plan, certificate, x, y, x, y, r.ops)
                self.assertEqual(state == Ternary.PRESENT, expected)

    def test_joint_exclusions_survive_reversed_guarded_contacts(self):
        for source in ("sqrt(x)=y;x<0", "x*x=y;y<0", "abs(x)=y;y<0"):
            with self.subTest(source=source):
                r = ProgressiveRenderer(
                    source,
                    bounds=(-2, 2, -2, 2),
                    width=9,
                    height=7,
                    max_subdivision_depth=1,
                    preview=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                for _ in range(256):
                    if r.complete:
                        break
                    r.refine_budget(max_work_quanta=19, time_budget_seconds=1)
                self.assertEqual(r.snapshot().data, bytes([Ternary.ABSENT]) * 63)

    def test_reversing_equality_preserves_masks_across_advances(self):
        def render(source):
            r = self.renderer(source)
            for _ in range(512):
                if r.complete:
                    break
                r.refine_budget(max_work_quanta=11, time_budget_seconds=1)
            self.assertTrue(r.complete)
            return r.snapshot().data

        for first, reversed_order in (
            ("y=sin(x)+0.1", "sin(x)+0.1=y"),
            ("x=1/y", "1/y=x"),
            ("y=x/x", "x/x=y"),
            ("x=floor(y)", "floor(y)=x"),
            ("y=sqrt(x)", "sqrt(x)=y"),
            ("y=sin(x) or y=cos(x)", "sin(x)=y or cos(x)=y"),
        ):
            with self.subTest(source=reversed_order):
                self.assertEqual(render(first), render(reversed_order))

        # The unguarded curve has points, but none satisfy x < 0. A
        # reversed equality must never publish the unguarded witnesses.
        self.assertIn(Ternary.PRESENT, render("sqrt(x)=y"))
        for source in ("y=sqrt(x);x<0", "sqrt(x)=y;x<0"):
            self.assertNotIn(Ternary.PRESENT, render(source))


@unittest.skipUnless(
    os.environ.get("RELGRAPH_TEST_LIBRARY"), "explicit public kernel required"
)
class GuardedStripTests(unittest.TestCase):
    def test_skip_stops_at_unknown_and_drops_anchor_after_settled_tail(self):
        from relgraph_render import renderer as driver
        from relgraph_render.traversal import _Region

        for column in (True, False):
            source = "y=x+0.25;x>=0" if column else "x=y+0.25;y>=0"
            width, height = (2, 260) if column else (260, 2)
            with self.subTest(source=source):
                r = ProgressiveRenderer(
                    source,
                    bounds=(0, width, 0, height),
                    width=width,
                    height=height,
                    preview=True,
                    record_classification_boxes=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                # The first input strip reaches outputs [0.25, 1.25].
                # Its first cell is proved, the second still needs a witness.
                r._paint(_Region(0, 1, 0, 1), Ternary.PRESENT)
                tail = _Region(0, 1, 2, 260) if column else _Region(2, 260, 0, 1)
                r._paint(tail, Ternary.ABSENT, clearance_source="preview")
                r.request_refinement()
                initial = list(r._pending_regions)
                r.refine_budget(max_work_quanta=0)
                self.assertEqual(list(r._pending_regions), initial)
                self.assertFalse(r._interactive_region_quantum())
                owner = list(r._pending_regions)
                with patch.object(
                    driver, "_guarded_explicit_state", side_effect=RuntimeError
                ):
                    with self.assertRaises(RuntimeError):
                        r._interactive_region_quantum()
                self.assertEqual(list(r._pending_regions), owner)
                self.assertEqual(len(r.recorded_classification_boxes()), 0)
                self.assertTrue(r._interactive_region_quantum())
                anchor = r._guarded_explicit
                self.assertIsNotNone(anchor)
                self.assertFalse(r._interactive_region_quantum())
                self.assertIs(r._guarded_explicit, anchor)
                region = r._pending_regions[0]
                self.assertEqual(region.y0 if column else region.x0, 258)
                self.assertFalse(r._interactive_region_quantum())
                self.assertIsNone(r._guarded_explicit)
                # The second strip starts at 1.25. Reusing the previous
                # anchor here would falsely prove a solution below 1.
                self.assertTrue(r._interactive_region_quantum())
                data = r.snapshot().data
                self.assertEqual(data[width if column else 1], Ternary.PRESENT)
                self.assertEqual(data[1 if column else width], Ternary.ABSENT)
                records = r.recorded_classification_boxes()
                self.assertEqual(len(records), 2)
                for record in records:
                    self.assertEqual(r.classify_recorded_box(record), record.state)

    def test_interactive_preview_skips_proved_cells_without_losing_pole(self):
        for source in ("y=1/x;x!=0", "x=1/y;y!=0"):
            with self.subTest(source=source):
                r = ProgressiveRenderer(
                    source,
                    bounds=(-2, 2, -2, 2),
                    width=32,
                    height=32,
                    preview=True,
                    record_classification_boxes=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                for _ in range(256):
                    if r._render_phase != "preview":
                        break
                    r.refine_budget(max_work_quanta=31, time_budget_seconds=1)
                before = r.snapshot().data
                unknown = before.count(Ternary.UNDECIDED)
                self.assertGreater(unknown, 0)
                self.assertLess(unknown, len(before))
                r.request_refinement()
                for _ in range(len(before)):
                    if not r._guarded_explicit_pending:
                        break
                    r._interactive_region_quantum()
                self.assertFalse(r._guarded_explicit_pending)
                self.assertIsNone(r._guarded_explicit)
                records = [
                    item
                    for item in r.recorded_classification_boxes()
                    if item.source == "guarded_explicit"
                ]
                self.assertEqual(len(records), unknown)
                # Both forms are exactly xy=1. The extrema of xy on
                # each closed dyadic pixel are attained at its corners.
                for i, state in enumerate(r.snapshot().data):
                    y, x = divmod(i, 32)
                    products = [
                        a * b for a in (x - 16, x - 15) for b in (y - 16, y - 15)
                    ]
                    present = min(products) <= 64 <= max(products)
                    self.assertEqual(
                        state, Ternary.PRESENT if present else Ternary.ABSENT
                    )


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class ExplicitUnionStripTests(unittest.TestCase):
    def renderer(self, source):
        return ProgressiveRenderer(
            source,
            bounds=(-2, 2, -2, 2),
            width=7,
            height=5,
            max_subdivision_depth=0,
            record_classification_boxes=True,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )

    def test_one_certificate_per_branch_and_input_strip_across_advances(self):
        for source, strips in (
            ("y=sin(x)+0.1 or y=cos(x)+0.1", 7),
            ("x=sin(y)+0.1 or x=cos(y)+0.1", 5),
            ("sin(x)+0.1=y or y=cos(x)+0.1", 7),
            ("sin(y)+0.1=x or cos(y)+0.1=x", 5),
            ("y=x;x<0 or y=-x;x>=0", 7),
        ):
            with self.subTest(source=source):
                renderer = self.renderer(source)
                with patch.object(
                    relation_unions,
                    "_guarded_explicit_enclosures",
                    wraps=relation_unions._guarded_explicit_enclosures,
                ) as build:
                    for _ in range(35):
                        renderer.refine_budget(
                            max_regions=1, max_boxes=0, time_budget_seconds=1
                        )
                    self.assertEqual(build.call_count, 2 * strips)
                records = renderer.recorded_classification_boxes()
                self.assertEqual(len(records), 35)
                self.assertEqual(
                    {(r.screen_x0, r.screen_y0) for r in records},
                    {(x, y) for x in range(7) for y in range(5)},
                )
                for record in records:
                    self.assertEqual(record.source, "relation_union")
                    self.assertEqual(renderer.classify_recorded_box(record), record.state)

    def test_preview_cleanup_stops_at_first_unknown_and_retry_keeps_it(self):
        from relgraph_render.traversal import _Region

        for source, width, height, known in (
            ("y=x+258 or y=x+259", 2, 260, _Region(0, 1, 0, 257)),
            ("x=y+258 or x=y+259", 260, 2, _Region(0, 257, 0, 1)),
        ):
            with self.subTest(source=source):
                renderer = ProgressiveRenderer(
                    source,
                    bounds=(0, width, 0, height),
                    width=width,
                    height=height,
                    preview=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                # The first 257 output cells end below 258. Only the next
                # cell touches the first branch at the closed edge.
                renderer._paint(known, Ternary.ABSENT, clearance_source="preview")
                renderer.request_refinement()
                initial = list(renderer._pending_regions)
                renderer.refine_budget(max_work_quanta=0)
                self.assertEqual(list(renderer._pending_regions), initial)
                for offset in (256, 257):
                    self.assertFalse(renderer._interactive_region_quantum())
                    region = renderer._pending_regions[0]
                    self.assertEqual(
                        (region.x0, region.y0),
                        (0, offset) if width == 2 else (offset, 0),
                    )
                owner = list(renderer._pending_regions)
                with patch.object(
                    relation_unions, "_guarded_explicit_state", side_effect=RuntimeError
                ):
                    with self.assertRaises(RuntimeError):
                        renderer._interactive_region_quantum()
                self.assertEqual(list(renderer._pending_regions), owner)
                self.assertTrue(renderer._interactive_region_quantum())
                data = renderer.snapshot().data
                self.assertEqual(data[region.y0 * width + region.x0], Ternary.PRESENT)
                self.assertEqual(data.count(Ternary.ABSENT), 257)
                self.assertEqual(data.count(Ternary.PRESENT), 1)
                self.assertEqual(data[-1], Ternary.UNDECIDED)

    def test_mixed_and_unsupported_branches_keep_row_order(self):
        for source in ("y=x^2 or x=y^2", "y=x^2 or x*y=1"):
            with self.subTest(source=source):
                renderer = self.renderer(source)
                renderer.refine_budget(max_regions=7, max_boxes=0, time_budget_seconds=1)
                records = renderer.recorded_classification_boxes()
                self.assertEqual([r.screen_x0 for r in records], list(range(7)))
                self.assertEqual(len({r.screen_y0 for r in records}), 1)


@unittest.skipUnless(
    os.environ.get("RELGRAPH_TEST_LIBRARY"), "explicit public kernel required"
)
class AlternativeExclusionTests(unittest.TestCase):
    circles = "x*x+y*y=1 or x*x+y*y=4"

    def renderer(self, source=circles, *, preview=True, **kwargs):
        return ProgressiveRenderer(
            source,
            bounds=(-2, 2, -2, 2),
            width=32,
            height=32,
            preview=preview,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
            **kwargs,
        )

    def test_only_complete_exclusions_transfer_on_contained_geometry(self):
        r = self.renderer()
        cache = r._alternative_exclusions
        self.assertIsNotNone(cache)

        def query(x, y, **kwargs):
            return core._formula_relation(
                r.formula,
                r.ops.make(*x),
                r.ops.make(*y),
                r.ops,
                exclusions=cache,
                **kwargs,
            )

        self.assertTrue(
            core._bool_is_false(query((-0.5, 0.5), (-0.5, 0.5), preview=True))
        )
        with patch.object(core, "_alternative_relation", side_effect=AssertionError):
            self.assertTrue(core._bool_is_false(query((0, 0.5), (-0.5, 0))))
        # An outer box widened in either coordinate can contain a witness.
        self.assertFalse(core._bool_is_false(query((0, 1), (0, 0))))
        self.assertFalse(core._bool_is_false(query((0, 0), (-1, 0))))
        # Only the second branch is excluded here. A MAYBE must stay live.
        result = query((0.75, 1.25), (0, 0), preview=True)
        self.assertEqual((result.lo, result.hi), (False, True))
        self.assertTrue(core._bool_is_true(query((1, 1), (0, 0))))

    def test_partial_domain_and_disjoint_guards_preserve_live_witnesses(self):
        r = self.renderer("1/x>1;x>0 or x*x+y*y=1;x<0")
        cache = r._alternative_exclusions
        self.assertIsNotNone(cache)

        def relation(lo, hi):
            return core._formula_relation(
                r.formula,
                r.ops.make(lo, hi),
                r.ops.point(0),
                r.ops,
                preview=True,
                exclusions=cache,
            )

        # A pole and a false first guard do not exclude a nearby positive
        # witness. A false second guard cannot exclude the negative one.
        self.assertTrue(core._bool_is_false(relation(-0.5, -0.25)))
        self.assertFalse(core._bool_is_false(relation(-1, 0.5)))
        self.assertTrue(core._bool_is_true(relation(0.25, 0.25)))
        self.assertTrue(core._bool_is_true(relation(-1, -1)))
        self.assertTrue(core._bool_is_false(relation(0, 0)))

    def test_stale_context_and_phase_indices_cannot_borrow_an_exclusion(self):
        r = self.renderer()
        other = self.renderer("x*x+y*y=0 or x*x+y*y=2")
        zero = r.ops.point(0)
        cache = r._alternative_exclusions
        core._formula_relation(
            r.formula, zero, zero, r.ops, preview=True, exclusions=cache
        )
        self.assertTrue(
            core._bool_is_true(
                core._formula_relation(
                    other.formula, zero, zero, r.ops, preview=True, exclusions=cache
                )
            )
        )
        for ops, mask in ((other.ops, None), (r.ops, 2)):
            with patch.object(
                core, "_alternative_relation", wraps=core._alternative_relation
            ) as calls:
                core._formula_relation(
                    r.formula,
                    zero,
                    zero,
                    ops,
                    live_phase_alternatives=mask,
                    exclusions=cache,
                )
                self.assertTrue(calls.called)

    def test_bounded_admission_and_storage(self):
        for r in (
            self.renderer(preview=False),
            self.renderer(record_classification_boxes=True),
            self.renderer(undefined_point_mode="removable_limits"),
            self.renderer("floor(x)+y=1 or floor(x)-y=2"),
            self.renderer("y=sin(x) or y=cos(x)"),
            self.renderer(" or ".join(f"x*x+y*y={i}" for i in range(9))),
        ):
            self.assertIsNone(r._alternative_exclusions)
        r = self.renderer()
        cache = r._alternative_exclusions
        for i in range(12):
            p = r.ops.point(i / 128)
            core._formula_relation(
                r.formula, p, p, r.ops, preview=True, exclusions=cache
            )
        self.assertEqual([len(boxes) for boxes in cache._boxes], [8, 8])

    def test_interactive_path_avoids_retests_with_identical_circle_masks(self):
        def render(reuse):
            r = self.renderer("(x+1)^2+y^2=0.29 or (x-1)^2+y^2=0.29")
            if not reuse:
                r._alternative_exclusions = None
            with patch.object(
                core, "_alternative_relation", wraps=core._alternative_relation
            ) as calls:
                for _ in range(256):
                    if r.complete:
                        break
                    r.refine_budget(max_work_quanta=7, time_budget_seconds=1)
                self.assertTrue(r.complete)
                self.assertNotIn(Ternary.UNDECIDED, r.snapshot().data)
                return r.snapshot().data, calls.call_count

        baseline, before = render(False)
        actual, after = render(True)
        self.assertEqual(actual, baseline)
        self.assertLess(after, before)


class ProductionRendererTests(unittest.TestCase):
    def test_regional_floor_deferral_retains_productive_joint_proof(self):
        from unittest.mock import patch

        from relgraph_render._engine.proofs import core
        from relgraph_render.logic import Ternary
        from relgraph_render.traversal import _Region

        # floor(y) is 0; the outer floor is 0 or 1. For 0, atan2 is 0;
        # for 1, cosine is below 0.8. Neither choice satisfies both terms.
        source = "cos(floor(x+floor(y)))>.8; atan2(floor(x+floor(y)),1)>.5"
        bounds = (0.97, 1.03, 0.1, 0.2)
        for retained, expected in (
            (True, Ternary.ABSENT),
            (False, Ternary.UNDECIDED),
        ):
            with self.subTest(retained=retained):
                renderer = ProgressiveRenderer(
                    source, bounds=bounds, width=4, height=4, preview=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                self.assertEqual(len(renderer.formula.shared_floor_sites), 2)
                x, y = renderer._region_intervals(_Region(0, 4, 0, 4))
                behavior = (
                    {"wraps": core._shared_floor_formula_is_absent}
                    if retained
                    else {"return_value": False}
                )
                with patch.object(
                    core, "_shared_floor_formula_is_absent", **behavior
                ) as floor_cases:
                    actual = renderer._classify_box(
                        x, y, allow_existence_proof=False,
                        defer_shared_floor_cases=True,
                    )
                self.assertEqual(actual, expected)
                floor_cases.assert_called_once()

    def test_regional_floor_deferral_does_not_skip_pixel_fallback(self):
        from unittest.mock import patch

        from relgraph_render._engine.proofs import core
        from relgraph_render.logic import Ternary

        source = "sin(floor(x))+cos(floor(y))>sin(floor(y))+cos(floor(x))"
        for defer, expected_calls in ((True, 0), (False, 1)):
            with self.subTest(defer=defer):
                renderer = ProgressiveRenderer(
                    source, width=4, height=4, preview=True,
                    library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                )
                self.assertEqual(len(renderer.formula.shared_floor_sites), 2)
                x, y = (renderer.ops.make(0.99, 1.01) for _ in range(2))
                with patch.object(
                    core, "_shared_floor_formula_is_absent",
                    wraps=core._shared_floor_formula_is_absent,
                ) as floor_cases:
                    actual = renderer._classify_box(
                        x, y, allow_existence_proof=False,
                        defer_shared_floor_cases=defer,
                    )
                self.assertEqual(actual, Ternary.UNDECIDED)
                self.assertEqual(floor_cases.call_count, expected_calls)

    def test_strict_nested_sine_order_rewrite(self):
        import ast

        from relgraph_render._engine.formulas.model import parse_formula

        canonical = parse_formula("sin(sin(x)) > sin(cos(y))").constraints[0]
        self.assertEqual(ast.unparse(canonical.left), "sin(sin(x))")
        self.assertEqual(ast.unparse(canonical.right), "sin(cos(y))")

        for source, expected in (
            ("sin(sin(x)) > sin(sin(y))", ("sin(x)", "sin(y)")),
            ("sin(cos(1/x)) < sin(sin(y))", ("cos(1 / x)", "sin(y)")),
            ("sin(sin(x)) > sin(y)", ("sin(sin(x))", "sin(y)")),
            ("sin(x) > sin(y)", ("sin(x)", "sin(y)")),
            ("sin(sin(x)) > sin(tan(y))", ("sin(sin(x))", "sin(tan(y))")),
            ("sin(sin(x)) = sin(sin(y))", ("sin(sin(x))", "sin(sin(y))")),
            ("sin(sin(x)) >= sin(cos(y))", ("sin(sin(x))", "sin(cos(y))")),
        ):
            with self.subTest(source=source):
                formula = parse_formula(source, optimize_for_rendering=True)
                relation = formula.constraints[0]
                self.assertEqual(formula.source, source)
                self.assertEqual((ast.unparse(relation.left), ast.unparse(relation.right)), expected)

    def test_strict_nested_sine_order_keeps_domain_and_boundary(self):
        from relgraph_render._engine.formulas.model import parse_formula
        from relgraph_render._engine.proofs.core import _formula_relation

        renderer = ProgressiveRenderer(
            "x=0", width=16, height=16,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        for source, point, expected in (
            ("sin(sin(x)) > sin(sin(y))", (1, 0), (1, 1)),
            ("sin(sin(x)) > sin(sin(y))", (0, 0), (0, 0)),
            ("sin(cos(1/x)) < sin(sin(y))", (0, 1), (0, 0)),
            ("sin(cos(1/x)) < sin(sin(y))", (1, 1), (1, 1)),
        ):
            with self.subTest(source=source, point=point):
                value = _formula_relation(
                    parse_formula(source, optimize_for_rendering=True),
                    *(renderer.ops.point(v) for v in point), renderer.ops,
                )
                self.assertEqual((value.lo, value.hi), expected)

    def test_strict_mixed_nested_trig_order_rewrites_only_proven_ranges(self):
        import ast

        from relgraph_render._engine.formulas.model import parse_formula
        from relgraph_render._engine.proofs.core import _formula_relation

        source = "sin(sin(x)) > cos(cos(y))"
        swapped = "cos(cos(y)) < sin(sin(x))"
        for text in (source, swapped):
            plain = parse_formula(text)
            active = parse_formula(text, optimize_for_rendering=True)
            self.assertEqual(active.source, text)
            before = plain.constraints[0]
            after = active.constraints[0]
            self.assertNotEqual(ast.dump(before.left), ast.dump(after.left))
            self.assertEqual(
                ast.unparse(after.right if after.operator == ">" else after.left),
                "pi / 2",
            )
        for text in (
            "sin(x)>cos(cos(y))",
            "sin(sin(x))>cos(y)",
            "sin(sin(1/x))>cos(cos(y))",
            "sin(sin(x))>=cos(cos(y))",
            "sin(sin(x))>cos(cos(y));y<0",
        ):
            self.assertEqual(
                [ast.dump(r.left) for r in parse_formula(text).constraints],
                [ast.dump(r.left) for r in parse_formula(text, optimize_for_rendering=True).constraints],
            )
        renderer = ProgressiveRenderer(
            "x=0", width=16, height=16, library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        for x,y,expected in ((0,0,0),(1.57,0,1),(-1.57,0,0),(1.57,1.57,0)):
            for text in (source, swapped):
                result = _formula_relation(
                    parse_formula(text, optimize_for_rendering=True),
                    renderer.ops.point(x), renderer.ops.point(y), renderer.ops,
                )
                self.assertEqual((result.lo,result.hi),(expected,expected))

    def test_bounded_triangle_wave_only_rewrites_proven_range(self):
        import ast

        from relgraph_render._engine.formulas.model import parse_formula

        def source(u, other=None):
            m = f"mod({u},4)"
            n = m if other is None else f"mod({other},4)"
            return f"1/x<max(min({m},2-{n}),{m}-4)"

        def wave(a):
            return f"(abs(mod({a},4)-2)-1)"

        terms = [wave("x"), wave("y"), wave("x-y")]
        admissible = "+".join(terms)
        cases = (
            (source(admissible), True),
            (source("+".join(terms+[wave("x+y")])), False),
            (source(admissible, "+".join([*terms[:2], wave("x+y")])), False),
            (source("+".join([*terms[:2], wave("1/x")])), False),
        )
        for formula, changed in cases:
            with self.subTest(formula=formula):
                plain = parse_formula(formula).constraints[0]
                active = parse_formula(formula, optimize_for_rendering=True).constraints[0]
                self.assertEqual(ast.unparse(plain.left), ast.unparse(active.left))
                self.assertEqual(ast.unparse(plain.right) != ast.unparse(active.right), changed)

    def test_bounded_triangle_wave_exact_points(self):
        from relgraph_render._engine.evaluation.functions.core import _eval_expr_set
        from relgraph_render._engine.formulas.model import parse_formula

        renderer = ProgressiveRenderer(
            "x=0", width=16, height=16,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        ops = renderer.ops
        # Unrelated phases can yield u below -1; the second tent is required.
        u = "(abs(mod(x,4)-2)-1)+(abs(mod(y,4)-2)-1)+(abs(mod(2,4)-2)-1)"
        m = f"mod({u},4)"
        s = f"0<max(min({m},2-{m}),{m}-4)"
        plain = parse_formula(s).constraints[0].right
        active = parse_formula(s, optimize_for_rendering=True).constraints[0].right
        for x, y, expected in ((2,2,1), (1,1,-1), (0,1,0), (0,0,1), (-.5,-.5,0)):
            for expr in (plain, active):
                out = _eval_expr_set(expr, ops.point(x), ops.point(y), ops)
                self.assertEqual([(b.interval.lo,b.interval.hi) for b in out.branches],
                                 [(expected,expected)])

    def test_bounded_production_snapshots_and_counters(self):
        data = capture(os.environ["RELGRAPH_TEST_LIBRARY"])
        digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        # The four reversed equalities use the coordinate-first strip
        # schedule at every budget, retaining their authored source hashes.
        self.assertEqual(
            digest, "bd672df7575c28a02881c56e3dadca188d20ba59f5025db806117f9948065465"
        )

    def test_bounded_singleton_failure_does_not_repeat_on_same_box(self):
        from unittest.mock import patch
        from relgraph_render._engine.evaluation import linear_pieces as pieces
        from relgraph_render._engine.intervals.core import _BOOL_MAYBE
        from relgraph_render._engine.formulas.model import parse_formula

        renderer = ProgressiveRenderer(
            "sqrt(abs(x+y))=sin(x)+cos(y)", width=16, height=16,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        ops = renderer.ops
        for source, box, decline in (
            ("sqrt(abs(x+y))=sin(x)+cos(y)", (-2, -1.5, 1, 1.5), "mixed_unary_domain"),
            ("sqrt(abs(x+y))=sin(x)+cos(y)", (-1, -.5, -2, -1.5), "numeric_bounds"),
            ("sqrt(abs(x*y))=1/2", (0, .5, 0, .5), "polynomial_primitive_chart"),
        ):
            with self.subTest(decline=decline):
                r = parse_formula(source).alternatives[0][0]
                x, y = ops.make(*box[:2]), ops.make(*box[2:])
                receipt = []
                value = pieces._linear_piece_refinement(
                    r, x, y, ops, True, _BOOL_MAYBE, receipt,
                )
                self.assertEqual((value.lo, value.hi), (0, 1))
                self.assertEqual([item.decline for item in receipt], [decline])
                self.assertFalse(pieces._linear_piece_alternative_is_absent((r,), x, y, ops))
                with patch.object(
                    pieces, "_linear_piece_attempt", wraps=pieces._linear_piece_attempt
                ) as build:
                    self.assertFalse(pieces._linear_piece_alternative_is_absent(
                        (r,), x, y, ops, receipt=receipt,
                    ))
                    self.assertEqual(build.call_count, 0)
                    self.assertFalse(pieces._linear_piece_alternative_is_absent(
                        (r,), x, y, ops, receipt=receipt,
                    ))
                    self.assertEqual(build.call_count, 1)
                pieces._linear_piece_refinement(r, x, y, ops, True, _BOOL_MAYBE, receipt)
                with patch.object(
                    pieces, "_linear_piece_attempt", wraps=pieces._linear_piece_attempt
                ) as build:
                    pieces._linear_piece_alternative_is_absent(
                        (r,), ops.make(x.lo, x.hi + .125), y, ops, receipt=receipt,
                    )
                    self.assertEqual(build.call_count, 1)

    def test_mixed_trig_product_only_suppresses_uniform_attempt(self):
        from unittest.mock import patch
        from relgraph_render._engine.evaluation import linear_pieces as pieces
        from relgraph_render._engine.formulas.model import parse_formula
        from relgraph_render._engine.intervals.core import _BOOL_MAYBE

        def renderer():
            return ProgressiveRenderer(
                "x=0", width=16, height=16,
                library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
            )

        owner, other = renderer(), renderer()
        ops = owner.ops
        r = parse_formula("sin(x)*cos(y)*cos(x+y)>0").alternatives[0][0]
        x, y = ops.make(-.25, .25), ops.make(-.125, .125)
        receipt = []
        with patch.object(pieces, "_linear_piece_attempt", return_value=None) as build:
            out = pieces._linear_piece_refinement(r, x, y, ops, True, _BOOL_MAYBE, receipt)
            self.assertEqual((out.lo, out.hi), (0, 1))
            build.assert_not_called()
            self.assertEqual(len(receipt), 1)
            self.assertIsNone(receipt[0].attempt)
            local = receipt[:]
            self.assertFalse(pieces._linear_piece_alternative_is_absent(
                (r,), x, y, ops, receipt=local,
            ))
            build.assert_not_called()

            for constraints, xx, evaluator in (
                ((r,), ops.make(-.25, .375), ops),
                ((r,), x, other.ops),
                ((r, r), x, ops),
            ):
                self.assertFalse(pieces._linear_piece_reuse_nonabsence(
                    receipt[:], constraints, xx, y, evaluator,
                ))

            for source, lo, hi in (
                ("sin(x)*cos(y)*cos(x+y)>0", .125, .25),
                ("sin(1/x)*cos(y)*cos(x+y)>0", 0., 0.),
                ("sin(x)*cos(y)>0", -.25, .25),
                ("sin(x)*cos(y)*cos(x+y)>=0", -.25, .25),
            ):
                with self.subTest(source=source, bounds=(lo, hi)):
                    other_relation = parse_formula(source).alternatives[0][0]
                    pieces._linear_piece_refinement(
                        other_relation, ops.make(lo, hi), y, ops, True, _BOOL_MAYBE, receipt,
                    )
                    build.assert_called_once()
                    build.reset_mock()
                    self.assertEqual(receipt, [])

    def test_mixed_minmax_phase_requires_two_defined_opposite_witnesses(self):
        from unittest.mock import patch
        from relgraph_render._engine.evaluation import linear_pieces as pieces
        from relgraph_render._engine.formulas.model import parse_formula
        from relgraph_render._engine.intervals.core import _BOOL_MAYBE

        renderer = ProgressiveRenderer(
            "x=0", width=16, height=16,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        ops = renderer.ops
        y = ops.make(.25, .5)
        receipt = []
        for source in ("sin(min(x,y))>0", "cos(max(x,y))<1/2"):
            r = parse_formula(source).alternatives[0][0]
            x = ops.make(-.5, 1.5)
            with self.subTest(source=source), patch.object(
                pieces, "_linear_piece_attempt", return_value=None
            ) as build:
                value = pieces._linear_piece_refinement(
                    r, x, y, ops, True, _BOOL_MAYBE, receipt,
                )
                self.assertEqual((value.lo, value.hi), (0, 1))
                self.assertEqual(len(receipt), 1)
                self.assertIsNone(receipt[0].attempt)
                self.assertFalse(pieces._linear_piece_alternative_is_absent(
                    (r,), x, y, ops, receipt=receipt[:],
                ))
                build.assert_not_called()
                self.assertFalse(pieces._linear_piece_reuse_nonabsence(
                    receipt[:], (r,), ops.make(-.5, 2), y, ops,
                ))

        for source, lo, hi in (
            ("sin(min(x,y))>0", .125, .25),  # Uniform, no false witness.
            ("sin(min(1/x,y))>0", 0., .25),  # Undefined samples are not false.
            ("sin(min(x,y))>=0", -.5, .5),  # Closed inequality not admitted.
            ("sin(x*y)+max(x,y)>0", -.5, .5),  # Selection not in the angle.
            ("sin(max(x,y,0))>0", -.5, .5),  # Variadic selection not admitted.
        ):
            with self.subTest(source=source), patch.object(
                pieces, "_linear_piece_attempt", return_value=None
            ) as build:
                r = parse_formula(source).alternatives[0][0]
                pieces._linear_piece_refinement(
                    r, ops.make(lo, hi), y, ops, True, _BOOL_MAYBE, receipt,
                )
                build.assert_called_once()
                self.assertEqual(receipt, [])

    def test_mixed_minmax_phase_preserves_progress_and_mask(self):
        from unittest.mock import patch
        from relgraph_render._engine.evaluation import linear_pieces as pieces
        from relgraph_render.contract import ProgressiveSessionScheduling

        def replay():
            backend = PythonProgressiveSessionBackend(
                os.environ["RELGRAPH_TEST_LIBRARY"]
            )
            session = backend.create_interactive(
                ProgressiveSessionRequest(
                    "sin(min(x,y))>cos(max(x,y))/4",
                    bounds=(-1., 1., -1., 1.), width=24, height=24,
                    max_subdivision_depth=3,
                    scheduling=ProgressiveSessionScheduling.PREVIEW_THEN_REFINE,
                ),
                control=lambda: None,
            )
            try:
                return [
                    progressive_session_snapshot_document(
                        session.advance(ProgressiveSessionAdvance(budget))
                    )
                    for budget in (1, 7, 31, 128, 256)
                ]
            finally:
                session.close()

        with patch.object(
            pieces, "_is_mixed_truth_probe_candidate",
            side_effect=pieces._is_bounded_trig_sign_product,
        ):
            baseline = replay()
        self.assertEqual(replay(), baseline)

    def test_circle_mask_against_exact_cell_geometry(self):
        renderer = ProgressiveRenderer(
            "x*x+y*y = 1",
            width=16,
            height=16,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        renderer.refine_budget(
            max_regions=4096, max_boxes=4096, time_budget_seconds=float("inf")
        )
        raster = renderer.snapshot()
        self.assertGreater(raster.data.count(1), 0)
        for row in range(16):
            for col in range(16):
                xs = [Fraction(-3, 2) + Fraction(3 * i, 16) for i in (col, col + 1)]
                ys = [Fraction(-3, 2) + Fraction(3 * i, 16) for i in (row, row + 1)]

                def extrema(v):
                    squares = [x * x for x in v]
                    return (
                        Fraction(0) if v[0] <= 0 <= v[1] else min(squares),
                        max(squares),
                    )

                xmin, xmax = extrema(xs)
                ymin, ymax = extrema(ys)
                state = raster.data[(15 - row) * 16 + col]
                if state == 1:
                    self.assertTrue(xmin + ymin <= 1 <= xmax + ymax)
                if state == 0:
                    self.assertFalse(xmin + ymin < 1 < xmax + ymax)


if __name__ == "__main__":
    unittest.main()


class RegionPieceAdmissionTests(unittest.TestCase):
    def test_periodic_retry_and_full_success_reset(self):
        from relgraph_render.renderer import Ternary, _RegionPieceAdmission

        band = _RegionPieceAdmission()
        for _ in range(8):
            self.assertFalse(band.deferred)
            band.observe(Ternary.UNDECIDED)
        for _ in range(31):
            self.assertTrue(band.deferred)
            band.observe(Ternary.UNDECIDED)
        self.assertFalse(band.deferred)
        band.observe(Ternary.ABSENT)
        self.assertEqual((band.misses, band.remaining), (0, 0))
        for _ in range(7):
            band.observe(Ternary.UNDECIDED)
        self.assertFalse(band.deferred)


@unittest.skipUnless(
    os.environ.get("RELGRAPH_TEST_LIBRARY"), "explicit public kernel required"
)
class RegionPieceRendererTests(unittest.TestCase):
    def make_renderer(self):
        # Left-hand side is identically zero, but the optional piece proof is
        # needed to certify this whole box before subdivisions.
        return ProgressiveRenderer(
            "(abs(x)+y)^2-abs(x)^2-2*abs(x)*y-y*y>1/16",
            bounds=(-1, 1, -1, 1),
            width=4,
            height=4,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
            preview=True,
        )

    def test_deferring_a_useful_piece_only_yields_undecided(self):
        from relgraph_render.renderer import Ternary

        q = self.make_renderer()
        for defer, expected in ((True, Ternary.UNDECIDED), (False, Ternary.ABSENT)):
            with self.subTest(defer=defer):
                x, y = q.ops.make(-1, 1), q.ops.make(-1, 1)
                self.assertEqual(q._classify_box(
                    x, y, allow_existence_proof=False,
                    allow_mod_phase_section_absence=False,
                    defer_optional_pieces=defer,
                ), expected)

    def test_scope_is_per_renderer_and_interruption_does_not_consume_it(self):
        from unittest.mock import patch
        from relgraph_render.contract import ProgressiveSessionInterrupted
        from relgraph_render.renderer import Ternary, _Region

        q = self.make_renderer()
        other = self.make_renderer()
        region = _Region(0, 4, 0, 4, 0)
        band = q._region_piece_bands[0]
        for _ in range(8):
            band.observe(Ternary.UNDECIDED)
        self.assertFalse(q._region_piece_bands[1].deferred)
        self.assertFalse(other._region_piece_bands[0].deferred)
        with (
            patch.object(q, "_try_early_cheap_region", return_value=False),
            patch.object(q, "_refine_axis_region", return_value=False),
            patch.object(q, "_classify_box", side_effect=ProgressiveSessionInterrupted) as classify,
        ):
            with self.assertRaises(ProgressiveSessionInterrupted):
                q._refine_region_inner(region, None)
        self.assertTrue(classify.call_args.kwargs["defer_optional_pieces"])
        self.assertEqual(band.remaining, 31)
        self.assertEqual(q.snapshot().data.count(Ternary.UNDECIDED), 16)
