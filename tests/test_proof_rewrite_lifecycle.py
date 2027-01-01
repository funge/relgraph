# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded-session controls for the original-grid phase proof experiment."""

import math
import os
import unittest
from dataclasses import replace
from decimal import Decimal
from threading import Event, Thread
from unittest.mock import patch

from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.proofs import core
from relgraph_render.backend import PythonProgressiveSessionBackend
from relgraph_render.contract import (
    ProgressiveSessionAdvance,
    ProgressiveSessionInterrupted,
    ProgressiveSessionRequest,
    ProgressiveSessionScheduling,
    ProgressiveSessionState,
)

_WAVE = "abs(sin(sqrt(x^2+y^2)))=abs(cos(x))"


@unittest.skipUnless(
    os.environ.get("RELGRAPH_TEST_LIBRARY"), "explicit native kernel required"
)
class PhaseLifecycleTests(unittest.TestCase):
    def make_session(
        self, source=_WAVE, control=None, width=16, height=16, bounds=(-4, 4, -4, 4)
    ):
        session = PythonProgressiveSessionBackend(
            os.environ["RELGRAPH_TEST_LIBRARY"]
        ).create(
            ProgressiveSessionRequest(
                source,
                bounds=bounds,
                width=width,
                height=height,
                scheduling=ProgressiveSessionScheduling.PREVIEW_THEN_REFINE,
            ),
            control=control,
        )
        self.addCleanup(session.close)
        return session

    def cover_owner(self):
        r = self.make_session("sin(x*y)=cos(x+y)")._renderer
        r._pending_regions.clear()
        r._next_regions.clear()
        r._region_probes.clear()
        self.assertTrue(r._activate_pixel_job(3, 4))
        owner = r._active_pixels[0]
        r._cheap_pixel_attempted.add(owner)
        return r, owner

    def advance_cover(self, r, owner):
        self.assertEqual(r._active_pixels.popleft(), owner)
        return r._advance_phase_cover(owner)

    def test_cover_requires_every_closed_child_and_charges_each_probe(self):
        r, owner = self.cover_owner()
        phase = r._trig_phase_proof
        root, = r._pixel_jobs[owner]
        before = r._undecided_classifications
        with patch.object(phase, "classify", return_value=Ternary.ABSENT) as probe:
            for _ in range(3):
                self.assertTrue(self.advance_cover(r, owner))
                self.assertEqual(r._data[owner], Ternary.UNDECIDED)
                self.assertIs(r._pixel_jobs[owner][0], root)
            self.assertTrue(self.advance_cover(r, owner))
        self.assertEqual(r._data[owner], Ternary.ABSENT)
        self.assertNotIn(owner, r._pixel_jobs)
        self.assertIsNone(r._phase_cover)
        self.assertEqual(r._undecided_classifications - before, 3)
        boxes = [call.args for call in probe.call_args_list]
        self.assertEqual(len(boxes), 4)
        self.assertTrue(all(len(box) == 2 for box in boxes))  # No inward witness.
        (x0, y0), (_, y1), (x1, _), _ = boxes
        self.assertEqual((x0.lo, x0.hi, x1.lo, x1.hi),
                         (root.x.lo, x0.hi, x0.hi, root.x.hi))
        self.assertEqual((y0.lo, y0.hi, y1.lo, y1.hi),
                         (root.y.lo, y0.hi, y0.hi, root.y.hi))

    def test_cover_interruption_retries_child_and_inconclusive_leaf_falls_back(self):
        r, owner = self.cover_owner()
        r.max_subdivision_depth = 1
        phase = r._trig_phase_proof
        with patch.object(phase, "classify", side_effect=[
            Ternary.ABSENT, ProgressiveSessionInterrupted, None,
        ]) as probe:
            self.assertTrue(self.advance_cover(r, owner))
            before = r._undecided_classifications
            with self.assertRaises(ProgressiveSessionInterrupted):
                self.advance_cover(r, owner)
            self.assertEqual(r._undecided_classifications, before)
            self.assertTrue(self.advance_cover(r, owner))
            self.assertEqual(probe.call_args_list[-1], probe.call_args_list[-2])
            self.assertFalse(self.advance_cover(r, owner))
        self.assertEqual(r._data[owner], Ternary.UNDECIDED)
        self.assertEqual(len(r._pixel_jobs[owner]), 1)
        self.assertIsNone(r._phase_cover)

    def test_phase_certificate_declines_wider_boxes_and_other_programs(self):
        first = self.make_session("sin(x)=cos(y)")._renderer._trig_phase_proof
        second = self.make_session("sin(x)=cos(y)")._renderer._trig_phase_proof
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        x = first._ops.make(0, 1.5)
        y = first._ops.make(0, 1.5)
        state, parent = first.classify_with_certificate(x, y, None, None)
        self.assertEqual(state, Ternary.UNDECIDED)
        self.assertIsNotNone(parent)
        child = first._ops.make(0, 0.25)
        restricted = first.restrict_certificate(parent, child, child)
        self.assertIsNotNone(restricted)
        self.assertEqual(restricted.targets, ())
        self.assertEqual(first.classify(child, child), Ternary.ABSENT)
        # The wider original box contains solutions; its empty child's
        # certificate must not be applied backwards to it.
        self.assertIsNone(first.restrict_certificate(restricted, x, y))
        self.assertIsNone(second.restrict_certificate(parent, child, child))
        invalid = first._ops.make(float("nan"), float("nan"))
        self.assertIsNone(first.restrict_certificate(parent, invalid, child))

    def test_sparse_region_reuses_only_targets_certified_on_its_parent(self):
        source = (
            "sin(x)=cos(y) or sin(x+1)=cos(y) or "
            "sin(x+2)=cos(y) or sin(x+3)=cos(y)"
        )
        phase = self.make_session(source)._renderer._trig_phase_proof
        other = self.make_session(source)._renderer._trig_phase_proof
        self.assertIsNotNone(phase)
        self.assertIsNotNone(other)
        ops = phase._ops
        for center in (math.pi / 2, -3 * math.pi / 2):
            with self.subTest(center=center):
                x = ops.make(center - 0.17, center + 0.13)
                y = ops.make(-0.015, 0.015)
                state, parent = phase.classify_with_certificate(x, y, None, None)
                self.assertEqual(Ternary.UNDECIDED, state)
                self.assertIsNotNone(parent)
                self.assertEqual(2, len(parent.targets))
                child = ops.make(center - 0.07, center + 0.08)
                expected = phase.classify_with_certificate(child, y, child, y)
                with patch.object(phase, "_candidate_targets", side_effect=AssertionError):
                    actual = phase.classify_with_certificate(
                        child, y, child, y, region_parent=parent
                    )
                self.assertEqual(expected, actual)
                self.assertEqual(Ternary.PRESENT, actual[0])

                # A lattice value touching one ULP-wide outer box cannot be
                # pruned, regardless of the sign of the target index.
                target = parent.targets[0][1]
                exact_target = ops.make(target.lo, target.hi)
                zero = ops.point(0)
                boundary_state, boundary_certificate = phase.classify_with_certificate(
                    exact_target, zero, None, None, region_parent=parent
                )
                self.assertEqual(Ternary.UNDECIDED, boundary_state)
                self.assertIsNotNone(boundary_certificate)
                self.assertEqual(2, len(boundary_certificate.targets))

                widened = ops.make(center - 0.27, center + 0.08)
                self.assertIsNone(phase._restrict_region_targets(parent, widened, y))
                self.assertIsNone(other._restrict_region_targets(parent, child, y))
                with patch.object(
                    phase, "_candidate_targets", wraps=phase._candidate_targets
                ) as full:
                    phase.classify_with_certificate(
                        widened, y, None, None, region_parent=parent
                    )
                    full.assert_called_once_with(widened, y)

    def phase_siblings(self, *, limit=None, record=False):
        # Three columns share one ULP. The middle column has no binary64
        # witness, but its outer box still touches a phase target.
        x = math.pi / 2
        source = " or ".join(f"sin(x+{i})=cos(y)" for i in range(4))
        r = self.make_session(
            source, width=3, height=2,
            bounds=(x, math.nextafter(x, math.inf), -1e-20, 1e-20),
        )._renderer
        r.max_subdivision_depth = limit
        r._record_classification_boxes = record
        r._region_probes.clear()
        r._refine_region_inner(r._pending_regions.popleft(), None)
        siblings = list(r._next_regions)
        self.assertEqual(len(siblings), 4)
        parent = siblings[0].phase_parent
        self.assertIsNotNone(parent)
        self.assertTrue(all(child.phase_parent is parent for child in siblings))
        phase = r._trig_phase_proof
        with patch.object(phase, "_candidate_targets", side_effect=AssertionError):
            while r._next_regions:
                r._refine_region_inner(r._next_regions.pop(), None)
        self.assertEqual(len(r._pixel_jobs), 6)
        return r

    def test_siblings_share_only_matching_axes_and_restrict_their_own_boxes(self):
        r = self.phase_siblings()
        roots = [r._pixel_jobs[i][0] for i in range(6)]
        for root in roots:
            self.assertTrue(r._trig_phase_proof.matches_box(root.phase_parent, root.x, root.y))
        self.assertIs(roots[1].x, roots[4].x)
        self.assertIs(roots[1].witness_x, roots[4].witness_x)
        self.assertTrue(r.ops.is_empty(roots[1].witness_x))
        self.assertFalse(r.ops.is_empty(roots[1].x))
        self.assertIs(roots[1].y, roots[2].y)
        self.assertIsNot(roots[1].y, roots[4].y)
        self.assertIsNot(roots[1].phase_parent, roots[4].phase_parent)

    def test_first_inherited_cover_probe_is_retryable(self):
        r = self.phase_siblings()
        owner = r._active_pixels[0]
        root, = r._pixel_jobs[owner]
        phase = r._trig_phase_proof
        before = r._undecided_classifications
        with patch.object(phase, "restrict_certificate", side_effect=ProgressiveSessionInterrupted):
            with self.assertRaises(ProgressiveSessionInterrupted):
                self.advance_cover(r, owner)
        self.assertNotIn(owner, r._cheap_pixel_attempted)
        self.assertEqual(before, r._undecided_classifications)
        self.assertIsNone(r._phase_cover)
        with patch.object(phase, "restrict_certificate", wraps=phase.restrict_certificate) as probe:
            self.assertTrue(self.advance_cover(r, owner))
            self.assertIs(probe.call_args.args[0], root.phase_parent)
        self.assertIn(owner, r._cheap_pixel_attempted)
        self.assertEqual(before + 1, r._undecided_classifications)
        self.assertEqual(r._data[owner], Ternary.UNDECIDED)

    def test_handoff_declines_foreign_proofs_changed_bounds_and_diagnostic_modes(self):
        r = self.phase_siblings()
        owner = r._active_pixels[0]
        root, = r._pixel_jobs[owner]
        other = self.phase_siblings()
        for stale in (other._pixel_jobs[owner][0], r._pixel_jobs[(owner + 3) % 6][0]):
            r._pixel_jobs[owner] = [replace(root, phase_parent=stale.phase_parent)]
            self.assertFalse(r._advance_phase_cover(owner))
            self.assertNotIn(owner, r._cheap_pixel_attempted)
            self.assertIsNone(r._phase_cover)
        for guarded in (self.phase_siblings(limit=1), self.phase_siblings(record=True)):
            self.assertTrue(all(job[0].phase_parent is None for job in guarded._pixel_jobs.values()))

    def test_phase_rich_mask_retains_alternatives_sharing_roots(self):
        # The first two alternatives have identical phase roots. A survivor
        # must retain both original relations, not just the first root owner.
        source = "sin(x)=cos(y) or cos(y)=sin(x) or sin(x+2)=cos(y)"
        r = self.make_session(source)._renderer
        phase = r._trig_phase_proof
        self.assertIsNotNone(phase)
        other = self.make_session(source)._renderer._trig_phase_proof
        self.assertIsNotNone(other)
        for center in (math.pi / 2, -3 * math.pi / 2):
            with self.subTest(center=center):
                x = r.ops.make(center - 0.02, center + 0.02)
                y = r.ops.make(-0.012, 0.012)
                state, cert = phase.classify_with_certificate(x, y, None, None)
                self.assertEqual(Ternary.UNDECIDED, state)
                self.assertEqual(0b011, phase.active_alternatives(cert, x, y))
                self.assertIsNone(other.active_alternatives(cert, x, y))
                wide = r.ops.make(center - 0.03, center + 0.02)
                self.assertIsNone(phase.active_alternatives(cert, wide, y))
                self.assertIsNone(phase.active_alternatives(None, x, y))
                stock = r._classify_box(x, y, allow_existence_proof=False)
                with patch.object(
                    core, "_formula_relation", wraps=core._formula_relation
                ) as fold:
                    got = r._classify_box(
                        x, y, allow_existence_proof=False, profile_source="pixel_box"
                    )
                self.assertEqual(stock, got)
                self.assertIn(
                    0b011, [c.kwargs.get("live_phase_alternatives") for c in fold.call_args_list]
                )

    def test_unadmitted_partial_formula_does_not_prune_other_alternatives(self):
        source = (
            "sin(sqrt(x))=cos(y) or sin(x+1)=cos(y) or "
            "sin(x+2)=cos(y) or sin(x+3)=cos(y)"
        )
        r = self.make_session(source)._renderer
        self.assertIsNone(r._trig_phase_proof)
        x, y = r.ops.make(-2, -1), r.ops.make(0.2, 0.3)
        with patch.object(
            core, "_formula_relation", wraps=core._formula_relation
        ) as fold:
            r._classify_box(
                x, y, allow_existence_proof=False, profile_source="pixel_box"
            )
        self.assertTrue(fold.called)
        self.assertTrue(
            all(c.kwargs.get("live_phase_alternatives") is None for c in fold.call_args_list)
        )

    def test_centered_phase_excludes_a_correlated_target(self):
        source = (
            "sin((x+sin(y))*(sin(x)+y))="
            "cos(sin((sin(x)+cos(y))*(sin(y)-cos(x))))"
        )
        p = self.make_session(source)._renderer._trig_phase_proof
        self.assertIsNotNone(p)
        x, y = p._ops.make(4, 133 / 32), p._ops.make(2, 69 / 32)
        state, cert = p.classify_with_certificate(x, y, None, None)
        self.assertEqual(Ternary.UNDECIDED, state)
        self.assertIsNotNone(cert)
        self.assertEqual(1, len(cert.targets))
        state, cert = p.classify_with_certificate(
            x, y, None, None, tighten_phase_range=True
        )
        self.assertEqual(Ternary.ABSENT, state)
        self.assertIsNone(cert)

    def test_centered_phase_keeps_a_surviving_negative_target(self):
        source = (
            "sin((x-sin(y))*(sin(x)-y))="
            "cos(sin((sin(x)+cos(y))*(sin(y)-cos(x))))"
        )
        p = self.make_session(source)._renderer._trig_phase_proof
        self.assertIsNotNone(p)
        x, y = p._ops.make(69 / 16, 557 / 128), p._ops.make(2, 261 / 128)
        state, cert = p.classify_with_certificate(
            x, y, None, None, tighten_phase_range=True
        )
        self.assertEqual(Ternary.UNDECIDED, state)
        self.assertIsNotNone(cert)
        self.assertEqual(1, len(cert.targets))
        self.assertLess(cert.targets[0][1].hi, 0)

    def test_centered_phase_does_not_attempt_sqrt_or_nonfinite_bounds(self):
        p = self.make_session()._renderer._trig_phase_proof
        self.assertIsNotNone(p)
        x, y = p._ops.make(0, 2), p._ops.make(0, 2)
        self.assertIsNone(p._centered_range(x, y, 0))
        self.assertEqual(
            p.classify_with_certificate(x, y, None, None),
            p.classify_with_certificate(x, y, None, None, tighten_phase_range=True),
        )
        total = self.make_session("sin(x)=cos(y)")._renderer._trig_phase_proof
        self.assertIsNotNone(total)
        self.assertIsNone(total._centered_range(total._ops.make(0, math.inf), y, 0))

    def test_unusable_inheritance_falls_back_to_full_child_classifier(self):
        r, owner = self.cover_owner()
        root, = r._pixel_jobs[owner]
        phase = r._trig_phase_proof
        # Use a deliberately unrelated certificate source.
        foreign = self.make_session("sin(x)=cos(y)")._renderer._trig_phase_proof
        _, certificate = foreign.classify_with_certificate(
            foreign._ops.make(0, 2), foreign._ops.make(0, 2), None, None
        )
        self.assertIsNotNone(certificate)
        r._phase_cover_parent = (owner, certificate)
        with patch.object(phase, "classify", return_value=Ternary.UNDECIDED) as full:
            self.assertTrue(self.advance_cover(r, owner))
        full.assert_called_once()
        self.assertIs(r._pixel_jobs[owner][0], root)
        self.assertEqual(r._data[owner], Ternary.UNDECIDED)
        self.assertIsNone(r._phase_cover_parent)

    def test_interrupted_restriction_keeps_same_child_and_parent(self):
        r, owner = self.cover_owner()
        phase = r._trig_phase_proof
        _, certificate = phase.classify_with_certificate(
            phase._ops.make(-4, 4), phase._ops.make(-4, 4), None, None
        )
        self.assertIsNotNone(certificate)
        r._phase_cover_parent = (owner, certificate)
        with patch.object(phase, "restrict_certificate", side_effect=[
            ProgressiveSessionInterrupted,
            None,
        ]) as attempt, patch.object(phase, "classify", return_value=Ternary.UNDECIDED):
            before = r._undecided_classifications
            with self.assertRaises(ProgressiveSessionInterrupted):
                self.advance_cover(r, owner)
            self.assertIs(r._phase_cover_parent[1], certificate)
            self.assertEqual(r._undecided_classifications, before)
            self.assertTrue(self.advance_cover(r, owner))
        for call in attempt.call_args_list:
            self.assertIs(call.args[0], certificate)
        first, second = (call.args[1:] for call in attempt.call_args_list)
        self.assertEqual([(v.lo, v.hi) for v in first],
                         [(v.lo, v.hi) for v in second])
        self.assertIsNone(r._phase_cover_parent)
        self.assertEqual(r._undecided_classifications, before + 1)

    def test_cover_does_not_split_when_depth_zero(self):
        r, owner = self.cover_owner()
        r.max_subdivision_depth = 0
        self.assertFalse(self.advance_cover(r, owner))
        self.assertIsNone(r._phase_cover)

    def test_phase_preserves_exact_work_cap_and_cancel_freezes_snapshot(self):
        session = self.make_session()
        self.assertIsNotNone(session._renderer._trig_phase_proof)
        before = session.snapshot()
        self.assertEqual(
            session.advance(ProgressiveSessionAdvance(0)).raster, before.raster
        )
        for trial in range(256):
            if trial == 3:
                session.request_refinement()
            after = session.advance(ProgressiveSessionAdvance(1))
            delta = (
                after.counts.classification_attempts
                - before.counts.classification_attempts
            )
            self.assertIn(delta, (0, 1))
            self.assertTrue(
                all(
                    a == b or a == 2
                    for a, b in zip(before.raster.data, after.raster.data)
                )
            )
            before = after
        cancelled = session.cancel()
        self.assertEqual(cancelled.state, ProgressiveSessionState.CANCELLED)
        self.assertEqual(cancelled.raster, before.raster)
        self.assertEqual(session.advance(ProgressiveSessionAdvance(100)), cancelled)

    def test_cooperative_pause_resume_and_interrupted_cancellation(self):
        entered, resume, cancel, done = (Event() for _ in range(4))

        def control():
            if not resume.is_set():
                entered.set()
                if not resume.wait(5):
                    raise RuntimeError("resume timed out")
            if cancel.is_set():
                raise ProgressiveSessionInterrupted

        session = self.make_session(control=control)
        self.assertIsNotNone(session._renderer._trig_phase_proof)
        before = session.snapshot()
        result = []

        def run():
            try:
                result.append(session.advance(ProgressiveSessionAdvance(1)))
            finally:
                done.set()

        owner = Thread(target=run)
        owner.start()
        try:
            self.assertTrue(entered.wait(3))
            self.assertFalse(done.is_set())
        finally:
            resume.set()
            owner.join(5)
        self.assertTrue(done.is_set())
        self.assertEqual(len(result), 1)
        self.assertEqual(
            result[0].counts.classification_attempts
            - before.counts.classification_attempts,
            1,
        )
        cancel.set()
        after = session.advance(ProgressiveSessionAdvance(1))
        self.assertEqual(after.state, ProgressiveSessionState.CANCELLED)
        self.assertEqual(after.raster, result[0].raster)

    def test_selective_corners_match_full_evaluation_on_non_dyadic_edges(self):
        session = self.make_session(
            "sin(x)=cos(y) or sin(x^2+1)=cos(y^2+1) "
            "or abs(sin(sqrt(x^2+y^2)))=abs(cos(x))"
        )
        proof = session._renderer._trig_phase_proof
        self.assertIsNotNone(proof)
        ops = proof._ops

        def eager(targets, wx, wy):
            points = [
                proof._eval(ops.point(a), ops.point(b))
                for a in (wx.lo, wx.hi)
                for b in (wy.lo, wy.hi)
            ]
            for index, target in targets:
                if any(
                    p is not None and p[index].hi < target.lo for p in points
                ) and any(
                    p is not None and p[index].lo > target.hi for p in points
                ):
                    return Ternary.PRESENT
            return Ternary.UNDECIDED

        states = set()
        for y in range(-7, 7):
            for x in range(-11, 11):
                a, b, c, d = x / 3, (x + 1) / 3, y / 2, (y + 1) / 2
                xb, yb = ops.make(a, b), ops.make(c, d)
                wx = ops.make(math.nextafter(a, b), math.nextafter(b, a))
                wy = ops.make(math.nextafter(c, d), math.nextafter(d, c))
                result = proof.classify(xb, yb, wx, wy)
                with patch.object(proof, "_witness", eager):
                    self.assertEqual(result, proof.classify(xb, yb, wx, wy))
                states.add(result)
        self.assertIn(Ternary.ABSENT, states)
        self.assertIn(Ternary.PRESENT, states)
        box = ops.make(0, 2)
        one_point = ops.point(0.5)
        self.assertEqual(proof.classify(box, box, one_point, one_point), Ternary.UNDECIDED)

    def test_point_cache_uses_exact_coordinates_and_only_requested_nodes(self):
        session = self.make_session("sin(x)=cos(y) or sin(x^2+1)=cos(y^2+1)")
        proof = session._renderer._trig_phase_proof
        self.assertIsNotNone(proof)
        ops = proof._ops
        x, y = 0.5, 0.25
        delta = math.nextafter(x, math.inf)
        near = proof._point_slots(delta, y)
        values, ready = proof._point_slots(x, y)
        self.assertIs(proof._point_slots(x, y)[0], values)
        self.assertIsNot(near[0], values)
        first_root, _ = proof._roots[0]
        other_root, _ = proof._roots[-1]
        proof._witness([(0, ops.pi_multiple(1, 2))], ops.point(x), ops.point(y))
        self.assertIn(first_root, ready)
        self.assertNotIn(other_root, ready)
        self.assertEqual(values[first_root].lo, 0.25)
        self.assertFalse(near[1])
        for i in range(2050):
            proof._point_slots(float(i), y)
        self.assertEqual(proof._point_slots.cache_info().currsize, 2048)
        self.assertIsNot(proof._point_slots(x, y)[0], values)

    def test_partial_domain_admission_keeps_original_traversal(self):
        session = self.make_session("sin(sqrt(x))=cos(y)")
        self.assertIsNone(session._renderer._trig_phase_proof)

    def test_wide_phase_still_requires_a_valid_domain_and_magnitude(self):
        for formula, extent in (
            ("sin(sqrt(x))=cos(y)", 80),
            ("sin(x)=cos(y)", 2**21),
        ):
            with self.subTest(formula=formula):
                session = self.make_session(formula, bounds=(-extent, extent, -4, 4))
                self.assertIsNone(session._renderer._trig_phase_proof)

    def test_local_phase_matches_exact_lattice_on_both_sides_of_cap(self):
        # Each closed pixel intersects a solution iff one of x +/- y
        # contains a lattice line (4k+1)*pi/2. Use scaled integers and
        # independently bracket pi/2, including targets with k < 0.
        pi2 = (0x1921FB54442D18, 0x1921FB54442D19)
        for w, h, x, y, scale, cached in (
            (128, 16, 17472, 2184, 256, True),  # 24 targets per root
            (128, 16, 17536, 2192, 256, False),  # 25 targets per root
            (48, 24, 29184, 384, 384, False),  # non-dyadic cell edges
        ):
            with self.subTest(width=w, x=x, y=y, cached=cached):
                session = self.make_session(
                    "sin(x)=cos(y)",
                    width=w,
                    height=h,
                    bounds=(-x / scale, x / scale, -y / scale, y / scale),
                )
                r = session._renderer
                proof = r._trig_phase_proof
                self.assertIsNotNone(proof)
                self.assertEqual(proof._scope is not None, cached)
                if not cached:
                    # No proof from the full-width box; smaller boxes alone
                    # regain the optimization.
                    self.assertIsNone(
                        proof._candidate_targets(
                            r.ops.make(-x / scale, x / scale),
                            r.ops.make(-y / scale, y / scale),
                        )
                    )

                targets = [
                    sorted(endpoint * (4 * k + 1) * scale for endpoint in pi2)
                    for k in range(-32, 33)
                ]
                dx, dy = 2 * x // w, 2 * y // h
                expected = bytearray()
                for row in range(h):
                    yl = -y + row * dy
                    yh = yl + dy
                    for col in range(w):
                        xl = -x + col * dx
                        xh = xl + dx
                        hit = False
                        for lo, hi in ((xl + yl, xh + yh), (xl - yh, xh - yl)):
                            lo, hi = lo << 52, hi << 52
                            for a, b in targets:
                                if b < lo or a > hi:
                                    continue
                                self.assertTrue(lo < a <= b < hi)
                                hit = True
                        expected.append(int(hit))
                for _ in range(1000):
                    snap = session.advance(ProgressiveSessionAdvance(128))
                    if snap.state != ProgressiveSessionState.ACTIVE:
                        break
                self.assertEqual(snap.state, ProgressiveSessionState.COMPLETE)
                self.assertEqual(snap.raster.data, bytes(expected))

    def test_unsupported_alternatives_keep_stock_route_even_at_large_sizes(self):
        for source, width, height in (
            ("sin(x)=cos(y) or x=y", 16, 16),
            ("sin(x)=cos(y); x>0", 16, 16),
            ("sin(sqrt(x))=cos(y)", 1024, 1024),
        ):
            with self.subTest(source=source, width=width, height=height):
                session = self.make_session(source, width=width, height=height)
                self.assertIsNone(session._renderer._trig_phase_proof)

    def test_coarse_exclusion_has_the_same_work_budget_on_finer_grids(self):
        # The center square maps to [-1/4, 1/4]^2, so both x+y and
        # x-y lie in [-1/2, 1/2], which misses every (4k+1)*pi/2.
        # The full view does contain solutions; this is not a blank plot.
        for width, height in ((512, 512), (1024, 1024), (1280, 1024)):
            with self.subTest(width=width, height=height):
                session = self.make_session(
                    "sin(x)=cos(y)", width=width, height=height,
                    bounds=(-2, 2, -2, 2),
                )
                self.assertIsNotNone(session._renderer._trig_phase_proof)
                frame = session.advance(ProgressiveSessionAdvance(128))
                self.assertLessEqual(frame.counts.classification_attempts, 128)
                span = bytes([Ternary.ABSENT]) * (width // 8)
                for row in range(7 * height // 16, 9 * height // 16):
                    start = row * width + 7 * width // 16
                    self.assertEqual(frame.raster.data[start:start + len(span)], span)

    def test_single_phase_and_absolute_value_match_independent_lattice(self):
        # No cell boundary on this dyadic grid is an irrational phase target.
        for wrapped, period in ((False, 2), (True, 1)):
            with self.subTest(absolute_value=wrapped):
                source = "abs(sin(x))=abs(cos(y))" if wrapped else "sin(x)=cos(y)"
                session = self.make_session(source)
                session.request_refinement()
                snap = session.snapshot()
                for _ in range(100):
                    snap = session.advance(ProgressiveSessionAdvance(128))
                    if snap.state == ProgressiveSessionState.COMPLETE:
                        break
                pi = Decimal("3.141592653589793238462643383")
                targets = [(Decimal("0.5") + period * k) * pi for k in range(-4, 5)]
                expected = bytearray()
                for j in range(16):
                    y0 = Decimal(j) / 2 - 4
                    y1 = y0 + Decimal("0.5")
                    for i in range(16):
                        x0 = Decimal(i) / 2 - 4
                        x1 = x0 + Decimal("0.5")
                        expected.append(
                            int(
                                any(
                                    x0 + y0 < t < x1 + y1 or x0 - y1 < t < x1 - y0
                                    for t in targets
                                )
                            )
                        )
                self.assertEqual(snap.state, ProgressiveSessionState.COMPLETE)
                self.assertEqual(snap.raster.data, bytes(expected))
