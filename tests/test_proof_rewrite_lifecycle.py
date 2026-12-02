# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded-session controls for the original-grid phase proof experiment."""

import os
from decimal import Decimal
import unittest
from threading import Event, Thread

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
    def make_session(self, source=_WAVE, control=None, width=16, height=16):
        session = PythonProgressiveSessionBackend(
            os.environ["RELGRAPH_TEST_LIBRARY"]
        ).create(
            ProgressiveSessionRequest(
                source,
                bounds=(-4, 4, -4, 4),
                width=width,
                height=height,
                scheduling=ProgressiveSessionScheduling.PREVIEW_THEN_REFINE,
            ),
            control=control,
        )
        self.addCleanup(session.close)
        return session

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

    def test_partial_domain_admission_keeps_original_traversal(self):
        session = self.make_session("sin(sqrt(x))=cos(y)")
        self.assertIsNone(session._renderer._trig_phase_proof)

    def test_unsupported_alternatives_and_large_grids_keep_stock_route(self):
        for source, width, height in (
            ("sin(x)=cos(y) or x=y", 16, 16),
            ("sin(x)=cos(y); x>0", 16, 16),
            ("sin(x)=cos(y)", 513, 512),
        ):
            with self.subTest(source=source, width=width, height=height):
                session = self.make_session(source, width=width, height=height)
                self.assertIsNone(session._renderer._trig_phase_proof)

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
