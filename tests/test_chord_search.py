# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest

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
        self.assertIsNotNone(session._renderer._chord_search)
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

    def test_specialized_and_compound_relations_remain_on_existing_routes(self):
        for expression in (
            "y=sin(sin(x))",
            "sin(x)=cos(y)",
            "sin(sin(x+y))>1/4",
            "sin(sin(x+y))=1/4 or x=y",
        ):
            with self.subTest(expression=expression):
                self.assertIsNone(self.session(expression)._renderer._chord_search)
