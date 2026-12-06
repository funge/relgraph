# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Original headless lifecycle and scheduling controls; no application/native load."""

import unittest
import subprocess
import sys
import os
from pathlib import Path
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

from relgraph_render.contract import (
    ProgressiveSessionAdvance as Budget,
    ProgressiveSessionClosedError,
    ProgressiveSessionInterrupted,
    ProgressiveSessionProvenance,
    ProgressiveSessionState as State,
)
from relgraph_render.raster import Raster
from relgraph_render.scheduler import drain_pixel_jobs
from relgraph_render.session import _PythonRendererSession


class Renderer:
    _interactive = False
    _render_phase = "full"

    def __init__(self):
        self.ops = SimpleNamespace(_cooperative_wait_seconds=0.0)
        self.data = bytes([2, 2])
        self.calls = []
        self.rasters = []
        self.failure = None
        self.current = SimpleNamespace(
            pending_regions=1,
            active_pixels=0,
            complete=False,
            undecided=2,
            direct_present_classifications=0,
            semantic_chart_proofs=0,
            fallback_chart_proofs=0,
            direct_absent_classifications=0,
            undecided_classifications=0,
            region_subdivisions=0,
            pixel_box_subdivisions=0,
        )

    def stats(self):
        return self.current

    def snapshot(self):
        raster = Raster(2, 1, (-1.0, 1.0, -1.0, 1.0), self.data)
        self.rasters.append(raster)
        return raster

    def refine_budget(self, **kwargs):
        self.calls.append(kwargs)
        if self.failure:
            self.data = bytes([0, 0])
            raise self.failure
        if kwargs["max_regions"] or kwargs["max_boxes"]:
            self.data = bytes([0, 1])
            self.current = SimpleNamespace(
                **{
                    **vars(self.current),
                    "complete": True,
                    "undecided": 0,
                    "pending_regions": 0,
                    "direct_absent_classifications": 1,
                    "direct_present_classifications": 1,
                }
            )
        return self.snapshot()

    def request_refinement(self):
        self._render_phase = "refine"


def session(renderer):
    return _PythonRendererSession(
        renderer,
        ProgressiveSessionProvenance(
            "original-test",
            "x = 0",
            "fixture",
            (-1.0, 1.0, -1.0, 1.0),
            2,
            1,
            None,
            None,
            "strict",
        ),
    )


class Queue:
    def __init__(self, indices=(99, 3, 5)):
        self._active_pixels = deque(indices)
        self._pixel_jobs = {3, 5}
        self._pixel_job_position = 0
        self.calls = []

    def _process_pixel_job(self, index, **kwargs):
        self.calls.append((index, kwargs))
        self._pixel_jobs.remove(index)
        return 1


class SessionTests(unittest.TestCase):
    def test_import_without_application_or_native_loader(self):
        source = """
import ctypes, sys
ctypes.CDLL = lambda *a, **k: (_ for _ in ()).throw(AssertionError('native load'))
import relgraph_render.contract, relgraph_render.session, relgraph_render.scheduler
assert not any(n == 'graphing' or n.startswith('graphing.') for n in sys.modules)
"""
        result = subprocess.run(
            [sys.executable, "-c", source],
            cwd="/",
            env={
                **os.environ,
                "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "python"),
            },
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_zero_budget_completion_identity_and_closed_contract(self):
        renderer = Renderer()
        s = session(renderer)
        first = s.snapshot()
        yielded = s.advance(Budget(0))
        self.assertEqual(first.raster, yielded.raster)
        self.assertEqual(yielded.counts.budget_yields, 1)
        done = s.advance(Budget(2))
        self.assertEqual(done.state, State.COMPLETE)
        self.assertEqual((done.absent, done.present, done.undecided), (1, 1, 0))
        self.assertEqual(done.counts.classification_attempts, 2)
        self.assertEqual(s.cancel(), done)
        self.assertEqual(s.advance(Budget(9)), done)
        self.assertEqual(len(renderer.calls), 2)
        s.close()
        with self.assertRaises(ProgressiveSessionClosedError):
            s.snapshot()

    def test_advance_commits_exactly_one_immutable_raster(self):
        for interactive in (False, True):
            with self.subTest(interactive=interactive):
                renderer = Renderer()
                renderer._interactive = interactive
                s = session(renderer)
                initial = renderer.rasters[0]
                yielded = s.advance(Budget(0))
                self.assertIs(yielded.raster, renderer.rasters[1])
                self.assertEqual(len(renderer.rasters), 2)
                done = s.advance(Budget(2))
                self.assertIs(done.raster, renderer.rasters[2])
                self.assertEqual(len(renderer.rasters), 3)
                self.assertEqual(done.state, State.COMPLETE)
                self.assertEqual(initial.data, bytes((2, 2)))
                self.assertEqual(yielded.raster.data, initial.data)
                self.assertEqual(done.raster.data, bytes((0, 1)))

    def test_interruption_returns_prior_safe_snapshot_and_no_retry(self):
        renderer = Renderer()
        s = session(renderer)
        before = s.snapshot()
        renderer.failure = ProgressiveSessionInterrupted()
        cancelled = s.advance(Budget(1))
        self.assertEqual(cancelled, replace(before, state=State.CANCELLED))
        self.assertNotEqual(renderer.snapshot(), cancelled.raster)
        self.assertEqual(s.advance(Budget(99)), cancelled)
        self.assertEqual(len(renderer.calls), 1)

    def test_exception_is_not_cancellation_and_exhaustion_stays_unknown(self):
        renderer = Renderer()
        s = session(renderer)
        failure = ValueError("original failure")
        renderer.failure = failure
        with self.assertRaises(ValueError) as caught:
            s.advance(Budget(1))
        self.assertIs(caught.exception, failure)
        renderer.failure = None
        renderer.current.complete = True
        self.assertEqual(s.snapshot().state, State.EXHAUSTED)
        self.assertEqual(s.snapshot().counts.pixel_exhausted_regions, 2)

    def test_interactive_budget_and_paused_accounting(self):
        renderer = Renderer()
        renderer._interactive = True
        s = session(renderer)
        s.record_paused_wait(0.125)
        self.assertEqual(renderer.ops._cooperative_wait_seconds, 0.125)
        s.advance(Budget(1, 0.5))
        self.assertEqual(
            renderer.calls,
            [
                dict(
                    max_regions=1,
                    max_boxes=1,
                    max_work_quanta=1,
                    time_budget_seconds=0.5,
                )
            ],
        )
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                s.record_paused_wait(bad)

    def test_scheduler_stale_jobs_limits_positions_and_deadlines(self):
        q = Queue()
        self.assertEqual(
            drain_pixel_jobs(
                q, clock=lambda: 0.0, box_quantum=1, max_boxes=2, job_limit=1
            ),
            0,
        )
        self.assertEqual(list(q._active_pixels), [3, 5])
        self.assertEqual(
            drain_pixel_jobs(q, clock=lambda: 0.0, box_quantum=1, max_boxes=1), 1
        )
        self.assertEqual(
            q.calls,
            [
                (
                    3,
                    dict(
                        max_boxes=1,
                        deadline=None,
                        job_position=1,
                        active_queue_length=2,
                    ),
                )
            ],
        )
        self.assertEqual(
            drain_pixel_jobs(q, clock=lambda: 2.0, box_quantum=1, deadline=1.0), 0
        )
        self.assertEqual(list(q._active_pixels), [5])
        self.assertEqual(
            drain_pixel_jobs(q, clock=lambda: 1.0, box_quantum=1, deadline=1.0), 1
        )
        self.assertEqual(q._pixel_job_position, 3)

    def test_unlimited_drain_and_budget_admission(self):
        q = Queue((3,))
        self.assertEqual(drain_pixel_jobs(q, clock=lambda: 0.0, box_quantum=1), 1)
        self.assertIsNone(q.calls[0][1]["max_boxes"])
        for bad in (True, 1.5):
            with self.assertRaises(TypeError):
                Budget(bad)
        with self.assertRaises(ValueError):
            Budget(-1)
        for bad in (-1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                Budget(1, bad)


if __name__ == "__main__":
    unittest.main()
