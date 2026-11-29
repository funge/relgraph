# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Original controls for bounded box traversal; no geometric proof policy."""

import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from relgraph_render.logic import Ternary as T
from relgraph_render.pixel_refinement import refine_pixel_boxes, PixelStep


@dataclass
class Box:
    name: str
    depth: int


def run(pending, **overrides):
    options = dict(
        processed=0,
        unresolved=False,
        max_boxes=None,
        deadline=None,
        limits=SimpleNamespace(max_subdivision_depth=None),
        clock=lambda: 0.0,
        classify=lambda box, length: T.ABSENT,
        split=lambda box: [],
        subdivided=lambda: None,
        on_present=lambda: None,
    )
    options.update(overrides)
    return refine_pixel_boxes(pending, **options)


class PixelRefinementTests(unittest.TestCase):
    def test_unresolved_child_survives_yield_and_remaining_absence(self):
        pending = [Box("absent", 0), Box("unknown", 0)]
        first = run(pending, max_boxes=1, classify=lambda b, n: T.UNDECIDED)
        self.assertEqual(first, PixelStep(1, True, False))
        self.assertEqual([b.name for b in pending], ["absent"])
        self.assertEqual(
            run(pending, unresolved=first.unresolved), PixelStep(1, True, False)
        )
        self.assertEqual(pending, [])

    def test_presence_callback_runs_before_return_and_dominates_unresolved(self):
        pending = [Box("later", 0), Box("present", 0)]
        calls = []
        result = run(
            pending,
            unresolved=True,
            classify=lambda b, n: T.PRESENT,
            on_present=lambda: calls.append(tuple(b.name for b in pending)),
        )
        self.assertEqual(result, PixelStep(1, True, True))
        self.assertEqual(calls, [("later",)])

    def test_zero_remaining_budget_still_promotes_before_yield(self):
        shallow, deep = Box("shallow", 0), Box("deep", 8)
        pending = [shallow, deep]
        result = run(
            pending,
            processed=2,
            max_boxes=2,
            deadline=0.0,
            clock=lambda: self.fail("clock after deterministic cap"),
            classify=lambda b, n: self.fail("classification after cap"),
        )
        self.assertEqual(result, PixelStep(2, False, False))
        self.assertIs(pending[-1], shallow)

    def test_deadline_boundary_and_queue_lengths(self):
        pending = [Box("second", 0), Box("first", 0)]
        clock = iter([1.0, 2.0])
        calls = []

        def classify(box, length):
            calls.append((box.name, length))
            return T.ABSENT

        self.assertEqual(
            run(pending, deadline=1.0, clock=lambda: next(clock), classify=classify),
            PixelStep(1, False, False),
        )
        self.assertEqual(calls, [("first", 2)])
        self.assertEqual([b.name for b in pending], ["second"])

    def test_depth_limit_is_read_live_after_classification(self):
        limits = SimpleNamespace(max_subdivision_depth=None)

        def classify(box, length):
            limits.max_subdivision_depth = 0
            return T.UNDECIDED

        result = run(
            [Box("root", 0)],
            limits=limits,
            classify=classify,
            split=lambda b: self.fail("depth-capped split"),
        )
        self.assertEqual(result, PixelStep(1, True, False))

    def test_split_counter_order_and_lifo_children(self):
        pending = [Box("root", 0)]
        events = []

        def classify(box, length):
            events.append(("classify", box.name, length))
            return T.ABSENT if box.depth else T.UNDECIDED

        def split(box):
            events.append(("split", box.name))
            return [Box("a", 1), Box("b", 1)]

        def subdivided():
            events.append(("count", len(pending)))

        self.assertEqual(
            run(pending, classify=classify, split=split, subdivided=subdivided),
            PixelStep(3, False, False),
        )
        self.assertEqual(
            events,
            [
                ("classify", "root", 1),
                ("split", "root"),
                ("count", 0),
                ("classify", "b", 2),
                ("classify", "a", 1),
            ],
        )

    def test_unsplittable_is_unresolved_without_counter_or_presence(self):
        result = run(
            [Box("root", 0)],
            classify=lambda b, n: T.UNDECIDED,
            subdivided=lambda: self.fail("unsplit counted"),
            on_present=lambda: self.fail("unproven presence"),
        )
        self.assertEqual(result, PixelStep(1, True, False))

    def test_callback_exception_propagates_without_new_recovery(self):
        class Stop(BaseException):
            pass

        stop = Stop()
        pending = [Box("deferred", 0), Box("active", 0)]

        def classify(box, length):
            raise stop

        with self.assertRaises(Stop) as raised:
            run(pending, classify=classify)
        self.assertIs(raised.exception, stop)
        self.assertEqual([b.name for b in pending], ["deferred"])

    def test_present_callback_failure_is_not_swallowed(self):
        failure = RuntimeError("finish")

        def finish():
            raise failure

        with self.assertRaises(RuntimeError) as raised:
            run([Box("root", 0)], classify=lambda b, n: T.PRESENT, on_present=finish)
        self.assertIs(raised.exception, failure)


if __name__ == "__main__":
    unittest.main()
