# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Original traversal order, ownership and interruption controls."""

import unittest
from dataclasses import dataclass
from relgraph_render.traversal import (
    _Region,
    _split_region,
    _spread_stride,
    _promote_shallow_pixel_box,
    fast_forward_regions_to_pixel_jobs,
)


class Host:
    def __init__(self, dependency="xy", width=4, height=4, reject=()):
        self._formula_dependency = dependency
        self.width = width
        self.height = height
        self.calls = []
        self.reject = set(reject)
        self.failure = None

    def _activate_pixel_job(self, col, row, *, owner=None):
        self.calls.append((col, row, owner))
        if self.failure is not None and len(self.calls) == 3:
            raise self.failure
        return (col, row) not in self.reject


class TraversalTests(unittest.TestCase):
    def test_split_preserves_order_depth_and_axis_ownership(self):
        self.assertEqual(
            _split_region(_Region(0, 4, 0, 4, 2)),
            [
                _Region(0, 2, 0, 2, 3),
                _Region(2, 4, 0, 2, 3),
                _Region(2, 4, 2, 4, 3),
                _Region(0, 2, 2, 4, 3),
            ],
        )
        self.assertEqual(
            _split_region(_Region(0, 4, 0, 4), dependency="x"),
            [_Region(0, 2, 0, 4, 1), _Region(2, 4, 0, 4, 1)],
        )
        self.assertEqual(
            _split_region(_Region(0, 4, 0, 4), dependency="y"),
            [_Region(0, 4, 0, 2, 1), _Region(0, 4, 2, 4, 1)],
        )
        self.assertEqual(_split_region(_Region(1, 1, 0, 3)), [])
        self.assertEqual(_split_region(_Region(1, 2, 1, 2)), [_Region(1, 2, 1, 2, 1)])

    def test_pixel_activation_exact_spatial_order_and_rejection_count(self):
        h = Host(reject={(2, 2)})
        self.assertEqual(
            fast_forward_regions_to_pixel_jobs(h, [_Region(0, 4, 0, 4)]), 15
        )
        expected = [
            (0, 0),
            (2, 0),
            (0, 2),
            (2, 2),
            (1, 0),
            (3, 0),
            (1, 2),
            (3, 2),
            (0, 1),
            (2, 1),
            (0, 3),
            (2, 3),
            (1, 1),
            (3, 1),
            (1, 3),
            (3, 3),
        ]
        self.assertEqual(h.calls, [(x, y, None) for x, y in expected])

    def test_strip_owners_and_area_counts(self):
        h = Host("x", 4, 2, reject={(2, 0)})
        self.assertEqual(
            fast_forward_regions_to_pixel_jobs(h, [_Region(0, 4, 0, 2, 9)]), 6
        )
        self.assertEqual(
            h.calls, [(x, 0, _Region(x, x + 1, 0, 2)) for x in (0, 2, 1, 3)]
        )
        h = Host("y", 3, 4)
        self.assertEqual(
            fast_forward_regions_to_pixel_jobs(h, [_Region(0, 3, 0, 4)]), 12
        )
        self.assertEqual(
            h.calls, [(0, y, _Region(0, 3, y, y + 1)) for y in (0, 2, 1, 3)]
        )

    def test_depth_fairness_retains_objects_and_eight_level_threshold(self):
        @dataclass
        class Box:
            depth: int

        first, second = Box(0), Box(7)
        pending = [first, second]
        _promote_shallow_pixel_box(pending)
        self.assertIs(pending[0], first)
        second.depth = 8
        _promote_shallow_pixel_box(pending)
        self.assertIs(pending[0], second)
        self.assertIs(pending[1], first)
        _promote_shallow_pixel_box([])

    def test_stride_boundaries(self):
        for count, batch, expected in [
            (0, 3, 1),
            (3, 0, 1),
            (1, 9, 1),
            (8, 3, 3),
            (9, 3, 3),
            (10, 3, 4),
        ]:
            self.assertEqual(_spread_stride(count, batch), expected)

    def test_interruption_propagates_at_original_activation_boundary(self):
        class Stop(BaseException):
            pass

        h = Host()
        failure = Stop()
        h.failure = failure
        with self.assertRaises(Stop) as caught:
            fast_forward_regions_to_pixel_jobs(h, [_Region(0, 4, 0, 4)])
        self.assertIs(caught.exception, failure)
        self.assertEqual(h.calls, [(0, 0, None), (2, 0, None), (0, 2, None)])

    def test_region_iterable_is_consumed_once_before_activation(self):
        h = Host()
        events = []

        def regions():
            events.append("first")
            yield _Region(0, 1, 0, 1)
            events.append("second")
            yield _Region(1, 2, 0, 1)

        original = h._activate_pixel_job

        def activate(*args, **kwargs):
            self.assertEqual(events, ["first", "second"])
            return original(*args, **kwargs)

        h._activate_pixel_job = activate
        self.assertEqual(fast_forward_regions_to_pixel_jobs(h, regions()), 2)


if __name__ == "__main__":
    unittest.main()
