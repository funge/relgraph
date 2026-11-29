# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import unittest
from collections import deque
from types import SimpleNamespace
from relgraph_render.logic import Ternary as T
from relgraph_render.traversal import _Region
from relgraph_render.waves import (
    complete_region_wave,
    prepare_region_probes,
    refine_region_probe,
)


def host():
    return SimpleNamespace(
        _interactive_generic_wave=True,
        _region_wave_resolved_pixels=0,
        _consecutive_zero_yield_region_waves=2,
        _next_regions=deque([_Region(0, 4, 0, 4)]),
        _pending_regions=deque(),
        _region_probes=deque(),
        _region_fast_forwarded_pixels=0,
        _region_wave_elapsed_seconds=3.0,
        _passes=1,
        _region_wave=2,
        _region_wave_position=4,
        _region_probe_classifications=0,
        _region_probe_successes=0,
    )


class WaveTests(unittest.TestCase):
    def complete(self, h, **kw):
        args = dict(
            blocked=lambda: False,
            should_cut=lambda: False,
            lookahead=lambda: False,
            prepare=lambda: None,
            fast_forward=lambda regions: 0,
            record=lambda n: None,
            clock=lambda: 0.0,
        )
        args.update(kw)
        complete_region_wave(h, **args)

    def probe(self, h, **kw):
        args = dict(
            classify=lambda region: T.UNDECIDED,
            fast_forward=lambda regions: 0,
            record_cut=lambda n, start: None,
            clock=lambda: 0.0,
        )
        args.update(kw)
        refine_region_probe(h, **args)

    def test_blocked_has_no_effect_or_other_callbacks(self):
        h = host()
        before = vars(h).copy()
        self.complete(
            h, blocked=lambda: True, should_cut=lambda: self.fail("blocked cut")
        )
        self.assertEqual(vars(h), before)

    def test_cut_order_and_live_threshold(self):
        h = host()
        events = []
        clock = iter([10.0, 12.0])

        def cut():
            events.append(("cut", h._consecutive_zero_yield_region_waves))
            return True

        def forward(regions):
            self.assertIs(regions, h._next_regions)
            events.append(("forward", len(regions)))
            return 16

        def record(n):
            events.append(
                (
                    "record",
                    n,
                    len(h._next_regions),
                    h._region_wave_elapsed_seconds,
                    h._passes,
                )
            )

        self.complete(
            h,
            should_cut=cut,
            fast_forward=forward,
            record=record,
            clock=lambda: next(clock),
        )
        self.assertEqual(
            events, [("cut", 3), ("forward", 1), ("record", 16, 0, 5.0, 1)]
        )
        self.assertEqual(
            (
                h._passes,
                h._region_wave,
                h._region_wave_position,
                h._region_wave_elapsed_seconds,
            ),
            (2, 3, 0, 0.0),
        )

    def test_lookahead_preserves_queue_swap_identity(self):
        h = host()
        queue = h._next_regions
        events = []
        self.complete(
            h,
            should_cut=lambda: True,
            lookahead=lambda: True,
            prepare=lambda: events.append("prepare"),
            clock=lambda: self.fail("lookahead clock"),
        )
        self.assertEqual(events, ["prepare"])
        self.assertIs(h._pending_regions, queue)
        self.assertEqual(h._next_regions, deque())

    def test_probe_selection_order_and_centers(self):
        h = host()
        h._next_regions = deque(_Region(i * 4, i * 4 + 4, 0, 4) for i in range(8))
        prepare_region_probes(h, limit=2)
        self.assertEqual(
            list(h._region_probes), [_Region(9, 10, 1, 2), _Region(25, 26, 1, 2)]
        )
        h._next_regions.clear()
        prepare_region_probes(h, limit=2)
        self.assertEqual(len(h._region_probes), 2)

    def test_success_clears_probes_without_cut(self):
        for state in (T.PRESENT, T.ABSENT):
            h = host()
            h._region_probes = deque([_Region(0, 1, 0, 1)] * 2)
            self.probe(
                h,
                classify=lambda region: state,
                fast_forward=lambda regions: self.fail("success cut"),
            )
            self.assertEqual(
                (
                    h._region_probe_classifications,
                    h._region_probe_successes,
                    h._consecutive_zero_yield_region_waves,
                ),
                (1, 1, 0),
            )
            self.assertFalse(h._region_probes)

    def test_unknown_remaining_does_not_cut(self):
        h = host()
        h._region_probes = deque([_Region(0, 1, 0, 1)] * 2)
        self.probe(h, clock=lambda: self.fail("early cut"))
        self.assertEqual(len(h._region_probes), 1)
        self.assertEqual(h._region_probe_classifications, 1)

    def test_final_unknown_cut_records_after_queue_and_counter(self):
        h = host()
        h._region_probes.append(_Region(0, 1, 0, 1))
        h._pending_regions = h._next_regions
        events = []
        self.probe(
            h,
            clock=lambda: 7.0,
            fast_forward=lambda regions: 16,
            record_cut=lambda n, start: events.append(
                (n, start, len(h._pending_regions), h._region_fast_forwarded_pixels)
            ),
        )
        self.assertEqual(events, [(16, 7.0, 0, 16)])

    def test_interruption_preserves_original_pop_before_proof(self):
        h = host()
        h._region_probes.append(_Region(0, 1, 0, 1))
        failure = KeyboardInterrupt()

        def classify(region):
            raise failure

        with self.assertRaises(KeyboardInterrupt) as raised:
            self.probe(h, classify=classify)
        self.assertIs(raised.exception, failure)
        self.assertFalse(h._region_probes)
        self.assertEqual(h._region_probe_classifications, 0)


if __name__ == "__main__":
    unittest.main()
