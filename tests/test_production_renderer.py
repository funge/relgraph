# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Original production-render controls; bounded regression plus circle oracle."""

import hashlib
import json
import os
import unittest
from fractions import Fraction
from relgraph_render.renderer import ProgressiveRenderer
from relgraph_render.backend import PythonProgressiveSessionBackend
from relgraph_render.contract import (
    ProgressiveSessionAdvance,
    ProgressiveSessionRequest,
    progressive_session_snapshot_document,
)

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
class ProductionRendererTests(unittest.TestCase):
    def test_bounded_production_snapshots_and_counters(self):
        data = capture(os.environ["RELGRAPH_TEST_LIBRARY"])
        digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        self.assertEqual(
            digest, "53c01d5bc2f4a15c80c78ebea35c8998f6e9206cdf12223c03c618c908d4e6db"
        )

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
