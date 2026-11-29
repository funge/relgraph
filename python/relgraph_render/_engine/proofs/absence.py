# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from typing import Callable

from collections import deque
from itertools import chain
from time import perf_counter
from typing import Iterable

from ..evaluation.context import _IntervalOps
from ..intervals.kernel import _CInterval
from .context import _Box, _SectionAbsenceContinuation, _SectionSamples
from .geometry import _split_residual_box


_SECTION_ABSENCE_MAX_DEPTH = 3

_SECTION_ABSENCE_MAX_BOXES = 512

_SECTION_SAMPLE_LIMIT = 8


def _section_absence_search(
    proves_absent: Callable[[_CInterval, _CInterval], bool],
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    max_depth: int = _SECTION_ABSENCE_MAX_DEPTH,
    stats_name: str | None = None,
) -> bool:
    proven_absent, _ = _section_absence_search_with_continuation(
        proves_absent,
        x,
        y,
        ops,
        max_depth=max_depth,
        stats_name=stats_name,
    )
    return proven_absent


def _retain_section_samples(
    boxes: Iterable[_Box],
    samples: _SectionSamples | None,
) -> None:
    # Keep the original eight midpoint candidates. Tupper 4.2.4 also permits
    # boundary witnesses: a discontinuous relation can be true only on a pixel
    # edge, so an interior midpoint cannot replace an edge sample. Use the same
    # boxes and at most eight extra points; never extend the absence search.
    if samples is None:
        return
    for box in boxes:
        if len(samples.midpoints) >= _SECTION_SAMPLE_LIMIT:
            break
        point = (
            box.x.lo + (box.x.hi - box.x.lo) / 2,
            box.y.lo + (box.y.hi - box.y.lo) / 2,
        )
        if point in samples.midpoints:
            continue
        samples.midpoints.append(point)
        if len(samples.boundary_points) >= _SECTION_SAMPLE_LIMIT:
            continue
        wx, wy = samples.witness_x, samples.witness_y
        left, right = max(wx.lo, box.x.lo), min(wx.hi, box.x.hi)
        bottom, top = max(wy.lo, box.y.lo), min(wy.hi, box.y.hi)
        if left > right or bottom > top:
            continue
        px, py = left + (right - left) / 2, bottom + (top - bottom) / 2
        # Clip to the represented box before constructing its edge points.
        # Outer rounded edges are not existence witnesses. Full-formula truth
        # and containment are still rechecked by the classifier.
        candidates = (
            *((edge, py) for edge in (wx.lo, wx.hi) if left <= edge <= right),
            *((px, edge) for edge in (wy.lo, wy.hi) if bottom <= edge <= top),
        )
        for candidate in candidates:
            if len(samples.boundary_points) >= _SECTION_SAMPLE_LIMIT:
                break
            if (
                candidate not in samples.boundary_points
                and candidate not in samples.midpoints
            ):
                samples.boundary_points.append(candidate)


def _section_absence_search_with_continuation(
    proves_absent: Callable[[_CInterval, _CInterval], bool],
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    max_depth: int = _SECTION_ABSENCE_MAX_DEPTH,
    stats_name: str | None = None,
    continuation: _SectionAbsenceContinuation | None = None,
    retain_depth_frontier: bool = False,
    section_samples: _SectionSamples | None = None,
) -> tuple[bool, _SectionAbsenceContinuation | None]:
    # Tupper's proper-cover rule lets us prove absence by exhausting a finite
    # cover: every sub-box must be independently false under interval inclusion.
    start = perf_counter()
    try:
        pending: deque[_Box]
        processed = 0
        split_boxes = 0
        conceptual_processed = 0
        if continuation is None:
            pending = deque([_Box(x, y, 0)])
        else:
            pending = deque(continuation.pending)
            conceptual_processed = continuation.conceptual_processed_boxes
            children = _split_residual_box(continuation.deferred_box, ops)
            if not children:
                _retain_section_samples(
                    chain((continuation.deferred_box,), pending), section_samples
                )
                ops.record_section_search(
                    stats_name,
                    proven_absent=False,
                    processed_boxes=processed,
                    split_boxes=split_boxes,
                    stop_reason="unsplittable",
                )
                return False, None
            split_boxes += 1
            pending.extend(children)
        while pending:
            if conceptual_processed >= _SECTION_ABSENCE_MAX_BOXES:
                _retain_section_samples(pending, section_samples)
                ops.record_section_search(
                    stats_name,
                    proven_absent=False,
                    processed_boxes=processed,
                    split_boxes=split_boxes,
                    stop_reason="box_budget",
                )
                return False, None
            box = pending.popleft()
            processed += 1
            conceptual_processed += 1
            if proves_absent(box.x, box.y):
                continue
            if box.depth >= max_depth:
                _retain_section_samples(chain((box,), pending), section_samples)
                ops.record_section_search(
                    stats_name,
                    proven_absent=False,
                    processed_boxes=processed,
                    split_boxes=split_boxes,
                    stop_reason="depth_limit",
                )
                if retain_depth_frontier:
                    return False, _SectionAbsenceContinuation(
                        deferred_box=box,
                        pending=tuple(pending),
                        conceptual_processed_boxes=conceptual_processed,
                    )
                return False, None
            children = _split_residual_box(box, ops)
            if not children:
                _retain_section_samples(chain((box,), pending), section_samples)
                ops.record_section_search(
                    stats_name,
                    proven_absent=False,
                    processed_boxes=processed,
                    split_boxes=split_boxes,
                    stop_reason="unsplittable",
                )
                return False, None
            split_boxes += 1
            pending.extend(children)
        ops.record_section_search(
            stats_name,
            proven_absent=True,
            processed_boxes=processed,
            split_boxes=split_boxes,
            stop_reason="proven",
        )
        return True, None
    finally:
        ops.record_phase_profile(
            f"section_absence:{stats_name or 'unnamed'}",
            perf_counter() - start,
        )
