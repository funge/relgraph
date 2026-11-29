# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import math

from ..evaluation.context import _ChartDomain, _IntervalOps
from ..intervals.kernel import _CInterval
from .context import _Box


def _split_residual_box(box: _Box, ops: _IntervalOps) -> tuple[_Box, ...]:
    x_parts = _split_residual_interval(box.x, ops)
    y_parts = _split_residual_interval(box.y, ops)
    if len(x_parts) == 1 and len(y_parts) == 1:
        return ()
    return tuple(
        _Box(x_part, y_part, box.depth + 1) for x_part in x_parts for y_part in y_parts
    )


def _split_residual_interval(
    value: _CInterval, ops: _IntervalOps
) -> tuple[_CInterval, ...]:
    if (
        ops.is_empty(value)
        or value.lo >= value.hi
        or not math.isfinite(value.lo)
        or not math.isfinite(value.hi)
    ):
        return (value,)

    midpoint = _midpoint(value)
    if not value.lo < midpoint < value.hi:
        return (value,)
    return (
        ops.make(value.lo, math.nextafter(midpoint, math.inf)),
        ops.make(math.nextafter(midpoint, -math.inf), value.hi),
    )


def _edge_samples(x: _CInterval, y: _CInterval) -> tuple[tuple[float, float], ...]:
    x_values = _boundary_axis_samples(x)
    y_values = _boundary_axis_samples(y)
    return (
        *((x_value, y.lo) for x_value in x_values),
        *((x.hi, y_value) for y_value in y_values[1:-1]),
        *((x_value, y.hi) for x_value in reversed(x_values)),
        *((x.lo, y_value) for y_value in reversed(y_values[1:-1])),
    )


def _boundary_axis_samples(value: _CInterval) -> tuple[float, ...]:
    samples = (value.lo, *_interior_samples(value), value.hi)
    ordered: list[float] = []
    for sample in samples:
        if not ordered or sample != ordered[-1]:
            ordered.append(sample)
    return tuple(ordered)


def _midpoint(value: _CInterval) -> float:
    if value.lo < 0.0 < value.hi:
        return (value.lo + value.hi) * 0.5
    return value.lo + (value.hi - value.lo) * 0.5


def _interior_samples(value: _CInterval) -> tuple[float, ...]:
    if value.lo == value.hi:
        return (value.lo,)
    width = value.hi - value.lo
    samples = (
        value.lo + width * 0.25,
        value.lo + width * 0.5,
        value.lo + width * 0.75,
    )
    return tuple(sample for sample in samples if value.lo < sample < value.hi)


def _chart_sample_points(chart: _ChartDomain) -> tuple[tuple[float, float], ...]:
    return (
        *_edge_samples(chart.x, chart.y),
        *(
            (x_value, y_value)
            for x_value in _interior_samples(chart.x)
            for y_value in _interior_samples(chart.y)
        ),
    )


def _subpixel_point_samples(
    x: _CInterval,
    y: _CInterval,
) -> tuple[tuple[float, float], ...]:
    x_midpoint = _midpoint(x)
    y_midpoint = _midpoint(y)
    samples = (
        (x.lo, y.lo),
        (x.lo, y.hi),
        (x.hi, y.lo),
        (x.hi, y.hi),
        (x_midpoint, y_midpoint),
    )
    deduped: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for sample in samples:
        if sample in seen:
            continue
        deduped.append(sample)
        seen.add(sample)
    return tuple(deduped)


def _split_box(box: _Box, ops: _IntervalOps, *, dependency: str = "xy") -> list[_Box]:
    # Paper section 9: children cover the parent; a true child must also
    # intersect the pixel's contained rectangle. Independently bisecting the
    # inner rectangle would assign witnesses to the wrong outer child.
    x_parts = (box.x,) if dependency == "y" else _split_cover_interval(box.x, ops)
    y_parts = (box.y,) if dependency == "x" else _split_cover_interval(box.y, ops)
    if len(x_parts) == 1 and len(y_parts) == 1:
        return []
    witness_x, witness_y = _box_witness_intervals(box)
    return [
        _Box(
            x_part,
            y_part,
            box.depth + 1,
            ops.intersect(witness_x, x_part),
            ops.intersect(witness_y, y_part),
        )
        for x_part in x_parts
        for y_part in y_parts
    ]


def _box_witness_intervals(box: _Box) -> tuple[_CInterval, _CInterval]:
    return (
        box.x if box.witness_x is None else box.witness_x,
        box.y if box.witness_y is None else box.witness_y,
    )


def _split_cover_interval(
    value: _CInterval, ops: _IntervalOps
) -> tuple[_CInterval, ...]:
    midpoint = _midpoint(value)
    if not value.lo < midpoint < value.hi:
        return (value,)
    # A shared binary64 split point covers the parent exactly. These need not
    # be the nominal finer-grid edges, so no outward padding is needed.
    return (ops.make(value.lo, midpoint), ops.make(midpoint, value.hi))
