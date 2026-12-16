# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from fractions import Fraction
from relgraph_render._engine.intervals.kernel import _CInterval
from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.intervals.core import _fraction_lower_float
from relgraph_render._engine.intervals.core import _fraction_upper_float
from relgraph_render.traversal import _Region as _Region
import math


def _owned_raster_pixel_index(
    point: tuple[Fraction, Fraction],
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
) -> int | None:
    """Map a point to one pixel, assigning grid boundaries toward screen upper-left."""

    x, y = point
    left, right, bottom, top = (Fraction(value) for value in bounds)
    if not (left <= x <= right and bottom <= y <= top):
        return None
    x_position = (x - left) * width / (right - left)
    y_position = (y - bottom) * height / (top - bottom)
    col = 0 if x_position <= 0 else min(width - 1, math.ceil(x_position) - 1)
    row = min(height - 1, max(0, math.floor(y_position)))
    return row * width + col


def _axis_bound(
    minimum: float, maximum: float, index: int, count: int, direction: float
) -> float:
    # Tupper paper section 6: bracket the exact real grid edge. Padding a
    # rounded span/interpolation by one ulp cannot repair cancellation.
    value = (Fraction(minimum) * (count - index) + Fraction(maximum) * index) / count
    return (
        _fraction_lower_float(value) if direction < 0 else _fraction_upper_float(value)
    )


def _axis_edges(
    minimum: float, maximum: float, count: int
) -> tuple[tuple[float, float], ...]:
    """Immutable per-renderer brackets; pay exact grid conversion once per edge."""
    return tuple(
        (
            _axis_bound(minimum, maximum, index, count, -math.inf),
            _axis_bound(minimum, maximum, index, count, math.inf),
        )
        for index in range(count + 1)
    )


def _axis_interval(
    minimum: float,
    maximum: float,
    start: int,
    end: int,
    count: int,
    ops: _IntervalOps,
) -> _CInterval:
    return ops.make(
        _axis_bound(minimum, maximum, start, count, -math.inf),
        _axis_bound(minimum, maximum, end, count, math.inf),
    )


def _axis_witness_interval(
    minimum: float,
    maximum: float,
    start: int,
    end: int,
    count: int,
    ops: _IntervalOps,
) -> _CInterval:
    # The contained rectangle may be empty for sub-ulp pixels; it then
    # supplies no existence witness, not an absence proof.
    return ops.make(
        _axis_bound(minimum, maximum, start, count, math.inf),
        _axis_bound(minimum, maximum, end, count, -math.inf),
    )


def _exact_closed_pixel_bounds(
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
    region: _Region,
) -> tuple[Fraction, Fraction, Fraction, Fraction] | None:
    if not region.is_pixel:
        return None
    return _exact_closed_region_bounds(bounds, width, height, region)


def _exact_closed_region_bounds(
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
    region: _Region,
) -> tuple[Fraction, Fraction, Fraction, Fraction] | None:
    """Original real grid edges, including shared non-binary boundaries."""
    if width <= 0 or height <= 0:
        return None
    if not (
        0 <= region.x0 < region.x1 <= width and 0 <= region.y0 < region.y1 <= height
    ):
        return None
    if not all(math.isfinite(v) for v in bounds):
        return None
    endpoints = tuple(Fraction(v) for v in bounds)
    # Bound weighted products before allocation. Optional certificates decline.
    for first, second, count in (
        (endpoints[0], endpoints[1], width),
        (endpoints[2], endpoints[3], height),
    ):
        if (
            max(
                first.numerator.bit_length() + second.denominator.bit_length(),
                second.numerator.bit_length() + first.denominator.bit_length(),
            )
            + count.bit_length()
            + 2
            > 4096
        ):
            return None
    left, right, bottom, top = endpoints
    if left >= right or bottom >= top:
        return None
    result = (
        (left * (width - region.x0) + right * region.x0) / width,
        (left * (width - region.x1) + right * region.x1) / width,
        (bottom * (height - region.y0) + top * region.y0) / height,
        (bottom * (height - region.y1) + top * region.y1) / height,
    )
    return (
        result
        if all(
            max(v.numerator.bit_length(), v.denominator.bit_length()) <= 4096
            for v in result
        )
        else None
    )
