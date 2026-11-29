# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast
import math

from ..evaluation.context import _ChartDomain, _IntervalOps
from ..evaluation.functions.core import _eval_expr
from ..formulas.model import (
    _collect_affine_periodic_calls,
    _collect_exact_affine_periodic_calls,
    _single_axis_affine,
    _bounded_exact_axis_affine,
    _EXACT_PERIODIC_NEW_CALL_LIMIT,
)
from ..intervals.core import (
    _IntervalBoundary,
    _bool_is_true,
    _periodic_pi_boundaries,
    _fraction_interval,
)
from ..intervals.kernel import _CInterval
from .geometry import _boundary_axis_samples, _midpoint


_MOD_PHASE_SECTION_AXIS_LIMIT = 8
_PERIODIC_WITNESS_AXIS_SAMPLE_LIMIT = 24


def _affine_periodic_axis_boundaries(
    call: ast.Call,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    max_boundaries: int = (_MOD_PHASE_SECTION_AXIS_LIMIT - 1) // 2,
) -> tuple[str, tuple[_IntervalBoundary, ...]] | None:
    if not isinstance(call.func, ast.Name):
        return None
    parameters = _periodic_call_boundary_parameters(call.func.id)
    if parameters is None:
        return None

    affine = _single_axis_affine(call.args[0])
    exact_coefficients: tuple[_CInterval, _CInterval] | None = None
    if affine is None:
        exact = _bounded_exact_axis_affine(call.args[0])
        if exact is None:
            return None
        axis, exact_scale, exact_offset = exact
        scale_interval = _fraction_interval(exact_scale, ops)
        offset_interval = _fraction_interval(exact_offset, ops)
        if scale_interval.lo <= 0.0 <= scale_interval.hi or not all(
            math.isfinite(value)
            for value in (
                scale_interval.lo,
                scale_interval.hi,
                offset_interval.lo,
                offset_interval.hi,
            )
        ):
            return None
        exact_coefficients = scale_interval, offset_interval
    else:
        axis, scale, offset = affine
        if axis is None or scale == 0.0:
            return None

    axis_interval = x if axis == "x" else y
    if affine is not None:
        _, scale, offset = affine
        phase_interval = ops.add(
            ops.mul(axis_interval, ops.point(scale)),
            ops.point(offset),
        )
    else:
        assert exact_coefficients is not None
        scale_interval, offset_interval = exact_coefficients
        phase_interval = ops.add(
            ops.mul(axis_interval, scale_interval), offset_interval
        )
        if not all(
            math.isfinite(value) for value in (phase_interval.lo, phase_interval.hi)
        ):
            return None
    phase_numerator, period_numerator, denominator = parameters
    boundaries = _periodic_pi_boundaries(
        phase_interval,
        ops,
        phase_numerator=phase_numerator,
        period_numerator=period_numerator,
        denominator=denominator,
        max_boundaries=max_boundaries,
        boundary_continuous=True,
    )
    if boundaries is None:
        return None

    axis_boundaries: list[_IntervalBoundary] = []
    for boundary in boundaries:
        if affine is not None:
            _, scale, offset = affine
            preimage = ops.div(
                ops.sub(boundary.interval, ops.point(offset)),
                ops.point(scale),
            )
        else:
            assert exact_coefficients is not None
            scale_interval, offset_interval = exact_coefficients
            preimage = ops.div(
                ops.sub(boundary.interval, offset_interval),
                scale_interval,
            )
        if affine is None and not all(
            math.isfinite(value) for value in (preimage.lo, preimage.hi)
        ):
            return None
        restricted = ops.intersect(axis_interval, preimage)
        if ops.is_empty(restricted):
            continue
        axis_boundaries.append(_IntervalBoundary(restricted, boundary.continuous))
    if not axis_boundaries:
        return None
    return axis, tuple(axis_boundaries)


def _append_affine_periodic_boundary_samples(
    call: ast.Call,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    x_values: list[float],
    x_seen: set[float],
    y_values: list[float],
    y_seen: set[float],
) -> bool:
    boundaries = _affine_periodic_axis_boundaries(
        call,
        x,
        y,
        ops,
        max_boundaries=_PERIODIC_WITNESS_AXIS_SAMPLE_LIMIT,
    )
    if boundaries is None:
        return False
    axis, axis_boundaries = boundaries

    added = False
    values = x_values if axis == "x" else y_values
    seen = x_seen if axis == "x" else y_seen
    for boundary in axis_boundaries:
        before_count = len(values)
        _append_witness_axis_samples(values, seen, boundary.interval)
        added = added or len(values) != before_count
    return added


def _append_exact_affine_periodic_boundary_samples(
    call: ast.Call,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    x_values: list[float],
    x_seen: set[float],
    y_values: list[float],
    y_seen: set[float],
) -> bool:
    exact = _bounded_exact_axis_affine(call.args[0])
    if exact is None:
        return False
    values = x_values if exact[0] == "x" else y_values
    seen = x_seen if exact[0] == "x" else y_seen
    if len(values) >= _PERIODIC_WITNESS_AXIS_SAMPLE_LIMIT:
        return False
    result = _affine_periodic_axis_boundaries(
        call, x, y, ops, max_boundaries=_PERIODIC_WITNESS_AXIS_SAMPLE_LIMIT
    )
    if result is None:
        return False
    added = False
    for boundary in result[1]:
        if len(values) >= _PERIODIC_WITNESS_AXIS_SAMPLE_LIMIT:
            break
        for value in _witness_axis_samples(boundary.interval):
            if len(values) >= _PERIODIC_WITNESS_AXIS_SAMPLE_LIMIT:
                break
            if math.isfinite(value) and value not in seen:
                values.append(value)
                seen.add(value)
                added = True
    return added


def _periodic_call_boundary_parameters(
    name: str,
) -> tuple[int, int, int] | None:
    if name == "cos":
        return (0, 1, 1)
    if name == "sin":
        return (1, 2, 2)
    return None


def _append_witness_axis_samples(
    values: list[float],
    seen: set[float],
    interval: _CInterval,
) -> None:
    if interval.lo > interval.hi:
        return
    for sample in _witness_axis_samples(interval):
        if sample in seen:
            continue
        if not math.isfinite(sample):
            continue
        values.append(sample)
        seen.add(sample)
        if len(values) >= _PERIODIC_WITNESS_AXIS_SAMPLE_LIMIT:
            return


def _witness_axis_samples(value: _CInterval) -> tuple[float, ...]:
    if value.lo == value.hi:
        return (value.lo,)
    midpoint = _midpoint(value)
    samples = (value.lo, midpoint, value.hi)
    deduped: list[float] = []
    for sample in samples:
        if not deduped or sample != deduped[-1]:
            deduped.append(sample)
    return tuple(deduped)


def _phase_sample_intervals(
    phase: ast.AST,
    chart: _ChartDomain,
    ops: _IntervalOps,
) -> tuple[_CInterval, ...]:
    samples: list[_CInterval] = []
    for x_value, y_value in _phase_sample_points(phase, chart, ops):
        result = _eval_expr(phase, ops.point(x_value), ops.point(y_value), ops)
        if not _bool_is_true(result.defined) or ops.is_empty(result.interval):
            continue
        if not math.isfinite(result.interval.lo) or not math.isfinite(
            result.interval.hi
        ):
            continue
        samples.append(result.interval)
    return tuple(samples)


def _phase_sample_points(
    phase: ast.AST,
    chart: _ChartDomain,
    ops: _IntervalOps,
) -> tuple[tuple[float, float], ...]:
    x_values = list(_boundary_axis_samples(chart.x))
    y_values = list(_boundary_axis_samples(chart.y))
    x_seen = set(x_values)
    y_seen = set(y_values)

    calls: list[ast.Call] = []
    _collect_affine_periodic_calls(phase, calls)
    _collect_exact_affine_periodic_calls((phase,), calls)
    new_calls = 0
    for call in calls:
        append = _append_affine_periodic_boundary_samples
        if _single_axis_affine(call.args[0]) is None:
            if new_calls >= _EXACT_PERIODIC_NEW_CALL_LIMIT:
                continue
            new_calls += 1
            append = _append_exact_affine_periodic_boundary_samples
        append(
            call,
            chart.x,
            chart.y,
            ops,
            x_values,
            x_seen,
            y_values,
            y_seen,
        )

    return tuple((x_value, y_value) for x_value in x_values for y_value in y_values)


def _phase_sample_segments(
    phase: ast.AST,
    chart: _ChartDomain,
    ops: _IntervalOps,
) -> tuple[tuple[_CInterval, _CInterval, _ChartDomain], ...]:
    x_values = _boundary_axis_samples(chart.x)
    y_values = _boundary_axis_samples(chart.y)
    phase_values: dict[tuple[float, float], _CInterval] = {}

    def phase_at(x_value: float, y_value: float) -> _CInterval | None:
        point = (x_value, y_value)
        if point in phase_values:
            return phase_values[point]
        result = _eval_expr(phase, ops.point(x_value), ops.point(y_value), ops)
        if not _bool_is_true(result.defined) or ops.is_empty(result.interval):
            return None
        if not math.isfinite(result.interval.lo) or not math.isfinite(
            result.interval.hi
        ):
            return None
        phase_values[point] = result.interval
        return result.interval

    segments: list[tuple[_CInterval, _CInterval, _ChartDomain]] = []
    for y_value in y_values:
        for left, right in zip(x_values, x_values[1:]):
            first = phase_at(left, y_value)
            second = phase_at(right, y_value)
            if first is None or second is None:
                continue
            segments.append(
                (
                    first,
                    second,
                    _ChartDomain(ops.make(left, right), ops.point(y_value)),
                )
            )

    for x_value in x_values:
        for bottom, top in zip(y_values, y_values[1:]):
            first = phase_at(x_value, bottom)
            second = phase_at(x_value, top)
            if first is None or second is None:
                continue
            segments.append(
                (
                    first,
                    second,
                    _ChartDomain(ops.point(x_value), ops.make(bottom, top)),
                )
            )

    return tuple(segments)
