# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from fractions import Fraction
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.intervals.kernel import _CInterval
from relgraph_render._engine.formulas.model import _Formula
from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.proofs import gcd as _gcd_proofs
from relgraph_render._engine.proofs import relation_policy as _relation_policy
from bisect import bisect_left
from bisect import bisect_right
from functools import lru_cache
import math

_GCD_PRIMITIVE_RAY_MAX_CANDIDATES = 4096


_RayParameterBounds = tuple[Fraction | None, Fraction | None]


def _gcd_x_one_formula_state(
    formula: _Formula,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> Ternary | None:
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    return _gcd_proofs._gcd_x_one_relation_state(formula.alternatives[0][0], x, y, ops)


@lru_cache(maxsize=256)
def _primitive_integer_directions(
    x_limit: int,
    y_limit: int,
) -> tuple[tuple[int, int], ...]:
    return tuple(
        (x_coefficient, y_coefficient)
        for x_coefficient in range(-x_limit, x_limit + 1)
        for y_coefficient in range(-y_limit, y_limit + 1)
        if (x_coefficient or y_coefficient)
        and math.gcd(abs(x_coefficient), abs(y_coefficient)) == 1
    )


def _strict_integer_coefficient_limit(
    magnitude: Fraction,
    threshold: Fraction,
) -> int:
    # d > threshold and |coordinate| = d*|coefficient| imply the strict
    # integer bound |coefficient| < magnitude/threshold.
    return max(0, math.ceil(magnitude / threshold) - 1)


def _primitive_ray_intersects_box(
    x: _CInterval,
    y: _CInterval,
    threshold: Fraction,
    x_coefficient: int,
    y_coefficient: int,
) -> bool:
    parameter_lo: Fraction | None = None
    parameter_hi: Fraction | None = None
    for interval, coefficient in (
        (x, x_coefficient),
        (y, y_coefficient),
    ):
        if coefficient == 0:
            if interval.lo > 0.0 or interval.hi < 0.0:
                return False
            continue
        first = Fraction(interval.lo) / coefficient
        second = Fraction(interval.hi) / coefficient
        coordinate_lo = min(first, second)
        coordinate_hi = max(first, second)
        parameter_lo = (
            coordinate_lo if parameter_lo is None else max(parameter_lo, coordinate_lo)
        )
        parameter_hi = (
            coordinate_hi if parameter_hi is None else min(parameter_hi, coordinate_hi)
        )
    if parameter_hi is None:
        return False
    lower = threshold if parameter_lo is None else max(threshold, parameter_lo)
    return parameter_hi > threshold and parameter_hi >= lower


def _gcd_xy_greater_than_constant_intersects(
    x: _CInterval,
    y: _CInterval,
    threshold: Fraction,
    ops: _IntervalOps,
) -> bool | None:
    if ops.is_empty(x) or ops.is_empty(y):
        return False
    if not all(math.isfinite(value) for value in (x.lo, x.hi, y.lo, y.hi)):
        return None

    x_magnitude = max(abs(Fraction(x.lo)), abs(Fraction(x.hi)))
    y_magnitude = max(abs(Fraction(y.lo)), abs(Fraction(y.hi)))
    x_limit = _strict_integer_coefficient_limit(x_magnitude, threshold)
    y_limit = _strict_integer_coefficient_limit(y_magnitude, threshold)
    candidate_count = (2 * x_limit + 1) * (2 * y_limit + 1) - 1
    if candidate_count > _GCD_PRIMITIVE_RAY_MAX_CANDIDATES:
        return None

    return any(
        _primitive_ray_intersects_box(
            x,
            y,
            threshold,
            x_coefficient,
            y_coefficient,
        )
        for x_coefficient, y_coefficient in _primitive_integer_directions(
            x_limit,
            y_limit,
        )
    )


def _gcd_xy_greater_than_constant_formula_state(
    formula: _Formula,
    x: _CInterval,
    y: _CInterval,
    proof_x: _CInterval,
    proof_y: _CInterval,
    ops: _IntervalOps,
    allow_existence_proof: bool,
) -> Ternary | None:
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    threshold = _relation_policy._relation_gcd_xy_positive_threshold(
        formula.alternatives[0][0]
    )
    if threshold is None:
        return None

    outer_intersects = _gcd_xy_greater_than_constant_intersects(
        x,
        y,
        threshold,
        ops,
    )
    if outer_intersects is False:
        return Ternary.ABSENT
    if not allow_existence_proof:
        return None
    proof_intersects = _gcd_xy_greater_than_constant_intersects(
        proof_x,
        proof_y,
        threshold,
        ops,
    )
    return Ternary.PRESENT if proof_intersects is True else None


def _ray_parameter_bounds(
    interval: _CInterval,
    coefficient: int,
) -> _RayParameterBounds | None:
    if math.isnan(interval.lo) or math.isnan(interval.hi) or interval.lo > interval.hi:
        return None
    if coefficient == 0:
        return (None, None) if interval.lo <= 0.0 <= interval.hi else None
    first = Fraction(interval.lo) / coefficient
    second = Fraction(interval.hi) / coefficient
    return min(first, second), max(first, second)


def _intersect_ray_parameter_bounds(
    threshold: Fraction,
    *bounds: _RayParameterBounds | None,
) -> tuple[Fraction, Fraction] | None:
    lower = threshold
    upper: Fraction | None = None
    for bound in bounds:
        if bound is None:
            return None
        bound_lower, bound_upper = bound
        if bound_lower is not None:
            lower = max(lower, bound_lower)
        if bound_upper is not None:
            upper = bound_upper if upper is None else min(upper, bound_upper)
    if upper is None or upper <= threshold or upper < lower:
        return None
    return lower, upper


def _axis_candidate_indices(
    coordinate_lo: Fraction,
    coordinate_hi: Fraction,
    intervals: tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...]],
) -> tuple[int, ...]:
    indices, lower, upper = intervals
    return indices[
        bisect_left(upper, coordinate_lo) : bisect_right(lower, coordinate_hi)
    ]


def _nonempty_axis_intervals(
    intervals: tuple[_CInterval, ...],
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...]]:
    entries = [
        (index, value.lo, value.hi)
        for index, value in enumerate(intervals)
        if value.lo <= value.hi
    ]
    return (
        tuple(entry[0] for entry in entries),
        tuple(entry[1] for entry in entries),
        tuple(entry[2] for entry in entries),
    )


def _gcd_primitive_ray_mask(
    x_intervals: tuple[_CInterval, ...],
    y_intervals: tuple[_CInterval, ...],
    bounds: tuple[float, float, float, float],
    threshold: Fraction,
    directions: tuple[tuple[int, int], ...],
) -> bytearray:
    left, right, bottom, top = bounds
    width = len(x_intervals)
    height = len(y_intervals)
    x_coefficients = {direction[0] for direction in directions}
    y_coefficients = {direction[1] for direction in directions}
    x_parameters = {
        coefficient: tuple(
            _ray_parameter_bounds(interval, coefficient) for interval in x_intervals
        )
        for coefficient in x_coefficients
    }
    y_parameters = {
        coefficient: tuple(
            _ray_parameter_bounds(interval, coefficient) for interval in y_intervals
        )
        for coefficient in y_coefficients
    }
    mask = bytearray(width * height)
    x_candidates = _nonempty_axis_intervals(x_intervals)
    y_candidates = _nonempty_axis_intervals(y_intervals)
    x_scale = width / (Fraction(right) - Fraction(left))
    y_scale = height / (Fraction(top) - Fraction(bottom))

    for x_coefficient, y_coefficient in directions:
        scan_x = (
            x_coefficient != 0
            and abs(x_coefficient) * x_scale >= abs(y_coefficient) * y_scale
        )
        if scan_x:
            for col, x_parameter in enumerate(x_parameters[x_coefficient]):
                parameter = _intersect_ray_parameter_bounds(
                    threshold,
                    x_parameter,
                )
                if parameter is None:
                    continue
                parameter_lo, parameter_hi = parameter
                y_first = y_coefficient * parameter_lo
                y_second = y_coefficient * parameter_hi
                for row in _axis_candidate_indices(
                    min(y_first, y_second),
                    max(y_first, y_second),
                    y_candidates,
                ):
                    if (
                        _intersect_ray_parameter_bounds(
                            threshold,
                            x_parameter,
                            y_parameters[y_coefficient][row],
                        )
                        is not None
                    ):
                        mask[row * width + col] = 1
        else:
            for row, y_parameter in enumerate(y_parameters[y_coefficient]):
                parameter = _intersect_ray_parameter_bounds(
                    threshold,
                    y_parameter,
                )
                if parameter is None:
                    continue
                parameter_lo, parameter_hi = parameter
                x_first = x_coefficient * parameter_lo
                x_second = x_coefficient * parameter_hi
                for col in _axis_candidate_indices(
                    min(x_first, x_second),
                    max(x_first, x_second),
                    x_candidates,
                ):
                    if (
                        _intersect_ray_parameter_bounds(
                            threshold,
                            x_parameters[x_coefficient][col],
                            y_parameter,
                        )
                        is not None
                    ):
                        mask[row * width + col] = 1
    return mask


def _gcd_primitive_ray_plan(
    formula: _Formula,
    bounds: tuple[float, float, float, float],
) -> tuple[Fraction, tuple[tuple[int, int], ...]] | None:
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    threshold = _relation_policy._relation_gcd_xy_positive_threshold(
        formula.alternatives[0][0]
    )
    if threshold is None:
        return None

    left, right, bottom, top = bounds
    x_magnitude = max(abs(Fraction(left)), abs(Fraction(right)))
    y_magnitude = max(abs(Fraction(bottom)), abs(Fraction(top)))
    x_limit = _strict_integer_coefficient_limit(x_magnitude, threshold)
    y_limit = _strict_integer_coefficient_limit(y_magnitude, threshold)
    candidate_count = (2 * x_limit + 1) * (2 * y_limit + 1) - 1
    if candidate_count > _GCD_PRIMITIVE_RAY_MAX_CANDIDATES:
        return None
    return threshold, _primitive_integer_directions(x_limit, y_limit)
