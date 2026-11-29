# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import math
from fractions import Fraction

from ..evaluation.comparisons import _compare_intervals
from ..evaluation.context import _IntervalOps
from ..formulas.model import _ExactLinearForm
from ..intervals.core import _fraction_interval
from ..intervals.kernel import _CBoolInterval, _CInterval


def _exact_linear_interval(
    form: _ExactLinearForm,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _CInterval:
    constant, x_coefficient, y_coefficient = form
    result = _fraction_interval(constant, ops)
    if x_coefficient:
        result = ops.add(
            result,
            ops.mul(_fraction_interval(x_coefficient, ops), x),
        )
    if y_coefficient:
        result = ops.add(
            result,
            ops.mul(_fraction_interval(y_coefficient, ops), y),
        )
    return result


def _compare_exact_linear_relation(
    residual: _ExactLinearForm | None,
    operator: str,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _CBoolInterval | None:
    if residual is None:
        return None
    return _compare_intervals(
        _exact_linear_interval(residual, x, y, ops),
        ops.point(0.0),
        operator,
        ops,
    )


def _exact_axis_linear_partition(
    residual: _ExactLinearForm | None,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> tuple[tuple[_CInterval, _CInterval], ...] | None:
    """Split a box at an exactly representable axis-aligned linear boundary.

    Closed sub-boxes deliberately overlap at the boundary. This preserves
    endpoint ownership for equality and inequality relations while allowing a
    discontinuous operand, such as floor, to correlate its chart section with
    an exact linear guard.
    """
    if residual is None:
        return None
    constant, x_coefficient, y_coefficient = residual
    if x_coefficient != 0 and y_coefficient == 0:
        root = -constant / x_coefficient
        axis = x
        split_x = True
    elif y_coefficient != 0 and x_coefficient == 0:
        root = -constant / y_coefficient
        axis = y
        split_x = False
    else:
        return None

    try:
        root_float = float(root)
    except OverflowError, ValueError:
        return None
    if not math.isfinite(root_float) or Fraction.from_float(root_float) != root:
        return None
    if not axis.lo < root_float < axis.hi:
        return None

    if split_x:
        return (
            (ops.make(x.lo, root_float), y),
            (ops.make(root_float, x.hi), y),
        )
    return (
        (x, ops.make(y.lo, root_float)),
        (x, ops.make(root_float, y.hi)),
    )


def _nonbinary_axis_linear_partition(
    residual: _ExactLinearForm | None,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> tuple[tuple[_CInterval, _CInterval], ...] | None:
    """Cover an original box around a bounded nonbinary split suggestion.

    Residual metadata supplies geometry only. Every returned piece must still
    evaluate all original constraints and operand domains, including the middle
    uncertainty band. No root point, totality or witness is inferred here.
    """
    if residual is None:
        return None
    if any(
        max(abs(value.numerator).bit_length(), value.denominator.bit_length()) > 4096
        for value in residual
    ):
        return None
    constant, xc, yc = residual
    if xc and not yc:
        coefficient, axis, split_x = xc, x, True
    elif yc and not xc:
        coefficient, axis, split_x = yc, y, False
    else:
        return None
    if not all(math.isfinite(v) for v in (x.lo, x.hi, y.lo, y.hi)):
        return None
    if x.lo > x.hi or y.lo > y.hi:
        return None
    # Fraction division multiplies these numerator/denominator pairs. Decline
    # before allocating an intermediate beyond the optional bit envelope.
    if (
        abs(constant.numerator).bit_length() + coefficient.denominator.bit_length()
        > 4096
        or constant.denominator.bit_length() + abs(coefficient.numerator).bit_length()
        > 4096
    ):
        return None
    root = -constant / coefficient
    try:
        approximate = float(root)
    except OverflowError, ValueError:
        return None
    if not math.isfinite(approximate) or Fraction(approximate) == root:
        return None
    bracket = _fraction_interval(root, ops)
    if not axis.lo < bracket.lo < bracket.hi < axis.hi:
        return None
    pieces = (
        ops.make(axis.lo, bracket.lo),
        ops.make(bracket.lo, bracket.hi),
        ops.make(bracket.hi, axis.hi),
    )
    if split_x:
        return tuple((piece, y) for piece in pieces)
    return tuple((x, piece) for piece in pieces)
