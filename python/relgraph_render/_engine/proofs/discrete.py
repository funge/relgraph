# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import math

from ..intervals.core import _BOOL_FALSE, _BOOL_MAYBE, _BOOL_TRUE
from ..intervals.kernel import _CBoolInterval, _CInterval


def _floor_coordinate_square_relation_state(
    x: _CInterval,
    y: _CInterval,
    predicate: tuple[str, int | None],
) -> _CBoolInterval | None:
    x_lo = math.floor(x.lo)
    x_hi = math.floor(x.hi)
    y_lo = math.floor(y.lo)
    y_hi = math.floor(y.hi)
    value_count = (x_hi - x_lo + 1) * (y_hi - y_lo + 1)
    if value_count <= 0:
        return _BOOL_FALSE

    # Keep this exact specialization bounded
    # so arbitrary user-entered intervals remain on the conservative generic
    # path rather than turning a classification into an unbounded scan.
    if value_count > 4096:
        return None

    satisfying = 0
    predicate_kind, target = predicate
    for x_value in range(x_lo, x_hi + 1):
        for y_value in range(y_lo, y_hi + 1):
            squared_radius = x_value * x_value + y_value * y_value
            if predicate_kind == "equals":
                is_satisfying = squared_radius == target
            else:
                root = math.isqrt(squared_radius)
                is_satisfying = root * root == squared_radius
            if is_satisfying:
                satisfying += 1
    if satisfying == 0:
        return _BOOL_FALSE
    if satisfying == value_count:
        return _BOOL_TRUE
    return _BOOL_MAYBE
