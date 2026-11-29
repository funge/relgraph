# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Exact authored and synthesized literal interval evaluation."""

from __future__ import annotations

import ast
from typing import cast
import math
from fractions import Fraction

from .context import _IntervalOps, _SOURCE_PREPARATION_MAX_ENTRIES
from ..formulas.model import _exact_decimal_fraction
from ..intervals.core import _fraction_interval
from ..intervals.kernel import _CInterval


def _literal_cache_key(
    node: ast.Constant,
) -> tuple[type, int | str, int | None, int | None] | None:
    value = getattr(node, "value", None)
    numerator = getattr(node, "_graphing_exact_decimal_numerator", None)
    denominator = getattr(node, "_graphing_exact_decimal_denominator", None)
    if type(value) not in (int, float):
        return None
    if any(type(part) not in (int, type(None)) for part in (numerator, denominator)):
        return None
    if any(
        isinstance(part, int) and part.bit_length() > 4096
        for part in (value, numerator, denominator)
    ):
        return None
    return (
        type(value),
        value.hex() if isinstance(value, float) else cast(int, value),
        cast(int | None, numerator),
        cast(int | None, denominator),
    )


def _constant_literal_interval(
    node: ast.Constant,
    ops: _IntervalOps,
) -> tuple[_CInterval, float | None]:
    # Raw/custom inputs retain the original metadata precedence, read order,
    # exceptions and interval identity. Only finalized ordinary leaves opt in.
    if (
        type(node) is not ast.Constant
        or type(ops) is not _IntervalOps
        or ops._source_preparation_nodes.get(id(node)) is not node
    ):
        return _constant_literal_interval_uncached(node, ops)
    key = _literal_cache_key(node)
    if key is None:
        return _constant_literal_interval_uncached(node, ops)
    cached = ops._literal_intervals.get(key)
    if cached is not None:
        lo, hi, scalar = cached
        return ops.make(lo, hi), scalar
    interval, scalar = _constant_literal_interval_uncached(node, ops)
    if len(ops._literal_intervals) >= _SOURCE_PREPARATION_MAX_ENTRIES:
        ops._literal_intervals.clear()
    ops._literal_intervals[key] = interval.lo, interval.hi, scalar
    return interval, scalar


def _constant_literal_interval_uncached(
    node: ast.Constant,
    ops: _IntervalOps,
) -> tuple[_CInterval, float | None]:
    exact = _exact_decimal_fraction(node)
    if exact is None:
        # Integer tokens remain integers. Synthesized float leaves denote their
        # exact binary64 value; authored floats always carry decimal metadata.
        exact = Fraction(cast(int | float, node.value))
    interval = _fraction_interval(exact, ops)
    scalar = (
        interval.lo
        if interval.lo == interval.hi and math.isfinite(interval.lo)
        else None
    )
    return interval, scalar
