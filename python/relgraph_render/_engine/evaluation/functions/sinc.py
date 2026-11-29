# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Inverse-sinc ranges with certified extrema and original-domain tracking."""

from __future__ import annotations

import ast
import math
import sys
from collections.abc import Callable
from fractions import Fraction

from ..context import _EvalResult, _EvalSet, _IntervalOps
from ..sets import _eval_set
from ...intervals.core import (
    _BOOL_FALSE,
    _BOOL_MAYBE,
    _BOOL_TRUE,
    _bool_and,
    _bool_is_false,
    _bool_is_true,
    _div_interval_sections,
    _interval_nonzero,
)
from ...intervals.kernel import _CBoolInterval, _CInterval


_SINC_CRITICAL_MAX_ROOTS = 64

_SINC_ROOT_BRACKET_STEPS = 80

_SINC_ROOT_CACHE_MAX_ENTRIES = 256


def _inverse_sinc_eval_set(
    phase: ast.AST,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    evaluate: Callable[[ast.AST, _CInterval, _CInterval, _IntervalOps], _EvalSet],
    expression_source: str | None = None,
) -> _EvalSet | None:
    # Tupper 2.11.2 defines an interval extension's value over the inputs where
    # the function is defined, while tracking its domain separately; values at
    # undefined inputs may be arbitrary. Section 3.2.22 also calls out division
    # rewrites as a way to expose salient structure. Therefore 1/sinc(phase) is
    # a valid enclosure for phase/sin(phase), including sinc's limiting value
    # at phase=0, provided the original zero exclusions remain in `domain` and
    # no continuity chart crosses one of them.
    argument = evaluate(phase, x, y, ops)
    branches: list[_EvalResult] = []
    domains: list[_CBoolInterval] = []

    for argument_branch in argument.branches:
        sinc_range = _sinc_interval(argument_branch.interval, ops)
        if sinc_range is None:
            return None

        domain = _bool_and(
            argument_branch.defined,
            _interval_nonzero(argument_branch.interval, ops),
            _interval_nonzero(sinc_range, ops),
        )
        domains.append(domain)
        quotient_sections = _div_interval_sections(ops.point(1.0), sinc_range, ops)
        missing_chart_sections = 0
        for quotient, _, _ in quotient_sections:
            chart = argument_branch.chart if _bool_is_true(domain) else None
            missing_chart = argument_branch.chart is not None and chart is None
            missing_chart_sections += int(missing_chart)
            if missing_chart and expression_source is not None:
                ops.record_chart_loss(
                    "div",
                    expression_source,
                    "inverse_sinc_domain",
                )
            branches.append(
                _EvalResult(
                    quotient.interval,
                    domain,
                    argument_branch.continuous
                    and quotient.continuous
                    and _bool_is_true(domain),
                    chart,
                )
            )
        ops.record_operator_sections(
            "div",
            len(quotient_sections),
            noncontinuous_sections=sum(
                1 for quotient, _, _ in quotient_sections if not quotient.continuous
            ),
            missing_chart_sections=missing_chart_sections,
        )

    if not domains:
        defined = _BOOL_FALSE
    elif all(_bool_is_true(domain) for domain in domains):
        defined = _BOOL_TRUE
    elif all(_bool_is_false(domain) for domain in domains):
        defined = _BOOL_FALSE
    else:
        defined = _BOOL_MAYBE
    return _eval_set(
        tuple(branches),
        defined,
        argument.continuous and _bool_is_true(defined),
        ops,
        piecewise_continuous=True,
    )


def _sinc_interval(value: _CInterval, ops: _IntervalOps) -> _CInterval | None:
    if ops.is_empty(value):
        return ops.empty()
    if value.lo == 0.0 and value.hi == 0.0:
        return ops.empty()
    if not math.isfinite(value.lo) or not math.isfinite(value.hi):
        return None

    max_abs = max(abs(value.lo), abs(value.hi))
    min_abs = 0.0 if value.lo <= 0.0 <= value.hi else min(abs(value.lo), abs(value.hi))
    if max_abs == 0.0:
        return ops.empty()
    if max_abs < sys.float_info.min:
        return ops.make(0.0, 1.0)

    candidates: list[_CInterval] = []

    def add_point(point: float) -> bool:
        if point == 0.0:
            return True
        point_interval = ops.point(point)
        quotient = ops.div(ops.sin(point_interval), point_interval)
        if ops.is_empty(quotient):
            return False
        candidates.append(quotient)
        return True

    if not add_point(value.lo) or not add_point(value.hi):
        return None
    if value.lo <= 0.0 <= value.hi:
        # The quotient is undefined at zero, but values arbitrarily close to
        # zero approach 1.  Including the limit is conservative for absence.
        candidates.append(ops.point(1.0))

    root_brackets = _sinc_critical_root_brackets(min_abs, max_abs, ops)
    if root_brackets is None:
        return None
    for root_lo, root_hi in root_brackets:
        positive = ops.make(root_lo, root_hi)
        negative = ops.make(-root_hi, -root_lo)
        for bracket in (negative, positive):
            if ops.is_empty(ops.intersect(value, bracket)):
                continue
            quotient = ops.div(ops.sin(bracket), bracket)
            if ops.is_empty(quotient):
                return None
            candidates.append(quotient)

    if not candidates:
        return ops.empty()
    return ops.make(
        min(candidate.lo for candidate in candidates),
        max(candidate.hi for candidate in candidates),
    )


def _sinc_critical_root_brackets(
    min_abs: float,
    max_abs: float,
    ops: _IntervalOps,
) -> tuple[tuple[float, float], ...] | None:
    # Every positive stationary point lies in (n*pi, (n+1/2)*pi), n >= 1.
    # Outward pi bounds and exact ratios may admit extra sections, but cannot
    # skip an intersecting one through rounded division or multiplication.
    pi = ops.pi_multiple(1, 1)
    first = max(1, math.ceil(Fraction(min_abs) / Fraction(pi.hi) - Fraction(1, 2)))
    last = math.floor(Fraction(max_abs) / Fraction(pi.lo))
    if last - first + 1 > _SINC_CRITICAL_MAX_ROOTS:
        return None
    roots: list[tuple[float, float]] = []
    for index in range(first, last + 1):
        bracket = _sinc_critical_root_bracket(index, ops)
        if bracket is None:
            return None
        roots.append(bracket)
    return tuple(roots)


def _sinc_critical_root_bracket(
    index: int,
    ops: _IntervalOps,
) -> tuple[float, float] | None:
    # Both n and 2*n+1 must fit the C pi-multiple API's signed int64.
    if not 1 <= index <= (2**63 - 2) // 2:
        return None
    cached = ops._sinc_root_cache.get(index)
    if cached is not None:
        return cached
    start = ops.pi_multiple(index, 1)
    end = ops.pi_multiple(2 * index + 1, 2)
    left, right = start.lo, end.hi
    # Tupper 3.2.10-3.2.15 / 4.6: only a certified sign on a continuous
    # section may restrict an extremum. Here g=t*cos(t)-sin(t) has derivative
    # -t*sin(t) with constant nonzero sign inside this section, exactly one
    # root, and initial sign (-1)**n. Extracted from the C++ sine_quotient_root
    # argument; the existing C kernels supply all directed bounds.
    initial_positive = index % 2 == 0
    for _ in range(_SINC_ROOT_BRACKET_STEPS):
        middle = left + (right - left) * 0.5
        if not left < middle < right or not start.hi < middle < end.lo:
            break
        point = ops.point(middle)
        residual = ops.sub(ops.mul(point, ops.cos(point)), ops.sin(point))
        if residual.lo > 0.0:
            positive = True
        elif residual.hi < 0.0:
            positive = False
        else:
            # Uncertain signs (including large-phase trig fallback) retain
            # the current enclosure; an ulp of padding cannot certify a guess.
            break
        if positive == initial_positive:
            left = middle
        else:
            right = middle
    result = (left, right)
    if len(ops._sinc_root_cache) >= _SINC_ROOT_CACHE_MAX_ENTRIES:
        ops._sinc_root_cache.clear()
    ops._sinc_root_cache[index] = result
    return result
