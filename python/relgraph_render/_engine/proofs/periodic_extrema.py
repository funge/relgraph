# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast
import math
import sys
from ..evaluation.context import _ChartDomain, _EvalResult, _EvalSet, _IntervalOps
from ..evaluation.comparisons import _compare_eval_sets
from .geometry import _midpoint
from .periodic_samples import (
    _PERIODIC_WITNESS_AXIS_SAMPLE_LIMIT,
    _phase_sample_segments,
)
from ..evaluation.functions.core import _eval_expr, _eval_expr_set
from ..formulas.model import (
    _PeriodicExtremumCandidate,
    _bounded_exact_axis_affine,
    _single_axis_affine,
)
from ..intervals.core import (
    _BOOL_TRUE,
    _bool_is_true,
    _fraction_interval,
    _periodic_pi_boundaries,
)
from ..intervals.kernel import _CInterval


def _attained_strip_extrema(
    expression: ast.AST,
    axis: str,
    inward: _CInterval,
    ranges: tuple[_CInterval, ...],
    ops: _IntervalOps,
) -> tuple[tuple[_CInterval, tuple[_CInterval, ...]], ...]:
    """Group exact extrema by their common continuous attaining domain."""
    if not (
        isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Name)
        and expression.func.id in {"sin", "cos"}
        and len(expression.args) == 1
        and not expression.keywords
        and -math.inf < inward.lo < inward.hi < math.inf
        and any(r.lo <= -1 or r.hi >= 1 for r in ranges)
    ):
        return ()
    # Both recognizers require a total affine phase. Preserve non-binary
    # rational coefficients with outward bounds, including decimal literals.
    phase = expression.args[0]
    affine = _single_axis_affine(phase)
    if affine is not None and affine[0] == axis:
        scale, offset = ops.point(affine[1]), ops.point(affine[2])
    else:
        exact = _bounded_exact_axis_affine(phase)
        if exact is None or exact[0] != axis:
            return _continuous_segment_extrema(
                phase, expression.func.id, axis, inward, ranges, ops
            )
        scale = _fraction_interval(exact[1], ops)
        offset = _fraction_interval(exact[2], ops)
    if not all(
        math.isfinite(v)
        for v in (inward.lo, inward.hi, scale.lo, scale.hi, offset.lo, offset.hi)
    ):
        return ()

    first = ops.add(ops.mul(ops.point(inward.lo), scale), offset)
    last = ops.add(ops.mul(ops.point(inward.hi), scale), offset)
    # The outer range is only a filter. A whole directed target bracket
    # strictly between the endpoint enclosures proves actual attainment.
    extrema = tuple(
        ops.point(value)
        for value in (-1.0, 1.0)
        if any(r.lo <= value <= r.hi for r in ranges)
        and _phase_pair_crosses_periodic_extremum(
            first, last, expression.func.id, value > 0, ops
        )
    )
    return ((inward, extrema),) if extrema else ()


def _continuous_segment_extrema(
    phase: ast.AST,
    name: str,
    axis: str,
    inward: _CInterval,
    ranges: tuple[_CInterval, ...],
    ops: _IntervalOps,
) -> tuple[tuple[_CInterval, tuple[_CInterval, ...]], ...]:
    # Tupper §§3.2.15, 4.2.6, 4.3. A pole can invalidate the whole strip
    # while leaving one half usable. Never connect across a partial phase.
    if ops.expression_dependency(phase) != axis:
        return ()
    zero = ops.point(0.0)

    def cover(domain: _CInterval) -> _CInterval | None:
        x, y = (domain, zero) if axis == "x" else (zero, domain)
        result = _eval_expr(phase, x, y, ops)
        if not (result.continuous and _bool_is_true(result.defined)):
            return None
        interval = result.interval
        if not -math.inf < interval.lo <= interval.hi < math.inf:
            return None
        return interval

    attained = []
    mid = _midpoint(inward)
    for lo, hi in ((inward.lo, mid), (mid, inward.hi)):
        if not inward.lo <= lo < hi <= inward.hi:
            continue
        domain = ops.make(lo, hi)
        if cover(domain) is None:
            continue
        first, last = cover(ops.point(lo)), cover(ops.point(hi))
        if first is None or last is None:
            continue
        extrema = tuple(
            ops.point(value)
            for value in (-1.0, 1.0)
            if any(r.lo <= value <= r.hi for r in ranges)
            and _phase_pair_crosses_periodic_extremum(
                first, last, name, value > 0, ops, one_period=True
            )
        )
        if extrema:
            attained.append((domain, extrema))
    return tuple(attained)


def _periodic_extremum_candidate_has_chart_solution(
    candidate: _PeriodicExtremumCandidate,
    operator: str,
    chart: _ChartDomain,
    ops: _IntervalOps,
    *,
    witness: tuple[bool, float] | None = None,
) -> bool:
    witnesses = (
        (witness,)
        if witness is not None
        else _periodic_extremum_witnesses(candidate, operator)
    )
    if not witnesses:
        return False

    for want_max, threshold in witnesses:
        threshold_value = _point_eval_set(threshold, ops)
        for first, second, segment_chart in _phase_sample_segments(
            candidate.phase,
            chart,
            ops,
        ):
            # Tupper's periodic extrema sections give the target value; continuity
            # on this segment gives the point witness without inverting the phase.
            if not _phase_pair_crosses_periodic_extremum(
                first,
                second,
                candidate.name,
                want_max,
                ops,
            ):
                continue

            if operator in {"=", "=="}:
                if _independent_axis_extremum_equality_has_solution(
                    candidate,
                    threshold,
                    segment_chart,
                    ops,
                ):
                    return True
                continue

            rest = _eval_expr_set(candidate.rest, segment_chart.x, segment_chart.y, ops)
            if _bool_is_true(_compare_eval_sets(rest, threshold_value, operator, ops)):
                return True
    return False


def _periodic_extremum_candidate_may_cross_branch(
    candidate: _PeriodicExtremumCandidate,
    operator: str,
    value: _CInterval,
    _ops: _IntervalOps,
) -> bool:
    return any(
        _periodic_extremum_target_may_be_between(candidate.name, want_max, value)
        for want_max, _ in _periodic_extremum_witnesses(candidate, operator)
    )


def _periodic_extremum_witness(
    candidate: _PeriodicExtremumCandidate,
    operator: str,
) -> tuple[bool, float] | None:
    if candidate.name not in {"sin", "cos"} or candidate.term_sign not in {-1, 1}:
        return None
    if operator in {">", ">="}:
        return (candidate.term_sign > 0, -1.0)
    if operator in {"<", "<="}:
        return (candidate.term_sign < 0, 1.0)
    return None


def _periodic_extremum_witnesses(
    candidate: _PeriodicExtremumCandidate,
    operator: str,
) -> tuple[tuple[bool, float], ...]:
    witness = _periodic_extremum_witness(candidate, operator)
    if witness is not None:
        return (witness,)
    if operator not in {"=", "=="}:
        return ()
    if candidate.name not in {"sin", "cos"} or candidate.term_sign not in {-1, 1}:
        return ()
    return (
        (True, float(-candidate.term_sign)),
        (False, float(candidate.term_sign)),
    )


def _periodic_extremum_target_may_be_between(
    name: str,
    want_max: bool,
    value: _CInterval,
) -> bool:
    parameters = _periodic_extremum_parameters(name, want_max)
    if parameters is None:
        return False
    phase_numerator, period_numerator, denominator = parameters
    return _float_periodic_pi_target_may_be_between(
        value.lo,
        value.hi,
        phase_numerator=phase_numerator,
        period_numerator=period_numerator,
        denominator=denominator,
    )


def _independent_axis_extremum_equality_has_solution(
    candidate: _PeriodicExtremumCandidate,
    threshold: float,
    chart: _ChartDomain,
    ops: _IntervalOps,
) -> bool:
    # For rest(axis) + sign * periodic(phase(other_axis)) = 0, the two
    # coordinates may be chosen independently. Keep this exact proof narrow:
    # the non-periodic term must be the other coordinate itself.
    if not isinstance(candidate.rest, ast.Name) or candidate.rest.id not in {"x", "y"}:
        return False
    rest_axis = candidate.rest.id
    phase_dependency = ops.expression_dependency(candidate.phase)
    if phase_dependency not in {"x", "y"} or phase_dependency == rest_axis:
        return False
    rest_interval = chart.x if rest_axis == "x" else chart.y
    return rest_interval.lo <= threshold <= rest_interval.hi


def _periodic_extremum_parameters(
    name: str,
    want_max: bool,
) -> tuple[int, int, int] | None:
    if name == "sin":
        return (1, 4, 2) if want_max else (3, 4, 2)
    if name == "cos":
        return (0, 2, 1) if want_max else (1, 2, 1)
    return None


def _periodic_pi_target_between(
    lo: float,
    hi: float,
    ops: _IntervalOps,
    *,
    phase_numerator: int,
    period_numerator: int,
    denominator: int,
) -> bool:
    if not math.isfinite(lo) or not math.isfinite(hi) or not lo < hi:
        return False

    boundaries = _periodic_pi_boundaries(
        ops.make(lo, hi),
        ops,
        phase_numerator=phase_numerator,
        period_numerator=period_numerator,
        denominator=denominator,
        max_boundaries=_PERIODIC_WITNESS_AXIS_SAMPLE_LIMIT,
        boundary_continuous=True,
    )
    if boundaries is None:
        return False
    return any(
        lo < boundary.interval.lo and boundary.interval.hi < hi
        for boundary in boundaries
    )


def _float_periodic_pi_target_may_be_between(
    lo: float,
    hi: float,
    *,
    phase_numerator: int,
    period_numerator: int,
    denominator: int,
) -> bool:
    if (
        denominator <= 0
        or period_numerator <= 0
        or not math.isfinite(lo)
        or not math.isfinite(hi)
        or not lo <= hi
    ):
        return False
    period = period_numerator * math.pi / denominator
    phase = phase_numerator * math.pi / denominator
    quotient = math.ceil((lo - phase) / period)
    target = quotient * period + phase
    scale = max(1.0, abs(lo), abs(hi), abs(target))
    margin = 16.0 * sys.float_info.epsilon * scale
    return lo - margin <= target <= hi + margin


def _point_eval_set(value: float, ops: _IntervalOps) -> _EvalSet:
    return _EvalSet(
        (_EvalResult(ops.point(value), _BOOL_TRUE, True),), _BOOL_TRUE, True
    )


def _continuous_phase_branches(
    phase: ast.AST,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> tuple[_EvalResult, ...]:
    phase_value = _eval_expr_set(phase, x, y, ops)
    return tuple(
        branch
        for branch in phase_value.branches
        if branch.chart is not None
        and branch.continuous
        and _bool_is_true(branch.defined)
    )


def _phase_pair_crosses_periodic_extremum(
    first: _CInterval,
    second: _CInterval,
    name: str,
    want_max: bool,
    ops: _IntervalOps,
    *,
    one_period: bool = False,
) -> bool:
    parameters = _periodic_extremum_parameters(name, want_max)
    if parameters is None:
        return False
    phase_numerator, period_numerator, denominator = parameters
    if second.hi < first.lo:
        first, second = second, first
    if not first.hi < second.lo:
        return False
    # A subinterval suffices for existence. Eight radians covers a period
    # and avoids enumerating every turn near a pole. Rounding can only
    # affect the search window: the directed bracket must fit strictly.
    hi = min(second.lo, first.hi + 8.0) if one_period else second.lo
    return _periodic_pi_target_between(
        first.hi,
        hi,
        ops,
        phase_numerator=phase_numerator,
        period_numerator=period_numerator,
        denominator=denominator,
    )
