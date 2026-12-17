# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from . import residuals as _residuals
from . import geometry as _geometry
import ast
import math
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, Iterator
from ..evaluation.context import _EvalSet, _IntervalOps
from ..evaluation.functions.core import _eval_expr, _LocalEvalCache
from ..formulas.model import _Relation
from ..intervals.core import _bool_is_true, _interval_is_point
from ..intervals.kernel import _CInterval
from .context import _Box, _ResidualChart


_RESIDUAL_CHART_MAX_DEPTH = 3


_RESIDUAL_CHART_MAX_BOXES = 96


class _SignChangeProofKind(IntEnum):
    NONE = 0
    STANDARD_SAMPLE = 1
    SALIENT_SAMPLE = 2


@dataclass(frozen=True)
class _ResidualChartSearch:
    charts: tuple[_ResidualChart, ...]
    subdivisions: int


def _relation_has_noncontinuous_gcd(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    for expression in (relation.left, relation.right):
        for node in ast.walk(expression):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "gcd"
            ):
                continue
            for argument_node in node.args:
                argument = _eval_expr(argument_node, x, y, ops)
                if argument.continuous and _interval_is_point(argument.interval, ops):
                    continue
                # A total finite singleton image on this whole box is a
                # constant argument, regardless of conservative dependency
                # continuity. Never borrow conditional or partial facts.
                if not (
                    type(ops) is _IntervalOps
                    and ops._eval_set_scope is None
                    and _bool_is_true(argument.defined)
                    and math.isfinite(argument.interval.lo)
                    and _interval_is_point(argument.interval, ops)
                ):
                    return True
    return False


def _semantic_residual_charts(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> tuple[_ResidualChart, ...]:
    return tuple(
        chart
        for chart in _residuals._relation_residual_charts(relation, x, y, ops)
        if chart.residual.continuous
        and _bool_is_true(chart.residual.defined)
        and chart.residual.chart is not None
    )


def _relation_has_strict_sign_change(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    left: _EvalSet,
    right: _EvalSet,
) -> bool:
    """Certify a root and a nonroot. Callers own guards and pixel containment."""
    if relation.operator not in {"=", "=="} or ops._eval_set_scope is not None:
        return False
    if not _finite_nonempty_coordinates(x, y):
        return False
    for value in (left, right):
        if (
            not _bool_is_true(value.defined)
            or not value.continuous
            or len(value.branches) != 1
        ):
            return False
        branch = value.branches[0]
        if not _bool_is_true(branch.defined) or not branch.continuous:
            return False
        interval = branch.interval
        if interval.lo > interval.hi or not all(
            math.isfinite(endpoint) for endpoint in (interval.lo, interval.hi)
        ):
            return False
    if _relation_has_noncontinuous_gcd(relation, x, y, ops):
        return False

    # Tupper 4.2.6 gives a root on the connected semantic chart. Strict
    # opposite signs also give nonroots, so 2.9.2's Boolean range is MAYBE.
    # Exact-zero-only presence, other chart searches and raster classification
    # remain with their original consumers; see guarded-mixed-equality.md.
    for chart in _semantic_residual_charts(relation, x, y, ops):
        ops.cooperate()
        if not _finite_nonempty_coordinates(chart.x, chart.y):
            continue
        first: int | None = None
        previous: int | None = None
        for index, (px, py) in enumerate(_geometry._edge_samples(chart.x, chart.y)):
            ops.cooperate()
            sign = _sample_residual_sign(relation, ops, px, py)
            if index == 0:
                first = sign
            if previous in (-1, 1) and sign in (-1, 1) and previous != sign:
                return True
            previous = sign
        if previous in (-1, 1) and first in (-1, 1) and previous != first:
            return True
    return False


def _finite_nonempty_coordinates(x: _CInterval, y: _CInterval) -> bool:
    return (
        x.lo <= x.hi
        and y.lo <= y.hi
        and all(math.isfinite(endpoint) for endpoint in (x.lo, x.hi, y.lo, y.hi))
    )


def _interval_affine_residual_charts(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> tuple[_ResidualChart, ...]:
    """Additional contained witness candidates, never an exhaustive cover."""
    division_equation = relation.semantic_division_equation()
    if division_equation is None:
        return ()
    return tuple(
        chart
        for chart in _residuals._division_residual_charts(
            *division_equation, x, y, ops, recover_interval_affine=True
        )
        if chart.residual.continuous
        and _bool_is_true(chart.residual.defined)
        and chart.residual.chart is not None
    )


def _continuous_residual_charts(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> tuple[_ResidualChart, ...]:
    return _continuous_residual_chart_search(relation, x, y, ops).charts


class _ContinuousResidualCharts(Iterator[_ResidualChart]):
    """One bounded BFS owner, consumed only as far as its caller needs."""

    def __init__(
        self, relation: _Relation, x: _CInterval, y: _CInterval, ops: _IntervalOps
    ) -> None:
        self._relation = relation
        self._ops = ops
        self._pending: deque[_Box] = deque([_Box(x, y, 0)])
        self._processed = 0
        self.subdivisions = 0
        self.charts_found = 0
        self._operation_error: StopIteration | None = None

    def __next__(self) -> _ResidualChart:
        if self._operation_error is not None:
            raise StopIteration
        try:
            chart = self._next_chart()
        except StopIteration as error:
            # Iterator consumers swallow this exception; restore it at their boundary.
            self._operation_error = error
            raise
        if chart is None:
            raise StopIteration
        return chart

    def raise_if_failed(self) -> None:
        if self._operation_error is not None:
            raise self._operation_error

    def _next_chart(self) -> _ResidualChart | None:
        # Only definitely continuous, defined connected charts can certify roots.
        while self._pending and self._processed < _RESIDUAL_CHART_MAX_BOXES:
            box = self._pending.popleft()
            self._processed += 1
            # Tupper §4.5: share full scalar results only within this box.
            if (
                type(self._ops) is _IntervalOps
                and self._ops._eval_set_scope is None
                and type(self._relation) is _Relation
                and self._relation.repeats_angular_expression
            ):
                residual = _residuals._relation_residual(
                    self._relation, box.x, box.y, self._ops, local_cache=_LocalEvalCache()
                )
            else:
                residual = _residuals._relation_residual(
                    self._relation, box.x, box.y, self._ops
                )
            if residual.continuous:
                self.charts_found += 1
                return _ResidualChart(box.x, box.y, residual)
            if box.depth >= _RESIDUAL_CHART_MAX_DEPTH:
                continue
            children = _geometry._split_residual_box(box, self._ops)
            if children:
                self.subdivisions += 1
                self._pending.extend(children)
        return None


@dataclass(frozen=True)
class _ResidualChartProof:
    proof: _SignChangeProofKind
    subdivisions: int
    has_charts: bool


def _continuous_residual_chart_search(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _ResidualChartSearch:
    search = _ContinuousResidualCharts(relation, x, y, ops)
    charts = tuple(search)
    search.raise_if_failed()
    return _ResidualChartSearch(charts, search.subdivisions)


def _continuous_residual_sign_change_search(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _ResidualChartProof:
    search = _ContinuousResidualCharts(relation, x, y, ops)
    # The existing consumer stops only at STANDARD; SALIENT retains full search.
    proof = _best_chart_sign_change_proof(relation, ops, search)
    search.raise_if_failed()
    return _ResidualChartProof(proof, search.subdivisions, search.charts_found > 0)


def _chart_has_sign_change_solution(
    relation: _Relation,
    ops: _IntervalOps,
    chart: _ResidualChart,
) -> bool:
    return (
        _chart_sign_change_proof_kind(
            relation,
            ops,
            chart,
        )
        != _SignChangeProofKind.NONE
    )


def _best_chart_sign_change_proof(
    relation: _Relation,
    ops: _IntervalOps,
    charts: Iterable[_ResidualChart],
) -> _SignChangeProofKind:
    best = _SignChangeProofKind.NONE
    for chart in charts:
        proof = _chart_sign_change_proof_kind(relation, ops, chart)
        if proof == _SignChangeProofKind.STANDARD_SAMPLE:
            return proof
        if proof == _SignChangeProofKind.SALIENT_SAMPLE:
            best = proof
    return best


def _chart_sign_change_proof_kind(
    relation: _Relation,
    ops: _IntervalOps,
    chart: _ResidualChart,
) -> _SignChangeProofKind:
    residual_interval = chart.residual.interval
    if (
        ops.is_empty(residual_interval)
        or residual_interval.hi < 0.0
        or residual_interval.lo > 0.0
    ):
        return _SignChangeProofKind.NONE

    edge_samples = _geometry._edge_samples(chart.x, chart.y)
    edge_values = [
        _sample_residual_sign(relation, ops, x_value, y_value)
        for x_value, y_value in edge_samples
    ]
    if any(sign == 0 for sign in edge_values):
        return _SignChangeProofKind.STANDARD_SAMPLE

    for start, end in _edge_segments(len(edge_values)):
        first = edge_values[start]
        second = edge_values[end]
        if first is not None and second is not None and first != second:
            return _SignChangeProofKind.STANDARD_SAMPLE

    interior_values = [
        _sample_residual_sign(relation, ops, x_value, y_value)
        for x_value in _geometry._interior_samples(chart.x)
        for y_value in _geometry._interior_samples(chart.y)
    ]
    standard_signs = {
        sign for sign in (*edge_values, *interior_values) if sign is not None
    }
    if -1 in standard_signs and 1 in standard_signs:
        return _SignChangeProofKind.STANDARD_SAMPLE

    salient_values = [
        _sample_residual_sign(relation, ops, x_value, y_value)
        for x_value, y_value in _salient_residual_sample_points(relation, chart)
    ]
    signs = {
        sign
        for sign in (*edge_values, *interior_values, *salient_values)
        if sign is not None
    }
    if -1 in signs and 1 in signs:
        return _SignChangeProofKind.SALIENT_SAMPLE
    return _SignChangeProofKind.NONE


def _salient_residual_sample_points(
    relation: _Relation,
    chart: _ResidualChart,
) -> tuple[tuple[float, float], ...]:
    x_values = _axis_samples_with_salient(chart.x, relation.salient_x_samples)
    y_values = _axis_samples_with_salient(chart.y, relation.salient_y_samples)
    if len(x_values) == len(_geometry._boundary_axis_samples(chart.x)) and len(
        y_values
    ) == len(_geometry._boundary_axis_samples(chart.y)):
        return ()
    return _dedupe_sample_points(
        (x_value, y_value) for x_value in x_values for y_value in y_values
    )


def _axis_samples_with_salient(
    interval: _CInterval,
    salient_values: tuple[float, ...],
) -> tuple[float, ...]:
    values = list(_geometry._boundary_axis_samples(interval))
    for value in salient_values:
        if interval.lo <= value <= interval.hi and value not in values:
            values.append(value)
    return tuple(sorted(values))


def _dedupe_sample_points(
    points: Iterable[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    deduped: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for point in points:
        if point in seen:
            continue
        deduped.append(point)
        seen.add(point)
    return tuple(deduped)


def _sample_residual_sign(
    relation: _Relation,
    ops: _IntervalOps,
    x_value: float,
    y_value: float,
) -> int | None:
    x, y = ops.point(x_value), ops.point(y_value)
    if (
        type(ops) is _IntervalOps
        and ops._eval_set_scope is None
        and math.isfinite(x_value)
        and math.isfinite(y_value)
    ):
        result = _residuals._relation_residual(
            relation, x, y, ops, local_cache=_LocalEvalCache()
        )
    else:
        result = _residuals._relation_residual(relation, x, y, ops)
    if not _bool_is_true(result.defined):
        return None
    point = result.interval
    if ops.is_empty(point):
        return None
    if point.lo == 0.0 and point.hi == 0.0:
        return 0
    if point.hi < 0.0:
        return -1
    if point.lo > 0.0:
        return 1
    return None


def _edge_segments(sample_count: int) -> tuple[tuple[int, int], ...]:
    return tuple((index, (index + 1) % sample_count) for index in range(sample_count))
