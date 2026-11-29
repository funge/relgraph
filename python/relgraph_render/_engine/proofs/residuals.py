# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from ..formulas.model import _Relation

import ast
from ..intervals.core import _BOOL_TRUE, _interval_nonzero
from ..evaluation.functions.core import _eval_expr, _LocalEvalCache
from .exact_linear import _exact_linear_interval

from ..evaluation.charts import (
    _chart_for_section,
    _chart_for_interval_affine_section,
    _combine_charts,
)
from ..evaluation.context import _EvalResult, _EvalSet, _IntervalOps
from ..evaluation.functions.core import _eval_expr_set
from ..formulas.model import _product_ast
from ..intervals.core import _bool_and, _bool_is_true, _nonzero_domain_sections
from ..intervals.kernel import _CInterval
from .context import _ResidualChart


def _residual_charts_from_eval_sets(
    left: _EvalSet,
    right: _EvalSet,
    ops: _IntervalOps,
) -> tuple[_ResidualChart, ...]:
    charts: list[_ResidualChart] = []
    for left_branch in left.branches:
        for right_branch in right.branches:
            defined = _bool_and(left_branch.defined, right_branch.defined)
            chart = _combine_charts(ops, left_branch.chart, right_branch.chart)
            if chart is None:
                continue
            residual = _EvalResult(
                ops.sub(left_branch.interval, right_branch.interval),
                defined,
                left_branch.continuous
                and right_branch.continuous
                and _bool_is_true(defined),
                chart,
            )
            charts.append(_ResidualChart(chart.x, chart.y, residual))
    return tuple(charts)


def _division_residual_charts(
    numerator: ast.expr,
    denominator: ast.expr,
    other: ast.expr,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    recover_interval_affine: bool = False,
) -> tuple[_ResidualChart, ...]:
    denominator_value = _eval_expr_set(denominator, x, y, ops)
    cross_right_ast = _product_ast(other, denominator)
    charts: list[_ResidualChart] = []
    for denominator_branch in denominator_value.branches:
        for denominator_section, denominator_defined in _nonzero_domain_sections(
            denominator_branch.interval,
            ops,
        ):
            denominator_chart = _chart_for_section(
                denominator_branch,
                denominator_section.interval,
                ops,
            )
            if denominator_chart is None and recover_interval_affine:
                denominator_chart = _chart_for_interval_affine_section(
                    denominator_branch, denominator_section.interval, ops
                )
            if denominator_chart is None:
                continue

            left = _eval_expr_set(
                numerator, denominator_chart.x, denominator_chart.y, ops
            )
            right = _eval_expr_set(
                cross_right_ast,
                denominator_chart.x,
                denominator_chart.y,
                ops,
            )
            for left_branch in left.branches:
                for right_branch in right.branches:
                    defined = _bool_and(
                        left_branch.defined,
                        right_branch.defined,
                        denominator_branch.defined,
                        denominator_defined,
                    )
                    chart = _combine_charts(
                        ops,
                        denominator_chart,
                        left_branch.chart,
                        right_branch.chart,
                    )
                    if chart is None:
                        continue
                    residual = _EvalResult(
                        ops.sub(left_branch.interval, right_branch.interval),
                        defined,
                        left_branch.continuous
                        and right_branch.continuous
                        and denominator_branch.continuous
                        and denominator_section.continuous
                        and _bool_is_true(defined),
                        chart,
                    )
                    charts.append(_ResidualChart(chart.x, chart.y, residual))
    return tuple(charts)


def _relation_residual(
    self: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    local_cache: _LocalEvalCache | None = None,
) -> _EvalResult:
    if local_cache is not None and type(local_cache) is not _LocalEvalCache:
        raise TypeError("residual local cache must be disposable")
    if self.exact_linear_residual is not None:
        return _EvalResult(
            _exact_linear_interval(self.exact_linear_residual, x, y, ops),
            _BOOL_TRUE,
            True,
        )

    division_equation = self.semantic_division_equation()
    if division_equation is not None:
        numerator, denominator, other = division_equation
        left = _eval_expr(numerator, x, y, ops, cache=local_cache)
        right = _eval_expr(
            _product_ast(other, denominator), x, y, ops, cache=local_cache
        )
        denominator_value = _eval_expr(denominator, x, y, ops, cache=local_cache)
        domain = _bool_and(
            denominator_value.defined,
            _interval_nonzero(denominator_value.interval, ops),
        )
        defined = _bool_and(left.defined, right.defined, domain)
        return _EvalResult(
            ops.sub(left.interval, right.interval),
            defined,
            left.continuous
            and right.continuous
            and denominator_value.continuous
            and _bool_is_true(domain),
        )

    left = _eval_expr(self.left, x, y, ops, cache=local_cache)
    right = _eval_expr(self.right, x, y, ops, cache=local_cache)
    defined = _bool_and(left.defined, right.defined)
    return _EvalResult(
        ops.sub(left.interval, right.interval),
        defined,
        left.continuous and right.continuous and _bool_is_true(defined),
    )


def _relation_residual_charts(
    self: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> tuple[_ResidualChart, ...]:
    division_equation = self.semantic_division_equation()
    if division_equation is not None:
        numerator, denominator, other = division_equation
        return _division_residual_charts(
            numerator,
            denominator,
            other,
            x,
            y,
            ops,
        )

    left = _eval_expr_set(self.left, x, y, ops)
    right = _eval_expr_set(self.right, x, y, ops)
    return _residual_charts_from_eval_sets(left, right, ops)
