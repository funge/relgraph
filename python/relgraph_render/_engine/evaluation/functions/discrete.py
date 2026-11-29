# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Discrete floor/ceil/factorial set evaluation with strict domain metadata."""

from __future__ import annotations

from relgraph_eval.functions.discrete import (
    _integer_scalar_result as _integer_scalar_result,
    _factorial_result as _factorial_result,
    _factorial_eval_set as _factorial_eval_set,
    _integer_function_result as _integer_function_result,
)


from typing import Callable
from ...intervals.kernel import _CInterval

import math

from ..branches import _branch_choice
from ..context import _EvalResult, _EvalSet, _IntervalOps
from ..charts import _chart_for_section
from ..sets import _eval_set
from ...intervals.core import (
    _integer_function_cover,
    _interval_is_point,
    _bool_is_true,
)


def _integer_function_eval_set(
    argument: _EvalSet,
    operation: Callable[[_CInterval], _CInterval],
    ops: _IntervalOps,
    *,
    operator_name: str,
    branch_site: object | None = None,
) -> _EvalSet:
    branches: list[_EvalResult] = []
    for branch in argument.branches:
        if branch.constant is not None:
            result = _integer_function_result(
                _EvalResult(
                    ops.point(branch.constant),
                    branch.defined,
                    branch.continuous,
                    branch.chart,
                    constant=branch.constant,
                    branch_map=branch.branch_map,
                ),
                operation,
                ops,
                branch_site=branch_site,
            )
            branches.append(result)
            ops.record_operator_sections(
                operator_name,
                1,
                noncontinuous_sections=int(not result.continuous),
            )
            continue
        # A total singleton input cannot cross an integer jump, even when
        # the input has no source-constant tag. Keep the original chart and
        # incoming continuity; partial/conditional/custom contexts stay as before.
        singleton_input = (
            type(ops) is _IntervalOps
            and ops._eval_set_scope is None
            and _bool_is_true(argument.defined)
            and _bool_is_true(branch.defined)
            and math.isfinite(branch.interval.lo)
            and _interval_is_point(branch.interval, ops)
        )
        cover = _integer_function_cover(branch.interval, ops)
        output_branches: list[_EvalResult] = []
        for section in cover.sections:
            chart = _chart_for_section(branch, section.interval, ops)
            result = _integer_function_result(
                _EvalResult(
                    section.interval,
                    branch.defined,
                    branch.continuous and (section.continuous or singleton_input),
                    chart,
                    branch_map=branch.branch_map,
                ),
                operation,
                ops,
                branch_site=branch_site,
            )
            lo, hi = result.interval.lo, result.interval.hi
            if section.boundary and -(2**53) <= lo < hi <= 2**53 and hi - lo <= 7:
                # Tupper 3.2.19--3.2.21: a jump has discrete integer values,
                # not every real value in its hull. Retain that bounded range
                # set, but do not assign the whole boundary's input chart to
                # any one of its values: its true preimage may be half-open.
                output_branches.extend(
                    _EvalResult(
                        ops.point(integer),
                        result.defined,
                        False,
                        None,
                        constant=float(integer),
                        branch_map=_branch_choice(
                            branch.branch_map, branch_site, integer
                        ),
                    )
                    for integer in range(int(lo), int(hi) + 1)
                )
            else:
                output_branches.append(result)
        missing_chart_sections = sum(
            branch.chart is not None and result.chart is None
            for result in output_branches
        )
        noncontinuous_sections = sum(
            not result.continuous for result in output_branches
        )
        branches.extend(output_branches)
        ops.record_operator_sections(
            operator_name,
            len(output_branches),
            noncontinuous_sections=noncontinuous_sections,
            missing_chart_sections=missing_chart_sections,
        )
    return _eval_set(tuple(branches), argument.defined, argument.continuous, ops)
