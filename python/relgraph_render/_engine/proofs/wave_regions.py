# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Uniform bounds for two tents over a sum of periodic distances."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass

from ..evaluation.comparisons import _compare_eval_sets
from ..evaluation.context import _EvalResult, _EvalSet, _IntervalOps
from ..evaluation.functions.core import _eval_expr_set
from ..formulas.model import (
    _Formula,
    _ast_equivalent,
    _call_arguments,
    _bounded_mod_wave_phases,
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
)
from ..intervals.core import _BOOL_TRUE, _bool_is_true
from ..intervals.kernel import _CBoolInterval, _CInterval


@dataclass(frozen=True)
class _WaveRegion:
    left: ast.expr
    phases: tuple[ast.expr, ...]


def _literal(node: ast.expr, value: int) -> bool:
    return (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and node.value == value
    )


def _tent(node: ast.expr, positive: bool) -> ast.expr | None:
    if not (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Sub)
        and _literal(node.left, 1)
    ):
        return None
    args = _call_arguments(node.right, "abs", 1)
    if args is None:
        return None
    distance = args[0]
    if (
        isinstance(distance, ast.BinOp)
        and isinstance(distance.op, ast.Add if positive else ast.Sub)
        and _literal(distance.right, 3 if positive else 1)
    ):
        return distance.left
    return None


def _wave_region_plan(formula: _Formula) -> _WaveRegion | None:
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    relation = formula.alternatives[0][0]
    args = _call_arguments(relation.right, "max", 2)
    if relation.operator != "<" or args is None:
        return None
    a, b = _tent(args[0], False), _tent(args[1], True)
    if a is None or b is None:
        return None
    for i, node in enumerate(ast.walk(relation.right)):
        if (
            i >= 512
            or hasattr(node, _EXACT_DECIMAL_NUMERATOR_ATTR)
            or hasattr(node, _EXACT_DECIMAL_DENOMINATOR_ATTR)
        ):
            return None
    phases = _bounded_mod_wave_phases(a)
    if phases is None or not _ast_equivalent(a, b):
        return None
    return _WaveRegion(relation.left, phases)


def _quarter_wave(p: _CInterval, ops: _IntervalOps) -> _CInterval:
    # Tupper §3.2.15. Rounding only proposes a section. Prove coverage
    # by directed subtraction from an exactly representable even integer.
    if -(2**50) <= p.lo <= p.hi <= 2**50:
        k = round((p.lo + p.hi) * 0.25)
        distance = ops.abs(ops.sub(p, ops.point(2 * k)))
        if 0 <= distance.lo <= distance.hi <= 2:
            value = ops.sub(ops.point(1), distance)
            return ops.neg(value) if k % 2 else value
    return ops.make(-1, 1)


def _wave_region_bound(
    plan: _WaveRegion, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _CBoolInterval | None:
    total = ops.point(0)
    for phase in plan.phases:
        ops.cooperate()
        value = _eval_expr_set(phase, x, y, ops)
        if (
            len(value.branches) != 1
            or not _bool_is_true(value.defined)
            or not _bool_is_true(value.branches[0].defined)
        ):
            return None
        p = value.branches[0].interval
        if not (math.isfinite(p.lo) and math.isfinite(p.hi) and p.lo <= p.hi):
            return None
        total = ops.add(total, _quarter_wave(p, ops))
    # max(1-|s-1|,1-|s+3|) over the same directed sum.
    one = ops.point(1)
    right = ops.max(
        ops.sub(one, ops.abs(ops.sub(total, one))),
        ops.sub(one, ops.abs(ops.add(total, ops.point(3)))),
    )
    bound = _EvalSet((_EvalResult(right, _BOOL_TRUE, True),), _BOOL_TRUE, True)
    return _compare_eval_sets(_eval_expr_set(plan.left, x, y, ops), bound, "<", ops)
