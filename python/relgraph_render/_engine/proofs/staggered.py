# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Regional bounds for squared distances on alternating rows."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import TypeGuard

from ..evaluation.comparisons import _compare_eval_sets
from ..evaluation.context import _EvalResult, _EvalSet, _IntervalOps
from ..evaluation.functions.core import _eval_expr_set
from ..formulas.model import (
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _ast_equivalent,
    _call_arguments,
    _Formula,
)
from ..intervals.core import _BOOL_TRUE, _bool_is_true
from ..intervals.kernel import _CBoolInterval, _CInterval


@dataclass(frozen=True)
class _StaggeredGrid:
    left: ast.expr
    scale: ast.expr
    frequency: int


def _binary(node: ast.expr, op: type[ast.operator]) -> TypeGuard[ast.BinOp]:
    return isinstance(node, ast.BinOp) and isinstance(node.op, op)


def _integer(node: ast.expr) -> int | None:
    return (
        node.value
        if isinstance(node, ast.Constant) and type(node.value) is int
        else None
    )


def _half(node: ast.expr) -> bool:
    return (
        _binary(node, ast.Div)
        and _integer(node.left) == 1
        and _integer(node.right) == 2
    )


def _centered_phase(node: ast.expr) -> ast.expr | None:
    if not _binary(node, ast.Pow) or _integer(node.right) != 2:
        return None
    centered = node.left
    if not _binary(centered, ast.Sub) or not _half(centered.right):
        return None
    frac = centered.left
    if not _binary(frac, ast.Sub):
        return None
    args = _call_arguments(frac.right, "floor", 1)
    return frac.left if args and _ast_equivalent(frac.left, args[0]) else None


def _staggered_grid(formula: _Formula) -> _StaggeredGrid | None:
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    relation = formula.alternatives[0][0]
    rhs = relation.right
    if (
        relation.operator != ">"
        or not _binary(rhs, ast.Mult)
        or not _binary(rhs.right, ast.Add)
    ):
        return None
    for i, node in enumerate(ast.walk(rhs)):
        if (
            i >= 192
            or hasattr(node, _EXACT_DECIMAL_NUMERATOR_ATTR)
            or hasattr(node, _EXACT_DECIMAL_DENOMINATOR_ATTR)
        ):
            return None
    scale = rhs.left
    coefficient = scale
    if (
        _binary(scale, ast.Mult)
        and isinstance(scale.right, ast.Name)
        and scale.right.id == "pi"
    ):
        coefficient = scale.left
    c = _integer(coefficient)
    if c is None or not 1 <= c <= 2**20:
        return None
    p = _centered_phase(rhs.right.left)
    q = _centered_phase(rhs.right.right)
    if p is None or q is None or not _binary(p, ast.Mult) or not _binary(q, ast.Mult):
        return None
    k = _integer(q.left)
    if k is None or not 1 <= k <= 2**20 or _integer(p.left) != k:
        return None
    if not (
        isinstance(q.right, ast.Name)
        and q.right.id == "y"
        and _binary(p.right, ast.Sub)
        and isinstance(p.right.left, ast.Name)
        and p.right.left.id == "x"
    ):
        return None
    # p = k*(x - (floor(q/2) - floor(q)/2)/k), q = k*y.
    offset = p.right.right
    if (
        not _binary(offset, ast.Div)
        or _integer(offset.right) != k
        or not _binary(offset.left, ast.Sub)
    ):
        return None
    a, b = offset.left.left, offset.left.right
    floor_half = _call_arguments(a, "floor", 1)
    if not (
        floor_half
        and _binary(floor_half[0], ast.Div)
        and _integer(floor_half[0].right) == 2
        and _ast_equivalent(floor_half[0].left, q)
    ):
        return None
    if not _binary(b, ast.Mult) or not _half(b.left):
        return None
    floor_q = _call_arguments(b.right, "floor", 1)
    if not floor_q or not _ast_equivalent(floor_q[0], q):
        return None
    return _StaggeredGrid(relation.left, scale, k)


def _square_distance(v: _CInterval, center: float, ops: _IntervalOps) -> _CInterval:
    d = ops.abs(ops.sub(v, ops.point(center)))
    return ops.mul(d, d)


def _horizontal(p: _CInterval, ops: _IntervalOps) -> _CInterval:
    j = math.floor(p.lo)
    if math.floor(p.hi) == j:
        return _square_distance(p, j + 0.5, ops)
    if p.hi >= j + 2:
        return ops.make(0, 0.25)
    # A crossed integer attains 1/4. Include the nearer half-integer
    # on each side, even when one endpoint is exactly on the cut.
    a = _square_distance(p, j + 0.5, ops)
    b = _square_distance(p, j + 1.5, ops)
    return ops.make(min(a.lo, b.lo), 0.25)


def _grid_distance(
    k: int, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _CInterval | None:
    freq = ops.point(k)
    u, v = ops.mul(freq, x), ops.mul(freq, y)
    # Leave room for exactly representable half-integer centers.
    if not all(-(2**50) <= a.lo <= a.hi <= 2**50 for a in (u, v)):
        return None
    first, last = math.floor(v.lo), math.floor(v.hi)
    if last - first > 2:
        return ops.make(0, 0.5)
    result = ops.empty()
    for j in range(first, last + 1):
        ops.cooperate()
        # Tupper §§3.2.15, 4.4.1. The closed strips cover both limits.
        # floor(q/2) - floor(q)/2 = -(j mod 2)/2, also for j < 0.
        strip = ops.make(max(v.lo, j), min(v.hi, j + 1))
        p = ops.add(u, ops.point(0.5)) if j % 2 else u
        distance = ops.add(_horizontal(p, ops), _square_distance(strip, j + 0.5, ops))
        result = ops.hull(result, distance)
    return result


def _grid_region_bound(
    plan: _StaggeredGrid, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _CBoolInterval | None:
    distance = _grid_distance(plan.frequency, x, y, ops)
    if distance is None:
        return None
    scale = _eval_expr_set(plan.scale, x, y, ops)
    if len(scale.branches) != 1 or not _bool_is_true(scale.defined):
        return None
    value = ops.mul(scale.branches[0].interval, distance)
    # The offset may jump across a row. This enclosure is used for a
    # uniform comparison only, never as a continuous chart.
    right = _EvalSet((_EvalResult(value, _BOOL_TRUE, False),), _BOOL_TRUE, False)
    return _compare_eval_sets(_eval_expr_set(plan.left, x, y, ops), right, ">", ops)
