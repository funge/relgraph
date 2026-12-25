# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Necessary magnitude ranges for unions of signed quotient equations."""

from __future__ import annotations

import ast
import math

from ..evaluation.context import _IntervalOps
from ..formulas.model import _ast_equivalent, _call_operand, _Formula
from ..intervals.core import _BOOL_FALSE, _BOOL_MAYBE
from ..intervals.kernel import _CBoolInterval, _CInterval


def _quotient_trig(node: ast.expr, variable: str) -> str | None:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Div):
        return None
    arg = node.left
    if variable == "xy":
        if not (
            isinstance(arg, ast.BinOp)
            and isinstance(arg.op, ast.Mult)
            and isinstance(arg.left, ast.Name)
            and arg.left.id == "x"
            and isinstance(arg.right, ast.Name)
            and arg.right.id == "y"
        ):
            return None
    elif not isinstance(arg, ast.Name) or arg.id != variable:
        return None
    for name in ("sin", "cos"):
        operand = _call_operand(node.right, name)
        if operand is not None and _ast_equivalent(arg, operand):
            return name
    return None


def _sign_union(formula: _Formula) -> tuple[str, str, str] | None:
    if len(formula.alternatives) != 4:
        return None
    plan = None
    seen = set()
    for branch in formula.alternatives:
        if len(branch) != 1 or branch[0].operator not in ("=", "=="):
            return None
        lhs, rhs = branch[0].left, branch[0].right
        if not isinstance(lhs, ast.BinOp) or not isinstance(lhs.op, (ast.Add, ast.Sub)):
            return None
        minus = isinstance(rhs, ast.UnaryOp) and isinstance(rhs.op, ast.USub)
        if isinstance(rhs, ast.UnaryOp) and minus:
            rhs = rhs.operand
        a = _quotient_trig(lhs.left, "x")
        b = _quotient_trig(lhs.right, "y")
        c = _quotient_trig(rhs, "xy")
        if not a or not b or not c or (plan is not None and plan != (a, b, c)):
            return None
        plan = a, b, c
        seen.add((isinstance(lhs.op, ast.Sub), minus))
    return plan if len(seen) == 4 else None


def _magnitude(arg: _CInterval, name: str, ops: _IntervalOps) -> _CInterval:
    denom = ops.abs(ops.sin(arg) if name == "sin" else ops.cos(arg))
    if denom.lo > 0:
        return ops.div(ops.abs(arg), denom)
    # Every defined quotient is at least |arg| / max |denom| in magnitude.
    # Retain an unbounded upper endpoint across possible poles.
    lower = ops.div(ops.abs(arg), ops.point(denom.hi)).lo if denom.hi > 0 else 0
    return ops.make(lower, math.inf)


def _union_region_bound(
    plan: tuple[str, str, str], x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _CBoolInterval | None:
    xy = ops.mul(x, y)
    if not all(-math.inf < z.lo <= z.hi < math.inf for z in (x, y, xy)):
        return None
    ops.cooperate()
    a, b, c = (
        _magnitude(x, plan[0], ops),
        _magnitude(y, plan[1], ops),
        _magnitude(xy, plan[2], ops),
    )
    # Tupper §§2.9.2, 4.4.1: any possible original equality requires
    # |C| to meet |A| + |B| or ||A| - |B||. No branch proves existence.
    for possible in (ops.add(a, b), ops.abs(ops.sub(a, b))):
        if not (possible.hi < c.lo or possible.lo > c.hi):
            return _BOOL_MAYBE
    return _BOOL_FALSE
