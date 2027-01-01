# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Directed magnitude tests for unions of signed quotient equations."""

from __future__ import annotations

import ast
import math

from ..evaluation.context import _IntervalOps
from ..formulas.model import _ast_equivalent, _call_operand, _Formula
from ..intervals.core import _BOOL_FALSE, _BOOL_MAYBE
from ..intervals.kernel import _CBoolInterval, _CInterval
from ..intervals.logic import Ternary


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
    # Tupper §3.2.10. For 0 < t <= 1, sin(t)-t*cos(t) increases from
    # zero, so t/sin(t) increases from 1. Enclose only defined values.
    if name == "sin" and arg.lo < arg.hi and -1 <= arg.lo and arg.hi <= 1:
        t = ops.abs(arg)
        upper = ops.point(t.hi)
        denominator = ops.sin(upper)
        if denominator.lo > 0:
            lo = 1.0
            if t.lo > 0:
                lower = ops.point(t.lo)
                sine = ops.sin(lower)
                if sine.lo > 0:
                    lo = max(lo, ops.div(lower, sine).lo)
            return ops.make(lo, ops.div(upper, denominator).hi)
    denom = ops.abs(ops.sin(arg) if name == "sin" else ops.cos(arg))
    if denom.lo > 0:
        return ops.div(ops.abs(arg), denom)
    # Every defined quotient is at least |arg| / max |denom| in magnitude.
    # Retain an unbounded upper endpoint across possible poles.
    lower = ops.div(ops.abs(arg), ops.point(denom.hi)).lo if denom.hi > 0 else 0
    return ops.make(lower, math.inf)


def _union_ranges(
    plan: tuple[str, str, str], x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> tuple[_CInterval, _CInterval, _CInterval] | None:
    xy = ops.mul(x, y)
    if not all(-math.inf < z.lo <= z.hi < math.inf for z in (x, y, xy)):
        return None
    ops.cooperate()
    return (
        _magnitude(x, plan[0], ops),
        _magnitude(y, plan[1], ops),
        _magnitude(xy, plan[2], ops),
    )


def _excluded(a: _CInterval, b: _CInterval, c: _CInterval, ops: _IntervalOps) -> bool:
    # Tupper §§2.9.2, 4.4.1. The four signs require one magnitude equality.
    for possible in (ops.add(a, b), ops.abs(ops.sub(a, b))):
        if not (possible.hi < c.lo or possible.lo > c.hi):
            return False
    return True


def _union_region_bound(
    plan: tuple[str, str, str], x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _CBoolInterval | None:
    ranges = _union_ranges(plan, x, y, ops)
    if ranges is None:
        return None
    return _BOOL_FALSE if _excluded(*ranges, ops) else _BOOL_MAYBE


def _union_pixel(
    plan: tuple[str, str, str], x: _CInterval, y: _CInterval,
    wx: _CInterval, wy: _CInterval, ops: _IntervalOps,
) -> Ternary | None:
    ranges = _union_ranges(plan, x, y, ops)
    if ranges is None:
        return None
    if _excluded(*ranges, ops):
        return Ternary.ABSENT
    if not (x.lo <= wx.lo <= wx.hi <= x.hi and y.lo <= wy.lo <= wy.hi <= y.hi):
        return Ternary.UNDECIDED

    # A finite bound across a sine hole never licenses a witness.
    if (
        (x.lo <= 0 <= x.hi and (plan[0] == "sin" or plan[2] == "sin"))
        or (y.lo <= 0 <= y.hi and (plan[1] == "sin" or plan[2] == "sin"))
    ):
        return Ternary.UNDECIDED

    # Tupper §4.2.6. Use two separate continuous residuals, |A|+|B|-|C|
    # and ||A|-|B||-|C|, each scaled by the product of absolute denominators.
    # At regular corners this preserves signs. At a lone pole with nonzero
    # numerator, exactly one scaled term survives, so neither zero can be
    # spurious. An infinite upper bound covers every possible pole.
    poles = [i for i, r in enumerate(ranges) if not math.isfinite(r.hi)]
    if poles:
        if len(poles) != 1:
            return Ternary.UNDECIDED
        arg = (x, y, ops.mul(x, y))[poles[0]]
        if arg.lo <= 0 <= arg.hi:
            return Ternary.UNDECIDED

    above = below = 0
    ys = [(v, _magnitude(v, plan[1], ops)) for v in (ops.point(wy.lo), ops.point(wy.hi))]
    for u in (ops.point(wx.lo), ops.point(wx.hi)):
        ops.cooperate()
        a = _magnitude(u, plan[0], ops)
        if not math.isfinite(a.hi):
            continue
        for v, b in ys:
            c = _magnitude(ops.mul(u, v), plan[2], ops)
            if not math.isfinite(b.hi) or not math.isfinite(c.hi):
                continue
            for bit, value in ((1, ops.add(a, b)), (2, ops.abs(ops.sub(a, b)))):
                if value.lo > c.hi:
                    above |= bit
                elif value.hi < c.lo:
                    below |= bit
            if above & below:
                return Ternary.PRESENT
    return Ternary.UNDECIDED
