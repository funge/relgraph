# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bound a polar sine or cosine without evaluating the angle itself."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
from typing import Callable

from relgraph_eval.numeric import _BOOL_TRUE, _bool_is_true
from relgraph_eval.sets import _eval_set_from_result
from relgraph_eval.values import _CInterval, _ChartDomain, _EvalResult, _EvalSet

from relgraph_render._engine.intervals.core import _IntervalOps


@dataclass(frozen=True)
class _PolarProjection:
    axis: str
    phase: ast.Call | None


def _named(node: ast.AST, spelling: str) -> bool:
    return isinstance(node, ast.Name) and node.id == spelling


def _call(node: ast.AST, names: tuple[str, ...], count: int) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in names
        and len(node.args) == count
        and not node.keywords
    )


def _polar_projection(node: ast.Call) -> _PolarProjection | None:
    if not _call(node, ("sin", "cos"), 1):
        return None
    angle = node.args[0]
    phase = None
    if isinstance(angle, ast.BinOp) and isinstance(angle.op, ast.Add):
        angle, term = angle.left, angle.right
        if not _call(angle, ("atan2",), 2):
            angle, term = term, angle
        if not isinstance(term, ast.BinOp) or not isinstance(term.op, ast.Mult):
            return None
        candidate, pi = term.left, term.right
        if not _named(pi, "pi"):
            pi, candidate = candidate, pi
        if not _named(pi, "pi") or not isinstance(candidate, ast.Call):
            return None
        if not _call(candidate, ("floor", "ceil"), 1):
            return None
        phase = candidate
    if not isinstance(angle, ast.Call) or not _call(angle, ("atan2",), 2):
        return None
    if not (_named(angle.args[0], "y") and _named(angle.args[1], "x")):
        return None
    return _PolarProjection("y" if _named(node.func, "sin") else "x", phase)


def _evaluate_polar_projection(
    plan: _PolarProjection,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    evaluate_phase: Callable[[ast.Call], _EvalSet],
) -> _EvalSet | None:
    if not all(map(math.isfinite, (x.lo, x.hi, y.lo, y.hi))):
        return None
    if x.lo > x.hi or y.lo > y.hi or (x.lo <= 0 <= x.hi and y.lo <= 0 <= y.hi):
        return None

    odd_phase = False
    if plan.phase is not None:
        phase = evaluate_phase(plan.phase)
        if not _bool_is_true(phase.defined) or not phase.branches:
            return None
        k = phase.branches[0].interval.lo
        if not math.isfinite(k) or abs(k) >= 2**53 or not k.is_integer():
            return None
        if any(
            not _bool_is_true(branch.defined)
            or branch.interval.lo != k
            or branch.interval.hi != k
            for branch in phase.branches
        ):
            return None
        odd_phase = bool(int(k) % 2)

    # Away from the undefined origin, sin(atan2(y,x)) = y/r and
    # cos(atan2(y,x)) = x/r. A fixed integer multiple of pi contributes
    # only its parity. Unlike atan2, each projection is continuous across
    # the negative-axis cut. Decline if arithmetic cannot prove r > 0.
    ax, ay = ops.abs(x), ops.abs(y)
    radius = ops.sqrt(ops.add(ops.mul(ax, ax), ops.mul(ay, ay)))
    if radius.lo <= 0 or not math.isfinite(radius.hi) or radius.lo > radius.hi:
        return None
    value = ops.div(y if plan.axis == "y" else x, radius)
    lo, hi = max(-1.0, value.lo), min(1.0, value.hi)
    if not lo <= hi:
        return None
    if odd_phase:
        lo, hi = -hi, -lo
    return _eval_set_from_result(
        _EvalResult(ops.make(lo, hi), _BOOL_TRUE, True, _ChartDomain(x, y)), ops
    )
