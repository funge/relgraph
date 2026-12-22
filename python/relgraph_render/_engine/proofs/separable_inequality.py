# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Shared directed bounds for a coupled expression versus two coordinate terms."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import gcd, inf, isfinite, nextafter

from ..evaluation.context import _IntervalOps
from ..evaluation.functions.core import _eval_expr_set
from ..intervals.core import _bool_is_true
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary

_Edges = Sequence[tuple[float, float]]
_Envelope = tuple[float, float]
_TILE = 8
_MAX_AXIS_CACHE = 4096
_MAX_TILES = 32768
_MAX_NODES = 128


@dataclass(frozen=True)
class _SeparableInequality:
    coupled: ast.expr
    column: ast.expr
    row: ast.expr
    scale: int
    maximum: bool = False


@dataclass(frozen=True)
class _SparseTileBatch:
    pixels: tuple[tuple[int, int, Ternary], ...]


def _single_valued_arithmetic(expr: ast.expr, *, allow_square: bool) -> bool:
    # First slice: bounded syntax, no multivalued branch choices, guards or
    # discrete/piecewise operations. The interval evaluator still proves the
    # total-domain condition on each box; sqrt, for example, may be partial.
    for count, node in enumerate(ast.walk(expr)):
        if count >= _MAX_NODES:
            return False
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in {"sin", "cos", "sqrt", "cbrt", "abs"}
                or node.keywords
                or len(node.args) != 1
            ):
                return False
        elif isinstance(node, ast.BinOp):
            if allow_square and isinstance(node.op, ast.Pow):
                exponent = node.right
                if (
                    not isinstance(exponent, ast.Constant)
                    or type(exponent.value) is not int
                    or exponent.value != 2
                    or hasattr(exponent, "_graphing_exact_decimal_numerator")
                    or hasattr(exponent, "_graphing_exact_decimal_denominator")
                ):
                    return False
            elif not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
                return False
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return False
        elif not isinstance(
            node, (ast.Name, ast.Constant, ast.Load, ast.operator, ast.unaryop)
        ):
            return False
    return True


def _separable_inequality(
    left: ast.expr, right: ast.expr, operator: str, ops: _IntervalOps
) -> _SeparableInequality | None:
    maximum = operator == "<"
    if not maximum and operator != ">":
        return None
    scale = 1
    if not maximum and isinstance(right, ast.BinOp) and isinstance(right.op, ast.Mult):
        factor = right.left
        if (
            not isinstance(factor, ast.Constant)
            or type(factor.value) is not int
            or not 1 <= factor.value <= 16
            or hasattr(factor, "_graphing_exact_decimal_numerator")
            or hasattr(factor, "_graphing_exact_decimal_denominator")
        ):
            return None
        scale = factor.value
        right = right.right
    if maximum:
        if (
            not isinstance(right, ast.Call)
            or not isinstance(right.func, ast.Name)
            or right.func.id != "max"
            or right.keywords
            or len(right.args) != 2
        ):
            return None
        a, b = right.args
    else:
        if not isinstance(right, ast.BinOp) or not isinstance(right.op, ast.Add):
            return None
        a, b = right.left, right.right
    dep_a, dep_b = ops.expression_dependency(a), ops.expression_dependency(b)
    if (dep_a, dep_b) == ("y", "x"):
        a, b, dep_a, dep_b = b, a, dep_b, dep_a
    if (
        (dep_a, dep_b) != ("x", "y")
        or ops.expression_dependency(left) != "xy"
        or not all(
            _single_valued_arithmetic(expr, allow_square=maximum)
            for expr in (left, a, b)
        )
    ):
        return None
    return _SeparableInequality(left, a, b, scale, maximum)


def _total_bounds(
    node: ast.expr, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _Envelope | None:
    value = _eval_expr_set(node, x, y, ops)
    if not _bool_is_true(value.defined) or not value.branches:
        return None
    if any(
        not _bool_is_true(b.defined) or ops.is_empty(b.interval) or b.branch_map
        for b in value.branches
    ):
        return None
    lo = min(b.interval.lo for b in value.branches)
    hi = max(b.interval.hi for b in value.branches)
    return (lo, hi) if isfinite(lo) and isfinite(hi) else None


def _axis_values(
    expr: ast.expr,
    edges: _Edges,
    index: int,
    axis: int,
    ops: _IntervalOps,
    maximum: bool = False,
) -> _Envelope | None:
    l, h = edges[index], edges[index + 1]
    zero = ops.point(0.0)

    def at(lo: float, hi: float) -> _Envelope | None:
        interval = ops.make(lo, hi)
        x, y = (interval, zero) if axis == 0 else (zero, interval)
        return _total_bounds(expr, x, y, ops)

    covering = at(l[0], h[1])
    if covering is None:
        return None
    witness_bound = -inf if maximum else inf
    if l[1] <= h[0]:
        # These are candidates only. Inward edges establish containment;
        # evaluating the actual point gives an outward directed endpoint.
        midpoint = l[1] + (h[0] - l[1]) / 2
        for point in {l[1], h[0], midpoint}:
            if l[1] <= point <= h[0]:
                witness = at(point, point)
                if witness is not None:
                    witness_bound = (
                        max(witness_bound, witness[0])
                        if maximum
                        else min(witness_bound, witness[1])
                    )
    return covering[1 if maximum else 0], witness_bound


def _scaled_sum(a: float, b: float, scale: int, direction: float) -> float:
    # The two separate roundings are each widened in the requested direction.
    # Scale is a positive exact integer. Overflow widens rather than certifies.
    return nextafter(scale * nextafter(a + b, direction), direction)


def _separable_batches(
    plan: _SeparableInequality,
    xedges: _Edges,
    yedges: _Edges,
    ops: _IntervalOps,
    data: Sequence[int],
) -> Iterator[_SparseTileBatch]:
    width, height = len(xedges) - 1, len(yedges) - 1
    nx, ny = (width + _TILE - 1) // _TILE, (height + _TILE - 1) // _TILE
    n = nx * ny
    stride = max(1, n * 5 // 8)
    for _ in range(32):
        if gcd(stride, n) == 1:
            break
        stride += 1
    else:
        stride = 1
    xs: dict[int, _Envelope | None] = {}
    ys: dict[int, _Envelope | None] = {}
    for i in range(min(n, _MAX_TILES)):
        ops.cooperate()
        t = (i * stride) % n
        c, d = (t % nx) * _TILE, (t // nx) * _TILE
        c1, d1 = min(c + _TILE, width), min(d + _TILE, height)
        pixels: list[tuple[int, int, Ternary]] = []
        if not any(
            data[y * width + x] == Ternary.UNDECIDED
            for y in range(d, d1)
            for x in range(c, c1)
        ):
            yield _SparseTileBatch(())
            continue
        x = ops.make(xedges[c][0], xedges[c1][1])
        y = ops.make(yedges[d][0], yedges[d1][1])
        coupled = _total_bounds(plan.coupled, x, y, ops)
        if coupled is not None:
            if len(xs) + _TILE > _MAX_AXIS_CACHE:
                xs.clear()
            if len(ys) + _TILE > _MAX_AXIS_CACHE:
                ys.clear()
            for col in range(c, c1):
                if col not in xs:
                    xs[col] = _axis_values(
                        plan.column, xedges, col, 0, ops, plan.maximum
                    )
            for row in range(d, d1):
                if row not in ys:
                    ys[row] = _axis_values(plan.row, yedges, row, 1, ops, plan.maximum)
            for row in range(d, d1):
                yv = ys[row]
                if yv is None:
                    continue
                for col in range(c, c1):
                    xv = xs[col]
                    if xv is None or data[row * width + col] != Ternary.UNDECIDED:
                        continue
                    if plan.maximum:
                        # Existence uses a contained joint point and at least
                        # one sufficiently large, directed point lower bound.
                        if (
                            isfinite(xv[1])
                            and isfinite(yv[1])
                            and coupled[1] < max(xv[1], yv[1])
                        ):
                            pixels.append((col, row, Ternary.PRESENT))
                        # Exclusion covers both independent alternatives.
                        elif coupled[0] >= max(xv[0], yv[0]):
                            pixels.append((col, row, Ternary.ABSENT))
                        continue
                    # Same joint contained point: each chosen coordinate
                    # minimizes only its own term; L is bounded over the tile.
                    if coupled[0] > _scaled_sum(xv[1], yv[1], plan.scale, inf):
                        pixels.append((col, row, Ternary.PRESENT))
                    # Absence uses only the full, outward pixel covers.
                    elif coupled[1] <= _scaled_sum(xv[0], yv[0], plan.scale, -inf):
                        pixels.append((col, row, Ternary.ABSENT))
        yield _SparseTileBatch(tuple(pixels))
