# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bilinear enclosures for strict sums of unit-direction cosine waves."""

from __future__ import annotations

import ast
from functools import lru_cache
from math import inf, nextafter

from ..evaluation.context import _IntervalOps
from ..formulas.model import _Formula, _call_arguments
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary


def _integer(node: ast.expr) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _angle(node: ast.expr, axis: str, function: str) -> int | None:
    if not (
        isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)
        and isinstance(node.left, ast.Name) and node.left.id == axis
    ):
        return None
    args = _call_arguments(node.right, function, 1)
    if not args:
        return None
    arg = args[0]
    if not (
        isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Mult)
        and isinstance(arg.right, ast.BinOp) and isinstance(arg.right.op, ast.Div)
        and isinstance(arg.right.left, ast.Name) and arg.right.left.id == "pi"
        and _integer(arg.right.right) == 180
    ):
        return None
    degrees = _integer(arg.left)
    return degrees if degrees is not None and 0 <= degrees <= 360 else None


def _projected_sum_directions(formula: _Formula) -> tuple[int, ...] | None:
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    rel = formula.alternatives[0][0]
    if rel.operator != ">" or _integer(rel.right) != 0:
        return None
    pending = [rel.left]
    angles = []
    while pending:
        node = pending.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            pending.extend((node.left, node.right))
            if len(pending) + len(angles) > 8:
                return None
            continue
        args = _call_arguments(node, "cos", 1)
        if not args:
            return None
        phase = args[0]
        if isinstance(phase, ast.Name) and phase.id == "x":
            angles.append(0)
        elif isinstance(phase, ast.BinOp) and isinstance(phase.op, ast.Add):
            degrees = _angle(phase.left, "x", "cos")
            if degrees is None or degrees != _angle(phase.right, "y", "sin"):
                return None
            angles.append(degrees)
        else:
            return None
    if len(angles) < 3 or not any(a % 90 for a in angles):
        return None
    return tuple(angles)


class _ProjectedSum:
    def __init__(self, directions: tuple[int, ...], ops: _IntervalOps) -> None:
        # The syntax proves that both coordinates use the same exact angle.
        phases = tuple(ops.pi_multiple(d, 180) for d in directions)
        ax = tuple(ops.cos(t) for t in phases)
        ay = tuple(ops.sin(t) for t in phases)
        self.scale = len(directions) / 8
        self.ops = ops

        # Both caches are local to this session, with exact binary64
        # coordinate keys. Reuse scalar enclosures, never pixel decisions.
        @lru_cache(maxsize=2048)
        def components(t: float, horizontal: bool) -> tuple[_CInterval, ...]:
            v = ops.point(t)
            return tuple(ops.mul(v, a) for a in (ax if horizontal else ay))

        @lru_cache(maxsize=16384)
        def corner(a: float, b: float) -> tuple[float, float]:
            value = ops.point(0)
            for u, v in zip(components(a, True), components(b, False)):
                value = ops.add(value, ops.cos(ops.add(u, v)))
            return value.lo, value.hi

        self.corner = corner

    def classify(
        self, x: _CInterval, y: _CInterval,
        wx: _CInterval | None = None, wy: _CInterval | None = None,
    ) -> Ternary | None:
        a, b, c, d = x.lo, x.hi, y.lo, y.hi
        if not (-1024 <= a <= b <= 1024 and -1024 <= c <= d <= 1024):
            return None
        self.ops.cooperate()
        # Tupper §§3.3.22, 4.4.1, 4.5. Interpolation in x has error at
        # most dx² sup|f_xx| / 8, and interpolation in y is a convex
        # combination with the corresponding y error. Each term has
        # sup|f_xx| + sup|f_yy| <= cos²(t) + sin²(t) = 1. Round every
        # operation up. Only the full outer enclosure proves exclusion.
        width = nextafter(max(b - a, d - c), inf)
        error = nextafter(nextafter(width * width, inf) * self.scale, inf)
        corners = self.corner
        bounds = (corners(a, c), corners(a, d), corners(b, c), corners(b, d))
        if all(hi <= -error for _, hi in bounds):
            return Ternary.ABSENT
        if all(lo > error for lo, _ in bounds):
            return Ternary.PRESENT
        if wx is not None and wy is not None and (
            a <= wx.lo <= wx.hi <= b and c <= wy.lo <= wy.hi <= d
        ):
            for u in (wx.lo, wx.hi):
                for v in (wy.lo, wy.hi):
                    if corners(u, v)[0] > 0:
                        return Ternary.PRESENT
        return Ternary.UNDECIDED
