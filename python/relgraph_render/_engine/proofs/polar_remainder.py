# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Directed half-open phase bands for polar remainders."""

from __future__ import annotations

import ast
import math
from functools import lru_cache

from ..formulas.model import _call_arguments
from ..intervals.logic import Ternary
from .pattern import _match
from .separable_inequality import _SparseTileBatch


def _positive(node):
    if (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and 1 <= node.value <= 64
    ):
        return node.value
    return None


def _wave(node, axis):
    for name in ("sin", "cos"):
        args = _call_arguments(node, name, 1)
        if args and isinstance(args[0], ast.Name) and args[0].id == axis:
            return name
    return None


def _polar_remainder(formula, ops):
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    relation = formula.alternatives[0][0]
    if relation.operator != "<":
        return None
    terms = {}
    pattern = "mod(sqrt(x**2+y**2)-N/D*atan2(y,x)+A+B,P)"
    if not _match(ast.parse(pattern, mode="eval").body, relation.left, terms):
        return None
    if not _match(ast.parse("pi/2", mode="eval").body, relation.right, terms):
        return None
    p = terms["P"]
    if isinstance(p, ast.Name) and p.id == "pi":
        period = 1
    elif _match(ast.parse("K*pi", mode="eval").body, p, terms):
        period = _positive(terms["K"])
    else:
        return None
    n, d = _positive(terms["N"]), _positive(terms["D"])
    a, b = _wave(terms["A"], "x"), _wave(terms["B"], "y")
    if not all((period, n, d, a, b)):
        return None
    return _PolarRemainder(ops, period, n, d, a, b)


def _band(lo, hi, period):
    # In units of pi the bands start at exact small integers, including
    # for negative dividends. Require the entire directed interval.
    if not -4096 <= lo <= hi <= 4096:
        return Ternary.UNDECIDED
    start = (math.floor(lo) // period) * period
    if hi < start + 0.5:
        return Ternary.PRESENT
    if lo >= start + 0.5 and hi < start + period:
        return Ternary.ABSENT
    return Ternary.UNDECIDED


class _PolarRemainder:
    def __init__(self, ops, period, n, d, a, b):
        self.ops = ops
        self.period = period
        rate = ops.div(ops.point(n), ops.point(d))
        pi = ops.pi_multiple(1, 1)
        waves = (getattr(ops, a), getattr(ops, b))

        @lru_cache(maxsize=8192)
        def axis(index, lo, hi):
            v = ops.make(lo, hi)
            mag = ops.abs(v)
            return v, ops.mul(mag, mag), waves[index](v)

        @lru_cache(maxsize=4096)
        def phase(x0, x1, y0, y1, below=False):
            x, xx, u = axis(0, x0, x1)
            y, yy, v = axis(1, y0, y1)
            r = ops.sqrt(ops.add(xx, yy))
            # Reflect only the angle of the lower half. At y=0 this
            # encloses the -pi limit, never an actual negative-axis hit.
            angle = ops.neg(ops.atan2(ops.neg(y), x)) if below else ops.atan2(y, x)
            f = ops.add(ops.add(ops.sub(r, ops.mul(rate, angle)), u), v)
            z = ops.div(f, pi)
            return z.lo, z.hi

        @lru_cache(maxsize=64)
        def error(h):
            side = ops.mul(ops.point(h), ops.point(0.5))
            e = ops.mul(side, side).hi
            return ops.make(-e, e)

        self.phase = phase
        self.error = error
        self.small_rate = n <= 4 * d

    def _cover(self, x0, x1, y0, y1):
        if x0 <= 0 <= x1 and y0 <= 0 <= y1:
            # The principal angle is undefined at the origin.
            return Ternary.ABSENT if x0 == x1 == y0 == y1 else Ternary.UNDECIDED
        if x0 < 0 and y0 < 0 <= y1:
            lower = _band(*self.phase(x0, x1, y0, 0.0, True), self.period)
            upper = _band(*self.phase(x0, x1, 0.0, y1), self.period)
            return lower if lower == upper else Ternary.UNDECIDED
        return _band(*self.phase(x0, x1, y0, y1), self.period)

    def _cell(self, xl, xh, yl, yh, depth=0):
        # Tupper §4.8.4 applied to the interpolation residual. In the
        # smooth chart, r >= 2, c <= 4, each pure second derivative
        # normalized by pi is bounded by (1 + 1/r + c/r**2)/pi < 1.
        # The 1-D residual is between ±(t-a)(b-t)/2 by convexity.
        # Convex interpolation in the other direction adds both errors.
        low, high = math.inf, -math.inf
        for x in (xl, xh):
            for y in (yl, yh):
                self.ops.cooperate()
                lo, hi = self.phase(x, x, y, y)
                if not -4096 <= lo <= hi <= 4096:
                    return Ternary.UNDECIDED
                if _band(lo, hi, self.period) == Ternary.PRESENT:
                    return Ternary.PRESENT
                low, high = min(low, lo), max(high, hi)
        # One upward step covers the binary64 subtraction rounding.
        h = math.nextafter(max(xh - xl, yh - yl), math.inf)
        eps = self.error(h)
        cover = self.ops.add(self.ops.make(low, high), eps)
        result = _band(cover.lo, cover.hi, self.period)
        if result != Ternary.UNDECIDED or depth >= 2:
            return result
        m, n = (xl + xh) / 2, (yl + yh) / 2
        if not (xl < m < xh and yl < n < yh):
            return Ternary.UNDECIDED
        state = Ternary.ABSENT
        for a, b in ((xl, m), (m, xh)):
            for c, d in ((yl, n), (n, yh)):
                child = self._cell(a, b, c, d, depth + 1)
                if child == Ternary.PRESENT:
                    return child
                if child == Ternary.UNDECIDED:
                    state = child
        return state

    def _pixel(self, xl, xh, yl, yh, a, b, c, d):
        if (
            self.small_rate
            and (xl, xh, yl, yh) == (a, b, c, d)
            and (xl >= 2 or xh <= -2 or yl >= 2 or yh <= -2)
            and not (xl < 0 and yl < 0 <= yh)
        ):
            return self._cell(xl, xh, yl, yh)
        state = self._cover(xl, xh, yl, yh)
        if not (xl <= a <= b <= xh and yl <= c <= d <= yh):
            return Ternary.ABSENT if state == Ternary.ABSENT else Ternary.UNDECIDED
        if state != Ternary.UNDECIDED:
            return state
        # Tupper §4.2.4. Only a directed, jointly owned hit suffices.
        for x in (a, b):
            for y in (c, d):
                self.ops.cooperate()
                if self._cover(x, x, y, y) == Ternary.PRESENT:
                    return Ternary.PRESENT
        if c < 0 < d and self._cover(b, b, 0.0, 0.0) == Ternary.PRESENT:
            return Ternary.PRESENT
        return Ternary.UNDECIDED

    def classify(self, x, y, wx=None, wy=None):
        if not (-1024 <= x.lo <= x.hi <= 1024 and -1024 <= y.lo <= y.hi <= 1024):
            return None
        self.ops.cooperate()
        if wx is None or wy is None:
            return self._cover(x.lo, x.hi, y.lo, y.hi)
        return self._pixel(x.lo, x.hi, y.lo, y.hi, wx.lo, wx.hi, wy.lo, wy.hi)

    def batches(self, xs, ys, data):
        width, height = len(xs) - 1, len(ys) - 1
        for j in range(0, height, 8):
            for i in range(0, width, 8):
                pixels = []
                for row in range(j, min(j + 8, height)):
                    yl, c = ys[row]
                    d, yh = ys[row + 1]
                    for col in range(i, min(i + 8, width)):
                        self.ops.cooperate()
                        if data[row * width + col] != Ternary.UNDECIDED:
                            continue
                        xl, a = xs[col]
                        b, xh = xs[col + 1]
                        state = self._pixel(xl, xh, yl, yh, a, b, c, d)
                        if state != Ternary.UNDECIDED:
                            pixels.append((col, row, state))
                yield _SparseTileBatch(tuple(pixels))
