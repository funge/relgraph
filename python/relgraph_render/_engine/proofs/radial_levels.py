# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Range signs and zero levels of products of periodic radial factors."""

from __future__ import annotations

import ast
import math
from functools import lru_cache

from ..intervals.logic import Ternary
from .separable_inequality import _SparseTileBatch


def _literal(node):
    if (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and 0 <= node.value <= 64
    ):
        return node.value
    return None


def _period(node):
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Div)
        and isinstance(node.left, ast.Name)
        and node.left.id == "pi"
    ):
        return _literal(node.right)
    return None


def _center(node, axis):
    if not (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Pow)
        and _literal(node.right) == 2
    ):
        return None
    arg = node.left
    center = 0
    if isinstance(arg, ast.BinOp) and isinstance(arg.op, (ast.Add, ast.Sub)):
        shift = _literal(arg.right)
        if shift is None:
            return None
        center = shift if isinstance(arg.op, ast.Sub) else -shift
        arg = arg.left
    return center if isinstance(arg, ast.Name) and arg.id == axis else None


def _call(node, names):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in names
        and len(node.args) == 1
        and not node.keywords
    )


def _factor(node):
    if not _call(node, ("sin", "cos")):
        return None
    phase = node.args[0]
    offset = 0
    if isinstance(phase, ast.BinOp) and isinstance(phase.op, ast.Add):
        offset = _period(phase.right)
        if not offset:
            return None
        phase = phase.left
    if not (
        isinstance(phase, ast.BinOp)
        and isinstance(phase.op, ast.Mult)
        and _call(phase.right, ("sqrt",))
    ):
        return None
    d = _period(phase.left)
    if not d or d % 2 or (offset and d % offset):
        return None
    squared = phase.right.args[0]
    if not isinstance(squared, ast.BinOp) or not isinstance(squared.op, ast.Add):
        return None
    x, y = _center(squared.left, "x"), _center(squared.right, "y")
    if x is None or y is None:
        return None
    # cos(t) = sin(t + pi/2). Every zero radius is an integer.
    shift = (d // offset if offset else 0) + (d // 2 if node.func.id == "cos" else 0)
    return x, y, d, shift


def _radial_levels(formula, ops):
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    rel = formula.alternatives[0][0]
    if rel.operator not in ("=", ">") or _literal(rel.right) != 0:
        return None
    terms = []
    pending = [rel.left]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            pending.extend((node.left, node.right))
            if len(pending) + len(terms) > 8:
                return None
        else:
            term = _factor(node)
            if term is None:
                return None
            terms.append(term)
    if len(terms) < 2 or len({term[:2] for term in terms}) != len(terms):
        return None
    return _RadialLevels(tuple(terms), rel.operator == "=", ops)


# Multiplication by a power of two is exact for finite inputs in scope.
# Round the covering box out and any witness box in, independently.
_SCALE = 1 << 40
_CONTACT = 0
_CROSSING = 2


def _square_range(lo, hi, center):
    a = (lo - center) ** 2
    b = (hi - center) ** 2
    return (0 if lo <= center <= hi else min(a, b)), max(a, b)


def _ranges(terms):
    # Only immutable geometry and signs. No session, relation or proof state.
    @lru_cache(maxsize=4096)
    def axis(lo, hi, index):
        return tuple(_square_range(lo, hi, t[index] * _SCALE) for t in terms)

    @lru_cache(maxsize=1024)
    def sign(x0, x1, y0, y1):
        """Return ±1 for a uniform sign, _CROSSING for both signs, else _CONTACT."""
        # Tupper §§3.2.10–12, 3.2.15. Squared distance has exact,
        # attained extrema on this integer-scaled closed rectangle.
        # Continuity gives every intermediate radius, even at tangency.
        negative = False
        for (_, _, d, shift), (a, b), (c, e) in zip(
            terms, axis(x0, x1, 0), axis(y0, y1, 1)
        ):
            low = a + c
            radius = math.isqrt(low) // _SCALE
            first = radius + (-radius - shift) % d
            if (first * _SCALE) ** 2 < low:
                first += d
            level = (first * _SCALE) ** 2
            if level <= b + e:
                # In a box with interior, a strictly intermediate level
                # contains an open arc. Other centres are distinct, so
                # only finitely many points on it meet another zero.
                # At all remaining points exactly one factor changes sign.
                if low < level < b + e and x0 < x1 and y0 < y1:
                    return _CROSSING
                return _CONTACT
            negative ^= (radius + shift) // d % 2 == 1
        return -1 if negative else 1

    return sign


class _RadialLevels:
    def __init__(self, terms, equality, ops):
        self.terms = terms
        self.sign = _ranges(terms)
        self.equality = equality
        self.ops = ops

    def classify(self, x, y, wx=None, wy=None):
        if not (-1024 <= x.lo <= x.hi <= 1024 and -1024 <= y.lo <= y.hi <= 1024):
            return None
        self.ops.cooperate()
        outer = (
            math.floor(x.lo * _SCALE),
            math.ceil(x.hi * _SCALE),
            math.floor(y.lo * _SCALE),
            math.ceil(y.hi * _SCALE),
        )
        s = self.sign(*outer)
        if s in (-1, 1):
            return Ternary.PRESENT if s > 0 and not self.equality else Ternary.ABSENT
        if (
            wx is None
            or wy is None
            or not (x.lo <= wx.lo <= wx.hi <= x.hi and y.lo <= wy.lo <= wy.hi <= y.hi)
        ):
            return Ternary.UNDECIDED
        a, b = math.ceil(wx.lo * _SCALE), math.floor(wx.hi * _SCALE)
        c, d = math.ceil(wy.lo * _SCALE), math.floor(wy.hi * _SCALE)
        if a > b or c > d:
            return None
        inner = s if (a, b, c, d) == outer else self.sign(a, b, c, d)
        if self.equality:
            if inner in (_CONTACT, _CROSSING):
                return Ternary.PRESENT
            return Ternary.UNDECIDED
        if inner in (1, _CROSSING) or self._corner_hit(a, b, c, d):
            return Ternary.PRESENT
        return Ternary.UNDECIDED

    def _corner_hit(self, a, b, c, d):
        for u in (a, b):
            for v in (c, d):
                self.ops.cooperate()
                if self.sign(u, u, v, v) == 1:
                    return True
        return False

    def batches(self, bounds, width, height, data):
        # Require exact integer-scaled edges throughout the original grid.
        if not all(abs(t) <= 1024 and (float(t) * _SCALE).is_integer() for t in bounds):
            return None
        left, right, bottom, top = (int(v * _SCALE) for v in bounds)
        dx, rem_x = divmod(right - left, width)
        dy, rem_y = divmod(top - bottom, height)
        if rem_x or rem_y or not dx or not dy:
            return None
        return self._tiles(left, bottom, dx, dy, width, height, data)

    def _tiles(self, left, bottom, dx, dy, width, height, data):
        for j in range(0, height, 8):
            for i in range(0, width, 8):
                pixels = []
                for row in range(j, min(j + 8, height)):
                    self.ops.cooperate()
                    y = bottom + row * dy
                    for col in range(i, min(i + 8, width)):
                        if data[row * width + col] != Ternary.UNDECIDED:
                            continue
                        x = left + col * dx
                        s = self.sign(x, x + dx, y, y + dy)
                        if self.equality:
                            hit = s in (_CONTACT, _CROSSING)
                        elif s != _CONTACT:
                            hit = s in (1, _CROSSING)
                        elif self._corner_hit(x, x + dx, y, y + dy):
                            hit = True
                        else:
                            continue
                        state = Ternary.PRESENT if hit else Ternary.ABSENT
                        pixels.append((col, row, state))
                yield _SparseTileBatch(tuple(pixels))
