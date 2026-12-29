# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Directed bounds for products of translated polar factors."""

from __future__ import annotations

import ast
from functools import lru_cache

from ..evaluation.context import _IntervalOps
from ..formulas.model import _Formula, _ast_equivalent
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary
from .pattern import _match


def _positive(node):
    if isinstance(node, ast.Constant) and type(node.value) is int and 1 <= node.value <= 128:
        return node.value
    return None


def _offset(node, axis):
    if isinstance(node, ast.Name) and node.id == axis:
        return 0
    if (isinstance(node, ast.BinOp) and isinstance(node.left, ast.Name)
            and node.left.id == axis and (n := _positive(node.right))):
        if isinstance(node.op, ast.Add):
            return n
        if isinstance(node.op, ast.Sub):
            return -n
    return None


def _polar_product(formula: _Formula, ops: _IntervalOps) -> _PolarProduct | None:
    # Tupper §4.9. Require the full comparison, including all band endpoints.
    branches = formula.alternatives
    bands = None
    if len(branches) == 1 and len(branches[0]) == 1:
        rel = branches[0][0]
        if rel.operator != ">" or not _ast_equivalent(rel.right, ast.Constant(value=0)):
            return None
        root = rel.left
    elif len(branches) == 2 and len(branches[0]) == 2 and len(branches[1]) == 1:
        (a, b), (c,) = branches
        slots = {}
        root = a.right
        if not (
            a.operator == b.operator == c.operator == "<="
            and _ast_equivalent(root, b.left) and _ast_equivalent(root, c.right)
            and _ast_equivalent(b.right, ast.Constant(value=0))
            and _match(ast.parse("-1/L", mode="eval").body, a.left, slots)
            and _match(ast.parse("1/H", mode="eval").body, c.left, slots)
            and (low := _positive(slots["L"])) and (high := _positive(slots["H"]))
        ):
            return None
        bands = low, high
    else:
        return None

    factors = []
    stack = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            stack.extend((node.right, node.left))
        else:
            factors.append(node)
        if len(stack) + len(factors) > 8:
            return None
    if len(factors) % 2:
        return None
    radial = ast.parse("sin(sqrt(U**2+V**2))", mode="eval").body
    angular = ast.parse("cos(K*atan(V/U))", mode="eval").body
    centers = []
    terms = {}
    for r, angle in zip(factors[::2], factors[1::2], strict=True):
        if not (_match(radial, r, terms) and _match(angular, angle, terms)):
            return None
        dx, dy = _offset(terms.pop("U"), "x"), _offset(terms.pop("V"), "y")
        if dx is None or dy is None:
            return None
        centers.append((dx, dy))
    k = _positive(terms["K"])
    if not k or k % 4:
        return None
    return _PolarProduct(ops, centers, k, bands)


class _PolarProduct:
    def __init__(self, ops, centers, k, bands):
        self.ops = ops
        self.centers = centers
        rate = ops.point(k)
        if bands:
            low, high = bands
            self.bands = ops.div(ops.point(-1), ops.point(low)), ops.div(ops.point(1), ops.point(high))
        else:
            self.bands = None

        @lru_cache(maxsize=8192)
        def axis(lo, hi, delta):
            v = ops.make(lo, hi)
            if delta:
                v = ops.add(v, ops.point(delta))
            m = ops.abs(v)
            return m.lo, m.hi

        @lru_cache(maxsize=4096)
        def square(bounds):
            v = ops.make(*bounds)
            return ops.mul(v, v)

        @lru_cache(maxsize=32768)
        def factor(a, b):
            radius = ops.sqrt(ops.add(square(a), square(b)))
            # Reflect by evenness. Swapping positive magnitudes replaces
            # atan(t) by pi/2-atan(t), preserving cosine for k divisible by 4.
            if a[0] > 0:
                ratio = ops.div(ops.make(*b), ops.make(*a))
                angle = ops.cos(ops.mul(rate, ops.atan(ratio)))
            else:
                angle = ops.make(-1, 1)
            return ops.mul(ops.sin(radius), angle)

        self.axis = axis
        self.factor = factor

    def cover(self, x, y):
        total = True
        product = None
        for dx, dy in self.centers:
            u = self.axis(x.lo, x.hi, dx)
            v = self.axis(y.lo, y.hi, dy)
            # The original denominator owns the domain even after a swap.
            if u[1] == 0:
                return Ternary.ABSENT
            total &= u[0] > 0
            f = self.factor(u, v) if u >= v else self.factor(v, u)
            product = f if product is None else self.ops.mul(product, f)
        lo, hi = product.lo, product.hi
        if self.bands:
            lower, upper = self.bands
            if hi < lower.lo or (lo > 0 and hi < upper.lo):
                return Ternary.ABSENT
            inside = (lo >= lower.hi and hi <= 0) or lo >= upper.hi
        else:
            if hi <= 0:
                return Ternary.ABSENT
            inside = lo > 0
        return Ternary.PRESENT if total and inside else Ternary.UNDECIDED

    def classify(
        self, x: _CInterval, y: _CInterval,
        wx: _CInterval | None = None, wy: _CInterval | None = None,
    ) -> Ternary | None:
        if not (-1024 <= x.lo <= x.hi <= 1024 and -1024 <= y.lo <= y.hi <= 1024):
            return None
        ops = self.ops
        ops.cooperate()
        state = self.cover(x, y)
        if state == Ternary.ABSENT or (wx is None and wy is None):
            return state
        if not (
            wx is not None and wy is not None
            and x.lo <= wx.lo <= wx.hi <= x.hi and y.lo <= wy.lo <= wy.hi <= y.hi
        ):
            return Ternary.UNDECIDED
        if state == Ternary.PRESENT:
            return state
        for a in (wx.lo, wx.hi):
            for b in (wy.lo, wy.hi):
                ops.cooperate()
                if self.cover(ops.point(a), ops.point(b)) == Ternary.PRESENT:
                    return Ternary.PRESENT
        return Ternary.UNDECIDED
