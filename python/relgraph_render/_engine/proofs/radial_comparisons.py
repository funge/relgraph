# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Directed radial comparisons with periodic or signed factors."""

from __future__ import annotations

import ast
import math
from functools import lru_cache

from ..evaluation.context import _IntervalOps
from ..formulas.model import _Formula
from ..intervals.core import _bool_is_true
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary
from .pattern import _match
from .wave_regions import _WaveRegion, _quarter_wave


def _rate(node: ast.expr) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int and 1 <= node.value <= 128:
        return node.value
    return None


def _radial_comparison(
    formula: _Formula, waves: _WaveRegion | None, ops: _IntervalOps,
) -> _RadialComparison | None:
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    rel = formula.alternatives[0][0]
    if rel.operator != "<" or not isinstance(rel.left, ast.BinOp):
        return None
    terms: dict[str, ast.expr] = {}

    def matches(node: ast.expr, pattern: str) -> bool:
        return _match(ast.parse(pattern, mode="eval").body, node, terms)

    if waves is not None:
        # The wave compiler has checked both tents and returns phases
        # in reverse addition order. Require p = q+r exactly.
        if not (
            len(waves.phases) == 3
            and matches(waves.left, "2/pi*atan(y/abs(x)*sin(A/B*sqrt(x**2+y**2))**(1/9))")
            and matches(waves.phases[2], "P*x")
            and matches(waves.phases[1], "Q*(x+sqrt(D)*y)")
            and matches(waves.phases[0], "Q*(x-sqrt(D)*y)")
        ):
            return None
        a, b, p, q, d = (_rate(terms[key]) for key in "ABPQD")
        if a and b and q and d and p == 2 * q:
            return _PeriodicDistance(ops, a, b, q, d)
        return None

    def sign(value: str) -> str:
        return f"(ceil(min(1,max(0,{value})))-ceil(min(1,max(0,-{value}))))"

    if not matches(rel.right, "max(sin(x*cos(y)),cos(y*sin(x)))"):
        return None
    if not matches(rel.left, f"tan(sqrt(x**2+y**2))*{sign('sin(A*(x-y))')}*{sign('sin(B*x)')}"):
        return None
    a, b = _rate(terms["A"]), _rate(terms["B"])
    return _SignedTangent(ops, a, b) if a and b else None


def _strict(left: _CInterval, right: _CInterval) -> Ternary:
    if left.lo >= right.hi:
        return Ternary.ABSENT
    if left.hi < right.lo:
        return Ternary.PRESENT
    return Ternary.UNDECIDED


class _RadialComparison:
    def __init__(self, ops: _IntervalOps) -> None:
        self.ops = ops

        @lru_cache(maxsize=4096)
        def square(lo: float, hi: float) -> _CInterval:
            v = ops.abs(ops.make(lo, hi))
            return ops.mul(v, v)

        self.square = square

    def radius(self, x: _CInterval, y: _CInterval) -> _CInterval:
        return self.ops.sqrt(self.ops.add(self.square(x.lo, x.hi), self.square(y.lo, y.hi)))

    def cover(self, x: _CInterval, y: _CInterval) -> Ternary:
        raise NotImplementedError

    def score(self, x: float, y: float) -> float:
        raise NotImplementedError

    def classify(
        self, x: _CInterval, y: _CInterval,
        wx: _CInterval | None = None, wy: _CInterval | None = None,
    ) -> Ternary | None:
        if not (-1024 <= x.lo <= x.hi <= 1024 and -1024 <= y.lo <= y.hi <= 1024):
            return None
        ops = self.ops
        ops.cooperate()
        state = self.cover(x, y)
        if state != Ternary.UNDECIDED or wx is None or wy is None:
            return state
        if x.lo <= wx.lo <= wx.hi <= x.hi and y.lo <= wy.lo <= wy.hi <= y.hi:
            # Tupper §4.2.4. Floating scores only choose a proposal.
            # Certify both sides and all domains at the same owned point.
            points = (
                (wx.lo, wy.lo), (wx.hi, wy.lo), (wx.lo, wy.hi), (wx.hi, wy.hi),
                ((wx.lo + wx.hi) / 2, (wy.lo + wy.hi) / 2),
            )
            u, v = max(points, key=lambda point: self.score(*point))
            if wx.lo <= u <= wx.hi and wy.lo <= v <= wy.hi:
                if self.cover(ops.point(u), ops.point(v)) == Ternary.PRESENT:
                    return Ternary.PRESENT
        return Ternary.UNDECIDED


class _PeriodicDistance(_RadialComparison):
    def __init__(self, ops: _IntervalOps, a: int, b: int, q: int, d: int) -> None:
        super().__init__(ops)
        self.rate = ops.div(ops.point(a), ops.point(b))
        self.scale = ops.div(ops.point(2), ops.pi_multiple(1, 1))
        self.q = ops.point(q)
        self.root = ops.sqrt(ops.point(d))
        self.one = ops.point(1)
        self.nominal = a / b, q, math.sqrt(d)

    def right(self, x: _CInterval, y: _CInterval) -> _CInterval:
        ops = self.ops
        u, v = ops.mul(self.q, x), ops.mul(self.q, ops.mul(self.root, y))
        a = _quarter_wave(ops.add(u, u), ops)
        b = _quarter_wave(ops.add(u, v), ops)
        c = _quarter_wave(ops.sub(u, v), ops)
        total = ops.add(a, ops.add(b, c))
        # Each wave is 1 minus the shorter arc length on a circle
        # of circumference 4. The three arcs join 0, u+v and 2u.
        # With a gap >= 2 their perimeter is twice the longest side.
        # Otherwise the perimeter is 4. Thus total is always >= -1
        # and the second tent cannot exceed the first.
        min_wave = ops.min(a, ops.min(b, c))
        linear = ops.add(self.one, ops.add(min_wave, min_wave))
        lo = max(total.lo, linear.lo) if total.lo > -1 else -1
        hi = min(total.hi, linear.hi) if total.hi >= linear.lo else -1
        return ops.sub(self.one, ops.abs(ops.sub(ops.make(lo, hi), self.one)))

    def cover(self, x: _CInterval, y: _CInterval) -> Ternary:
        ops = self.ops
        sine = ops.sin(ops.mul(self.rate, self.radius(x, y)))
        # The real ninth root is the composition of two odd cube roots.
        numerator = ops.mul(y, ops.cbrt(ops.cbrt(sine)))
        denominator = ops.abs(x)
        if denominator.lo == 0:
            if denominator.hi == 0:
                return Ternary.ABSENT
            # Only x != 0 is defined. With a nonnegative numerator,
            # the maximum denominator gives a lower bound at every
            # defined point. This bound can only exclude.
            if numerator.lo >= 0:
                z = ops.div(numerator, ops.point(denominator.hi))
                if ops.mul(self.scale, ops.atan(z)).lo >= self.right(x, y).hi:
                    return Ternary.ABSENT
            return Ternary.UNDECIDED
        z = ops.div(numerator, denominator)
        return _strict(ops.mul(self.scale, ops.atan(z)), self.right(x, y))

    def score(self, x: float, y: float) -> float:
        if not x:
            return -math.inf
        rate, q, root = self.nominal
        u, v = q * x, q * root * y
        s = sum(abs(t % 4 - 2) - 1 for t in (2 * u, u + v, u - v))
        z = math.cbrt(math.cbrt(math.sin(rate * math.hypot(x, y))))
        return 1 - abs(s - 1) - 2 / math.pi * math.atan2(y * z, abs(x))


class _SignedTangent(_RadialComparison):
    def __init__(self, ops: _IntervalOps, a: int, b: int) -> None:
        super().__init__(ops)
        self.a, rate = ops.point(a), ops.point(b)
        self.nominal = a, b

        @lru_cache(maxsize=4096)
        def factors(lo: float, hi: float) -> tuple[_CInterval, _CInterval]:
            x = ops.make(lo, hi)
            return ops.sin(x), _SignedTangent.sign(ops, ops.mul(rate, x))

        self.factors = factors

    @staticmethod
    def sign(ops: _IntervalOps, phase: _CInterval) -> _CInterval:
        # The difference of clamped ceilings is the sign, including
        # zero. Monotonicity of sign covers every possible value.
        value = ops.sin(phase)
        return ops.make(
            (value.lo > 0) - (value.lo < 0), (value.hi > 0) - (value.hi < 0)
        )

    def cover(self, x: _CInterval, y: _CInterval) -> Ternary:
        ops = self.ops
        r = self.radius(x, y)
        if not _bool_is_true(ops.tan_defined(r)):
            return Ternary.UNDECIDED
        sx, sign = self.factors(x.lo, x.hi)
        other = self.sign(ops, ops.mul(self.a, ops.sub(x, y)))
        left = ops.mul(ops.tan(r), ops.mul(other, sign))
        right = ops.max(ops.sin(ops.mul(x, ops.cos(y))), ops.cos(ops.mul(y, sx)))
        return _strict(left, right)

    def score(self, x: float, y: float) -> float:
        a, b = self.nominal
        s = math.sin(a * (x - y)) * math.sin(b * x)
        left = math.tan(math.hypot(x, y)) * ((s > 0) - (s < 0))
        return max(math.sin(x * math.cos(y)), math.cos(y * math.sin(x))) - left
