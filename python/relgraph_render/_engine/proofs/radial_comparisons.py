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
from .staggered import _StaggeredGrid, _grid_distance
from .wave_regions import _WaveRegion, _quarter_wave


def _rate(node: ast.expr) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int and 1 <= node.value <= 128:
        return node.value
    return None


def _radial_comparison(
    formula: _Formula, waves: _WaveRegion | None, ops: _IntervalOps,
    grid: _StaggeredGrid | None = None,
) -> _RadialComparison | None:
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    rel = formula.alternatives[0][0]
    if grid is not None and rel.operator == ">":
        return _radial_grid(grid, ops)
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

    if matches(rel.right, "C*gcd(x-y+K,U)-D"):
        if not matches(rel.left, "2/pi*atan(y/abs(x)*sin(A/B*sqrt(x**2+y**2))**(1/9))"):
            return None
        a, b, c, k, u, d = (_rate(terms[key]) for key in "ABCKUD")
        if a and b and c and k and u and d and d > 1:
            limit = (c * u - 1) // (d - 1)
            if 1 <= limit <= 32:
                return _AffineDivisor(ops, a, b, c, k, u, d, limit)
        return None

    def sign(value: str) -> str:
        return f"(ceil(min(1,max(0,{value})))-ceil(min(1,max(0,-{value}))))"

    if not matches(rel.right, "max(sin(x*cos(y)),cos(y*sin(x)))"):
        return _radial_cosines(rel.left, rel.right, ops)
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


def _radial_cosines(
    left: ast.expr, right: ast.expr, ops: _IntervalOps,
) -> _RadialCosines | None:
    terms: dict[str, ast.expr] = {}
    angle = "2/pi*atan(y/abs(x)*sin(A/B*sqrt(x**2+y**2))**(1/9))"
    if not _match(ast.parse(angle, mode="eval").body, left, terms):
        return None
    for kind, pattern in (
        ("peak", "2*max(X,Y,Z)-1"),
        ("median", "max(min(X,Y),min(X,Z),min(Y,Z))"),
        ("sum", "1/2*(X+Y+Z)-1/2"),
    ):
        slots = terms.copy()
        if not _match(ast.parse(pattern, mode="eval").body, right, slots):
            continue
        if not _match(ast.parse("cos(P*x)", mode="eval").body, slots["X"], slots):
            return None
        for s, t in (("-", "+"), ("+", "-")):
            pair = slots.copy()
            if all(
                _match(ast.parse(f"cos(Q*(x{op}sqrt(D)*y))", mode="eval").body, slots[key], pair)
                for key, op in (("Y", s), ("Z", t))
            ):
                a, b, p, q, d = (_rate(pair[key]) for key in "ABPQD")
                if a and b and p and q and d:
                    return _RadialCosines(ops, a, b, p, q, d, kind)
        return None
    return None


class _RadialAngle(_RadialComparison):
    def __init__(self, ops: _IntervalOps, a: int, b: int) -> None:
        super().__init__(ops)
        self.rate = ops.div(ops.point(a), ops.point(b))
        self.scale = ops.div(ops.point(2), ops.pi_multiple(1, 1))

    def left(self, x: _CInterval, y: _CInterval) -> _CInterval:
        ops = self.ops
        sine = ops.sin(ops.mul(self.rate, self.radius(x, y)))
        numerator = ops.mul(y, ops.cbrt(ops.cbrt(sine)))
        denominator = ops.abs(x)
        if denominator.lo > 0:
            return ops.mul(self.scale, ops.atan(ops.div(numerator, denominator)))
        # For each sign, the largest |x| bounds the end nearer zero.
        # The opposite end is bounded by the scaled atan limit.
        z = ops.div(numerator, ops.point(denominator.hi))
        v = ops.mul(self.scale, ops.atan(z))
        return ops.make(
            -1 if numerator.lo < 0 else v.lo, 1 if numerator.hi > 0 else v.hi
        )


class _RadialCosines(_RadialAngle):
    def __init__(
        self, ops: _IntervalOps, a: int, b: int, p: int, q: int, d: int, kind: str,
    ) -> None:
        super().__init__(ops, a, b)
        self.p = ops.point(p)
        self.q = ops.point(q)
        self.root = ops.sqrt(ops.point(d))
        self.one = ops.point(1)
        self.half = ops.point(0.5)
        self.kind = kind
        self.nominal = a / b, p, q, math.sqrt(d)

    def right(self, x: _CInterval, y: _CInterval) -> _CInterval:
        ops = self.ops
        v = ops.mul(self.root, y)
        a = ops.cos(ops.mul(self.p, x))
        b = ops.cos(ops.mul(self.q, ops.sub(x, v)))
        c = ops.cos(ops.mul(self.q, ops.add(x, v)))
        if self.kind == "peak":
            peak = ops.max(a, ops.max(b, c))
            return ops.sub(ops.add(peak, peak), self.one)
        if self.kind == "median":
            # max of all pairwise minima is the median, ties included.
            # It is nondecreasing in every coordinate (Tupper §2.11.2).
            return ops.make(
                sorted((a.lo, b.lo, c.lo))[1], sorted((a.hi, b.hi, c.hi))[1]
            )
        total = ops.add(a, ops.add(b, c))
        return ops.sub(ops.mul(self.half, total), self.half)

    def cover(self, x: _CInterval, y: _CInterval) -> Ternary:
        if x.lo == x.hi == 0:
            return Ternary.ABSENT
        state = _strict(self.left(x, y), self.right(x, y))
        if state == Ternary.PRESENT and x.lo <= 0 <= x.hi:
            return Ternary.UNDECIDED
        return state

    def score(self, x: float, y: float) -> float:
        if not x:
            return -math.inf
        rate, p, q, root = self.nominal
        a = math.cos(p * x)
        b = math.cos(q * (x - root * y))
        c = math.cos(q * (x + root * y))
        if self.kind == "peak":
            right = 2 * max(a, b, c) - 1
        elif self.kind == "median":
            right = sorted((a, b, c))[1]
        else:
            right = (a + b + c - 1) / 2
        z = math.cbrt(math.cbrt(math.sin(rate * math.hypot(x, y))))
        return right - 2 / math.pi * math.atan2(y * z, abs(x))


class _AffineDivisor(_RadialAngle):
    """Strict radial threshold against a fixed-unit real gcd."""

    def __init__(
        self, ops: _IntervalOps, a: int, b: int, c: int, k: int, u: int, d: int,
        limit: int,
    ) -> None:
        super().__init__(ops, a, b)
        self.shift = k
        self.unit = u
        # The scaled atan is in (-1,1) wherever defined. For a divisor
        # u/q to work, (d-1)q < c*u. Include only these denominators.
        self.thresholds = [
            ops.div(ops.point(c * u - d * q), ops.point(q))
            for q in range(1, limit + 1)
        ]

    def maximum(self, x: _CInterval, y: _CInterval) -> _CInterval | None:
        """Largest relevant threshold attained with x != 0, or none."""
        if x.lo == x.hi == 0:
            return None
        # Exact common dyadic units. A real line section can intersect
        # the box without containing any binary64 point.
        pairs = [v.as_integer_ratio() for v in (x.lo, x.hi, y.lo, y.hi)]
        scale = max(d for _, d in pairs)
        xl, xh, yl, yh = (n * (scale // den) for n, den in pairs)
        unit = self.unit * scale
        shift = self.shift * scale
        lo, hi = xl - yh + shift, xh - yl + shift
        # Tupper §4.9. The first q with q*(x-y+shift) = unit*n
        # gives the greatest common real divisor, even for negative n.
        for q, threshold in enumerate(self.thresholds, 1):
            first = -((-lo * q) // unit)
            last = (hi * q) // unit
            if first > last:
                continue
            if xl <= 0 <= xh and first == last:
                delta = unit * first - shift * q
                # Clip q*x to the line. Only a singleton at zero fails.
                if max(q * xl, q * yl + delta) == min(q * xh, q * yh + delta) == 0:
                    continue
            # With nonzero x extent, at most one parallel section can
            # meet the rectangle exclusively on the excluded axis.
            return threshold
        return None

    def classify(
        self, x: _CInterval, y: _CInterval,
        wx: _CInterval | None = None, wy: _CInterval | None = None,
    ) -> Ternary | None:
        if not (-1024 <= x.lo <= x.hi <= 1024 and -1024 <= y.lo <= y.hi <= 1024):
            return None
        self.ops.cooperate()
        bound = self.maximum(x, y)
        if bound is None:
            return Ternary.ABSENT
        left = self.left(x, y) if bound.lo < 1 else None
        if left is not None and left.lo >= bound.hi:
            return Ternary.ABSENT
        if wx is not None and wy is not None and (
            x.lo <= wx.lo <= wx.hi <= x.hi and y.lo <= wy.lo <= wy.hi <= y.hi
        ):
            # Tupper §4.2.4. Only the inward rectangle can supply a hit.
            if wx.lo != x.lo or wx.hi != x.hi or wy.lo != y.lo or wy.hi != y.hi:
                bound = self.maximum(wx, wy)
            if bound is not None:
                if bound.lo >= 1:
                    return Ternary.PRESENT
                if left is None:
                    left = self.left(x, y)
                if left.hi < bound.lo:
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


def _radial_grid(grid: _StaggeredGrid, ops: _IntervalOps) -> _RadialGrid | None:
    """Normalize only a matched positive pi factor on the two sides."""
    terms: dict[str, ast.expr] = {}

    def matches(node: ast.expr, pattern: str) -> bool:
        return _match(ast.parse(pattern, mode="eval").body, node, terms)

    left = grid.left
    if isinstance(grid.scale, ast.Constant):
        if not matches(left, "1/(A*pi)*L"):
            return None
        a, b = _rate(terms["A"]), _rate(grid.scale)
        left = terms["L"]
    elif matches(grid.scale, "B*pi"):
        a, b = 1, _rate(terms["B"])
    else:
        return None
    if not a or not b:
        return None
    if not (
        matches(left, "mod(2*R,2*pi)+pi*sin(atan2(y,x)+S)+pi")
        and matches(terms["R"], "sqrt(x**2+y**2)")
        and (
            matches(terms["S"], "pi*floor(R/pi)")
            or matches(terms["S"], "floor(R/pi)*pi")
        )
    ):
        return None
    return _RadialGrid(ops, grid.frequency, a * b)


class _RadialGrid(_RadialComparison):
    def __init__(self, ops: _IntervalOps, frequency: int, scale: int) -> None:
        super().__init__(ops)
        self.frequency = frequency
        self.scale = ops.point(scale)
        self.pi = ops.pi_multiple(1, 1)
        self.one = ops.point(1)
        self.two = ops.point(2)

    def wave(self, r: _CInterval, y: _CInterval) -> _CInterval:
        # Tupper §3.2.15. The quotient in mod(2r,2pi) is exactly the
        # integer multiplying pi in the phase. Preserve that dependency
        # through each section, including both limits at a radial cut.
        ops = self.ops
        t = ops.div(r, self.pi)
        first, last = math.floor(t.lo), math.floor(t.hi)
        if last - first > 1:
            return ops.make(0, 4)
        if r.lo > 0:
            ratio = ops.div(y, r)
            projection = ops.make(max(-1, ratio.lo), min(1, ratio.hi))
        else:
            projection = ops.make(-1, 1)
        result = ops.empty()
        for j in range(first, last + 1):
            strip = ops.make(max(t.lo, j), min(t.hi, j + 1))
            frac = ops.sub(strip, ops.point(j))
            # sin(atan2(y,x)+j*pi) = (-1)^j y/r for r > 0.
            signed = ops.neg(projection) if j % 2 else projection
            value = ops.add(ops.mul(self.two, frac), ops.add(self.one, signed))
            result = ops.hull(result, value)
        return result

    def cover(self, x: _CInterval, y: _CInterval) -> Ternary:
        r = self.radius(x, y)
        if x.lo == x.hi == y.lo == y.hi == 0:
            return Ternary.ABSENT
        distance = _grid_distance(self.frequency, x, y, self.ops)
        if distance is None:
            return Ternary.UNDECIDED
        state = _strict(self.ops.mul(self.scale, distance), self.wave(r, y))
        # The original angle is undefined at the origin. An outer
        # exclusion still covers all defined points in the box.
        if state == Ternary.PRESENT and r.lo == 0:
            return Ternary.UNDECIDED
        return state

    def score(self, x: float, y: float) -> float:
        r = math.hypot(x, y)
        if not r:
            return -math.inf
        t = r / math.pi
        j = math.floor(t)
        wave = 2 * (t - j) + (-y if j % 2 else y) / r + 1
        v = self.frequency * y
        u = self.frequency * x + (math.floor(v) % 2) * .5
        return wave - self.scale.lo * ((u % 1 - .5)**2 + (v % 1 - .5)**2)
