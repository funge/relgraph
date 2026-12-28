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
    if formula.shared_floor_sites:
        cells = _floor_cells(rel.left, rel.right, ops)
        if cells is not None:
            return cells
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
        return _radial_cosines(rel.left, rel.right, ops) or _radial_wave_sum(rel.left, rel.right, ops)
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

    def numerator(self, x: _CInterval, y: _CInterval) -> _CInterval:
        ops = self.ops
        sine = ops.sin(ops.mul(self.rate, self.radius(x, y)))
        return ops.mul(y, ops.cbrt(ops.cbrt(sine)))

    def left(self, x: _CInterval, y: _CInterval) -> _CInterval:
        ops = self.ops
        numerator = self.numerator(x, y)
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


def _floor_cells(left: ast.expr, right: ast.expr, ops: _IntervalOps) -> _FloorCells | None:
    angle = (
        "2/pi*atan(floor(y)/abs(floor(x)+1/2)"
        "*sin(A/B*sqrt(floor(x)**2+floor(y)**2))**(1/9))"
    )
    rates = {}
    if not _match(ast.parse(angle, mode="eval").body, left, rates):
        return None
    a, b = _rate(rates["A"]), _rate(rates["B"])
    if not a or not b:
        return None
    x = "floor(N*mod(x,1))"
    y = "floor(N*mod(y,1))"
    for pattern in (
        f"C/D*mod(P*{x}+Q*{y},M)-1",
        f"C/D*{x}+P/Q*{y}-1",
    ):
        slots = {}
        if not _match(ast.parse(pattern, mode="eval").body, right, slots):
            continue
        values = {key: _rate(node) for key, node in slots.items()}
        n, c, d, p, q = (values[k] for k in "NCDPQ")
        if not (n and c and d and p and q) or n > 16 or ("M" in slots and not values["M"]):
            return None
        return _FloorCells(ops, a, b, n, c, d, p, q, values.get("M"))
    return None


def _floor_index(value: float, n: int) -> int:
    # Multiplication in binary64 can round onto the next section.
    num, den = value.as_integer_ratio()
    return (n * num) // den


class _FloorCells(_RadialAngle):
    """A constant radial angle per unit square and a repeating step threshold."""

    def __init__(self, ops, a, b, n, c, d, p, q, modulus):
        super().__init__(ops, a, b)
        self.n = n

        @lru_cache(maxsize=4096)
        def angle(i, j):
            numerator = self.numerator(ops.point(i), ops.point(j))
            # The shifted integer is exact and never zero.
            ratio = ops.div(numerator, ops.point(abs(i + 0.5)))
            return ops.mul(self.scale, ops.atan(ratio))

        @lru_cache(maxsize=256)
        def threshold(u, v):
            # Combine before directed division so a zero remains exact.
            # Rates <= 128 and residues < 16 keep every integer below 2**53.
            if modulus is not None:
                top, bottom = c * ((p * u + q * v) % modulus), d
            else:
                top, bottom = c * q * u + p * d * v, d * q
            return ops.div(ops.point(top - bottom), ops.point(bottom))

        @lru_cache(maxsize=16384)
        def cell(x, y):
            # divmod(floor(n*x), n) gives floor(x), floor(n*mod(x,1))
            # on the entire half-open section, including negative x.
            i, u = divmod(x, n)
            j, v = divmod(y, n)
            return _strict(angle(i, j), threshold(u, v))

        self.cell = cell

    def classify(
        self, x: _CInterval, y: _CInterval,
        wx: _CInterval | None = None, wy: _CInterval | None = None,
    ) -> Ternary | None:
        if not (-1024 <= x.lo <= x.hi <= 1024 and -1024 <= y.lo <= y.hi <= 1024):
            return None
        self.ops.cooperate()
        n = self.n
        xl, xh = _floor_index(x.lo, n), _floor_index(x.hi, n)
        yl, yh = _floor_index(y.lo, n), _floor_index(y.hi, n)
        pixel = wx is not None or wy is not None
        if (xh - xl + 1) * (yh - yl + 1) > 64:
            return None if pixel else Ternary.UNDECIDED
        owned = (
            wx is not None and wy is not None
            and x.lo <= wx.lo <= wx.hi <= x.hi and y.lo <= wy.lo <= wy.hi <= y.hi
        )
        if owned:
            a, b = _floor_index(wx.lo, n), _floor_index(wx.hi, n)
            c, d = _floor_index(wy.lo, n), _floor_index(wy.hi, n)

        # Tupper §§3.2.8–9, 4.2.4–5. Both outer endpoints are included.
        # A mixed cover can prove a pixel hit, never a whole region hit.
        uniform = None
        for j in range(yl, yh + 1):
            self.ops.cooperate()
            for i in range(xl, xh + 1):
                state = self.cell(i, j)
                if state == Ternary.PRESENT and owned and a <= i <= b and c <= j <= d:
                    return state
                if uniform is None:
                    uniform = state
                elif state != uniform:
                    if not owned:
                        return Ternary.UNDECIDED
                    uniform = Ternary.UNDECIDED
        if pixel and uniform == Ternary.PRESENT:
            return Ternary.UNDECIDED
        return uniform


class _RadialThreshold(_RadialAngle):
    def right(self, x: _CInterval, y: _CInterval) -> _CInterval:
        raise NotImplementedError

    def cover(self, x: _CInterval, y: _CInterval) -> Ternary:
        if x.lo == x.hi == 0:
            return Ternary.ABSENT
        state = _strict(self.left(x, y), self.right(x, y))
        if state == Ternary.PRESENT and x.lo <= 0 <= x.hi:
            return Ternary.UNDECIDED
        return state


def _radial_wave_sum(
    left: ast.expr, right: ast.expr, ops: _IntervalOps,
) -> _RadialWaveSum | None:
    slots = {}
    angle = "2/pi*atan(y/abs(x)*sin(A/B*sqrt(x**2+y**2))**(1/9))"
    if not _match(ast.parse(angle, mode="eval").body, left, slots):
        return None
    a, b = _rate(slots["A"]), _rate(slots["B"])
    if not a or not b:
        return None
    offset = _match(ast.parse("1/N*S-1/2", mode="eval").body, right, slots)
    if not offset and not _match(ast.parse("1/N*S", mode="eval").body, right, slots):
        return None
    n = _rate(slots["N"])
    if not n:
        return None
    terms = []
    pending = [slots["S"]]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            pending.extend((node.right, node.left))
            if len(terms) + len(pending) > 4:
                return None
            continue
        term = _wave_projection(node)
        if term is None or (offset and term[0] != "distance"):
            return None
        terms.append(term)
    if len(terms) < 2:
        return None
    return _RadialWaveSum(ops, a, b, n, offset, terms)


def _wave_projection(node: ast.expr) -> tuple[str, int, int, int, int] | None:
    """Return kind, signed x and y multipliers, and their radicands."""
    for kind, pattern in (
        ("sin", "sin(T)"),
        ("cos", "cos(T)"),
        ("distance", "abs(mod(T,4)-2)-1"),
        ("tent", "max(min(mod(T,4),2-mod(T,4)),mod(T,4)-4)"),
        ("clipped", "max(min(mod(T,8),1,4-mod(T,8)),-1,mod(T,8)-8)"),
    ):
        slots = {}
        if _match(ast.parse(pattern, mode="eval").body, node, slots):
            break
    else:
        return None
    for pattern, x, y, rx, ry in (
        ("P*x", 1, 0, False, False),
        ("P*y", 0, 1, False, False),
        ("P*(x+sqrt(D)*y)", 1, 1, False, True),
        ("P*(x-sqrt(D)*y)", 1, -1, False, True),
        ("P*sqrt(D)*(x+y)", 1, 1, True, True),
        ("P*sqrt(D)*(x-y)", 1, -1, True, True),
    ):
        phase = {}
        if _match(ast.parse(pattern, mode="eval").body, slots["T"], phase):
            p = _rate(phase["P"])
            d = _rate(phase["D"]) if "D" in phase else 1
            if p and d:
                return kind, p * x, p * y, d if rx else 1, d if ry else 1
    return None


class _RadialWaveSum(_RadialThreshold):
    def __init__(self, ops, a, b, n, offset, terms):
        super().__init__(ops, a, b)
        self.one = ops.point(1)
        self.half = ops.point(0.5)
        self.factor = ops.div(self.one, ops.point(n))
        self.offset = offset
        self.rate_value = a / b
        self.n = n
        self.terms = []
        self.nominal = []

        def coefficient(k, d):
            return ops.mul(ops.point(k), ops.sqrt(ops.point(d))) if k else None

        for kind, p, q, r, s in terms:
            self.terms.append((kind, coefficient(p, r), coefficient(q, s)))
            self.nominal.append((kind, p * math.sqrt(r), q * math.sqrt(s)))

        # Only the exact triple 2u, u+v, u-v with half weight
        # and offset admits the two independent axis sections below.
        self.coupled = False
        if offset and n == 2 and len(terms) == 3:
            _, p, q, r, s = terms[1]
            if (
                p > 0 and q == p and r == 1
                and terms[0] == ("distance", 2*p, 0, 1, 1)
                and terms[2] == ("distance", p, -p, 1, s)
            ):
                self.coupled = True
                self.slope = ops.point(p)
                self.minimum = ops.div(self.scale, ops.point(2 * p))
                self.terms = [
                    ("distance", ops.point(p), None),
                    ("distance", None, coefficient(p, s)),
                ]

        @lru_cache(maxsize=4096)
        def axis(i, lo, hi):
            kind, u, v = self.terms[i]
            return self.wave(kind, ops.mul(u if v is None else v, ops.make(lo, hi)))

        self.axis = axis

    def cover(self, x, y):
        # If |kx| <= 1 the coupled threshold is at most 1-2k|x|.
        # For x != 0 and N >= 1/(pi*k), atan(|x|/N) <= |x|/N
        # puts the left side at or above this bound. x=0 is undefined.
        if self.coupled and x.lo <= 0 <= x.hi:
            if (
                self.ops.mul(self.slope, self.ops.abs(x)).hi <= 1
                and self.numerator(x, y).lo >= self.minimum.hi
            ):
                return Ternary.ABSENT
        return super().cover(x, y)

    def wave(self, kind, t):
        ops = self.ops
        if kind == "sin":
            return ops.sin(t)
        if kind == "cos":
            return ops.cos(t)
        if kind == "distance":
            return _quarter_wave(t, ops)
        # W(t-1) peaks at 1. Doubling its width and height and
        # clamping both ends gives the flat parts [1,3] and [5,7].
        if kind == "tent":
            return _quarter_wave(ops.sub(t, self.one), ops)
        w = _quarter_wave(ops.sub(ops.mul(t, self.half), self.one), ops)
        return ops.max(ops.point(-1), ops.min(self.one, ops.add(w, w)))

    def right(self, x, y):
        ops = self.ops
        if self.coupled:
            # Put p = d(u), q = d(v) for distance to 4Z. Then
            # d(2u) = 2 min(p,2-p) and the diagonal distances sum to
            # |p-q| + min(p+q,4-p-q). With a=1-p and b=1-q, splitting
            # at p=1 and p+q=2 gives the two monotone pieces below.
            a = self.axis(0, x.lo, x.hi)
            b = self.axis(1, y.lo, y.hi)
            twice, both = ops.add(a, a), ops.add(a, b)
            rising = ops.min(twice, both)
            falling = ops.neg(ops.max(twice, both))
            return ops.sub(ops.max(ops.point(0), ops.max(rising, falling)), self.one)
        total = ops.point(0)
        for i, (kind, u, v) in enumerate(self.terms):
            if u is None or v is None:
                z = y if u is None else x
                value = self.axis(i, z.lo, z.hi)
            else:
                value = self.wave(kind, ops.add(ops.mul(u, x), ops.mul(v, y)))
            total = ops.add(total, value)
        result = ops.mul(self.factor, total)
        return ops.sub(result, self.half) if self.offset else result

    def score(self, x, y):
        if not x:
            return -math.inf
        total = 0.0
        for kind, u, v in self.nominal:
            t = u * x + v * y
            if kind == "sin":
                total += math.sin(t)
            elif kind == "cos":
                total += math.cos(t)
            elif kind == "distance":
                total += abs(t % 4 - 2) - 1
            elif kind == "tent":
                total += abs((t - 1) % 4 - 2) - 1
            else:
                total += max(-1, min(1, abs((t - 2) % 8 - 4) - 2))
        z = math.cbrt(math.cbrt(math.sin(self.rate_value * math.hypot(x, y))))
        return total / self.n - 0.5 * self.offset - 2 / math.pi * math.atan2(y * z, abs(x))


class _RadialCosines(_RadialThreshold):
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
