# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Enclose a sector-indexed cross product over a periodic grid."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import floor, gcd
from typing import Literal

from ..evaluation.context import _IntervalOps
from ..formulas.model import _Formula, _ast_equivalent
from ..intervals.core import _fraction_interval
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary


def _match(pattern, value, terms: dict[str, ast.expr]) -> bool:
    """Uppercase expression slots must agree at every occurrence."""
    if isinstance(pattern, ast.Name) and pattern.id.isupper():
        if not isinstance(value, ast.expr):
            return False
        previous = terms.setdefault(pattern.id, value)
        return previous is value or _ast_equivalent(previous, value)
    if type(pattern) is not type(value):
        return False
    if isinstance(pattern, ast.AST):
        return all(
            _match(child, getattr(value, name), terms)
            for name, child in ast.iter_fields(pattern)
        )
    if isinstance(pattern, list):
        return len(pattern) == len(value) and all(
            _match(a, b, terms) for a, b in zip(pattern, value)
        )
    return pattern == value


def _integer(node: ast.expr) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= 128:
        return node.value
    return None


def _ratio(node: ast.expr) -> Fraction | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        a, b = _integer(node.left), _integer(node.right)
        if a is not None and b:
            return Fraction(a, b)
    return None


@dataclass(frozen=True, slots=True)
class _Layout:
    family: Literal["unit", "alternating", "gcd"]
    base: int
    outer: Fraction
    inner: Fraction
    row_base: int = 0
    offset: int = 0

    def count(self, x: int, y: int) -> int:
        if self.family == "gcd":
            return (x + self.base) * (y + self.row_base)
        n = x + y + self.base
        return 2 * n if self.family == "alternating" else n

    def uses_inner(self, j: int, y: int) -> bool:
        if self.family == "gcd":
            return gcd(j + self.offset, y + self.row_base) > 1
        return self.family == "alternating" and j % 2 == 0

    def clears_guard_on_crossing(self, cut: Fraction) -> bool:
        # Strict rectangle overlap gives an open interval of segment
        # parameters. We can discard an isolated equality, never a whole
        # edge. The L1 norm dominates either Euclidean bound below.
        if self.family == "unit":
            # Distance >= cos(pi/k) >= 1/2, with equality only at the
            # midpoint of a triangle edge.
            return 2 * cut <= 1
        if self.family == "alternating":
            # Project onto the smaller endpoint's ray. k >= 6 so the
            # other endpoint projects by at least half its radius.
            return cut <= self.inner and 2 * cut < self.outer
        return False


def _sector_chords(
    formula: _Formula, bounds: tuple[float, float, float, float], ops: _IntervalOps,
) -> _SectorChords | None:
    if len(formula.alternatives) != 1:
        return None
    clauses = formula.alternatives[0]
    if not 2 <= len(clauses) <= 8:
        return None
    relation, guard, *bindings = clauses
    if relation.operator != "=" or guard.operator != ">" or not relation.repeats_angular_expression:
        return None
    terms: dict[str, ast.expr] = {}

    def matches(value: ast.expr, pattern: str) -> bool:
        return _match(ast.parse(pattern, mode="eval").body, value, terms)

    if not (
        matches(relation.left, "(U-X0)*(Y1-Y0)")
        and matches(relation.right, "(X1-X0)*(V-Y0)")
        and matches(guard.left, "abs(U)+abs(V)")
        and matches(terms["U"], "mod(x,P)-H")
        and matches(terms["V"], "mod(y,P)-H")
    ):
        return None
    p, h = _integer(terms["P"]), _integer(terms["H"])
    cut = _ratio(guard.right)
    if p not in (4, 8, 16, 32) or h != p // 2 or cut is None:
        return None

    unit = isinstance(terms["X0"], ast.Call)
    first, second = ("", "") if unit else ("D*", "E*")
    if not (
        matches(terms["X0"], first + "cos(2*pi*J/K)")
        and matches(terms["Y0"], first + "sin(2*pi*J/K)")
        and matches(terms["X1"], second + "cos(2*pi*(J+1)/K)")
        and matches(terms["Y1"], second + "sin(2*pi*(J+1)/K)")
        and matches(terms["J"], "floor(K/(2*pi)*atan2(V,U))")
    ):
        return None

    additive = "floor(abs(x)/P)+floor(abs(y)/P)+A"
    if unit:
        if not matches(terms["K"], additive):
            return None
        a = _integer(terms["A"])
        if a is None or a < 3:
            return None
        layout = _Layout("unit", a, Fraction(1), Fraction(1))
    elif isinstance(terms["D"], ast.BinOp) and isinstance(terms["D"].op, ast.Add):
        if not (
            matches(terms["K"], f"2*({additive})")
            and matches(terms["D"], "R+mod(J,2)")
            and matches(terms["E"], "R+mod(J+1,2)")
        ):
            return None
        a, r = _integer(terms["A"]), _ratio(terms["R"])
        if a is None or a < 3 or r is None or not 0 < r < h - 1:
            return None
        layout = _Layout("alternating", a, r + 1, r)
    else:
        if not (
            matches(terms["K"], "(floor(abs(x)/P)+A)*M")
            and matches(terms["M"], "B+floor(abs(y)/P)")
        ):
            return None
        # The difference of the clamped ceilings is sign(gcd(j+offset,m)-1).
        for key, offset in (("D", "I"), ("E", "L")):
            g = f"(gcd(J+{offset},M)-1)"
            if not matches(terms[key], f"R-(ceil(min(1,max(0,{g})))-ceil(min(1,max(0,-{g}))))"):
                return None
        a, b, i, j = (_integer(terms[key]) for key in ("A", "B", "I", "L"))
        r = _ratio(terms["R"])
        if not (
            a is not None and a >= 3 and b
            and i is not None and j == i + 1
            and r is not None and 1 < r < h
        ):
            return None
        layout = _Layout("gcd", a, r, r - 1, b, i)
    if layout.family != "gcd" and not layout.clears_guard_on_crossing(cut):
        return None

    allowed = [terms[key] for key in ("K", "M", "J", "D", "E") if key in terms]
    for term in bindings:
        # Each recognized RHS is defined away from the excluded center.
        if not (
            term.operator == "=" and _ast_equivalent(term.left, term.right)
            and any(_ast_equivalent(term.left, value) for value in allowed)
        ):
            return None
    # Bound the vertex work and retained tile tables before activation.
    x0, x1, y0, y1 = bounds
    nx, ny = floor(max(abs(x0), abs(x1))) // p, floor(max(abs(y0), abs(y1))) // p
    if layout.count(nx, ny) > 128 or (nx + 1) * (ny + 1) > 128:
        return None
    return _SectorChords(ops, p, layout, cut)


@dataclass(frozen=True, slots=True)
class _Edge:
    left: float
    right: float
    bottom: float
    top: float
    x0: _CInterval
    y0: _CInterval
    x1: _CInterval
    y1: _CInterval
    dx: _CInterval
    dy: _CInterval
    guarded: bool

    def cross(self, x: _CInterval, y: _CInterval, ops: _IntervalOps) -> _CInterval:
        return ops.sub(
            ops.mul(self.dx, ops.sub(y, self.y0)),
            ops.mul(self.dy, ops.sub(x, self.x0)),
        )

    def crosses(self, x: _CInterval, y: _CInterval, ops: _IntervalOps) -> bool:
        # Strict overlap on both coordinate axes and the segment normal
        # proves an interior intersection. The two corners only propose
        # opposite signs: certify both with the original cross product.
        if not (
            self.guarded
            and min(self.x0.hi, self.x1.hi) < x.hi
            and max(self.x0.lo, self.x1.lo) > x.lo
            and min(self.y0.hi, self.y1.hi) < y.hi
            and max(self.y0.lo, self.y1.lo) > y.lo
        ):
            return False
        a, b = (x.hi, x.lo) if self.dy.lo >= 0 else (x.lo, x.hi)
        c, d = (y.lo, y.hi) if self.dx.lo >= 0 else (y.hi, y.lo)
        return (
            self.cross(ops.point(a), ops.point(c), ops).hi < 0
            and self.cross(ops.point(b), ops.point(d), ops).lo > 0
        )


class _SectorChords:
    def __init__(
        self, ops: _IntervalOps, period: int, layout: _Layout, cut: Fraction,
    ) -> None:
        self.ops = ops
        self.period = period
        radii = (_fraction_interval(layout.outer, ops), _fraction_interval(layout.inner, ops))
        guard = _fraction_interval(cut, ops)

        @lru_cache(maxsize=128)
        def tile(col: int, row: int) -> tuple[_Edge, ...] | None:
            # On a negative open tile floor(abs(x)/P) = -col-1.
            # On a seam one coordinate is -P/2, beyond every chord.
            ix = col if col >= 0 else -col - 1
            iy = row if row >= 0 else -row - 1
            k = layout.count(ix, iy)
            if k > 128:
                return None
            cx = ops.point(col * period + period // 2)
            cy = ops.point(row * period + period // 2)
            # Every point on a segment projects onto its angular bisector
            # by at least the smaller radius times cos(pi/k). This also
            # bounds the L1 norm from below, even for steep radial steps.
            # The additive families already certified the open crossing.
            guarded = layout.family != "gcd" or (
                ops.mul(radii[1], ops.cos(ops.pi_multiple(1, k))).lo > guard.hi
            )
            vertices = []
            for j in range(k):
                ops.cooperate()
                phase = ops.pi_multiple(2 * j, k)
                r = radii[layout.uses_inner(j, iy)]
                vertices.append((ops.mul(r, ops.cos(phase)), ops.mul(r, ops.sin(phase))))
            # A full turn adds k to j. This preserves parity for 2N
            # and gcd for multiples of the row modulus, even at the cut.
            edges = []
            for (u, v), (s, t) in zip(vertices, vertices[1:] + vertices[:1]):
                ops.cooperate()
                dx, dy = ops.sub(s, u), ops.sub(t, v)
                # Every point z on the line has |det(z,d)| = |det(start,d)|
                # <= ||z||_1 ||d||_inf. Require the original strict guard.
                if not guarded:
                    area = ops.abs(ops.sub(ops.mul(u, dy), ops.mul(v, dx)))
                    limit = ops.mul(guard, ops.max(ops.abs(dx), ops.abs(dy)))
                    edge_guarded = area.lo > limit.hi
                else:
                    edge_guarded = True
                x, y = ops.add(cx, u), ops.add(cy, v)
                end_x, end_y = ops.add(cx, s), ops.add(cy, t)
                edges.append(_Edge(
                    min(x.lo, end_x.lo), max(x.hi, end_x.hi),
                    min(y.lo, end_y.lo), max(y.hi, end_y.hi),
                    x, y, end_x, end_y, dx, dy, edge_guarded,
                ))
            return tuple(edges)

        self.tile = tile

    def classify(
        self, x: _CInterval, y: _CInterval,
        wx: _CInterval | None = None, wy: _CInterval | None = None,
    ) -> Ternary | None:
        # In a sector narrower than pi the two rays form a basis. A
        # collinear point in the sector is a convex combination of the
        # two positive-radius endpoints. Conversely the open segment lies
        # inside the sector. At a bounding ray either index gives the same
        # vertex. This covers the original cross product, excluding origin.
        ops = self.ops
        if not (-4096 <= x.lo <= x.hi <= 4096 and -4096 <= y.lo <= y.hi <= 4096):
            return None
        p = self.period
        left, right = floor(x.lo) // p, floor(x.hi) // p
        bottom, top = floor(y.lo) // p, floor(y.hi) // p
        if right - left > 1 or top - bottom > 1:
            return Ternary.UNDECIDED
        owned = (
            wx is not None and wy is not None
            and x.lo <= wx.lo < wx.hi <= x.hi and y.lo <= wy.lo < wy.hi <= y.hi
        )
        for col in range(left, right + 1):
            for row in range(bottom, top + 1):
                ops.cooperate()
                edges = self.tile(col, row)
                if edges is None:
                    return None
                for edge in edges:
                    if (
                        x.hi < edge.left or x.lo > edge.right
                        or y.hi < edge.bottom or y.lo > edge.top
                    ):
                        continue
                    # Tupper §4.4.2. A separating axis on the outward
                    # rectangle excludes this entire closed segment.
                    cross = edge.cross(x, y, ops)
                    if cross.lo > 0 or cross.hi < 0:
                        continue
                    if owned and edge.crosses(wx, wy, ops):
                        return Ternary.PRESENT
                    return Ternary.UNDECIDED
        return Ternary.ABSENT
