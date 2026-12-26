# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Contained witnesses for strict products of total affine cosine factors."""

from __future__ import annotations

import ast
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Sequence
from fractions import Fraction
from math import gcd, inf, isqrt, nextafter

from ..intervals.logic import Ternary

_Box = tuple[float, float, float, float]
_Edges = Sequence[tuple[float, float]]
_Factor = tuple[int, int, int]  # projection, integer multiple, integer radicand
_Roots = tuple[tuple[float, ...], tuple[float, ...]]
_Pixel = tuple[int, int]
_MAX_FACTORS = 8
_MAX_SCALE = 32
_MAX_COORDINATE = 64
_MAX_ROOT_PAIRS = 512
_LANES_PER_BATCH = 8


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _positive_integer(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant):
        value = node.value
        if type(value) is int and 1 <= value <= _MAX_SCALE:
            return value
    return None


def _product(node: ast.AST) -> tuple[ast.expr, ast.expr] | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return node.left, node.right
    return None


def _argument(node: ast.AST, name: str) -> ast.expr | None:
    if (
        isinstance(node, ast.Call)
        and _is_name(node.func, name)
        and not node.keywords
        and len(node.args) == 1
    ):
        return node.args[0]
    return None


def _cosine_factor(node: ast.expr) -> _Factor | None:
    arg = _argument(node, "cos")
    parsed = None if arg is None else _product(arg)
    if parsed is None:
        return None
    coefficient, projection = parsed
    k = _positive_integer(coefficient)
    radicand = 1
    if k is None:
        parts = _product(coefficient)
        if parts is None:
            return None
        k = _positive_integer(parts[0])
        radical = _argument(parts[1], "sqrt")
        r = None if radical is None else _positive_integer(radical)
        if k is None or r is None:
            return None
        radicand = r
    if _is_name(projection, "x"):
        axis = 0
    elif _is_name(projection, "y"):
        axis = 1
    elif (
        isinstance(projection, ast.BinOp)
        and _is_name(projection.left, "x")
        and _is_name(projection.right, "y")
    ):
        if isinstance(projection.op, ast.Sub):
            axis = 2
        elif isinstance(projection.op, ast.Add):
            axis = 3
        else:
            return None
    else:
        return None
    return axis, k, radicand


def _strict_cosine_product(
    left: ast.expr, right: ast.expr, operator: str
) -> tuple[_Factor, ...] | None:
    if (
        operator != ">"
        or not isinstance(right, ast.Constant)
        or type(right.value) is not int
        or right.value != 0
        or _product(left) is None
    ):
        return None
    pending = [left]
    factors: list[_Factor] = []
    while pending:
        node = pending.pop()
        if (parts := _product(node)) is not None:
            pending.extend(parts)
        elif (factor := _cosine_factor(node)) is not None:
            factors.append(factor)
        else:
            return None
        if len(pending) + len(factors) > _MAX_FACTORS:
            return None
    return tuple(factors)


def _lower_upper_float(value: Fraction, toward: float) -> float:
    rounded = float(value)
    if (toward < 0 and rounded > value) or (toward > 0 and rounded < value):
        return nextafter(rounded, toward)
    return rounded


# Adjacent binary64 values bracketing pi. They are used as exact rationals.
_PI_LO = Fraction(float.fromhex("0x1.921fb54442d18p+1"))
_PI_HI = Fraction(float.fromhex("0x1.921fb54442d19p+1"))


def _root_brackets(k: int, radicand: int, extent: float) -> _Roots:
    # k*sqrt(radicand) is strictly positive. Bracket it using integer sqrt
    # and divide in exact rationals before rounding each endpoint outward.
    scale = 1 << 64
    square = radicand * scale * scale
    q = isqrt(square)
    coefficient_lo = Fraction(k * q, scale)
    coefficient_hi = Fraction(k * (q + (q * q != square)), scale)
    lo, hi = _PI_LO / (2 * coefficient_hi), _PI_HI / (2 * coefficient_lo)
    count = min(_MAX_ROOT_PAIRS, max(2, int(Fraction(extent) / (2 * lo)) + 2))
    lows: list[float] = []
    highs: list[float] = []
    for j in range(-count, count):
        odd = 2 * j + 1
        a, b = (hi, lo) if odd < 0 else (lo, hi)
        lows.append(_lower_upper_float(odd * a, -inf))
        highs.append(_lower_upper_float(odd * b, inf))
    return tuple(lows), tuple(highs)


def _projections(box: _Box, toward: float) -> tuple[tuple[float, float], ...]:
    a, b, c, d = box
    return (
        (a, b),
        (c, d),
        (nextafter(a - d, -toward), nextafter(b - c, toward)),
        (nextafter(a + c, -toward), nextafter(b + d, toward)),
    )


def _certifies_crossing(
    factors: Sequence[tuple[int, _Roots]], outer: _Box, inner: _Box
) -> bool:
    a, b, c, d = inner
    if not (a < b and c < d):
        return False
    cover = _projections(outer, inf)
    interior = None
    found = False
    for axis, (lows, highs) in factors:
        lo, hi = cover[axis]
        # The table includes consecutive roots. Only reason strictly between
        # the two sentinel brackets, even if setup hit its size cap.
        if lo <= highs[0] or hi >= lows[-1]:
            return False
        first, stop = bisect_left(highs, lo), bisect_right(lows, hi)
        if first == stop:
            continue
        if found or stop != first + 1:
            return False
        if interior is None:
            interior = _projections(inner, -inf)
        p, q = interior[axis]
        if not p < lows[first] <= highs[first] < q:
            return False
        found = True
    # A simple cosine zero is crossed strictly inside the pixel. All other
    # factors are continuous with fixed nonzero sign over the outer cover.
    # The product therefore has both strict signs, so a positive point exists.
    return found


class _CosineSections:
    """Session-local, complete tables for distinct projection directions."""

    def __init__(self) -> None:
        self.tables: tuple[tuple[int, _Roots], ...] = ()

    def classify(self, outer: _Box, inner: _Box | None = None) -> Ternary | None:
        if not self.tables:
            return None
        cover = _projections(outer, inf)
        interior = None
        if inner is not None:
            a, b, c, d = inner
            if outer[0] <= a < b <= outer[1] and outer[2] <= c < d <= outer[3]:
                interior = _projections(inner, -inf)

        # Tupper §§3.2.15, 4.4.1. In a gap between consecutive zeros,
        # each cosine has constant sign, positive for the gap at zero.
        negative = False
        mixed = False
        for axis, (lows, highs) in self.tables:
            lo, hi = cover[axis]
            if not highs[0] < lo <= hi < lows[-1]:
                return None
            first = bisect_left(highs, lo)
            if first == bisect_right(lows, hi):
                negative ^= bool((first - len(lows) // 2) & 1)
                continue
            if interior is None:
                return Ternary.UNDECIDED
            mixed = True
            p, q = interior[axis]
            j = bisect_right(lows, p)
            if j < len(highs) and highs[j] < q:
                # This simple zero cuts the open inner rectangle in a
                # segment. Nonparallel zero lines meet it in finitely many
                # points. Elsewhere on it the other factors keep their
                # signs locally, so both strict product signs occur.
                return Ternary.PRESENT
        if mixed:
            return Ternary.UNDECIDED
        return Ternary.ABSENT if negative else Ternary.PRESENT


def _crossing_witness_batches(
    factors: Sequence[_Factor],
    xedges: _Edges,
    yedges: _Edges,
    data: Sequence[int],
    sections: _CosineSections | None = None,
) -> Iterator[list[_Pixel]]:
    viewport = (xedges[0][0], xedges[-1][1], yedges[0][0], yedges[-1][1])
    if any(not -_MAX_COORDINATE <= t <= _MAX_COORDINATE for t in viewport):
        return
    cover = _projections(viewport, inf)
    tables: dict[tuple[int, int, float], _Roots] = {}
    checked: list[tuple[int, _Roots]] = []
    lanes: list[tuple[int, float, int]] = []
    ends: list[int] = []
    total = 0
    for axis, k, radicand in factors:
        lo, hi = cover[axis]
        key = k, radicand, max(abs(lo), abs(hi))
        roots = tables.get(key)
        if roots is None:
            roots = tables[key] = _root_brackets(*key)
        checked.append((axis, roots))
        lows, highs = roots
        length = len(xedges if axis == 1 else yedges) - 1
        for j in range(bisect_left(highs, lo), bisect_right(lows, hi)):
            lanes.append((axis, (lows[j] + highs[j]) * 0.5, length))
            total += length
            ends.append(total)
        yield []  # One bounded factor setup per quantum, cooperatively scheduled.
    # Publish atomically after the existing per-factor setup quanta.
    if sections is not None and len({axis for axis, _ in checked}) == len(checked):
        sections.tables = tuple(checked)
    if not total:
        return
    width, height = len(xedges) - 1, len(yedges) - 1
    stride = max(1, round(total * 0.61803398875))
    # Bounded effort; step 1 always visits every lane/row pair if needed.
    for _ in range(32):
        if gcd(stride, total) == 1:
            break
        stride += 1
    else:
        stride = 1

    hits: list[_Pixel] = []
    for j in range(total):
        # Project approximate zero locations to choose candidates only.
        # The inward/outward test below, not this selection, decides pixels.
        q = j * stride % total
        lane = bisect_right(ends, q)
        row = q - (ends[lane - 1] if lane else 0)
        axis, root, _ = lanes[lane]
        if axis == 1:
            pixels = ((row, bisect_right(yedges, (root, inf)) - 1),)
        else:
            cy = (yedges[row][0] + yedges[row + 1][1]) * 0.5
            approximate_x = root if axis == 0 else root + cy if axis == 2 else root - cy
            col = bisect_right(xedges, (approximate_x, inf)) - 1
            pixels = (
                ((col, row),)
                if axis == 0
                else ((col - 1, row), (col, row), (col + 1, row))
            )
        for x, y in pixels:
            if (
                0 <= x < width
                and 0 <= y < height
                and data[y * width + x] == Ternary.UNDECIDED
            ):
                a, ai = xedges[x]
                bi, b = xedges[x + 1]
                c, ci = yedges[y]
                di, d = yedges[y + 1]
                if _certifies_crossing(checked, (a, b, c, d), (ai, bi, ci, di)):
                    hits.append((x, y))
        if (j + 1) % _LANES_PER_BATCH == 0:
            yield hits
            hits = []
    if hits:
        yield hits
