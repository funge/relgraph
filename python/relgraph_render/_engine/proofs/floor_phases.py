# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Sine zeros of affine phases on shared half-open floor strips."""

from __future__ import annotations

import ast
import math
from fractions import Fraction
from functools import lru_cache

from ..evaluation.context import _IntervalOps
from ..formulas.model import _Formula
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary
from .pattern import _match


def _floor_phases(formula: _Formula, ops: _IntervalOps) -> _FloorPhases | None:
    if not 1 <= len(formula.alternatives) <= 2:
        return None
    terms = {}
    signs = []
    for branch in formula.alternatives:
        if len(branch) != 1:
            return None
        rel = branch[0]
        if rel.operator not in ("=", "=="):
            return None
        rhs = rel.right
        if not (isinstance(rhs, ast.Constant) and type(rhs.value) is int and rhs.value == 0):
            return None
        for sign, op in ((1, "+"), (-1, "-")):
            pattern = f"sin(B**floor(V)*U{op}pi/D*(V-floor(V))-pi/M)"
            slots = terms.copy()
            if _match(ast.parse(pattern, mode="eval").body, rel.left, slots):
                signs.append(sign)
                terms = slots
                break
        else:
            return None
    u, v = terms["U"], terms["V"]
    if not (isinstance(u, ast.Name) and isinstance(v, ast.Name) and {u.id, v.id} == {"x", "y"}):
        return None
    for key in ("B", "D", "M"):
        t = terms[key]
        if not (isinstance(t, ast.Constant) and type(t.value) is int and 1 <= t.value <= 128):
            return None
    return _FloorPhases(ops, u.id == "y", tuple(signs), *(terms[k].value for k in "BDM"))


def _integer_between(lo: Fraction, hi: Fraction, open_lo: bool, open_hi: bool) -> bool:
    first = math.floor(lo) + 1 if open_lo else math.ceil(lo)
    last = math.ceil(hi) - 1 if open_hi else math.floor(hi)
    return first <= last


class _FloorPhases:
    def __init__(self, ops, swap, signs, base, divisor, shift):
        self.ops = ops
        self.swap = swap
        pi = ops.pi_multiple(1, 1)
        lower, upper = Fraction(pi.lo), Fraction(pi.hi)
        offset = Fraction(1, shift)

        @lru_cache(maxsize=8192)
        def scaled(u, k):
            value = Fraction(u) * Fraction(base) ** k
            a, b = value / lower, value / upper
            return (a, b) if value < 0 else (b, a)

        @lru_cache(maxsize=2048)
        def strips(lo, hi):
            # Tupper, SIGGRAPH 2001, algorithm 3.2. Use the same branch
            # k in the scale and in the fractional part, even at a cut.
            pieces = []
            for k in range(math.floor(lo), math.floor(hi) + 1):
                a = (Fraction(max(lo, k)) - k) / divisor
                b = (Fraction(min(hi, k + 1)) - k) / divisor
                cut = hi >= k + 1
                intervals = []
                for sign in signs:
                    if sign > 0:
                        intervals.append((a - offset, b - offset, False, cut))
                    else:
                        intervals.append((-b - offset, -a - offset, cut, False))
                pieces.append((k, intervals))
            return pieces

        self.scaled = scaled
        self.strips = strips

    def intersects(self, u, v, *, inward):
        # Divide the phase by pi. Within a strip its image is an
        # interval, with one excluded extremum if v reaches the cut.
        for k, intervals in self.strips(v.lo, v.hi):
            self.ops.cooperate()
            lo = self.scaled(u.lo, k)[int(inward)]
            hi = self.scaled(u.hi, k)[int(not inward)]
            for a, b, open_lo, open_hi in intervals:
                if _integer_between(lo + a, hi + b, open_lo, open_hi):
                    return True
        return False

    def classify(
        self, x: _CInterval, y: _CInterval,
        wx: _CInterval | None = None, wy: _CInterval | None = None,
    ) -> Ternary | None:
        if self.swap:
            x, y, wx, wy = y, x, wy, wx
        if not (-1024 <= x.lo <= x.hi <= 1024 and -32 <= y.lo <= y.hi <= 32):
            return None
        if (
            wx is not None and wy is not None
            and x.lo <= wx.lo <= wx.hi <= x.hi and y.lo <= wy.lo <= wy.hi <= y.hi
            and self.intersects(wx, wy, inward=True)
        ):
            return Ternary.PRESENT
        if not self.intersects(x, y, inward=False):
            return Ternary.ABSENT
        return Ternary.UNDECIDED
