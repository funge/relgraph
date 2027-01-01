# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Directed covers and contained witnesses for positive remainder relations."""

from __future__ import annotations

import ast
from functools import lru_cache
import math

from ..evaluation.context import _IntervalOps
from ..formulas.model import _Formula, _call_arguments
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary


def _positive(node: ast.expr) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int and 1 <= node.value <= 1024:
        return node.value
    return None


def _axis_rate(node: ast.expr, axis: str) -> int | None:
    args = _call_arguments(node, "sin", 1)
    if not args:
        return None
    term = args[0]
    if (
        isinstance(term, ast.BinOp) and isinstance(term.op, ast.Mult)
        and isinstance(term.right, ast.Name) and term.right.id == axis
    ):
        return _positive(term.left)
    return None


def _trig(node: ast.expr) -> tuple[str, ast.expr] | None:
    for name in ("sin", "cos"):
        args = _call_arguments(node, name, 1)
        if args:
            return name, args[0]
    return None


def _operand(node: ast.expr) -> tuple[str, str] | None:
    outer = _trig(node)
    if outer is None:
        return None
    name, phase = outer
    if not (
        isinstance(phase, ast.BinOp) and isinstance(phase.op, ast.Mult)
        and isinstance(phase.left, ast.Name) and phase.left.id == "x"
    ):
        return None
    inner = _trig(phase.right)
    if inner and isinstance(inner[1], ast.Name) and inner[1].id == "y":
        return name, inner[0]
    return None


def _remainder_waves(formula: _Formula, ops: _IntervalOps) -> _RemainderWaves | _CrossedRemainders | None:
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    rel = formula.alternatives[0][0]
    lhs, rhs = rel.left, rel.right
    if rel.operator == "=":
        return _crossed(lhs, rhs, ops)
    if not (
        rel.operator == "<"
        and isinstance(lhs, ast.BinOp) and isinstance(lhs.op, ast.Mult)
        and isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Add)
    ):
        return None
    scale = _positive(lhs.left)
    args = _call_arguments(lhs.right, "mod", 2)
    if scale is None or not args:
        return None
    rx, ry = _axis_rate(rhs.left, "x"), _axis_rate(rhs.right, "y")
    a, b = _operand(args[0]), _operand(args[1])
    if rx is None or ry is None or a is None or b is None:
        return None
    return _RemainderWaves(ops, scale, rx, ry, a, b)


class _RemainderWaves:
    def __init__(
        self, ops: _IntervalOps, scale: int, rx: int, ry: int,
        dividend: tuple[str, str], divisor: tuple[str, str],
    ) -> None:
        self.ops = ops
        self.scale = ops.point(scale)
        self.rx, self.ry = rx, ry
        trig = {"sin": ops.sin, "cos": ops.cos}
        self.outer_a, self.outer_b = trig[dividend[0]], trig[divisor[0]]
        rates = {r: ops.point(r) for r in (rx, ry)}

        @lru_cache(maxsize=4096)
        def wave(r: int, lo: float, hi: float) -> _CInterval:
            return ops.sin(ops.mul(rates[r], ops.make(lo, hi)))

        @lru_cache(maxsize=2048)
        def factors(lo: float, hi: float) -> tuple[_CInterval, _CInterval]:
            y = ops.make(lo, hi)
            return trig[dividend[1]](y), trig[divisor[1]](y)

        self.wave, self.factors = wave, factors
        self.propose = lru_cache(maxsize=4096)(self._proposal)

    @staticmethod
    def _proposal(rate: int, lo: float, hi: float) -> float:
        # Floating arithmetic only selects a contained sample. No sampled
        # value, including a nominal extremum, contributes to exclusion.
        k = math.ceil((rate * lo - math.pi / 2) / math.tau)
        peak = (math.pi / 2 + k * math.tau) / rate
        if lo <= peak <= hi:
            return peak
        return lo if math.sin(rate * lo) >= math.sin(rate * hi) else hi

    def _cover(self, x: _CInterval, y: _CInterval) -> Ternary:
        ops = self.ops
        rhs = ops.add(self.wave(self.rx, x.lo, x.hi), self.wave(self.ry, y.lo, y.hi))
        if rhs.hi <= 0:
            return Ternary.ABSENT
        ay, by = self.factors(y.lo, y.hi)
        b = self.outer_b(ops.mul(x, by))
        if b.lo <= 0 <= b.hi:
            return Ternary.UNDECIDED
        a = self.outer_a(ops.mul(x, ay))
        # Tupper §§2.13, 3.2.6. The existing positive-remainder kernel
        # covers every quotient, including wraps and negative divisors.
        lhs = ops.mul(self.scale, ops.mod(a, b))
        if lhs.lo >= rhs.hi:
            return Ternary.ABSENT
        if lhs.hi < rhs.lo:
            return Ternary.PRESENT
        return Ternary.UNDECIDED

    def classify(
        self, x: _CInterval, y: _CInterval,
        wx: _CInterval | None = None, wy: _CInterval | None = None,
    ) -> Ternary | None:
        if not (-1024 <= x.lo <= x.hi <= 1024 and -1024 <= y.lo <= y.hi <= 1024):
            return None
        self.ops.cooperate()
        state = self._cover(x, y)
        if state != Ternary.UNDECIDED or wx is None or wy is None:
            return state
        if x.lo <= wx.lo <= wx.hi <= x.hi and y.lo <= wy.lo <= wy.hi <= y.hi:
            # Tupper §4.2.4. Recheck the entire relation at one joint point.
            u = self.ops.point(self.propose(self.rx, wx.lo, wx.hi))
            v = self.ops.point(self.propose(self.ry, wy.lo, wy.hi))
            if self._cover(u, v) == Ternary.PRESENT:
                return Ternary.PRESENT
        return Ternary.UNDECIDED


def _crossed(lhs: ast.expr, rhs: ast.expr, ops: _IntervalOps) -> _CrossedRemainders | None:
    left, right = _call_arguments(lhs, "mod", 2), _call_arguments(rhs, "mod", 2)
    if not left or not right:
        return None
    names, axes = [], []
    for term in (*left, *right):
        wave = _trig(term)
        if wave is None or not isinstance(wave[1], ast.Name):
            return None
        names.append(wave[0])
        axes.append(wave[1].id)
    # Matching waves can agree on open patches with no sign change.
    # Leave those to the ordinary evaluator.
    if names[0] == names[1] or names[:2] != names[2:] or "".join(axes) not in ("xyyx", "yxxy"):
        return None
    return _CrossedRemainders(ops, names[0], names[1])


class _CrossedRemainders:
    def __init__(self, ops: _IntervalOps, dividend: str, divisor: str) -> None:
        self.ops = ops
        self.sine = dividend == "sin"
        trig = {"sin": ops.sin, "cos": ops.cos}

        @lru_cache(maxsize=4096)
        def axis(lo: float, hi: float) -> tuple[_CInterval, _CInterval]:
            t = ops.make(lo, hi)
            return trig[dividend](t), ops.abs(trig[divisor](t))

        self.axis = axis

    def _raw(self, a: _CInterval, q: int, d: _CInterval) -> _CInterval:
        if q == 0:
            return a
        if q == 1:
            return self.ops.sub(a, d)
        if q == -1:
            return self.ops.add(a, d)
        return self.ops.sub(a, self.ops.mul(self.ops.point(q), d))

    def _sections(self, a: _CInterval, d: _CInterval) -> list[tuple[int | None, _CInterval]]:
        # Tupper §§3.2.16, 3.2.18–19. Keep raw ranges for the root guard.
        if d.hi == 0:
            return []
        ops = self.ops
        if d.lo > 0:
            ratio = ops.div(a, d)
            if -(2**52) <= ratio.lo <= ratio.hi <= 2**52:
                first, last = math.floor(ratio.lo), math.floor(ratio.hi)
                if last - first <= 2:
                    return [
                        (q, self._raw(a, q, d))
                        for q in range(first, last + 1)
                    ]
        return [(None, ops.make(0, d.hi))]

    def _identity(self, x: _CInterval, y: _CInterval) -> bool:
        if x.lo == x.hi or y.lo == y.hi:
            return False
        ops = self.ops
        for add in (False, True):
            # A nontrivial segment survives removal of isolated poles.
            # Equal waves agree modulo equal periods. At odd quarter
            # turns complementary waves give two exact zero remainders.
            # Floating arithmetic only proposes an identity to verify.
            start = x.lo + y.lo if add else x.lo - y.hi
            end = x.hi + y.hi if add else x.hi - y.lo
            k = round((start + end) / math.pi)
            if not start < k * (math.pi / 2) < end:
                continue
            combine = ops.add if add else ops.sub
            low = combine(ops.point(x.lo), ops.point(y.lo if add else y.hi)).hi
            high = combine(ops.point(x.hi), ops.point(y.hi if add else y.lo)).lo
            if k % 2 == 0 and k % 4 != (2 if self.sine and add else 0):
                continue
            phase = ops.pi_multiple(k, 2)
            if low < phase.lo and phase.hi < high:
                return True
        return False

    def _off_lattice(self, x: _CInterval, y: _CInterval) -> bool:
        # For unit floors the rearranged equation compares two waves
        # sin(t) ± cos(t) (or cos(t) ± sin(t)). Their amplitudes agree
        # and phases are ±π/4, so x+y or x-y must be a multiple of π/2.
        ops = self.ops
        step = ops.pi_multiple(1, 2)
        for projection in (ops.add(x, y), ops.sub(x, y)):
            turns = ops.div(projection, step)
            if math.ceil(turns.lo) <= math.floor(turns.hi):
                return False
        return True

    def _crosses(self, x: _CInterval, y: _CInterval, q: int, p: int) -> bool:
        # Tupper §4.2.6. Test the same continuous difference at every
        # corner, never the sign of the discontinuous remainder itself.
        positive = negative = False
        for i in (x.lo, x.hi):
            a, e = self.axis(i, i)
            for j in (y.lo, y.hi):
                b, d = self.axis(j, j)
                left = self._raw(a, q, d)
                right = self._raw(b, p, e)
                positive |= left.lo > right.hi
                negative |= left.hi < right.lo
                if positive and negative:
                    return True
        return False

    def classify(
        self, x: _CInterval, y: _CInterval,
        wx: _CInterval | None = None, wy: _CInterval | None = None,
    ) -> Ternary | None:
        if not (-1024 <= x.lo <= x.hi <= 1024 and -1024 <= y.lo <= y.hi <= 1024):
            return None
        self.ops.cooperate()
        a, e = self.axis(x.lo, x.hi)
        b, d = self.axis(y.lo, y.hi)
        left, right = self._sections(a, d), self._sections(b, e)
        possible = False
        for q, r in left:
            for p, s in right:
                lo, hi = max(r.lo, s.lo), min(r.hi, s.hi)
                if max(0, lo) > min(d.hi, e.hi, hi):
                    continue
                if (
                    q in (-1, 1) and p in (-1, 1)
                    and self._off_lattice(x, y)
                ):
                    continue
                if wx is None or wy is None or not (
                    x.lo <= wx.lo <= wx.hi <= x.hi and y.lo <= wy.lo <= wy.hi <= y.hi
                ):
                    return Ternary.UNDECIDED
                if not possible and self._identity(wx, wy):
                    return Ternary.PRESENT
                possible = True
                # At a zero the common raw value must be in both sections.
                # If it is in [0,min(d,e)), both floors are certified there,
                # even if other points on the chord use different floors.
                if (
                    q is not None and p is not None
                    and (len(left) == len(right) == 1 or (lo >= 0 and hi < min(d.lo, e.lo)))
                    and self._crosses(wx, wy, q, p)
                ):
                    return Ternary.PRESENT
        return Ternary.UNDECIDED if possible else Ternary.ABSENT
