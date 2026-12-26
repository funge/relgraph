# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Directed covers and contained witnesses for a positive remainder threshold."""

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


def _remainder_waves(formula: _Formula, ops: _IntervalOps) -> _RemainderWaves | None:
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    rel = formula.alternatives[0][0]
    lhs, rhs = rel.left, rel.right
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
