# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded value-only programs for repeated terms in strict comparisons."""

from __future__ import annotations

import ast
import math
from collections.abc import Callable
from functools import lru_cache

from ..evaluation.context import _IntervalOps
from ..formulas.model import _Formula, _expression_cache_key
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary
from .monotonic import _monotonic_expression_plan, _monotonic_upper_bound


class _Decline(Exception):
    pass


def _integer(node: ast.expr) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 2**53:
        return node.value
    return None


def _pairs(node: ast.Call, inner: str) -> tuple[ast.expr, ...] | None:
    """Recover a complete graph of unordered pairs, with no loops or duplicates."""
    inputs = {}
    edges = set()
    for pair in node.args:
        if not (
            isinstance(pair, ast.Call) and isinstance(pair.func, ast.Name)
            and pair.func.id == inner and not pair.keywords and len(pair.args) == 2
        ):
            return None
        edge = frozenset(_expression_cache_key(arg) for arg in pair.args)
        if len(edge) != 2 or edge in edges:
            return None
        edges.add(edge)
        for arg in pair.args:
            inputs[_expression_cache_key(arg)] = arg
    n = len(inputs)
    if n >= 3 and len(edges) == n * (n - 1) // 2:
        return tuple(inputs.values())
    return None


type _Step = tuple[int, Callable[[list[_CInterval]], _CInterval]]


def _shared_comparison(formula: _Formula, ops: _IntervalOps) -> _SharedComparison | None:
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    rel = formula.alternatives[0][0]
    if rel.operator not in (">", "<"):
        return None
    left, right = (rel.left, rel.right) if rel.operator == ">" else (rel.right, rel.left)
    # Keep the existing product witnesses and factor searches.
    for a, b in ((left, right), (right, left)):
        if _integer(b) == 0 and isinstance(a, ast.BinOp) and isinstance(a.op, ast.Mult):
            return None
    for count, _ in enumerate(n for root in (left, right) for n in ast.walk(root)):
        if count >= 1024:
            return None

    slots: dict[str, int] = {}
    dependencies: list[int] = []
    initial: list[_CInterval] = []
    groups: list[list[_Step]] = [[], [], [], []]
    binary = {ast.Add: ops.add, ast.Sub: ops.sub, ast.Mult: ops.mul, ast.Div: ops.div}
    unary = {"sin": ops.sin, "cos": ops.cos, "abs": ops.abs}
    shared = False

    def visit(node: ast.expr) -> int:
        nonlocal shared
        key = _expression_cache_key(node)
        if key in slots:
            i = slots[key]
            if dependencies[i] and not isinstance(node, ast.Name):
                shared = True
            return i
        dep = 0
        if isinstance(node, ast.Name) and node.id in ("x", "y"):
            dep = 1 if node.id == "x" else 2
            value = ops.point(0)
        elif isinstance(node, ast.Name) and node.id == "pi":
            value = ops.pi_multiple(1, 1)
        elif (integer := _integer(node)) is not None:
            value = ops.point(integer)
        elif isinstance(node, ast.BinOp) and type(node.op) in binary:
            if isinstance(node.op, ast.Div) and (_integer(node.right) or 0) <= 0:
                raise _Decline
            u, v = visit(node.left), visit(node.right)
            dep = dependencies[u] | dependencies[v]
            op = binary[type(node.op)]

            def apply(data):
                return op(data[u], data[v])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in unary and len(node.args) == 1:
                u = visit(node.args[0])
                dep = dependencies[u]
                fn = unary[name]

                def apply(data):
                    return fn(data[u])
            elif name in ("min", "max") and 2 <= len(node.args) <= 28:
                # The two largest attain the greatest pairwise minimum.
                # Reverse the order for the least pairwise maximum.
                pair = _pairs(node, "min" if name == "max" else "max")
                args = tuple(visit(arg) for arg in (pair or node.args))
                for i in args:
                    dep |= dependencies[i]
                if pair and dep:
                    shared = True
                rank = (1 if pair else 0) if name == "min" else (-2 if pair else -1)

                def apply(data):
                    # All order statistics are coordinatewise nondecreasing.
                    return ops.make(
                        sorted(data[i].lo for i in args)[rank],
                        sorted(data[i].hi for i in args)[rank],
                    )
            else:
                raise _Decline
        else:
            raise _Decline
        i = len(initial)
        if i >= 64:
            raise _Decline
        if isinstance(node, (ast.Call, ast.BinOp)):
            if dep:
                groups[dep].append((i, apply))
                value = ops.point(0)
            else:
                value = apply(initial)
                _finite(value)
        slots[key] = i
        initial.append(value)
        dependencies.append(dep)
        return i

    try:
        roots = visit(left), visit(right)
    except _Decline:
        return None
    if not shared or 1 not in dependencies or 2 not in dependencies:
        return None
    x, y = (dependencies.index(k) for k in (1, 2))
    upper = ()
    if dependencies[roots[1]] == 0:
        upper = _upper_plans(left)
    return _SharedComparison(ops, initial, x, y, groups, roots, upper)


def _upper_plans(left: ast.expr):
    """Use only smooth branches. Never differentiate through absolute value."""
    branches = (left,)
    if isinstance(left, ast.BinOp) and isinstance(left.op, ast.Add):
        for f, g in ((left.left, left.right), (left.right, left.left)):
            if isinstance(g, ast.Call) and g.func.id == "abs":
                branches = tuple(ast.BinOp(f, op, g.args[0]) for op in (ast.Add(), ast.Sub()))
                break
    plans = tuple(_monotonic_expression_plan((b,), allow_division=False) for b in branches)
    return plans if all(plans) else ()


def _finite(v: _CInterval) -> None:
    if not (-math.inf < v.lo <= v.hi < math.inf):
        raise _Decline


def _run(data: list[_CInterval], steps: list[_Step]) -> None:
    for i, apply in steps:
        value = apply(data)
        _finite(value)
        data[i] = value


class _SharedComparison:
    def __init__(self, ops, initial, x_slot, y_slot, groups, roots, upper):
        self.ops = ops
        self.upper = upper
        self.threshold = initial[roots[1]].lo if upper else None

        # Tupper §4.5. Reuse exact axis inputs inside this one program.
        # Signed zeros represent the same real in this total grammar.
        @lru_cache(maxsize=2048)
        def axis(k, lo, hi):
            data = initial.copy()
            i = x_slot if k == 1 else y_slot
            data[i] = ops.make(lo, hi)
            steps = groups[k]
            _run(data, steps)
            return ((i, data[i]), *((j, data[j]) for j, _ in steps))

        def cover(x, y):
            data = initial.copy()
            for i, value in axis(1, x.lo, x.hi):
                data[i] = value
            for i, value in axis(2, y.lo, y.hi):
                data[i] = value
            _run(data, groups[3])
            a, b = data[roots[0]], data[roots[1]]
            if a.hi <= b.lo:
                return Ternary.ABSENT
            if a.lo > b.hi:
                return Ternary.PRESENT
            return Ternary.UNDECIDED

        @lru_cache(maxsize=8192)
        def point(a, b):
            return cover(ops.point(a), ops.point(b))

        self.cover = cover
        self.point = point

    def classify(
        self, x: _CInterval, y: _CInterval,
        wx: _CInterval | None = None, wy: _CInterval | None = None,
    ) -> Ternary | None:
        if not (-1024 <= x.lo <= x.hi <= 1024 and -1024 <= y.lo <= y.hi <= 1024):
            return None
        self.ops.cooperate()
        try:
            state = self.cover(x, y)
            if state != Ternary.UNDECIDED or wx is None or wy is None:
                return state
            if x.lo <= wx.lo <= wx.hi <= x.hi and y.lo <= wy.lo <= wy.hi <= y.hi:
                for a in (wx.lo, wx.hi):
                    for b in (wy.lo, wy.hi):
                        self.ops.cooperate()
                        if self.point(a, b) == Ternary.PRESENT:
                            return Ternary.PRESENT
            # Tupper §4.8.4. Bound every branch over the original box.
            if self.upper and max(x.hi - x.lo, y.hi - y.lo) <= 1 / 512:
                for plan in self.upper:
                    self.ops.cooperate()
                    bound = _monotonic_upper_bound(plan, x, y, self.ops, allow_mean_value=True)
                    if not bound <= self.threshold:
                        break
                else:
                    return Ternary.ABSENT
            return Ternary.UNDECIDED
        except _Decline:
            return None
