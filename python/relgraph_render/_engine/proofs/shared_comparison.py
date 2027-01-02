# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded value-only programs for shared terms in comparisons."""

from __future__ import annotations

import ast
import math
from collections.abc import Callable
from functools import lru_cache

from ..evaluation.context import _IntervalOps
from ..formulas.model import _Formula, _call_operand, _exact_decimal_fraction, _expression_cache_key
from ..intervals.core import _fraction_interval
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary
from .floor_phases import _FloorPhases, _floor_phases
from .pattern import _match
from .separable_inequality import _separable_inequality
from .polar_products import _PolarProduct, _polar_product
from .monotonic import (
    _monotonic_evaluate, _monotonic_expression_plan, _monotonic_extremum_bound,
    _monotonic_upper_bound,
)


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


def _shared_comparison(
    formula: _Formula, ops: _IntervalOps,
) -> _SharedComparison | _RadialRank | _PolarProduct | _ContinuousEquality | _FloorPhases | None:
    if formula.shared_floor_sites:
        plan = _floor_phases(formula, ops)
        if plan is not None:
            return plan
    if len(formula.alternatives) == 2:
        return _polar_product(formula, ops) or _guarded_comparison(formula, ops)
    if len(formula.alternatives) == 3:
        return _radial_rank(formula, ops)
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    rel = formula.alternatives[0][0]
    if rel.operator in ("=", "=="):
        # Preserve identities and the existing absolute-value reductions.
        if (rel.abs_identity_argument() is not None
                or _expression_cache_key(rel.left) == _expression_cache_key(rel.right)):
            return None
        a, b = _call_operand(rel.left, "floor"), _call_operand(rel.right, "floor")
        if a is not None and b is not None:
            # Keep discontinuous equations out of the chord proof.
            if not all(
                _call_operand(t, "sin") is not None or _call_operand(t, "cos") is not None
                for t in (a, b)
            ):
                return None
            return _compile_pair(
                a, b, ops, require_shared=False, equality=True, floor_equality=True,
            )
        pair = _compile_pair(
            rel.left, rel.right, ops, require_shared=not _paired_phases(rel.left, rel.right),
            equality=True,
        )
        if pair is None:
            return None
        return _ContinuousEquality(ops, pair.bounds, exclusion=pair.exclusion)
    if rel.operator not in (">", "<"):
        return None
    left, right = (rel.left, rel.right) if rel.operator == ">" else (rel.right, rel.left)
    if isinstance(left, ast.Call) and isinstance(right, ast.Constant):
        band = _cosine_band(left, right, ops)
        if band is not None:
            return band
    # Keep the existing product witnesses and factor searches.
    for a, b in ((left, right), (right, left)):
        if _integer(b) == 0 and isinstance(a, ast.BinOp) and isinstance(a.op, ast.Mult):
            return _polar_product(formula, ops)
    pair = _compile_pair(left, right, ops, require_shared=not _paired_phases(left, right))
    if pair is not None:
        return pair
    # Tupper §4.5. The sparse pass can leave many mixed pixels.
    # Reuse each axis oscillation during ordinary refinement too.
    axes = _separable_inequality(rel.left, rel.right, rel.operator, ops)
    if axes is None:
        return None

    def oscillation(term: ast.AST) -> bool:
        return (
            isinstance(term, ast.Call) and isinstance(term.func, ast.Name)
            and term.func.id in ("sin", "cos")
        )

    # Keep linear cancellation proofs for simpler coupled expressions.
    if not (oscillation(axes.column) and oscillation(axes.row) and any(
        oscillation(term) and ops.expression_dependency(term) == "xy"
        for term in ast.walk(axes.coupled)
    )):
        return None
    return _compile_pair(left, right, ops, require_shared=False, separable=True)


def _guarded_comparison(formula: _Formula, ops: _IntervalOps) -> _SharedComparison | None:
    """Compile L > A when G <= 0 and L > B when G > 0."""
    first, second = formula.alternatives
    if len(first) != 2 or len(second) != 2:
        return None
    if first[1].operator == ">":
        first, second = second, first
    (a, low), (b, high) = first, second
    if not (
        a.operator == b.operator == ">"
        and low.operator == "<=" and high.operator == ">"
        and _integer(low.right) == _integer(high.right) == 0
        and _expression_cache_key(low.left) == _expression_cache_key(high.left)
        and _expression_cache_key(a.left) == _expression_cache_key(b.left)
        and isinstance(a.left, ast.BinOp) and isinstance(a.left.op, ast.Add)
        and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == "cos" for n in ast.walk(a.left))
    ):
        return None
    return _compile_pair(
        a.left, low.left, ops, require_shared=False, thresholds=(a.right, b.right),
    )


def _cosine_band(left: ast.Call, right: ast.Constant, ops: _IntervalOps) -> _ContinuousEquality | None:
    # Tupper §§3.2.11, 3.2.15. Both terms are in [-1,1], so the
    # magnitude of their difference stays on [0, pi), where cos decreases.
    c = _exact_decimal_fraction(right)
    if c is None or not 0 < c < 1:
        return None
    terms = {}
    if not _match(ast.parse("cos(A-B)", mode="eval").body, left, terms):
        return None
    a, b = terms["A"], terms["B"]
    if not all(isinstance(t, ast.Call) and isinstance(t.func, ast.Name)
               and t.func.id in ("sin", "cos") for t in (a, b)):
        return None
    pair = _compile_pair(a, b, ops, require_shared=False, equality=True)
    if pair is None:
        return None
    width = ops.elementary("acos", _fraction_interval(c, ops))
    if not 0 <= width.lo <= width.hi < math.inf:
        return None
    return _ContinuousEquality(ops, pair.bounds, width)


def _paired_phases(left: ast.expr, right: ast.expr) -> bool:
    # Both mixed phases can reuse the two axis programs across boxes
    # even when they share only a variable within a single evaluation.
    if not isinstance(left, ast.Call) or not isinstance(right, ast.Call):
        return False
    for a, b in ((left, right), (right, left)):
        terms = {}
        if (
            _match(ast.parse("sin(U*cos(V))", mode="eval").body, a, terms)
            and _match(ast.parse("cos(U*sin(V))", mode="eval").body, b, terms)
            and all(isinstance(t, ast.Name) for t in terms.values())
            and {t.id for t in terms.values()} == {"x", "y"}
        ):
            return True
    return False


def _compile_pair(
    left: ast.expr, right: ast.expr, ops: _IntervalOps, *, require_shared: bool,
    equality: bool = False, separable: bool = False, floor_equality: bool = False,
    thresholds: tuple[ast.expr, ast.expr] | None = None,
) -> _SharedComparison | None:
    expressions = (left, right, *(thresholds or ()))
    for count, _ in enumerate(n for root in expressions for n in ast.walk(root)):
        if count >= 1024:
            return None

    slots: dict[str, int] = {}
    dependencies: list[int] = []
    initial: list[_CInterval] = []
    groups: list[list[_Step]] = [[], [], [], []]
    binary = {ast.Add: ops.add, ast.Sub: ops.sub, ast.Mult: ops.mul, ast.Div: ops.div}
    unary = {"sin": ops.sin, "cos": ops.cos, "abs": ops.abs}
    if thresholds is not None or separable:
        def root(value):
            if value.lo < 0:
                raise _Decline
            return ops.sqrt(value)

        unary["sqrt"] = root
        if separable:
            unary["cbrt"] = ops.cbrt
        else:
            unary["atan"] = ops.atan
    shared = False
    axis_trig = {1: 0, 2: 0}
    powered = trig_extremum = False

    def visit(node: ast.expr) -> int:
        nonlocal shared, powered, trig_extremum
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
        elif separable and isinstance(node, ast.Constant) and type(node.value) is float:
            if _exact_decimal_fraction(node) != node.value:
                raise _Decline
            value = ops.point(node.value)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exponent = _integer(node.right)
            if exponent != 2 and (exponent != 3 or equality or thresholds is not None):
                raise _Decline
            powered = True
            u = visit(node.left)
            dep = dependencies[u]

            def apply(data):
                # Square the magnitude before restoring the signed factor.
                # The same outward products cover either sign and zero.
                magnitude = ops.abs(data[u])
                square = ops.mul(magnitude, magnitude)
                if exponent == 2:
                    return square
                _finite(square)
                return ops.mul(square, data[u])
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
                if equality and dep in axis_trig and name in ("sin", "cos"):
                    axis_trig[dep] += 1
                arg = node.args[0]
                if (
                    name in ("sin", "cos") and isinstance(arg, ast.Call)
                    and isinstance(arg.func, ast.Name) and arg.func.id in ("min", "max")
                ):
                    trig_extremum = True

                def apply(data):
                    return fn(data[u])
            elif (
                equality and name == "sqrt" and len(node.args) == 1
                and isinstance(node.args[0], ast.Call)
                and isinstance(node.args[0].func, ast.Name) and node.args[0].func.id == "abs"
            ):
                # Total and continuous through zero. No derivative needed.
                u = visit(node.args[0])
                dep = dependencies[u]

                def apply(data):
                    return ops.sqrt(data[u])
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
        roots = tuple(visit(expr) for expr in expressions)
    except _Decline:
        return None
    # The separable recognizer permits squares only on the maximum path.
    # Preserve exact tie reductions on bare polynomial comparisons.
    if powered and not (
        equality or separable or thresholds is not None or (require_shared and trig_extremum)
    ):
        return None
    if floor_equality and not all(axis_trig.values()):
        return None
    if equality and any(dependencies[i] != 3 for i in roots):
        return None
    # Tupper §4.5. Distinct single-axis functions share work across
    # adjacent boxes even when no call repeats within the equation.
    exclusion = None
    if equality and min(axis_trig.values()) >= 2 and require_shared and not shared:
        shared = True
        exclusion = _absolute_exclusion(left, right)
    if (require_shared and not shared) or 1 not in dependencies or 2 not in dependencies:
        return None
    x, y = (dependencies.index(k) for k in (1, 2))
    upper = ()
    if require_shared and dependencies[roots[1]] == 0:
        upper = _upper_plans(left)
    return _SharedComparison(ops, initial, x, y, groups, roots, upper, exclusion, floor_equality)


def _absolute_exclusion(left: ast.expr, right: ast.expr):
    """Compile smooth residuals without differentiating through a cusp."""
    a = _call_operand(left, "abs")
    b = _call_operand(right, "abs")
    if a is None and b is None:
        return None
    single = a is None or b is None
    if a is None:
        a, b = b, left
    elif b is None:
        b = right
    plan = _monotonic_expression_plan(
        (ast.BinOp(a, ast.Sub(), b), ast.BinOp(ast.UnaryOp(ast.USub(), a), ast.Sub(), b)),
        allow_division=False,
    )
    return (plan, single) if plan is not None else None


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
    def __init__(self, ops, initial, x_slot, y_slot, groups, roots, upper, exclusion, floor_equality):
        self.exclusion = exclusion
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

        def bounds(x, y):
            data = initial.copy()
            for i, value in axis(1, x.lo, x.hi):
                data[i] = value
            for i, value in axis(2, y.lo, y.hi):
                data[i] = value
            _run(data, groups[3])
            left, right = data[roots[0]], data[roots[1]]
            if len(roots) == 4:
                # Tupper §§4.2.4–5, 4.5. A shared guard chooses the
                # threshold at each point. Enclose both across a cut.
                low, high = data[roots[2]], data[roots[3]]
                if right.hi <= 0:
                    return left, low
                if right.lo > 0:
                    return left, high
                return left, ops.make(min(low.lo, high.lo), max(low.hi, high.hi))
            return left, right

        self.bounds = bounds

        def cover(x, y):
            a, b = bounds(x, y)
            if floor_equality:
                # Tupper §§3.2.13, 3.2.19. Keep the closed upper
                # endpoint, including an isolated trigonometric peak.
                lo, hi = math.floor(a.lo), math.floor(a.hi)
                low, high = math.floor(b.lo), math.floor(b.hi)
                if hi < low or high < lo:
                    return Ternary.ABSENT
                if lo == hi == low == high:
                    return Ternary.PRESENT
                return Ternary.UNDECIDED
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


class _ContinuousEquality:
    """Tupper §§4.2.4–6. Only a contained chord can certify a crossing."""

    def __init__(self, ops, bounds, width: _CInterval | None = None, *, exclusion=None):
        self.exclusion = exclusion
        self.width = width
        self.ops = ops
        self.bounds = bounds

        @lru_cache(maxsize=8192)
        def sign(a, b):
            left, right = bounds(ops.point(a), ops.point(b))
            if width is not None and ops.abs(ops.sub(left, right)).hi < width.lo:
                # An attained point in the open band suffices, even off center.
                return 0
            if left.hi < right.lo:
                return -1
            if left.lo > right.hi:
                return 1
            if left.lo == left.hi == right.lo == right.hi:
                return 0
            return None

        self.sign = sign

    def classify(
        self, x: _CInterval, y: _CInterval,
        wx: _CInterval | None = None, wy: _CInterval | None = None,
    ) -> Ternary | None:
        if not (-1024 <= x.lo <= x.hi <= 1024 and -1024 <= y.lo <= y.hi <= 1024):
            return None
        self.ops.cooperate()
        try:
            a, b = self.bounds(x, y)
            if self.width is not None:
                if self.ops.abs(self.ops.sub(a, b)).lo >= self.width.hi:
                    return Ternary.ABSENT
            elif a.hi < b.lo or b.hi < a.lo:
                return Ternary.ABSENT
            if not (
                wx is not None and wy is not None
                and x.lo <= wx.lo <= wx.hi <= x.hi and y.lo <= wy.lo <= wy.hi <= y.hi
            ):
                return Ternary.UNDECIDED
            # Every operation admitted by the compiler is continuous
            # on the entire rectangle, including the segment between corners.
            first = None
            for u in (wx.lo, wx.hi):
                for v in (wy.lo, wy.hi):
                    self.ops.cooperate()
                    sign = self.sign(u, v)
                    if sign is None:
                        continue
                    if sign == 0 or (first is not None and first != sign):
                        return Ternary.PRESENT
                    first = sign
            if self.exclusion is not None:
                if wx.lo <= 0 <= wx.hi and wy.lo <= 0 <= wy.hi and self.sign(0, 0) == 0:
                    return Ternary.PRESENT
                if max(x.hi - x.lo, y.hi - y.lo) <= 1 / 64 and self._separated(x, y):
                    return Ternary.ABSENT
            return Ternary.UNDECIDED
        except _Decline:
            return None

    def _separated(self, x: _CInterval, y: _CInterval) -> bool:
        # Tupper §§3.2.10–12, 4.8.4. With two absolute values both
        # smooth residuals must miss zero. With one, |A|-B is their
        # maximum, so one strictly positive lower bound also suffices.
        plan, single = self.exclusion
        self.ops.cooperate()
        values = _monotonic_evaluate(plan, x, y, self.ops)
        if values is None:
            return False
        separated = True
        for i, (value, _, _) in enumerate(values):
            lo, hi = value.lo, value.hi
            if lo <= 0 <= hi:
                self.ops.cooperate()
                # Try the closer endpoint first. Only a strict outward
                # bound can settle a branch, regardless of this choice.
                upper = hi < -lo
                bound = _monotonic_extremum_bound(
                    plan, x, y, self.ops, values, index=i,
                    upper=upper, stop_outside_zero=True,
                )
                if upper:
                    hi = bound
                else:
                    lo = bound
            if single and lo > 0:
                return True
            if lo <= 0 <= hi:
                separated = False
        return separated


def _radial_rank(formula: _Formula, ops: _IntervalOps) -> _RadialRank | None:
    # Tupper §4.9. Require the entire expansion, including every
    # pair in the second rank and the same threshold and leaves.
    slots = {}
    guard = ast.parse("floor(sin(sqrt(x**2+y**2)))+2", mode="eval").body
    patterns = (
        "max(gcd(x,y),A,B)",
        "max(min(gcd(x,y),A),min(gcd(x,y),B),min(A,B))",
        "min(gcd(x,y),A,B)",
    )
    for k, (branch, pattern) in enumerate(zip(formula.alternatives, patterns, strict=True), 1):
        if len(branch) != 2:
            return None
        band, test = branch
        if not (
            band.operator == "=" and _integer(band.right) == k
            and _match(guard, band.left, slots)
            and test.operator == ">" and _match(ast.Name(id="C"), test.right, slots)
            and _match(ast.parse(pattern, mode="eval").body, test.left, slots)
        ):
            return None
    threshold = _integer(slots["C"])
    if not threshold or threshold < 0:
        return None
    pair = _compile_pair(slots["A"], slots["B"], ops, require_shared=False)
    return _RadialRank(ops, pair.bounds, threshold) if pair is not None else None


def _ray_hit(x: _CInterval, y: _CInterval, threshold: int) -> bool:
    """Intersect the closed box with (dp,dq), d > threshold, p,q integral."""
    def magnitude(lo, hi):
        return max(0, lo, -hi), max(hi, -lo)

    xl, xh = magnitude(x.lo, x.hi)
    yl, yh = magnitude(y.lo, y.hi)
    if not xl or not yl:
        return (not xl and yh > threshold) or (not yl and xh > threshold)
    if min(xh, yh) <= threshold:
        return False
    # Common dyadic units preserve singleton contacts. Primitive directions
    # suffice, but a nonprimitive hit also supplies a valid common divisor.
    pairs = [v.as_integer_ratio() for v in (xl, xh, yl, yh)]
    scale = max(d for _, d in pairs)
    a, b, c, d = (v * (scale // den) for v, den in pairs)
    limit = threshold * scale
    q_max = (d - 1) // limit
    # Both d-intervals reach past the strict threshold. They intersect
    # iff c*p/b <= q <= d*p/a. At most 30 positive p in this viewport.
    for p in range(1, (b - 1) // limit + 1):
        if (c * p + b - 1) // b <= min(q_max, d * p // a):
            return True
    return False


class _RadialRank:
    def __init__(self, ops, bounds, threshold):
        self.ops = ops
        self.bounds = bounds
        self.threshold = threshold

        @lru_cache(maxsize=4096)
        def square(lo, hi):
            v = ops.abs(ops.make(lo, hi))
            return ops.mul(v, v)

        self.square = square

        @lru_cache(maxsize=8192)
        def point(a, b):
            need, _ = self.required(ops.point(a), ops.point(b))
            return need <= 0

        self.point = point

    def required(self, x, y):
        """Greatest and least number of further votes required."""
        ops = self.ops
        r2 = ops.add(self.square(x.lo, x.hi), self.square(y.lo, y.hi))
        s = ops.sin(ops.sqrt(r2))
        _finite(s)
        # Do not round 2+s to an integer. The third rank is reached
        # only at a peak, and a bound touching it must include that rank.
        low = 1 if s.lo < 0 else 2 if s.lo < 1 else 3
        high = 1 if s.hi < 0 else 2 if s.hi < 1 else 3
        a, b = self.bounds(x, y)
        t = self.threshold
        return high - (a.lo > t) - (b.lo > t), low - (a.hi > t) - (b.hi > t)

    def classify(self, x, y, wx=None, wy=None):
        # Even the full signed coefficient lattice stays below 4096.
        if not (-31 <= x.lo <= x.hi <= 31 and -31 <= y.lo <= y.hi <= 31):
            return None
        self.ops.cooperate()
        try:
            need, least = self.required(x, y)
            if least > 1 or (least == 1 and not _ray_hit(x, y, self.threshold)):
                return Ternary.ABSENT
            if wx is None and wy is None:
                return Ternary.PRESENT if need <= 0 else Ternary.UNDECIDED
            if not (
                wx is not None and wy is not None
                and x.lo <= wx.lo <= wx.hi <= x.hi and y.lo <= wy.lo <= wy.hi <= y.hi
            ):
                return Ternary.UNDECIDED
            # One ray hit is never a region proof. Every other required
            # vote must hold at the same point of the inward rectangle.
            if need <= 0 or (need == 1 and _ray_hit(wx, wy, self.threshold)):
                return Ternary.PRESENT
            if least <= 0:
                for a in (wx.lo, wx.hi):
                    for b in (wy.lo, wy.hi):
                        self.ops.cooperate()
                        if self.point(a, b):
                            return Ternary.PRESENT
            return Ternary.UNDECIDED
        except _Decline:
            return None
