# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from typing import NoReturn
from fractions import Fraction
from functools import lru_cache

from ..evaluation.context import (
    _EvalSet,
    _IntervalOps,
    _RELATION_ABSENCE_CACHE_MAX_ENTRIES,
)
from ..formulas.model import (
    _Formula,
    _ast_equivalent,
    _expression_cache_key,
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
)
from ..intervals.core import (
    _fraction_lower_float,
    _fraction_upper_float,
    _interval_cache_key,
    _bool_is_true,
    _BOOL_FALSE,
    _BOOL_MAYBE,
    _BOOL_TRUE,
)
from ..intervals.kernel import _CBoolInterval, _CInterval
from .context import _Box
from .geometry import _split_residual_box


_MONOTONIC_ABSENCE_MAX_BOXES = 4096

_MONOTONIC_ABSENCE_MAX_DEPTH = 12

_MONOTONIC_MEAN_VALUE_MAX_NODES = 64
_MONOTONIC_MEAN_VALUE_MAX_TRIG = 8


@dataclass(frozen=True)
class _MonotonicNode:
    operator: str
    left: int = 0
    right: int = 0
    constant: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class _MonotonicPlan:
    nodes: tuple[_MonotonicNode, ...]
    outputs: tuple[int, ...]


@lru_cache(maxsize=1024)
def _monotonic_relation_plan(
    left: ast.expr,
    operator: str,
    right: ast.expr,
) -> _MonotonicPlan | None:
    """A shared expression plan for smooth, total strict-inequality residuals.

    Without repeated variables the supported natural interval extensions already
    retain operand independence. Avoid derivative work on those expressions.
    Constants preserve the ordinary literal interpretation; every partial or
    discontinuous operator keeps the ordinary evaluator.
    """
    if operator != ">":
        return None
    residual = ast.BinOp(left, ast.Sub(), right)
    names = [node.id for node in ast.walk(residual) if isinstance(node, ast.Name)]
    if names.count("x") < 2 and names.count("y") < 2:
        return None
    return _monotonic_expression_plan((residual,), allow_division=False)


def _monotonic_expression_plan(
    expressions: tuple[ast.AST, ...],
    *,
    allow_division: bool,
) -> _MonotonicPlan | None:
    """Share repeated smooth expressions, including across OR alternatives."""
    nodes: list[_MonotonicNode] = []
    indices: dict[str, int] = {}
    binary: dict[type[ast.operator], str] = {
        ast.Add: "add",
        ast.Sub: "sub",
        ast.Mult: "mul",
    }
    if allow_division:
        binary[ast.Div] = "div"

    def visit(node: ast.AST) -> int:
        key = _expression_cache_key(node)
        if key in indices:
            return indices[key]
        if isinstance(node, ast.Name) and node.id in {"x", "y"}:
            item = _MonotonicNode(node.id)
        elif isinstance(node, ast.Constant) and type(node.value) is int:
            value = Fraction(node.value)
            item = _MonotonicNode(
                "constant",
                constant=(
                    _fraction_lower_float(value),
                    _fraction_upper_float(value),
                ),
            )
        elif isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub)
        ):
            item = _MonotonicNode(
                "positive" if isinstance(node.op, ast.UAdd) else "negative",
                visit(node.operand),
            )
        elif isinstance(node, ast.BinOp) and type(node.op) in binary:
            item = _MonotonicNode(
                binary[type(node.op)],
                visit(node.left),
                visit(node.right),
            )
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"sin", "cos"}
            and len(node.args) == 1
            and not node.keywords
        ):
            item = _MonotonicNode(node.func.id, visit(node.args[0]))
        else:
            raise ValueError("outside the supported monotonic grammar")
        indices[key] = len(nodes)
        nodes.append(item)
        return len(nodes) - 1

    try:
        outputs = tuple(visit(expr) for expr in expressions)
    except ValueError, OverflowError:
        return None
    return _MonotonicPlan(tuple(nodes), outputs)


def _monotonic_evaluate(
    plan: _MonotonicPlan,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    derivatives: bool = True,
    cooperative: bool = False,
    budget: _MeanValueAttempt | None = None,
) -> tuple[tuple[_CInterval, ...], ...] | None:
    if budget is not None:
        if ops is not budget.ops:
            budget.decline("owner")
        return _mean_value_evaluate(plan, x, y, budget, derivatives=derivatives)
    # In value-only nondivision mode each node has at most one dispatch.
    # AD nodes can multiplex several calls and do not use this checkpoint mode.
    assert not (cooperative and derivatives)
    if cooperative:
        ops.cooperate()
    zero = ops.point(0.0)
    if cooperative:
        ops.cooperate()
    one = ops.point(1.0)
    values: list[tuple[_CInterval, ...]] = []
    for node in plan.nodes:
        if cooperative:
            ops.cooperate()
        kind = node.operator
        if kind == "x":
            result = (x, one, zero) if derivatives else (x,)
        elif kind == "y":
            result = (y, zero, one) if derivatives else (y,)
        elif kind == "constant":
            value = ops.make(*node.constant)
            result = (value, zero, zero) if derivatives else (value,)
        elif kind in {"positive", "negative"}:
            operand = values[node.left]
            result = (
                operand if kind == "positive" else tuple(ops.neg(v) for v in operand)
            )
        elif kind in {"add", "sub"}:
            operation = ops.add if kind == "add" else ops.sub
            result = tuple(
                operation(a, b) for a, b in zip(values[node.left], values[node.right])
            )
        elif kind in {"mul", "div"}:
            a, b = values[node.left], values[node.right]
            if kind == "div" and b[0].lo <= 0.0 <= b[0].hi:
                return None
            result = ((ops.mul if kind == "mul" else ops.div)(a[0], b[0]),)
            if derivatives:
                if kind == "mul":
                    result += tuple(
                        ops.add(ops.mul(a[i], b[0]), ops.mul(a[0], b[i]))
                        for i in (1, 2)
                    )
                else:
                    square = ops.mul(b[0], b[0])
                    # A nonzero real denominator can still square to an
                    # enclosure containing zero through outward underflow.
                    if square.lo <= 0.0 <= square.hi:
                        return None
                    result += tuple(
                        ops.div(
                            ops.sub(ops.mul(a[i], b[0]), ops.mul(a[0], b[i])), square
                        )
                        for i in (1, 2)
                    )
        else:
            operand = values[node.left]
            operation = ops.sin if kind == "sin" else ops.cos
            result = (operation(operand[0]),)
            if derivatives:
                slope = (
                    ops.cos(operand[0])
                    if kind == "sin"
                    else ops.neg(ops.sin(operand[0]))
                )
                result += tuple(ops.mul(slope, operand[i]) for i in (1, 2))
        if any(
            not math.isfinite(v.lo) or not math.isfinite(v.hi) or v.lo > v.hi
            for v in result
        ):
            return None
        values.append(result)
    return tuple(values[index] for index in plan.outputs)


def _sine_product(side: ast.expr) -> ast.BinOp | None:
    if not (
        isinstance(side, ast.Call)
        and isinstance(side.func, ast.Name)
        and side.func.id == "sin"
        and not side.keywords
        and len(side.args) == 1
        and isinstance(side.args[0], ast.BinOp)
        and isinstance(side.args[0].op, ast.Mult)
    ):
        return None
    for index, node in enumerate(ast.walk(side)):
        if index >= 32 or isinstance(node, ast.Constant):
            return None
    return side.args[0]


def _sine_region_plan(formula: _Formula) -> _MonotonicPlan | None:
    """Factor two phases only within the total, division-free grammar."""
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    relation = formula.alternatives[0][0]
    if relation.operator not in {"<", ">"}:
        return None
    left, right = _sine_product(relation.left), _sine_product(relation.right)
    if left is None or right is None:
        return None
    if relation.operator == "<":
        left, right = right, left
    for f, u in ((left.left, left.right), (left.right, left.left)):
        for g, v in ((right.left, right.right), (right.right, right.left)):
            if (
                isinstance(f, ast.BinOp)
                and isinstance(g, ast.BinOp)
                and isinstance(f.op, ast.Sub)
                and isinstance(g.op, ast.Sub)
                and _ast_equivalent(f.left, g.right)
                and _ast_equivalent(f.right, g.left)
            ):
                v = ast.UnaryOp(ast.USub(), v)
            elif not _ast_equivalent(f, g):
                continue
            return _monotonic_expression_plan(
                (f, ast.BinOp(u, ast.Sub(), v), ast.BinOp(u, ast.Add(), v)),
                allow_division=False,
            )
    return None


def _sine_region_bound(
    plan: _MonotonicPlan, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _CBoolInterval:
    # sin(f*u) - sin(f*v) = 2 sin(f*(u-v)/2) cos(f*(u+v)/2).
    # No division by f or sign assumptions, including when f vanishes.
    values = _monotonic_evaluate(plan, x, y, ops, derivatives=False, cooperative=True)
    if values is None:
        return _BOOL_MAYBE
    (factor,), (difference,), (total,) = values
    ops.cooperate()
    half = ops.mul(factor, ops.point(0.5))
    a, b = ops.mul(half, difference), ops.mul(half, total)
    if not _mean_value_finite(a) or not _mean_value_finite(b):
        return _BOOL_MAYBE
    ops.cooperate()
    residual = ops.mul(ops.sin(a), ops.cos(b))
    if _mean_value_finite(residual):
        if residual.hi <= 0.0:
            return _BOOL_FALSE
        if residual.lo > 0.0:
            return _BOOL_TRUE
    return _BOOL_MAYBE


def _monotonic_upper_bound(
    plan: _MonotonicPlan,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    allow_mean_value: bool = False,
) -> float:
    initial = _monotonic_evaluate(plan, x, y, ops)
    if initial is None:
        return math.inf
    bound = _monotonic_extremum_bound(plan, x, y, ops, initial, index=0, upper=True)
    if (
        not allow_mean_value
        or bound <= 0.0
        or ops._eval_set_scope is not None
        or len(plan.nodes) > _MONOTONIC_MEAN_VALUE_MAX_NODES
        or len(plan.outputs) != 1
    ):
        return bound
    if (
        sum(node.operator in {"sin", "cos"} for node in plan.nodes)
        > _MONOTONIC_MEAN_VALUE_MAX_TRIG
        or any(node.operator == "div" for node in plan.nodes)
        or any(not math.isfinite(v) for v in (x.lo, x.hi, y.lo, y.hi))
        or x.lo > x.hi
        or y.lo > y.hi
    ):
        return bound

    # Tupper 4.8.4: derivatives cover the ORIGINAL connecting rectangle,
    # never a restricted face or sample. Inward-clamp midpoint rounding only;
    # the represented displacement and every arithmetic bound are outward.
    jx = min(x.hi, max(x.lo, x.lo / 2.0 + x.hi / 2.0))
    jy = min(y.hi, max(y.lo, y.lo / 2.0 + y.hi / 2.0))
    ops.cooperate()
    sample_x = ops.point(jx)
    ops.cooperate()
    sample_y = ops.point(jy)
    sample = _monotonic_evaluate(
        plan, sample_x, sample_y, ops, derivatives=False, cooperative=True
    )
    if sample is None:
        return bound
    ops.cooperate()
    delta_x = ops.sub(x, sample_x)
    ops.cooperate()
    delta_y = ops.sub(y, sample_y)
    ops.cooperate()
    term_x = ops.mul(delta_x, initial[0][1])
    ops.cooperate()
    term_y = ops.mul(delta_y, initial[0][2])
    ops.cooperate()
    projection = ops.add(sample[0][0], term_x)
    ops.cooperate()
    projection = ops.add(projection, term_y)
    if (
        not math.isfinite(projection.lo)
        or not math.isfinite(projection.hi)
        or projection.lo > projection.hi
    ):
        return bound
    return min(bound, projection.hi)


def _monotonic_extremum_bound(
    plan: _MonotonicPlan,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    values: tuple[tuple[_CInterval, ...], ...],
    *,
    index: int,
    upper: bool,
    stop_outside_zero: bool = False,
    budget: _MeanValueAttempt | None = None,
) -> float:
    # Tupper 3.2.10-3.2.12: restrict a maximum to an endpoint only after
    # bounding the derivative over the entire current closed box. The grammar
    # and interval-certified denominators supply smoothness on this box.
    # Every arithmetic bound is outward; recompute on each restricted face.
    domains = [x, y]
    bound = values[index][0].hi if upper else values[index][0].lo
    for axis in (0, 1):
        gradient = values[index][axis + 1]
        if gradient.lo >= 0.0:
            edge = domains[axis].hi if upper else domains[axis].lo
        elif gradient.hi <= 0.0:
            edge = domains[axis].lo if upper else domains[axis].hi
        else:
            continue
        domains[axis] = ops.point(edge) if budget is None else budget.point(edge)
        next_values = _monotonic_evaluate(
            plan, domains[0], domains[1], ops, derivatives=axis == 0, budget=budget
        )
        if next_values is None:
            return bound
        values = next_values
        bound = (
            min(bound, values[index][0].hi)
            if upper
            else max(bound, values[index][0].lo)
        )
        if stop_outside_zero and (bound < 0.0 if upper else bound > 0.0):
            break
    return bound


def _monotonic_cover_is_absent(
    plan: _MonotonicPlan,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    # Tupper 4.2.5: success requires every member of a complete closed cover.
    # Budgets bound optional work; failure retains the ordinary proof path.
    pending = [_Box(x, y, 0)]
    processed = split = 0
    while pending and processed < _MONOTONIC_ABSENCE_MAX_BOXES:
        box = pending.pop()
        processed += 1
        if _monotonic_upper_bound(plan, box.x, box.y, ops) <= 0.0:
            continue
        if box.depth >= _MONOTONIC_ABSENCE_MAX_DEPTH:
            break
        children = _split_residual_box(box, ops)
        if not children:
            break
        split += 1
        pending.extend(children)
    else:
        if not pending:
            ops.record_section_search(
                "monotonic",
                proven_absent=True,
                processed_boxes=processed,
                split_boxes=split,
                stop_reason="proven",
            )
            return True
    ops.record_section_search(
        "monotonic",
        proven_absent=False,
        processed_boxes=processed,
        split_boxes=split,
        stop_reason="inconclusive",
    )
    return False


_MEAN_VALUE_MAX_SOURCE = 128
_MEAN_VALUE_MAX_DISPATCHES = 1560
_MEAN_VALUE_DIV_MAX_DISPATCHES = 2136
_MEAN_VALUE_SMOOTH_MAX_DISPATCHES = 1944
_MEAN_VALUE_POWER_MAX_DISPATCHES = 3672
_MEAN_VALUE_SIGNED_POWER_MAX_DISPATCHES = 4632
_MEAN_VALUE_NEW_UNARY = frozenset(
    {
        "exp",
        "ln",
        "sqrt",
        "tan",
        "sinh",
        "cosh",
        "tanh",
        "asin",
        "acos",
        "atan",
        "asinh",
        "acosh",
        "atanh",
    }
)
_MEAN_VALUE_UNARY = _MEAN_VALUE_NEW_UNARY | {"sin", "cos"}
_MEAN_VALUE_POSITIVE_PREMISES = {
    "ln": ("denominator",),
    "sqrt": ("denominator",),
    "atan": ("denominator",),
    "asinh": ("radicand", "denominator"),
    "asin": ("radicand", "denominator"),
    "acos": ("radicand", "denominator"),
    "acosh": ("left", "right", "left_root", "right_root", "denominator"),
    "atanh": ("denominator",),
}
_MeanValueSourceKey = tuple[str, int, int, int]
_MeanValueInterval = tuple[float, float]
_MeanValueDenominator = tuple[int, _MeanValueInterval, _MeanValueInterval]


class _MeanValueDecline(Exception):
    """Sticky unavailability of this optional full-box expression attempt."""


@dataclass(frozen=True)
class _MeanValueUnaryPremise:
    node: int
    name: str
    argument: _MeanValueInterval
    value: _MeanValueInterval
    slope: _MeanValueInterval
    positive: tuple[tuple[str, _MeanValueInterval], ...]
    tan_defined: bool | None


@dataclass(frozen=True)
class _MeanValuePowerPremise:
    node: int
    exponent: int
    base_node: int
    exponent_node: int
    argument: _MeanValueInterval
    value: _MeanValueInterval
    slope: _MeanValueInterval
    reciprocal_denominator: _MeanValueInterval | None = None


@dataclass(frozen=True)
class _MeanValueEnclosure:
    token: object
    ops: _IntervalOps
    roots: tuple[ast.AST, ast.AST]
    source: tuple[_MeanValueSourceKey, ...]
    plan: _MonotonicPlan
    box: tuple[str, str, str, str]
    domain: tuple[_EvalSet, _EvalSet]
    natural: _MeanValueInterval
    derivatives: tuple[_MeanValueInterval, _MeanValueInterval]
    sample: tuple[float, float] | None
    sampled_value: _MeanValueInterval | None
    displacements: tuple[_MeanValueInterval, _MeanValueInterval] | None
    projection: _MeanValueInterval | None
    lower: float
    upper: float
    stage: str
    denominators: tuple[_MeanValueDenominator, ...]
    unaries: tuple[_MeanValueUnaryPremise, ...]
    powers: tuple[_MeanValuePowerPremise, ...]


@dataclass(eq=False)
class _MeanValueAttempt:
    roots: tuple[ast.AST, ast.AST]
    x: _CInterval
    y: _CInterval
    ops: _IntervalOps
    domain: tuple[_EvalSet, _EvalSet]
    token: object = field(default_factory=object)
    source: tuple[_MeanValueSourceKey, ...] = ()
    plan: _MonotonicPlan | None = None
    inspected: int = 0
    dispatches: int = 0
    dispatch_limit: int = _MEAN_VALUE_MAX_DISPATCHES
    division_nodes: tuple[int, ...] = ()
    initial_denominators: tuple[_MeanValueDenominator, ...] | None = None
    unary_nodes: tuple[tuple[int, str], ...] = ()
    initial_unaries: tuple[_MeanValueUnaryPremise, ...] | None = None
    power_nodes: tuple[tuple[int, int], ...] = ()
    initial_powers: tuple[_MeanValuePowerPremise, ...] | None = None
    failure: str | None = None
    completed: _MeanValueEnclosure | None = None

    def decline(self, reason: str) -> NoReturn:
        if self.failure is None:
            self.failure = reason
        raise _MeanValueDecline

    def active(self) -> None:
        if self.failure is not None:
            raise _MeanValueDecline

    def inspect(self, count: int) -> None:
        self.active()
        self.ops.cooperate()
        if self.inspected + count > _MEAN_VALUE_MAX_SOURCE:
            self.decline("source_limit")
        self.inspected += count

    def charge(self) -> None:
        self.active()
        self.ops.cooperate()
        if self.dispatches >= self.dispatch_limit:
            self.decline("dispatch_limit")
        self.dispatches += 1

    def checked(self, result: _CInterval) -> _CInterval:
        if not _mean_value_finite(result):
            self.decline("nonfinite_or_empty")
        return result

    def point(self, value: float) -> _CInterval:
        self.charge()
        return self.checked(self.ops.point(value))

    def make(self, lo: float, hi: float) -> _CInterval:
        self.charge()
        return self.checked(self.ops.make(lo, hi))

    def unary(self, kind: str, value: _CInterval) -> _CInterval:
        self.charge()
        if kind == "negative":
            result = self.ops.neg(value)
        elif kind == "sin":
            result = self.ops.sin(value)
        elif kind == "cos":
            result = self.ops.cos(value)
        elif kind == "absolute":
            result = self.ops.abs(value)
        elif kind == "sqrt":
            result = self.ops.sqrt(value)
        elif kind == "atan":
            result = self.ops.atan(value)
        elif kind == "tan":
            result = self.ops.tan(value)
        elif kind in _MEAN_VALUE_NEW_UNARY:
            result = self.ops.elementary(kind, value)
        else:
            self.decline("operator")
        return self.checked(result)

    def binary(self, kind: str, a: _CInterval, b: _CInterval) -> _CInterval:
        self.charge()
        if kind == "add":
            result = self.ops.add(a, b)
        elif kind == "sub":
            result = self.ops.sub(a, b)
        elif kind == "mul":
            result = self.ops.mul(a, b)
        elif kind == "div":
            if b.lo <= 0.0 <= b.hi:
                self.decline("denominator")
            result = self.ops.div(a, b)
        else:
            self.decline("operator")
        return self.checked(result)


def _mean_value_finite(value: _CInterval) -> bool:
    return math.isfinite(value.lo) and math.isfinite(value.hi) and value.lo <= value.hi


def _mean_value_box(x: _CInterval, y: _CInterval) -> tuple[str, str, str, str]:
    return (*_interval_cache_key(x), *_interval_cache_key(y))


def _mean_value_domain(values: tuple[_EvalSet, _EvalSet]) -> bool:
    return all(
        _bool_is_true(value.defined)
        and value.continuous
        and len(value.branches) == 1
        and _bool_is_true(value.branches[0].defined)
        and value.branches[0].continuous
        for value in values
    )


def _mean_value_integer(node: ast.Constant, attempt: _MeanValueAttempt) -> int:
    if type(node.value) is not int or node.value.bit_length() > 4096:
        attempt.decline("literal")
    if hasattr(node, _EXACT_DECIMAL_NUMERATOR_ATTR) != hasattr(
        node, _EXACT_DECIMAL_DENOMINATOR_ATTR
    ):
        attempt.decline("literal")
    numerator = getattr(node, _EXACT_DECIMAL_NUMERATOR_ATTR, node.value)
    denominator = getattr(node, _EXACT_DECIMAL_DENOMINATOR_ATTR, 1)
    if (
        type(numerator) is not int
        or type(denominator) is not int
        or denominator <= 0
        or max(numerator.bit_length(), denominator.bit_length()) > 4096
        or numerator % denominator
    ):
        attempt.decline("literal")
    return numerator // denominator


def _mean_value_power_literal(node: ast.AST) -> tuple[ast.Constant, int] | None:
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if isinstance(node, ast.Constant) and type(node.value) is int:
        if -32 <= node.value <= 32:
            return node, sign
    return None


def _mean_value_plan_exponent(plan: _MonotonicPlan, index: int) -> int | None:
    if not 0 <= index < len(plan.nodes):
        return None
    node = plan.nodes[index]
    sign = 1
    if node.operator in {"positive", "negative"}:
        if not 0 <= node.left < index:
            return None
        sign = -1 if node.operator == "negative" else 1
        node = plan.nodes[node.left]
    lo, hi = node.constant
    if (
        node.operator != "constant"
        or not math.isfinite(lo)
        or lo != hi
        or not -32 <= lo <= 32
        or not lo.is_integer()
    ):
        return None
    return sign * int(lo)


def _mean_value_plan(attempt: _MeanValueAttempt) -> _MonotonicPlan:
    """Bounded postorder admission; original children precede structural sharing."""
    left_root, right_root = attempt.roots
    if not isinstance(left_root, ast.expr) or not isinstance(right_root, ast.expr):
        attempt.decline("grammar")
    residual = ast.BinOp(left_root, ast.Sub(), right_root)
    pending: list[tuple[ast.AST, bool]] = [(residual, False)]
    active: set[int] = set()
    indices: dict[ast.AST, int] = {}
    shared: dict[_MeanValueSourceKey, int] = {}
    keys: list[_MeanValueSourceKey] = []
    nodes: list[_MonotonicNode] = []
    integers: dict[ast.AST, int] = {}
    names = {"x": 0, "y": 0}
    trig = 0
    divisions: list[int] = []
    unaries: list[tuple[int, str]] = []
    powers: list[tuple[int, int]] = []
    primitives = 0
    tangents = 0
    while pending:
        node, ready = pending.pop()
        if not ready:
            if id(node) in active:
                attempt.decline("cycle")
            children: tuple[ast.AST, ...]
            if isinstance(node, ast.Name) and node.id in names:
                attempt.inspect(2)  # Name and its context.
                names[node.id] += 1
                children = ()
            elif isinstance(node, ast.Constant):
                attempt.inspect(1)
                integers[node] = _mean_value_integer(node, attempt)
                children = ()
            elif isinstance(node, ast.UnaryOp) and isinstance(
                node.op, (ast.UAdd, ast.USub)
            ):
                attempt.inspect(2)
                children = (node.operand,)
            elif isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
            ):
                attempt.inspect(2)
                children = (node.left, node.right)
            elif (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Pow)
                and _mean_value_power_literal(node.right) is not None
            ):
                attempt.inspect(2)
                children = (node.left, node.right)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in _MEAN_VALUE_UNARY
                and len(node.args) == 1
                and not node.keywords
            ):
                attempt.inspect(3)  # Call, function Name and context.
                children = (node.args[0],)
            else:
                attempt.inspect(1)
                attempt.decline("grammar")
            active.add(id(node))
            pending.append((node, True))
            pending.extend((child, False) for child in reversed(children))
            continue
        active.remove(id(node))
        value = 0
        left = right = 0
        if isinstance(node, ast.Name):
            kind = node.id
        elif isinstance(node, ast.Constant):
            kind, value = "constant", integers[node]
        elif isinstance(node, ast.UnaryOp):
            kind = "positive" if isinstance(node.op, ast.UAdd) else "negative"
            left = indices[node.operand]
        elif isinstance(node, ast.BinOp):
            kind = (
                "add"
                if isinstance(node.op, ast.Add)
                else "sub"
                if isinstance(node.op, ast.Sub)
                else "mul"
                if isinstance(node.op, ast.Mult)
                else "div"
                if isinstance(node.op, ast.Div)
                else "pow"
            )
            left, right = indices[node.left], indices[node.right]
            if kind == "pow":
                literal = _mean_value_power_literal(node.right)
                assert literal is not None
                leaf, sign = literal
                if integers[leaf] != leaf.value:
                    attempt.decline("power_exponent")
                value = sign * integers[leaf]
        else:
            assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            kind, left = node.func.id, indices[node.args[0]]
        key = kind, left, right, value
        if key in shared:
            indices[node] = shared[key]
            continue
        if len(nodes) >= _MONOTONIC_MEAN_VALUE_MAX_NODES:
            attempt.decline("node_limit")
        if kind in {"sin", "cos"}:
            trig += 1
            if trig > _MONOTONIC_MEAN_VALUE_MAX_TRIG:
                attempt.decline("trig_limit")
        constant = (0.0, 0.0)
        if kind == "constant":
            try:
                fraction = Fraction(value)
                constant = (
                    _fraction_lower_float(fraction),
                    _fraction_upper_float(fraction),
                )
            except OverflowError:
                attempt.decline("constant_range")
            if not all(math.isfinite(v) for v in constant):
                attempt.decline("constant_range")
        shared[key] = indices[node] = len(nodes)
        if kind == "div":
            divisions.append(len(nodes))
        if kind == "pow":
            powers.append((len(nodes), value))
        if kind in _MEAN_VALUE_UNARY:
            primitives += 1
        if kind in _MEAN_VALUE_NEW_UNARY:
            unaries.append((len(nodes), kind))
        if kind == "tan":
            tangents += 1
        keys.append(key)
        nodes.append(_MonotonicNode(kind, left, right, constant))
    if max(names.values()) < 2:
        attempt.decline("no_dependency")
    if unaries and primitives > _MONOTONIC_MEAN_VALUE_MAX_TRIG:
        attempt.decline("primitive_limit")
    attempt.source = tuple(keys)
    attempt.plan = _MonotonicPlan(tuple(nodes), (indices[residual],))
    attempt.division_nodes = tuple(divisions)
    attempt.unary_nodes = tuple(unaries)
    attempt.power_nodes = tuple(powers)
    if powers:
        attempt.dispatch_limit = (
            _MEAN_VALUE_SIGNED_POWER_MAX_DISPATCHES
            if any(n < 0 or n > 16 for _, n in powers)
            else _MEAN_VALUE_POWER_MAX_DISPATCHES
        ) + 3 * tangents
    elif unaries:
        attempt.dispatch_limit = (
            _MEAN_VALUE_DIV_MAX_DISPATCHES
            if divisions
            else _MEAN_VALUE_SMOOTH_MAX_DISPATCHES
        ) + 3 * tangents
    elif divisions:
        attempt.dispatch_limit = _MEAN_VALUE_DIV_MAX_DISPATCHES
    return attempt.plan


def _mean_value_smooth_domain(
    name: str, argument: _MeanValueInterval, tan_defined: bool | None
) -> bool:
    lo, hi = argument
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        return False
    if name in {"ln", "sqrt"}:
        return lo > 0.0
    if name in {"asin", "acos", "atanh"}:
        return -1.0 < lo <= hi < 1.0
    if name == "acosh":
        return lo > 1.0
    if name == "tan":
        return tan_defined is True
    return name in _MEAN_VALUE_NEW_UNARY


def _mean_value_smooth(
    name: str,
    index: int,
    operand: tuple[_CInterval, ...],
    one: _CInterval,
    attempt: _MeanValueAttempt,
    *,
    derivatives: bool,
) -> tuple[tuple[_CInterval, ...], _MeanValueUnaryPremise | None]:
    argument = operand[0]
    predicate = None
    if name == "tan":
        attempt.charge()
        predicate = _bool_is_true(attempt.ops.tan_defined(argument))
    if not _mean_value_smooth_domain(name, (argument.lo, argument.hi), predicate):
        attempt.decline("smooth_domain")
    value = attempt.unary(name, argument)
    if not derivatives:
        return (value,), None
    positives: list[tuple[str, _MeanValueInterval]] = []

    def positive(label: str, item: _CInterval) -> _CInterval:
        attempt.checked(item)
        if item.lo <= 0.0:
            attempt.decline("smooth_positive")
        positives.append((label, (item.lo, item.hi)))
        return item

    def square(item: _CInterval) -> _CInterval:
        absolute = attempt.unary("absolute", item)
        return attempt.binary("mul", absolute, absolute)

    if name == "exp":
        slope = value
    elif name == "ln":
        slope = attempt.binary("div", one, positive("denominator", argument))
    elif name == "sqrt":
        denominator = positive("denominator", attempt.binary("add", value, value))
        slope = attempt.binary("div", one, denominator)
    elif name in {"sinh", "cosh"}:
        slope = attempt.unary("cosh" if name == "sinh" else "sinh", argument)
    elif name in {"tanh", "tan"}:
        slope = attempt.binary("sub" if name == "tanh" else "add", one, square(value))
    elif name in {"atan", "asinh", "asin", "acos", "atanh"}:
        radicand = attempt.binary(
            "add" if name in {"atan", "asinh"} else "sub", one, square(argument)
        )
        if name in {"asinh", "asin", "acos"}:
            root = attempt.unary("sqrt", positive("radicand", radicand))
            denominator = positive("denominator", root)
        else:
            denominator = positive("denominator", radicand)
        slope = attempt.binary("div", one, denominator)
        if name == "acos":
            slope = attempt.unary("negative", slope)
    elif name == "acosh":
        left = positive("left", attempt.binary("sub", argument, one))
        right = positive("right", attempt.binary("add", argument, one))
        left_root = positive("left_root", attempt.unary("sqrt", left))
        right_root = positive("right_root", attempt.unary("sqrt", right))
        denominator = positive(
            "denominator", attempt.binary("mul", left_root, right_root)
        )
        slope = attempt.binary("div", one, denominator)
    else:
        attempt.decline("operator")
    result = (value,) + tuple(attempt.binary("mul", slope, operand[i]) for i in (1, 2))
    premise = _MeanValueUnaryPremise(
        index,
        name,
        (argument.lo, argument.hi),
        (value.lo, value.hi),
        (slope.lo, slope.hi),
        tuple(positives),
        predicate,
    )
    return result, premise


def _mean_value_magnitude(
    magnitude: _CInterval, exponent: int, one: _CInterval, attempt: _MeanValueAttempt
) -> _CInterval:
    """Nonnegative even powers through32, at most seven charged products."""
    if exponent == 0:
        return one
    result = magnitude
    for bit in bin(exponent)[3:]:
        result = attempt.binary("mul", result, result)
        if bit == "1":
            result = attempt.binary("mul", result, magnitude)
    return result


def _mean_value_power(
    node: _MonotonicNode,
    index: int,
    exponent: int,
    operand: tuple[_CInterval, ...],
    coefficient: _CInterval,
    zero: _CInterval,
    one: _CInterval,
    attempt: _MeanValueAttempt,
    *,
    derivatives: bool,
) -> tuple[tuple[_CInterval, ...], _MeanValuePowerPremise | None]:
    if (
        not -32 <= exponent <= 32
        or coefficient.lo != exponent
        or coefficient.hi != exponent
    ):
        attempt.decline("power_exponent")
    argument = operand[0]
    reciprocal_denominator = None
    if exponent < 0:
        attempt.checked(argument)
        if argument.lo <= 0.0 <= argument.hi:
            attempt.decline("power_denominator")
        positive = -exponent
        denominator = argument
        if positive >= 2:
            magnitude = attempt.unary("absolute", argument)
            if magnitude.lo < 0.0:
                attempt.decline("power_magnitude")
            denominator = _mean_value_magnitude(
                magnitude, positive - positive % 2, one, attempt
            )
            if positive % 2:
                denominator = attempt.binary("mul", argument, denominator)
        if denominator.lo <= 0.0 <= denominator.hi:
            attempt.decline("power_denominator")
        reciprocal_denominator = denominator.lo, denominator.hi
        value = attempt.binary("div", one, denominator)
        if not derivatives:
            return (value,), None
        quotient = attempt.binary("div", value, argument)
        slope = attempt.binary("mul", coefficient, quotient)
        result = (value,) + tuple(
            attempt.binary("mul", slope, operand[axis]) for axis in (1, 2)
        )
    elif exponent == 0:
        value, slope = one, zero
        result = (one, zero, zero) if derivatives else (one,)
    elif exponent == 1:
        value, slope, result = argument, one, operand
    else:
        magnitude = attempt.unary("absolute", argument)
        if magnitude.lo < 0.0:
            attempt.decline("power_magnitude")
        if not derivatives:
            value = _mean_value_magnitude(
                magnitude, exponent - exponent % 2, one, attempt
            )
            if exponent % 2:
                value = attempt.binary("mul", argument, value)
            return (value,), None
        if exponent % 2:
            power = _mean_value_magnitude(magnitude, exponent - 1, one, attempt)
            value = attempt.binary("mul", argument, power)
            slope = attempt.binary("mul", coefficient, power)
        else:
            power = _mean_value_magnitude(magnitude, exponent - 2, one, attempt)
            signed = (
                argument if exponent == 2 else attempt.binary("mul", argument, power)
            )
            square = attempt.binary("mul", magnitude, magnitude)
            value = square if exponent == 2 else attempt.binary("mul", square, power)
            slope = attempt.binary("mul", coefficient, signed)
        result = (value,) + tuple(
            attempt.binary("mul", slope, operand[axis]) for axis in (1, 2)
        )
    premise = (
        _MeanValuePowerPremise(
            index,
            exponent,
            node.left,
            node.right,
            (argument.lo, argument.hi),
            (value.lo, value.hi),
            (slope.lo, slope.hi),
            reciprocal_denominator,
        )
        if derivatives
        else None
    )
    return result, premise


def _mean_value_evaluate(
    plan: _MonotonicPlan,
    x: _CInterval,
    y: _CInterval,
    attempt: _MeanValueAttempt,
    *,
    derivatives: bool,
) -> tuple[tuple[_CInterval, ...], ...]:
    original = attempt.initial_denominators is None
    if original and (
        not derivatives
        or plan is not attempt.plan
        or _mean_value_box(x, y) != _mean_value_box(attempt.x, attempt.y)
    ):
        attempt.decline("original_derivatives")
    denominators: list[_MeanValueDenominator] = []
    unaries: list[_MeanValueUnaryPremise] = []
    powers: list[_MeanValuePowerPremise] = []
    zero, one = attempt.point(0.0), attempt.point(1.0)
    values: list[tuple[_CInterval, ...]] = []
    for index, node in enumerate(plan.nodes):
        kind = node.operator
        if kind in {"x", "y"}:
            result = (
                ((x, one, zero) if kind == "x" else (y, zero, one))
                if derivatives
                else ((x,) if kind == "x" else (y,))
            )
        elif kind == "constant":
            value = attempt.make(*node.constant)
            result = (value, zero, zero) if derivatives else (value,)
        elif kind in {"positive", "negative"}:
            operand = values[node.left]
            result = (
                operand
                if kind == "positive"
                else tuple(attempt.unary("negative", v) for v in operand)
            )
        elif kind in {"add", "sub"}:
            result = tuple(
                attempt.binary(kind, a, b)
                for a, b in zip(values[node.left], values[node.right])
            )
        elif kind == "mul":
            a, b = values[node.left], values[node.right]
            result = (attempt.binary("mul", a[0], b[0]),)
            if derivatives:
                result += tuple(
                    attempt.binary(
                        "add",
                        attempt.binary("mul", a[i], b[0]),
                        attempt.binary("mul", a[0], b[i]),
                    )
                    for i in (1, 2)
                )
        elif kind == "div":
            a, b = values[node.left], values[node.right]
            if b[0].lo <= 0.0 <= b[0].hi:
                attempt.decline("denominator")
            result = (attempt.binary("div", a[0], b[0]),)
            if derivatives:
                square = attempt.binary("mul", b[0], b[0])
                if square.lo <= 0.0:
                    attempt.decline("denominator_square")
                if original:
                    denominators.append(
                        (index, (b[0].lo, b[0].hi), (square.lo, square.hi))
                    )
                result += tuple(
                    attempt.binary(
                        "div",
                        attempt.binary(
                            "sub",
                            attempt.binary("mul", a[i], b[0]),
                            attempt.binary("mul", a[0], b[i]),
                        ),
                        square,
                    )
                    for i in (1, 2)
                )
        elif kind in {"sin", "cos"}:
            operand = values[node.left]
            result = (attempt.unary(kind, operand[0]),)
            if derivatives:
                slope = (
                    attempt.unary("cos", operand[0])
                    if kind == "sin"
                    else attempt.unary("negative", attempt.unary("sin", operand[0]))
                )
                result += tuple(
                    attempt.binary("mul", slope, operand[i]) for i in (1, 2)
                )
        elif kind == "pow":
            coefficient = values[node.right][0]
            result, premise = _mean_value_power(
                node,
                index,
                int(coefficient.lo),
                values[node.left],
                coefficient,
                zero,
                one,
                attempt,
                derivatives=derivatives,
            )
            if original:
                assert premise is not None
                powers.append(premise)
        elif kind in _MEAN_VALUE_NEW_UNARY:
            result, premise = _mean_value_smooth(
                kind, index, values[node.left], one, attempt, derivatives=derivatives
            )
            if original:
                assert premise is not None
                unaries.append(premise)
        else:
            attempt.decline("operator")
        values.append(result)
    if original:
        attempt.initial_denominators = tuple(denominators)
        attempt.initial_unaries = tuple(unaries)
        attempt.initial_powers = tuple(powers)
    return tuple(values[index] for index in plan.outputs)


def _mean_value_denominators_valid(
    attempt: _MeanValueAttempt,
    denominators: tuple[_MeanValueDenominator, ...] | None,
) -> bool:
    if denominators is None or attempt.plan is None:
        return False
    expected = tuple(
        index for index, node in enumerate(attempt.plan.nodes) if node.operator == "div"
    )
    return (
        expected == attempt.division_nodes
        and tuple(item[0] for item in denominators) == expected
        and attempt.dispatch_limit == _mean_value_expected_cap(attempt.plan)
        and all(
            all(math.isfinite(v) for v in (*d, *square))
            and d[0] <= d[1]
            and (d[0] > 0.0 or d[1] < 0.0)
            and 0.0 < square[0] <= square[1]
            for _, d, square in denominators
        )
    )


def _mean_value_expected_cap(plan: _MonotonicPlan) -> int:
    division = any(node.operator == "div" for node in plan.nodes)
    unaries = [
        node.operator for node in plan.nodes if node.operator in _MEAN_VALUE_NEW_UNARY
    ]
    if any(node.operator == "pow" for node in plan.nodes):
        extended = any(
            (n := _mean_value_plan_exponent(plan, node.right)) is None
            or n < 0
            or n > 16
            for node in plan.nodes
            if node.operator == "pow"
        )
        return (
            _MEAN_VALUE_SIGNED_POWER_MAX_DISPATCHES
            if extended
            else _MEAN_VALUE_POWER_MAX_DISPATCHES
        ) + 3 * unaries.count("tan")
    if unaries:
        return (
            _MEAN_VALUE_DIV_MAX_DISPATCHES
            if division
            else _MEAN_VALUE_SMOOTH_MAX_DISPATCHES
        ) + 3 * unaries.count("tan")
    return _MEAN_VALUE_DIV_MAX_DISPATCHES if division else _MEAN_VALUE_MAX_DISPATCHES


def _mean_value_unaries_valid(
    attempt: _MeanValueAttempt, unaries: tuple[_MeanValueUnaryPremise, ...] | None
) -> bool:
    if unaries is None or attempt.plan is None:
        return False
    expected = tuple(
        (index, node.operator)
        for index, node in enumerate(attempt.plan.nodes)
        if node.operator in _MEAN_VALUE_NEW_UNARY
    )
    if (
        expected != attempt.unary_nodes
        or tuple((p.node, p.name) for p in unaries) != expected
    ):
        return False
    if (
        expected
        and sum(node.operator in _MEAN_VALUE_UNARY for node in attempt.plan.nodes) > 8
    ):
        return False
    return all(
        _mean_value_smooth_domain(p.name, p.argument, p.tan_defined)
        and (p.tan_defined is None if p.name != "tan" else p.tan_defined is True)
        and all(math.isfinite(v) for v in (*p.value, *p.slope))
        and p.value[0] <= p.value[1]
        and p.slope[0] <= p.slope[1]
        and tuple(label for label, _ in p.positive)
        == _MEAN_VALUE_POSITIVE_PREMISES.get(p.name, ())
        and all(
            math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi
            for _, (lo, hi) in p.positive
        )
        for p in unaries
    )


def _mean_value_powers_valid(
    attempt: _MeanValueAttempt, powers: tuple[_MeanValuePowerPremise, ...] | None
) -> bool:
    if powers is None or attempt.plan is None:
        return False
    expected: list[tuple[int, int]] = []
    for index, node in enumerate(attempt.plan.nodes):
        if node.operator != "pow":
            continue
        if not (0 <= node.left < index and 0 <= node.right < index):
            return False
        exponent = _mean_value_plan_exponent(attempt.plan, node.right)
        if (
            exponent is None
            or index >= len(attempt.source)
            or attempt.source[index] != ("pow", node.left, node.right, exponent)
        ):
            return False
        child_index = node.right
        child = attempt.plan.nodes[child_index]
        if child.operator in {"positive", "negative"}:
            if (
                child_index >= len(attempt.source)
                or child.right != 0
                or child.constant != (0.0, 0.0)
                or attempt.source[child_index] != (child.operator, child.left, 0, 0)
            ):
                return False
            child_index = child.left
            child = attempt.plan.nodes[child_index]
        if (
            child_index >= len(attempt.source)
            or child.left != 0
            or child.right != 0
            or attempt.source[child_index] != ("constant", 0, 0, int(child.constant[0]))
        ):
            return False
        expected.append((index, exponent))
    if tuple(expected) != attempt.power_nodes or tuple(
        (p.node, p.exponent) for p in powers
    ) != tuple(expected):
        return False
    return all(
        (p.base_node, p.exponent_node)
        == (attempt.plan.nodes[p.node].left, attempt.plan.nodes[p.node].right)
        and all(math.isfinite(v) for v in (*p.argument, *p.value, *p.slope))
        and all(lo <= hi for lo, hi in (p.argument, p.value, p.slope))
        and (p.exponent != 0 or (p.value == (1.0, 1.0) and p.slope == (0.0, 0.0)))
        and (p.exponent != 1 or (p.value == p.argument and p.slope == (1.0, 1.0)))
        and (p.exponent % 2 != 0 or p.value[0] >= 0.0)
        and (
            p.exponent % 2 == 0
            or (p.slope[0] >= 0.0 if p.exponent > 0 else p.slope[1] <= 0.0)
        )
        and (
            p.reciprocal_denominator is None
            if p.exponent >= 0
            else p.reciprocal_denominator is not None
            and all(math.isfinite(v) for v in p.reciprocal_denominator)
            and p.reciprocal_denominator[0] <= p.reciprocal_denominator[1]
            and not p.reciprocal_denominator[0] <= 0.0 <= p.reciprocal_denominator[1]
            and not p.argument[0] <= 0.0 <= p.argument[1]
        )
        for p in powers
    )


def _mean_value_truth(
    lower: float, upper: float, operator: str
) -> _CBoolInterval | None:
    if operator in {"=", "=="}:
        return _BOOL_FALSE if upper < 0 or lower > 0 else None
    if operator == ">=":
        return _BOOL_TRUE if lower >= 0 else _BOOL_FALSE if upper < 0 else None
    if operator == "<=":
        return _BOOL_TRUE if upper <= 0 else _BOOL_FALSE if lower > 0 else None
    return None


def _mean_value_enclosure(
    attempt: _MeanValueAttempt, operator: str
) -> _MeanValueEnclosure:
    attempt.active()
    if attempt.plan is None:
        attempt.decline("plan")
    plan, x, y, ops = attempt.plan, attempt.x, attempt.y, attempt.ops
    if (
        not _mean_value_finite(x)
        or not _mean_value_finite(y)
        or not _mean_value_domain(attempt.domain)
        or ops._eval_set_scope is not None
    ):
        attempt.decline("domain")
    initial = _monotonic_evaluate(plan, x, y, ops, budget=attempt)
    if initial is None:
        attempt.decline("initial")
    if not _mean_value_denominators_valid(attempt, attempt.initial_denominators):
        attempt.decline("denominator_identity")
    assert attempt.initial_denominators is not None
    if not _mean_value_unaries_valid(attempt, attempt.initial_unaries):
        attempt.decline("unary_identity")
    assert attempt.initial_unaries is not None
    if not _mean_value_powers_valid(attempt, attempt.initial_powers):
        attempt.decline("power_identity")
    assert attempt.initial_powers is not None
    natural = initial[0][0].lo, initial[0][0].hi
    lower, upper = natural
    derivatives = tuple((v.lo, v.hi) for v in initial[0][1:])
    assert len(derivatives) == 2
    stage = "natural"
    if _mean_value_truth(lower, upper, operator) is None:
        lower = _monotonic_extremum_bound(
            plan, x, y, ops, initial, index=0, upper=False, budget=attempt
        )
        stage = "faces"
    if _mean_value_truth(lower, upper, operator) is None:
        upper = _monotonic_extremum_bound(
            plan, x, y, ops, initial, index=0, upper=True, budget=attempt
        )
    sample = None
    sampled_value = None
    displacements = None
    projection_bounds = None
    if _mean_value_truth(lower, upper, operator) is None:
        jx = min(x.hi, max(x.lo, x.lo / 2.0 + x.hi / 2.0))
        jy = min(y.hi, max(y.lo, y.lo / 2.0 + y.hi / 2.0))
        sample = jx, jy
        sx, sy = attempt.point(jx), attempt.point(jy)
        sampled = _monotonic_evaluate(
            plan, sx, sy, ops, derivatives=False, budget=attempt
        )
        if sampled is None:
            attempt.decline("sample")
        sampled_value = sampled[0][0].lo, sampled[0][0].hi
        dx, dy = attempt.binary("sub", x, sx), attempt.binary("sub", y, sy)
        displacements = ((dx.lo, dx.hi), (dy.lo, dy.hi))
        tx = attempt.binary("mul", dx, initial[0][1])
        ty = attempt.binary("mul", dy, initial[0][2])
        projection = attempt.binary("add", attempt.binary("add", sampled[0][0], tx), ty)
        projection_bounds = projection.lo, projection.hi
        lower, upper = max(lower, projection.lo), min(upper, projection.hi)
        stage = "mean-value"
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        attempt.decline("intersection")
    result = _MeanValueEnclosure(
        attempt.token,
        ops,
        attempt.roots,
        attempt.source,
        plan,
        _mean_value_box(x, y),
        attempt.domain,
        natural,
        (derivatives[0], derivatives[1]),
        sample,
        sampled_value,
        displacements,
        projection_bounds,
        lower,
        upper,
        stage,
        attempt.initial_denominators,
        attempt.initial_unaries,
        attempt.initial_powers,
    )
    attempt.completed = result
    return result


def _mean_value_compare(
    attempt: _MeanValueAttempt,
    record: _MeanValueEnclosure,
    left: ast.AST,
    right: ast.AST,
    operator: str,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    domain: tuple[_EvalSet, _EvalSet],
) -> _CBoolInterval | None:
    if (
        attempt.failure is not None
        or record is not attempt.completed
        or record.token is not attempt.token
        or record.ops is not ops
        or ops is not attempt.ops
        or record.roots[0] is not left
        or record.roots[1] is not right
        or record.roots != attempt.roots
        or record.plan is not attempt.plan
        or record.source != attempt.source
        or record.powers != attempt.initial_powers
        or not _mean_value_powers_valid(attempt, record.powers)
        or record.unaries != attempt.initial_unaries
        or not _mean_value_unaries_valid(attempt, record.unaries)
        or record.denominators != attempt.initial_denominators
        or not _mean_value_denominators_valid(attempt, record.denominators)
        or record.box != _mean_value_box(x, y)
        or record.box != _mean_value_box(attempt.x, attempt.y)
        or any(a is not b for a, b in zip(record.domain, domain))
        or any(a is not b for a, b in zip(record.domain, attempt.domain))
        or not _mean_value_domain(domain)
        or ops._eval_set_scope is not None
        or not math.isfinite(record.lower)
        or not math.isfinite(record.upper)
        or record.lower > record.upper
    ):
        attempt.decline("identity")
    return _mean_value_truth(record.lower, record.upper, operator)


def _two_sided_mean_value_relation(
    left: ast.AST,
    right: ast.AST,
    operator: str,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    left_value: _EvalSet,
    right_value: _EvalSet,
) -> _CBoolInterval | None:
    domain = left_value, right_value
    if (
        operator not in {"=", "==", "<=", ">="}
        or ops._eval_set_scope is not None
        or not _mean_value_domain(domain)
        or not _mean_value_finite(x)
        or not _mean_value_finite(y)
    ):
        return None
    key = left, right
    if (
        key in ops._mean_value_broad_attempted
        or len(ops._mean_value_broad_attempted) >= _RELATION_ABSENCE_CACHE_MAX_ENTRIES
    ):
        return None
    ops.cooperate()
    ops._mean_value_broad_attempted.add(key)
    attempt = _MeanValueAttempt(key, x, y, ops, domain)
    try:
        _mean_value_plan(attempt)
        record = _mean_value_enclosure(attempt, operator)
        return _mean_value_compare(
            attempt, record, left, right, operator, x, y, ops, domain
        )
    except _MeanValueDecline:
        return None
