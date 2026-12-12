# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Tupper 4.3 guarded explicit pieces; common witnesses, never mask intersection."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from fractions import Fraction
import math
from typing import Literal

from relgraph_render._engine.evaluation.context import _EvalSet, _IntervalOps
from relgraph_render._engine.evaluation.comparisons import _compare_intervals
from relgraph_render._engine.evaluation.functions.core import _eval_expr, _eval_expr_set
from relgraph_render._engine.formulas.model import (
    _Formula,
    _Relation,
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
)
from relgraph_render._engine.intervals.core import (
    _bool_and,
    _bool_is_false,
    _bool_is_true,
)
from relgraph_render._engine.intervals.kernel import _CBoolInterval, _CInterval
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.intervals.registry import _ELEMENTARY_UNARY_FUNCTIONS
from relgraph_render._engine.proofs.geometry import _midpoint
from relgraph_render._engine.rendering.explicit_columns import (
    _explicit_column_expression,
)
from relgraph_render._engine.rendering.explicit_rows import _explicit_row_expression

_MAX_NODES = 128
_MAX_RELATIONS = 16
_MAX_BITS = 4096


@dataclass(frozen=True)
class _GuardedExplicitPlan:
    input_axis: Literal["x", "y"]
    expression: ast.AST
    guards: tuple[_Relation, ...]
    reversed_anchor: bool = False


@dataclass(frozen=True)
class _GuardedSlice:
    input: _CInterval
    output: _CInterval


@dataclass(frozen=True)
class _GuardedExplicit:
    ranges: tuple[_CInterval, ...]
    slices: tuple[_GuardedSlice, ...]
    connecting_input: _CInterval
    continuous_gap: _CInterval | None


def _guarded_explicit_resources(relations: tuple[_Relation, ...]) -> bool:
    """Bound optional explicit work before dependency analysis/conversion."""
    if not 1 <= len(relations) <= _MAX_RELATIONS:
        return False
    pending: list[ast.AST] = []
    count = 0
    for relation in relations:
        for node in (relation.left, relation.right):
            count += 1
            if count > _MAX_NODES:
                return False
            pending.append(node)
    while pending:
        for child in ast.iter_child_nodes(pending.pop()):
            count += 1
            if count > _MAX_NODES:
                return False
            pending.append(child)

    def size(node: ast.AST) -> int | None:
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) is int:
                bits = max(1, value.bit_length())
            elif type(value) is float and math.isfinite(value):
                n, d = value.as_integer_ratio()
                bits = max(1, n.bit_length(), d.bit_length())
            else:
                return None
            n = getattr(node, _EXACT_DECIMAL_NUMERATOR_ATTR, None)
            d = getattr(node, _EXACT_DECIMAL_DENOMINATOR_ATTR, None)
            if n is not None or d is not None:
                if type(n) is not int or type(d) is not int or d <= 0:
                    return None
                bits = max(bits, n.bit_length(), d.bit_length())
            return bits if bits <= _MAX_BITS else None
        if isinstance(node, ast.Name):
            return (
                1 if node.id in {"x", "y"} else 1075 if node.id in {"pi", "e"} else None
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return size(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            left, right = size(node.left), size(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.Pow):
                if (
                    not isinstance(node.right, ast.Constant)
                    or type(node.right.value) is not int
                    or not 0 <= node.right.value <= 8
                ):
                    return None
                n = getattr(node.right, _EXACT_DECIMAL_NUMERATOR_ATTR, node.right.value)
                d = getattr(node.right, _EXACT_DECIMAL_DENOMINATOR_ATTR, 1)
                if Fraction(n, d) != node.right.value:
                    return None
                bits = max(1, left * node.right.value)
            else:
                bits = left + right + 1
            return bits if bits <= _MAX_BITS else None
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
            and len(node.args) == 1
            and node.func.id
            in {
                "abs",
                "atan",
                "cbrt",
                "ceil",
                "cos",
                "floor",
                "log2",
                "sin",
                "sqrt",
                "tan",
                *_ELEMENTARY_UNARY_FUNCTIONS,
            }
        ):
            return 1075 if size(node.args[0]) is not None else None
        return None

    return not any(
        size(node) is None for rel in relations for node in (rel.left, rel.right)
    )


def _guarded_explicit_plan(
    formula: _Formula, ops: _IntervalOps, *, allow_reversed: bool = False
) -> _GuardedExplicitPlan | None:
    if len(formula.alternatives) != 1:
        return None
    relations = formula.alternatives[0]
    if not 2 <= len(relations) <= _MAX_RELATIONS:
        return None
    if not _guarded_explicit_resources(relations):
        return None
    plans = []
    reversed_plans = []
    for relation in relations:
        isolated = replace(formula, alternatives=((relation,),))
        expression = _explicit_column_expression(isolated, ops)
        axis: Literal["x", "y"] = "x"
        if expression is None:
            expression = _explicit_row_expression(isolated, ops)
            axis = "y"
        if expression is None:
            continue
        reversed_anchor = expression is relation.left
        if reversed_anchor and not allow_reversed:
            continue
        candidates = reversed_plans if reversed_anchor else plans
        candidates.append(
            _GuardedExplicitPlan(
                axis,
                expression,
                tuple(r for r in relations if r is not relation),
                reversed_anchor=reversed_anchor,
            )
        )
    # Preserve the established anchor even if a guard is also a reversed
    # equality. Never use a reversed choice to break a forward tie.
    candidates = plans or reversed_plans
    return candidates[0] if len(candidates) == 1 else None


def _guarded_explicit_enclosures(
    plan: _GuardedExplicitPlan,
    outer_input: _CInterval,
    inward_input: _CInterval,
    ops: _IntervalOps,
) -> _GuardedExplicit:
    def evaluate(domain: _CInterval) -> _EvalSet:
        return (
            _eval_expr_set(plan.expression, domain, ops.point(0.0), ops)
            if plan.input_axis == "x"
            else _eval_expr_set(plan.expression, ops.point(0.0), domain, ops)
        )

    outer = evaluate(outer_input)
    ranges = tuple(b.interval for b in outer.branches if not ops.is_empty(b.interval))
    slices: list[_GuardedSlice] = []

    def retain(result: _EvalSet, domain: _CInterval) -> _CInterval | None:
        if (
            not ops.is_empty(domain)
            and _bool_is_true(result.defined)
            and result.branches
            and all(
                _bool_is_true(b.defined) and not ops.is_empty(b.interval)
                for b in result.branches
            )
        ):
            hull = ops.make(
                min(b.interval.lo for b in result.branches),
                max(b.interval.hi for b in result.branches),
            )
            slices.append(_GuardedSlice(domain, hull))
            return hull
        return None

    gap = None
    if not ops.is_empty(inward_input):
        retain(outer, inward_input)
        points = []
        for point in dict.fromkeys(
            (inward_input.lo, _midpoint(inward_input), inward_input.hi)
        ):
            domain = ops.point(point)
            hull = retain(evaluate(domain), domain)
            if hull is not None:
                points.append(hull)
        connected = outer
        if not (outer.continuous and _bool_is_true(outer.defined)) and (
            outer_input.lo != inward_input.lo or outer_input.hi != inward_input.hi
        ):
            connected = evaluate(inward_input)
        if (
            connected.continuous
            and _bool_is_true(connected.defined)
            and len(points) >= 2
        ):
            lo, hi = min(p.hi for p in points), max(p.lo for p in points)
            if math.isfinite(lo) and math.isfinite(hi) and lo <= hi:
                gap = ops.make(lo, hi)
    return _GuardedExplicit(ranges, tuple(slices), inward_input, gap)


def _guard_truth(
    relation: _Relation, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _CBoolInterval:
    # The scalar cover is sufficient for uniform truth; optional specialized
    # relation/set searches are deliberately absent from this fixed envelope.
    left = _eval_expr(relation.left, x, y, ops)
    right = _eval_expr(relation.right, x, y, ops)
    return _bool_and(
        left.defined,
        right.defined,
        _compare_intervals(left.interval, right.interval, relation.operator, ops),
    )


def _guarded_explicit_state(
    plan: _GuardedExplicitPlan,
    certificate: _GuardedExplicit,
    x: _CInterval,
    y: _CInterval,
    witness_x: _CInterval,
    witness_y: _CInterval,
    ops: _IntervalOps,
) -> Ternary:
    output, inward_output = (y, witness_y) if plan.input_axis == "x" else (x, witness_x)
    if all(v.hi < output.lo or v.lo > output.hi for v in certificate.ranges):
        return Ternary.ABSENT
    # Only a FULL outward-pixel guard result can add an absence certificate.
    if any(_bool_is_false(_guard_truth(g, x, y, ops)) for g in plan.guards):
        return Ternary.ABSENT
    if ops.is_empty(witness_x) or ops.is_empty(witness_y):
        return Ternary.UNDECIDED

    def all_guards(domain: _CInterval, band: _CInterval) -> bool:
        gx, gy = (domain, band) if plan.input_axis == "x" else (band, domain)
        return all(_bool_is_true(_guard_truth(g, gx, gy, ops)) for g in plan.guards)

    for pair in certificate.slices:
        if (
            inward_output.lo <= pair.output.lo
            and pair.output.hi <= inward_output.hi
            and all_guards(pair.input, pair.output)
        ):
            return Ternary.PRESENT
    gap = certificate.continuous_gap
    if gap is not None:
        lo, hi = max(gap.lo, inward_output.lo), min(gap.hi, inward_output.hi)
        if lo <= hi and all_guards(certificate.connecting_input, ops.make(lo, hi)):
            return Ternary.PRESENT
    return Ternary.UNDECIDED
