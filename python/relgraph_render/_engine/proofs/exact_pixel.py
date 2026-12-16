# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded absence-only polynomial ranges on an original rational pixel."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from fractions import Fraction

from ..evaluation.context import _IntervalOps
from ..formulas.model import (
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _Formula,
    _Relation,
)
from ..intervals.linear_constraints import (
    _LinearConstraintBudget,
    _LinearConstraintLimit,
    _constraint_add,
    _constraint_check,
    _constraint_cmp,
    _constraint_div,
    _constraint_mul,
    _constraint_sub,
)

_Polynomial = dict[tuple[int, int], Fraction]
_Range = tuple[Fraction, Fraction]
_ZERO = Fraction(0)
_ONE = Fraction(1)


class _Decline(Exception):
    """Optional syntax/range admission failed; existing proofs remain available."""


@dataclass(frozen=True)
class _Source:
    node: ast.AST
    kind: str
    scalar: Fraction | None = None
    raw: tuple[object, ...] = ()
    children: tuple[_Source, ...] = ()


def _source(node: ast.AST) -> _Source:
    """Fresh bounded snapshot; final authentication uses no callback or cache."""
    count = 0

    def visit(current: ast.AST, depth: int) -> _Source:
        nonlocal count
        count += 1
        if count > 128 or depth > 32:
            raise _Decline
        if isinstance(current, ast.Constant):
            value = current.value
            if type(value) not in (int, float):
                raise _Decline
            if isinstance(value, int) and value.bit_length() > 4096:
                raise _Decline
            if isinstance(value, float) and not math.isfinite(value):
                raise _Decline
            numerator = getattr(current, _EXACT_DECIMAL_NUMERATOR_ATTR, None)
            denominator = getattr(current, _EXACT_DECIMAL_DENOMINATOR_ATTR, None)
            if numerator is not None or denominator is not None:
                if (
                    type(numerator) is not int
                    or type(denominator) is not int
                    or denominator <= 0
                    or max(numerator.bit_length(), denominator.bit_length()) > 4096
                ):
                    raise _Decline
                scalar = Fraction(numerator, denominator)
            else:
                assert isinstance(value, (int, float))
                scalar = Fraction(value)
            return _Source(current, "constant", scalar, (value, numerator, denominator))
        if isinstance(current, ast.Name) and current.id in {"x", "y"}:
            return _Source(current, current.id)
        if isinstance(current, ast.UnaryOp) and isinstance(
            current.op, (ast.UAdd, ast.USub)
        ):
            return _Source(
                current,
                "positive" if isinstance(current.op, ast.UAdd) else "negative",
                children=(visit(current.operand, depth + 1),),
            )
        if isinstance(current, ast.BinOp) and isinstance(
            current.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            kinds: dict[type[ast.operator], str] = {
                ast.Add: "add",
                ast.Sub: "sub",
                ast.Mult: "mul",
                ast.Div: "div",
                ast.Pow: "pow",
            }
            kind = kinds.get(type(current.op))
            if kind is None:
                raise _Decline
            return _Source(
                current,
                kind,
                children=(
                    visit(current.left, depth + 1),
                    visit(current.right, depth + 1),
                ),
            )
        raise _Decline

    return visit(node, 0)


def _combine(
    left: _Polynomial,
    right: _Polynomial,
    budget: _LinearConstraintBudget,
    *,
    subtract: bool = False,
) -> _Polynomial:
    result = dict(left)
    operation = _constraint_sub if subtract else _constraint_add
    for powers, value in right.items():
        result[powers] = operation(result.get(powers, _ZERO), value, budget)
    return {powers: value for powers, value in result.items() if value}


def _product(
    left: _Polynomial,
    right: _Polynomial,
    budget: _LinearConstraintBudget,
    limit: int = 2,
) -> _Polynomial:
    result: _Polynomial = {}
    for (lx, ly), lv in left.items():
        for (rx, ry), rv in right.items():
            powers = lx + rx, ly + ry
            if sum(powers) > limit:
                raise _Decline
            value = _constraint_mul(lv, rv, budget)
            result[powers] = _constraint_add(result.get(powers, _ZERO), value, budget)
    return {powers: value for powers, value in result.items() if value}


def _polynomial(
    source: _Source, budget: _LinearConstraintBudget, limit: int = 2
) -> _Polynomial:
    budget.charge("operations")
    if source.kind == "constant":
        assert source.scalar is not None
        scalar = _constraint_check(source.scalar, budget)
        return {(0, 0): scalar} if scalar else {}
    if source.kind in {"x", "y"}:
        return {(1, 0) if source.kind == "x" else (0, 1): _ONE}
    left = _polynomial(source.children[0], budget, limit)
    if source.kind == "positive":
        return left
    if source.kind == "negative":
        return {
            powers: _constraint_sub(_ZERO, value, budget)
            for powers, value in left.items()
        }
    # Validate both original operands before zero multiplication or power zero.
    right = _polynomial(source.children[1], budget, limit)
    if source.kind in {"add", "sub"}:
        return _combine(left, right, budget, subtract=source.kind == "sub")
    if source.kind == "mul":
        return _product(left, right, budget, limit)
    if source.kind == "div":
        if set(right) != {(0, 0)} or not right[(0, 0)]:
            raise _Decline
        return {
            powers: _constraint_div(value, right[(0, 0)], budget)
            for powers, value in left.items()
        }
    exponent_source = source.children[1]
    if (
        exponent_source.kind != "constant"
        or type(exponent_source.raw[0]) is not int
        or not 0 <= exponent_source.raw[0] <= limit
        or exponent_source.scalar != exponent_source.raw[0]
    ):
        raise _Decline
    if exponent_source.scalar == 0:
        return {(0, 0): _ONE}
    result = left
    for _ in range(1, exponent_source.raw[0]):
        result = _product(result, left, budget, limit)
    return result


def _hull(values: tuple[Fraction, ...], budget: _LinearConstraintBudget) -> _Range:
    lo = hi = values[0]
    for value in values[1:]:
        if _constraint_cmp(value, lo, budget) < 0:
            lo = value
        if _constraint_cmp(value, hi, budget) > 0:
            hi = value
    return lo, hi


def _range_product(
    left: _Range, right: _Range, budget: _LinearConstraintBudget
) -> _Range:
    return _hull(
        tuple(_constraint_mul(a, b, budget) for a in left for b in right), budget
    )


def _axis_powers(
    lo: Fraction, hi: Fraction, budget: _LinearConstraintBudget
) -> tuple[_Range, ...]:
    squares = _hull(
        (_constraint_mul(lo, lo, budget), _constraint_mul(hi, hi, budget)), budget
    )
    if lo <= 0 <= hi:
        squares = _ZERO, squares[1]
    return (_ONE, _ONE), (lo, hi), squares


def _range(
    polynomial: _Polynomial,
    bounds: tuple[Fraction, Fraction, Fraction, Fraction],
    budget: _LinearConstraintBudget,
) -> _Range:
    x = _axis_powers(bounds[0], bounds[1], budget)
    y = _axis_powers(bounds[2], bounds[3], budget)
    low = high = _ZERO
    for (xp, yp), coefficient in polynomial.items():
        term = _range_product(x[xp], y[yp], budget)
        term = _range_product(term, (coefficient, coefficient), budget)
        low = _constraint_add(low, term[0], budget)
        high = _constraint_add(high, term[1], budget)
    return low, high


def _false(operator: str, value: _Range) -> bool:
    low, high = value
    if operator in {"=", "=="}:
        return low > 0 or high < 0
    if operator == "<":
        return low >= 0
    if operator == "<=":
        return low > 0
    if operator == ">":
        return high <= 0
    if operator == ">=":
        return high < 0
    return operator == "!=" and low == high == 0


def _sides(relation: _Relation) -> tuple[_Source, _Source]:
    """Snapshot polynomial sides or one direct sine/tangent zero comparison."""
    left, right = relation.left, relation.right
    if relation.operator in ("=", "=="):
        for call, other in ((left, right), (right, left)):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id in {"sin", "tan"}
                and len(call.args) == 1
                and not call.keywords
            ):
                zero = _source(other)
                if zero.scalar != 0:
                    raise _Decline
                phase = _source(call.args[0])
                trig = _Source(call, call.func.id, raw=(call.func,), children=(phase,))
                return (trig, zero) if call is left else (zero, trig)
    return _source(left), _source(right)


def _periodic_zero_absent(
    phase: _Source,
    bounds: tuple[Fraction, Fraction, Fraction, Fraction],
    budget: _LinearConstraintBudget,
    ops: _IntervalOps,
) -> bool:
    # Paper §6. Horner evaluation on the original closed interval can
    # separate a zero that touches only the expanded binary64 cover.
    polynomial = _polynomial(phase, budget, limit=8)
    if not polynomial:
        return False
    if all(yp == 0 for _, yp in polynomial):
        domain = bounds[0], bounds[1]
        coefficients = {xp: c for (xp, _), c in polynomial.items()}
    elif all(xp == 0 for xp, _ in polynomial):
        domain = bounds[2], bounds[3]
        coefficients = {yp: c for (_, yp), c in polynomial.items()}
    else:
        return False

    degree = max(coefficients)
    low = high = coefficients[degree]
    for power in reversed(range(degree)):
        low, high = _range_product((low, high), domain, budget)
        offset = coefficients.get(power, _ZERO)
        low = _constraint_add(low, offset, budget)
        high = _constraint_add(high, offset, budget)

    # Thesis §3.2.15. Neither function has a zero strictly between
    # adjacent multiples of pi. Tangent need not be continuous there.
    if low <= 0 <= high:
        return False
    limit = Fraction(ops.pi_multiple(1, 1).lo)
    return _constraint_cmp(high if low > 0 else -low, limit, budget) < 0


def _exact_pixel_candidate(formula: _Formula) -> bool:
    """Cheap syntax routing only; no cached source can authorize a proof."""
    alternatives = formula.alternatives
    if len(alternatives) > 16 or sum(map(len, alternatives)) > 16:
        return False
    for alternative in alternatives:
        for relation in alternative:
            try:
                _sides(relation)
            except _Decline:
                continue
            break
        else:
            return False
    return bool(alternatives)


def _exact_pixel_absent(
    formula: _Formula,
    bounds: tuple[Fraction, Fraction, Fraction, Fraction],
    ops: _IntervalOps,
) -> bool:
    """Refute every original alternative over this exact closed rectangle."""
    alternatives = formula.alternatives
    if (
        type(alternatives) is not tuple
        or not alternatives
        or len(alternatives) > 16
        or any(type(alternative) is not tuple for alternative in alternatives)
        or sum(map(len, alternatives)) > 16
        or any(not alternative for alternative in alternatives)
        or type(bounds) is not tuple
        or len(bounds) != 4
        or any(type(value) is not Fraction for value in bounds)
    ):
        return False
    budget = _LinearConstraintBudget(control=ops.cooperate)
    selected: list[tuple[_Relation, str, _Source, _Source]] = []
    try:
        for value in bounds:
            _constraint_check(value, budget)
        if (
            _constraint_cmp(bounds[0], bounds[1], budget) > 0
            or _constraint_cmp(bounds[2], bounds[3], budget) > 0
        ):
            return False
        for alternative in alternatives:
            for relation in alternative:
                operator = relation.operator
                try:
                    left, right = _sides(relation)
                    if left.kind in {"sin", "tan"} or right.kind in {"sin", "tan"}:
                        trig = right if left.kind == "constant" else left
                        excluded = _periodic_zero_absent(
                            trig.children[0], bounds, budget, ops
                        )
                    else:
                        polynomial = _combine(
                            _polynomial(left, budget),
                            _polynomial(right, budget),
                            budget,
                            subtract=True,
                        )
                        excluded = _false(operator, _range(polynomial, bounds, budget))
                except _Decline:
                    continue
                if excluded:
                    selected.append((relation, operator, left, right))
                    break
            else:
                return False
        # No callbacks follow authentication: earlier sources can have changed
        # during any later arithmetic/cooperative step. No retained proof exists.
        return formula.alternatives is alternatives and all(
            relation.operator == operator
            and _sides(relation) == (left, right)
            for relation, operator, left, right in selected
        )
    except _Decline, _LinearConstraintLimit:
        return False
