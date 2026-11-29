# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded outward synthetic division over the original coordinate box.

For each fixed coefficient assignment, P = D*Q + r. Directed interval
recurrence encloses its correlated coefficients; it does not assert Q*D is an
interval identity. This optional range proof never uses an inner witness chart.
"""

from __future__ import annotations

from relgraph_eval.rational_refinement import (
    _MAX_OPERATIONS as _MAX_OPERATIONS,
    _MAX_DEGREE as _MAX_DEGREE,
    _Decline as _Decline,
    _OperationBudget as _OperationBudget,
    _Polynomial as _Polynomial,
    _LinearRationalPlan as _LinearRationalPlan,
    _finite as _finite,
    _binary as _binary,
    _point as _point,
    _normalized as _normalized,
    _combine as _combine,
    _refine_linear_rational_interval as _refine_linear_rational_interval,
)


import ast
from fractions import Fraction
import math

from .context import _IntervalOps, _SOURCE_PREPARATION_MAX_ENTRIES
from .literals import _constant_literal_interval
from ..formulas.model import (
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
    _constant_integer,
    _exact_named_constant_binary64_interval,
)
from ..intervals.kernel import _CInterval

_MAX_NODES = 128
_MAX_BITS = 4096


def _polynomial(
    node: ast.AST, ops: _IntervalOps, budget: _OperationBudget
) -> _Polynomial:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        # Check authored exact integers before Fraction/conversion work. Ordinary
        # operands already evaluated; these limits bound only the optional proof.
        for attribute in (
            _EXACT_DECIMAL_NUMERATOR_ATTR,
            _EXACT_DECIMAL_DENOMINATOR_ATTR,
        ):
            value = getattr(node, attribute, None)
            if isinstance(value, int) and value.bit_length() > _MAX_BITS:
                raise _Decline
        value = node.value
        if isinstance(value, int):
            if value.bit_length() > _MAX_BITS:
                raise _Decline
        elif not isinstance(value, float) or not math.isfinite(value):
            raise _Decline
        exact = Fraction(value)
        if (
            max(exact.numerator.bit_length(), exact.denominator.bit_length())
            > _MAX_BITS
        ):
            raise _Decline
        budget.use()
        interval, _ = _constant_literal_interval(node, ops)
        if not _finite(interval):
            raise _Decline
        return _Polynomial(None, (interval,))
    if isinstance(node, ast.Name):
        if node.id in ("x", "y"):
            return _Polynomial(
                node.id, (_point(0, ops, budget), _point(1, ops, budget))
            )
        bounds = (
            _exact_named_constant_binary64_interval(node)
            if node.id in ("pi", "e")
            else None
        )
        if bounds is not None:
            budget.use()
            return _Polynomial(None, (ops.make(*bounds),))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _polynomial(node.operand, ops, budget)
        if isinstance(node.op, ast.UAdd):
            return operand
        result = []
        for coefficient in operand.coefficients:
            budget.use()
            result.append(ops.neg(coefficient))
        return _normalized(operand.axis, result)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            # Admission checks exponent leaves first, before exact recognition.
            exponent_leaf = node.right
            while isinstance(exponent_leaf, ast.UnaryOp) and isinstance(
                exponent_leaf.op, (ast.UAdd, ast.USub)
            ):
                exponent_leaf = exponent_leaf.operand
            if (
                not isinstance(exponent_leaf, ast.Constant)
                or type(exponent_leaf.value) is not int
                or exponent_leaf.value.bit_length() > _MAX_BITS
            ):
                raise _Decline
            for attribute in (
                _EXACT_DECIMAL_NUMERATOR_ATTR,
                _EXACT_DECIMAL_DENOMINATOR_ATTR,
            ):
                value = getattr(exponent_leaf, attribute, None)
                if isinstance(value, int) and value.bit_length() > _MAX_BITS:
                    raise _Decline
            exponent = _constant_integer(node.right)
            if exponent is None or not 0 <= exponent <= _MAX_DEGREE:
                raise _Decline
            base = _polynomial(node.left, ops, budget)
            result = _Polynomial(None, (_point(1, ops, budget),))
            for _ in range(exponent):
                result = _combine(result, base, "mul", ops, budget)
            return result
        if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            left = _polynomial(node.left, ops, budget)
            right = _polynomial(node.right, ops, budget)
            operation = (
                "add"
                if isinstance(node.op, ast.Add)
                else "sub"
                if isinstance(node.op, ast.Sub)
                else "mul"
            )
            return _combine(left, right, operation, ops, budget)
    raise _Decline


def _linear_rational_plan(
    node: ast.BinOp,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _LinearRationalPlan | None:
    eligible = ops._source_preparation_nodes.get(id(node)) is node
    if eligible and node in ops._rational_source_declines:
        return None
    plan = _linear_rational_plan_uncached(node, x, y, ops)
    if plan is None and eligible:
        if len(ops._rational_source_declines) >= _SOURCE_PREPARATION_MAX_ENTRIES:
            ops._rational_source_declines.clear()
        ops._rational_source_declines.add(node)
    return plan


def _linear_rational_plan_uncached(
    node: ast.BinOp,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _LinearRationalPlan | None:
    """Recognize only a bounded one-axis numerator / linear denominator."""
    if not isinstance(node.op, ast.Div):
        return None
    pending: list[ast.AST] = [node]
    count = 1
    while pending:
        candidate = pending.pop()
        for child in ast.iter_child_nodes(candidate):
            count += 1
            if count > _MAX_NODES:
                return None
            pending.append(child)
    budget = _OperationBudget(_MAX_OPERATIONS)
    try:
        numerator = _polynomial(node.left, ops, budget)
        denominator = _polynomial(node.right, ops, budget)
        if (
            numerator.axis not in ("x", "y")
            or numerator.axis != denominator.axis
            or len(numerator.coefficients) < 2
            or len(denominator.coefficients) != 2
        ):
            return None
        leading = denominator.coefficients[1]
        if leading.lo <= 0 <= leading.hi:
            return None
        residual = list(numerator.coefficients)
        quotient = [_point(0, ops, budget)] * (len(residual) - 1)
        for degree in range(len(residual) - 1, 0, -1):
            coefficient = _binary(ops.div, residual[degree], leading, budget)
            quotient[degree - 1] = coefficient
            # Exact elimination for each fixed correlated assignment. No
            # independent interval Q*A equality is used to erase this term.
            residual[degree] = _point(0, ops, budget)
            product = _binary(ops.mul, coefficient, denominator.coefficients[0], budget)
            residual[degree - 1] = _binary(
                ops.sub, residual[degree - 1], product, budget
            )
        coefficients = _normalized(numerator.axis, quotient).coefficients
        return _LinearRationalPlan(
            numerator.axis,
            coefficients,
            residual[0],
            x if numerator.axis == "x" else y,
            budget,
        )
    except _Decline:
        return None
