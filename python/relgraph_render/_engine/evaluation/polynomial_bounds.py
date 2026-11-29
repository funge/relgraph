# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Original-domain MAYBE comparison refinement by bounded polynomial pairs."""

from __future__ import annotations

import ast
import math
import struct
from fractions import Fraction

from ..formulas.model import (
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _Relation,
)
from ..intervals.core import _bool_is_true
from ..intervals.kernel import _CBoolInterval, _CInterval
from ..intervals.linear_bounds import _finite_interval, _linear_basis
from ..intervals.polynomial_bounds import (
    _polynomial_check_fraction,
    _polynomial_combine,
    _polynomial_constant,
    _polynomial_coordinate,
    _polynomial_fraction_op,
    _polynomial_power,
    _polynomial_product,
    _polynomial_range,
    _polynomial_scale,
    _polynomial_unary,
    _polynomial_valid,
    _PolynomialAttempt,
    _PolynomialBounds,
    _PolynomialChargeTrace,
    _PolynomialDecline,
)
from .comparisons import _compare_intervals
from .context import (
    _EvalResult,
    _EvalSet,
    _IntervalOps,
    _PolynomialUnaryCache,
    _PolynomialUnaryEntry,
    _proof_numeric_constant,
)


def _polynomial_source_fits(
    left: ast.AST, right: ast.AST, *, require_polynomial_feature: bool = True
) -> bool:
    pending = [left, right]
    nodes: list[ast.AST] = []
    while pending:
        node = pending.pop()
        nodes.append(node)
        if len(nodes) > 128:
            return False
        if isinstance(node, ast.Constant):
            if type(node.value) not in {int, float}:
                return False
            if isinstance(node.value, int) and node.value.bit_length() > 4096:
                return False
            if isinstance(node.value, float) and not math.isfinite(node.value):
                return False
            numerator = getattr(node, _EXACT_DECIMAL_NUMERATOR_ATTR, None)
            denominator = getattr(node, _EXACT_DECIMAL_DENOMINATOR_ATTR, None)
            if numerator is not None or denominator is not None:
                if type(numerator) is not int or type(denominator) is not int:
                    return False
                if (
                    numerator.bit_length() > 4096
                    or denominator.bit_length() > 4096
                    or denominator <= 0
                ):
                    return False
        elif isinstance(node, ast.Call):
            if len(node.args) + len(node.keywords) > 128 - len(nodes) - len(pending):
                return False
            if not isinstance(node.func, ast.Name) or node.func.id not in {
                "exp",
                "ln",
                "sqrt",
                "sin",
                "cos",
                "sinh",
                "cosh",
                "tanh",
                "atan",
                "asin",
                "acos",
                "asinh",
                "acosh",
                "atanh",
                "tan",
            }:
                return False
            if (
                len(node.args) != 1
                or node.keywords
                or isinstance(node.args[0], ast.Starred)
            ):
                return False
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                return False
            if isinstance(node.op, ast.Pow):
                if (
                    not isinstance(node.right, ast.Constant)
                    or type(node.right.value) is not int
                    or not 0 <= node.right.value <= 4
                ):
                    return False
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return False
        elif isinstance(node, ast.Name):
            if node.id not in {
                "x",
                "y",
                "exp",
                "ln",
                "sqrt",
                "sin",
                "cos",
                "sinh",
                "cosh",
                "tanh",
                "atan",
                "asin",
                "acos",
                "asinh",
                "acosh",
                "atanh",
                "tan",
            }:
                return False
        elif not isinstance(
            node,
            (
                ast.Load,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.Pow,
                ast.UAdd,
                ast.USub,
            ),
        ):
            return False
        for child in ast.iter_child_nodes(node):
            if len(nodes) + len(pending) >= 128:
                return False
            pending.append(child)

    if not require_polynomial_feature:
        return True

    # All recursive walks below occur only after COMPLETE joint preflight.
    def variable(node: ast.AST) -> bool:
        return any(
            isinstance(child, ast.Name) and child.id in {"x", "y"}
            for child in ast.walk(node)
        )

    return any(
        isinstance(node, ast.Call)
        or (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Mult)
            and variable(node.left)
            and variable(node.right)
        )
        or (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and variable(node.right)
        )
        or (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Pow)
            and variable(node.left)
            and isinstance(node.right, ast.Constant)
            and isinstance(node.right.value, int)
            and node.right.value > 1
        )
        for node in nodes
    )


def _polynomial_numeric_constant(
    node: ast.AST,
    attempt: _PolynomialAttempt,
    constants: dict[ast.AST, Fraction | None] | None = None,
) -> Fraction | None:
    # Existing helper has its own complete 128-node/4096-bit preallocation
    # guards. At most 128 Fraction operations can occur in this admitted tree;
    # conservatively charge that ceiling before invoking the shared helper.
    attempt.charge(128)
    value = _proof_numeric_constant(node, constants)
    if value is not None:
        _polynomial_check_fraction(value, attempt)
    return value


def _polynomial_unary_reused(
    node: ast.AST,
    function: str,
    child: _PolynomialBounds,
    attempt: _PolynomialAttempt,
) -> _PolynomialBounds:
    """Tupper §4.5: same-input numerical CSE, after all ordinary child work."""
    ops = attempt.ops
    if not isinstance(ops, _IntervalOps):
        return _polynomial_unary(function, child, attempt)
    if ops._polynomial_unary_inflight is not None:
        ops._polynomial_unary_inflight.valid = False
        return _polynomial_unary(function, child, attempt)
    representative = ops._repeated_eval_nodes.get(node)
    if (
        representative is None
        or attempt.decline_reason is not None
        or ops._eval_set_scope is not None
        or ops._source_preparation_nodes.get(id(node)) is not node
        or ops._source_preparation_nodes.get(id(representative)) is not representative
        or not _polynomial_valid(child, attempt)
    ):
        return _polynomial_unary(function, child, attempt)
    cache = ops._polynomial_unary_cache
    if cache is None or cache.native_owner is not ops.lib:
        cache = _PolynomialUnaryCache(ops.lib)
        ops._polynomial_unary_cache = cache
    # Exact binary64 representations include signed zero. No box reanchoring,
    # approximate coefficient comparison or current-budget key is admissible.
    inputs = struct.pack(
        "!34d", *attempt.basis.x, *attempt.basis.y, *child.lower, *child.upper
    )
    entry = cache.entries.get(representative)
    if entry is not None and entry.function == function and entry.input_bits == inputs:
        ops._polynomial_unary_inflight = _PolynomialChargeTrace(None)
        try:
            for count in entry.charges:
                attempt.charge(count)
            return _PolynomialBounds(attempt, attempt.basis, entry.lower, entry.upper)
        finally:
            ops._polynomial_unary_inflight = None
    trace = _PolynomialChargeTrace(bytearray())
    prior_trace = attempt._charge_trace
    ops._polynomial_unary_inflight = trace
    attempt._charge_trace = trace
    try:
        result = _polynomial_unary(function, child, attempt)
        if (
            trace.valid
            and attempt.decline_reason is None
            and trace.amounts is not None
            and _polynomial_valid(result, attempt)
            and ops._polynomial_unary_cache is cache
            and cache.native_owner is ops.lib
        ):
            if representative not in cache.entries and len(cache.entries) >= 16:
                cache.entries.clear()
            cache.entries[representative] = _PolynomialUnaryEntry(
                function, inputs, result.lower, result.upper, bytes(trace.amounts)
            )
        return result
    finally:
        attempt._charge_trace = prior_trace
        ops._polynomial_unary_inflight = None


def _polynomial_build(
    node: ast.AST,
    attempt: _PolynomialAttempt,
    memo: dict[ast.AST, _PolynomialBounds],
    constants: dict[ast.AST, Fraction | None] | None = None,
) -> _PolynomialBounds:
    if node in memo:
        return memo[node]
    if len(memo) >= 128:
        attempt.decline_reason = "memo"
        raise _PolynomialDecline
    scalar = _polynomial_numeric_constant(node, attempt, constants)
    if scalar is not None:
        result = _polynomial_constant(scalar, attempt)
    elif isinstance(node, ast.Name) and node.id in {"x", "y"}:
        result = _polynomial_coordinate(node.id, attempt)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        child = _polynomial_build(node.operand, attempt, memo, constants)
        result = (
            child
            if isinstance(node.op, ast.UAdd)
            else _polynomial_scale(child, Fraction(-1), attempt)
        )
    elif isinstance(node, ast.BinOp):
        # Build BOTH original children even for zero factors or power zero.
        left = _polynomial_build(node.left, attempt, memo, constants)
        right = _polynomial_build(node.right, attempt, memo, constants)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            result = _polynomial_combine(
                left, right, "add" if isinstance(node.op, ast.Add) else "sub", attempt
            )
        elif isinstance(node.op, ast.Mult):
            left_scalar = _polynomial_numeric_constant(node.left, attempt, constants)
            right_scalar = _polynomial_numeric_constant(node.right, attempt, constants)
            if left_scalar is not None:
                result = _polynomial_scale(right, left_scalar, attempt)
            elif right_scalar is not None:
                result = _polynomial_scale(left, right_scalar, attempt)
            else:
                result = _polynomial_product(left, right, attempt)
        elif isinstance(node.op, ast.Div):
            denominator = _polynomial_numeric_constant(node.right, attempt, constants)
            if denominator is None:
                reciprocal = _polynomial_unary("reciprocal", right, attempt)
                result = _polynomial_product(left, reciprocal, attempt)
            else:
                if denominator == 0:
                    attempt.decline_reason = "nonconstant_division"
                    raise _PolynomialDecline
                reciprocal_scalar = _polynomial_fraction_op(
                    Fraction(1), denominator, "div", attempt
                )
                result = _polynomial_scale(left, reciprocal_scalar, attempt)
        elif (
            isinstance(node.op, ast.Pow)
            and isinstance(node.right, ast.Constant)
            and type(node.right.value) is int
        ):
            exponent = _polynomial_numeric_constant(node.right, attempt, constants)
            attempt.charge()
            if (
                exponent is None
                or exponent.denominator != 1
                or exponent != node.right.value
            ):
                attempt.decline_reason = "exponent_provenance"
                raise _PolynomialDecline
            result = _polynomial_power(left, node.right.value, attempt)
        else:
            attempt.decline_reason = "operator"
            raise _PolynomialDecline
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id
        in {
            "exp",
            "ln",
            "sqrt",
            "sin",
            "cos",
            "sinh",
            "cosh",
            "tanh",
            "atan",
            "asin",
            "acos",
            "asinh",
            "acosh",
            "atanh",
            "tan",
        }
        and len(node.args) == 1
        and not node.keywords
    ):
        result = _polynomial_unary_reused(
            node,
            node.func.id,
            _polynomial_build(node.args[0], attempt, memo, constants),
            attempt,
        )
    else:
        attempt.decline_reason = "source"
        raise _PolynomialDecline
    memo[node] = result
    return result


def _polynomial_residual(
    relation: _Relation, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _CInterval | None:
    key = ("polynomial", relation.left, relation.right)
    if key not in ops._proof_source_fits:
        ops._store_cached_value(
            ops._proof_source_fits,
            key,
            _polynomial_source_fits(relation.left, relation.right),
        )
    if not ops._proof_source_fits[key]:
        return None
    basis = _linear_basis(x, y)
    if basis is None:
        return None
    attempt = _PolynomialAttempt(basis, ops)
    memo: dict[ast.AST, _PolynomialBounds] = {}
    try:
        left = _polynomial_build(
            relation.left, attempt, memo, ops._proof_numeric_constants
        )
        right = _polynomial_build(
            relation.right, attempt, memo, ops._proof_numeric_constants
        )
        residual = _polynomial_combine(left, right, "sub", attempt)
        return _polynomial_range(residual, attempt)
    except _PolynomialDecline:
        return None


def _refine_polynomial_scalar_relation(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    left: _EvalResult,
    right: _EvalResult,
    comparison: _CBoolInterval,
) -> _CBoolInterval:
    if comparison.lo == comparison.hi or ops._eval_set_scope is not None:
        return comparison
    if (
        not _bool_is_true(left.defined)
        or not _bool_is_true(right.defined)
        or not left.continuous
        or not right.continuous
        or not _finite_interval(left.interval)
        or not _finite_interval(right.interval)
    ):
        return comparison
    residual = _polynomial_residual(relation, x, y, ops)
    if residual is None:
        return comparison
    ordinary = ops.sub(left.interval, right.interval)
    if _finite_interval(ordinary):
        residual = ops.intersect(residual, ordinary)
        if not _finite_interval(residual):
            return comparison
    return _compare_intervals(residual, ops.point(0.0), relation.operator, ops)


def _refine_polynomial_set_relation(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    left: _EvalSet,
    right: _EvalSet,
    comparison: _CBoolInterval,
) -> _CBoolInterval:
    if comparison.lo == comparison.hi or ops._eval_set_scope is not None:
        return comparison
    if (
        not _bool_is_true(left.defined)
        or not _bool_is_true(right.defined)
        or not left.continuous
        or not right.continuous
        or len(left.branches) != 1
        or len(right.branches) != 1
    ):
        return comparison
    return _refine_polynomial_scalar_relation(
        relation, x, y, ops, left.branches[0], right.branches[0], comparison
    )
