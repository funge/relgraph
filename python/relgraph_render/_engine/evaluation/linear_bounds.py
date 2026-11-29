# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded, attempt-local affine/smooth-unary certificates for original comparisons."""

from __future__ import annotations

import ast
from fractions import Fraction

from ..formulas.model import _Relation, _bounded_numeric_constant
from ..intervals.core import _bool_is_true
from ..intervals.kernel import _CBoolInterval, _CInterval
from ..intervals.linear_bounds import (
    _LinearBounds,
    _finite_interval,
    _linear_add,
    _linear_basis,
    _linear_constant,
    _linear_coordinate,
    _linear_exp,
    _linear_ln,
    _linear_product,
    _linear_quotient,
    _linear_sqrt,
    _linear_sin,
    _linear_cos,
    _linear_sinh,
    _linear_cosh,
    _linear_tanh,
    _linear_atan,
    _linear_asin,
    _linear_acos,
    _linear_asinh,
    _linear_acosh,
    _linear_atanh,
    _linear_tan,
    _linear_range,
    _linear_scale,
    _linear_sub,
)
from .comparisons import _compare_intervals
from .context import _EvalResult, _EvalSet, _IntervalOps, _proof_numeric_constant


_LINEAR_MAX_NODES = 128


def _linear_source_fits(left: ast.AST, right: ast.AST) -> bool:
    pending = [left, right]
    visited = 0
    has_feature = False
    powers: list[ast.BinOp] = []
    while pending:
        node = pending.pop()
        visited += 1
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            powers.append(node)
        if isinstance(node, ast.Call):
            # Bound wide source before inspecting or enqueueing arguments.
            if len(node.args) + len(node.keywords) > _LINEAR_MAX_NODES - visited - len(
                pending
            ):
                return False
            has_feature |= isinstance(node.func, ast.Name) and node.func.id in {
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
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
            has_feature = True
        for child in ast.iter_child_nodes(node):
            if visited + len(pending) >= _LINEAR_MAX_NODES:
                return False
            pending.append(child)
    # Only after the complete bounded walk may constant recognition recurse.
    # The builder accepts numeric constant powers, but has no variable-power
    # constructor. Rejecting those here cannot lose a constructible bound.
    return has_feature and all(
        _bounded_numeric_constant(node) is not None for node in powers
    )


def _linear_residual(
    relation: _Relation, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _CInterval | None:
    key = ("linear", relation.left, relation.right)
    if key not in ops._proof_source_fits:
        ops._store_cached_value(
            ops._proof_source_fits,
            key,
            _linear_source_fits(relation.left, relation.right),
        )
    if not ops._proof_source_fits[key]:
        return None
    basis = _linear_basis(x, y)
    if basis is None:
        return None
    memo: dict[ast.AST, _LinearBounds | None] = {}

    def build(node: ast.AST) -> _LinearBounds | None:
        if node in memo:
            return memo[node]
        result: _LinearBounds | None = None
        constant = _proof_numeric_constant(node, ops._proof_numeric_constants)
        if constant is not None:
            result = _linear_constant(basis, constant, ops)
        elif isinstance(node, ast.Name) and node.id in {"x", "y"}:
            result = _linear_coordinate(basis, node.id, ops)
        elif isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub)
        ):
            operand = build(node.operand)
            if operand is not None:
                result = (
                    operand
                    if isinstance(node.op, ast.UAdd)
                    else _linear_scale(operand, Fraction(-1), ops)
                )
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Add, ast.Sub)):
                left = build(node.left)
                right = build(node.right)
                if left is not None and right is not None:
                    result = (
                        _linear_add if isinstance(node.op, ast.Add) else _linear_sub
                    )(left, right, ops)
            elif isinstance(node.op, ast.Mult):
                scalar = _proof_numeric_constant(
                    node.left, ops._proof_numeric_constants
                )
                operand_node = node.right
                if scalar is None:
                    scalar = _proof_numeric_constant(
                        node.right, ops._proof_numeric_constants
                    )
                    operand_node = node.left
                if scalar is not None:
                    operand = build(operand_node)
                    if operand is not None:
                        result = _linear_scale(operand, scalar, ops)
                else:
                    left = build(node.left)
                    right = build(node.right)
                    if left is not None and right is not None:
                        result = _linear_product(left, right, ops)
            elif isinstance(node.op, ast.Div):
                scalar = _proof_numeric_constant(
                    node.right, ops._proof_numeric_constants
                )
                if scalar is not None and scalar != 0:
                    operand = build(node.left)
                    if operand is not None:
                        result = _linear_scale(operand, Fraction(1) / scalar, ops)
                elif scalar is None:
                    left = build(node.left)
                    right = build(node.right)
                    if left is not None and right is not None:
                        result = _linear_quotient(left, right, ops)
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
            and not isinstance(node.args[0], ast.Starred)
        ):
            operand = build(node.args[0])
            if operand is not None:
                constructor = {
                    "exp": _linear_exp,
                    "ln": _linear_ln,
                    "sqrt": _linear_sqrt,
                    "sin": _linear_sin,
                    "cos": _linear_cos,
                    "sinh": _linear_sinh,
                    "cosh": _linear_cosh,
                    "tanh": _linear_tanh,
                    "atan": _linear_atan,
                    "asin": _linear_asin,
                    "acos": _linear_acos,
                    "asinh": _linear_asinh,
                    "acosh": _linear_acosh,
                    "atanh": _linear_atanh,
                    "tan": _linear_tan,
                }[node.func.id]
                result = constructor(operand, ops)
        memo[node] = result
        return result

    left = build(relation.left)
    right = build(relation.right)
    if left is None or right is None:
        return None
    residual = _linear_sub(left, right, ops)
    return None if residual is None else _linear_range(residual, ops)


def _refine_linear_scalar_relation(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    left: _EvalResult,
    right: _EvalResult,
    comparison: _CBoolInterval,
) -> _CBoolInterval:
    """Refine MAYBE only after both original operands and their domains."""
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
    residual = _linear_residual(relation, x, y, ops)
    if residual is None:
        return comparison
    ordinary = ops.sub(left.interval, right.interval)
    if _finite_interval(ordinary):
        residual = ops.intersect(residual, ordinary)
        if not _finite_interval(residual):
            # Contradictory certificates never manufacture an absence.
            return comparison
    return _compare_intervals(residual, ops.point(0.0), relation.operator, ops)


def _refine_linear_set_relation(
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
    return _refine_linear_scalar_relation(
        relation, x, y, ops, left.branches[0], right.branches[0], comparison
    )
