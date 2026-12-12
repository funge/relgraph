# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Recognize already isolated equalities for Tupper §4.3 strips."""

from __future__ import annotations

import ast
from typing import Literal

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import (
    _Formula,
    _constant_integer,
    _exact_named_constant_binary64_interval,
    _is_name,
)
from relgraph_render._engine.intervals.registry import _ELEMENTARY_UNARY_FUNCTIONS


def _explicit_expression(
    formula: _Formula, ops: _IntervalOps, input_axis: Literal["x", "y"]
) -> ast.AST | None:
    """Return the authored function subtree without rearranging the relation."""
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    relation = formula.alternatives[0][0]
    if relation.operator not in {"=", "=="}:
        return None
    output_axis = "y" if input_axis == "x" else "x"
    if _is_name(relation.left, output_axis):
        expression = relation.right
    elif _is_name(relation.right, output_axis) and not _is_name(
        relation.left, input_axis
    ):
        # For x=y and y=x, keep the left coordinate as the output.
        expression = relation.left
    else:
        return None
    if ops.expression_dependency(expression) != input_axis:
        return None

    def supported(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (int, float)) and not isinstance(
                node.value, bool
            )
        if isinstance(node, ast.Name):
            return (
                node.id == input_axis
                or _exact_named_constant_binary64_interval(node) is not None
            )
        if isinstance(node, ast.UnaryOp):
            return isinstance(node.op, (ast.UAdd, ast.USub)) and supported(node.operand)
        if isinstance(node, ast.BinOp):
            operation = isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)) or (
                isinstance(node.op, ast.Pow)
                and _constant_integer(node.right) is not None
            )
            return operation and supported(node.left) and supported(node.right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return (
                node.func.id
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
                and len(node.args) == 1
                and supported(node.args[0])
            )
        return False

    return expression if supported(expression) else None
