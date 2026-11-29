# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded exact admission for the LCM numerator-section construction."""

from __future__ import annotations

import ast
import math
from fractions import Fraction
from .model import (
    _Formula,
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
)

_MAX_UNIT_NODES = 128
_MAX_UNIT_BITS = 4096


def _lcm_exact_unit(node: ast.expr) -> bool:
    pending: list[ast.AST] = [node]
    seen = 1
    while pending:
        for child in ast.iter_child_nodes(pending.pop()):
            seen += 1
            if seen > _MAX_UNIT_NODES:
                return False
            pending.append(child)

    def bounded(value: Fraction) -> Fraction | None:
        return (
            value
            if max(value.numerator.bit_length(), value.denominator.bit_length())
            <= _MAX_UNIT_BITS
            else None
        )

    def visit(candidate: ast.AST) -> Fraction | None:
        if isinstance(candidate, ast.Constant):
            value = candidate.value
            if type(value) is int:
                if value.bit_length() > _MAX_UNIT_BITS:
                    return None
            elif type(value) is not float or not math.isfinite(value):
                return None
            numerator = getattr(candidate, _EXACT_DECIMAL_NUMERATOR_ATTR, None)
            denominator = getattr(candidate, _EXACT_DECIMAL_DENOMINATOR_ATTR, None)
            if numerator is not None or denominator is not None:
                if (
                    type(numerator) is not int
                    or type(denominator) is not int
                    or denominator <= 0
                ):
                    return None
                if (
                    max(numerator.bit_length(), denominator.bit_length())
                    > _MAX_UNIT_BITS
                ):
                    return None
                return bounded(Fraction(numerator, denominator))
            return bounded(Fraction(value))
        if isinstance(candidate, ast.UnaryOp) and isinstance(
            candidate.op, (ast.UAdd, ast.USub)
        ):
            value = visit(candidate.operand)
            return (
                None
                if value is None
                else value
                if isinstance(candidate.op, ast.UAdd)
                else -value
            )
        if not isinstance(candidate, ast.BinOp) or not isinstance(
            candidate.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            return None
        left = visit(candidate.left)
        right = visit(candidate.right)
        if left is None or right is None:
            return None
        if isinstance(candidate.op, ast.Pow):
            if (
                not isinstance(candidate.right, ast.Constant)
                or type(candidate.right.value) is not int
                or right.denominator != 1
                or right.numerator != candidate.right.value
                or not 0 <= right <= 8
            ):
                return None
            exponent = right.numerator
            if (
                max(left.numerator.bit_length(), left.denominator.bit_length())
                * exponent
                > _MAX_UNIT_BITS
            ):
                return None
            return bounded(left**exponent)
        # Bound products before constructing them; optional admission may decline.
        if (
            max(left.numerator.bit_length(), left.denominator.bit_length())
            + max(right.numerator.bit_length(), right.denominator.bit_length())
            + 1
            > _MAX_UNIT_BITS
        ):
            return None
        if isinstance(candidate.op, ast.Add):
            return bounded(left + right)
        if isinstance(candidate.op, ast.Sub):
            return bounded(left - right)
        if isinstance(candidate.op, ast.Mult):
            return bounded(left * right)
        return None if right == 0 else bounded(left / right)

    return visit(node) == 1


def _lcm_x_one_formula(formula: _Formula) -> bool:
    """Admit only one total-unit equality, with source x input and y output."""
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return False
    relation = formula.alternatives[0][0]
    if relation.operator not in {"=", "=="}:
        return False
    if isinstance(relation.left, ast.Name) and relation.left.id == "y":
        call = relation.right
    elif isinstance(relation.right, ast.Name) and relation.right.id == "y":
        call = relation.left
    else:
        return False
    if (
        not isinstance(call, ast.Call)
        or not isinstance(call.func, ast.Name)
        or call.func.id != "lcm"
        or len(call.args) != 2
        or call.keywords
    ):
        return False
    first, second = call.args
    if isinstance(first, ast.Name) and first.id == "x":
        return _lcm_exact_unit(second)
    if isinstance(second, ast.Name) and second.id == "x":
        return _lcm_exact_unit(first)
    return False
