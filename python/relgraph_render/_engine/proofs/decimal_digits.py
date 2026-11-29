# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast
from typing import cast
import math

from ..evaluation.context import _ChartDomain, _IntervalOps
from ..evaluation.functions.core import _eval_expr_set
from ..formulas.model import (
    _Relation,
    _ast_equivalent,
    _constant_float,
    _is_name,
    _mod_call_parts,
)
from ..intervals.core import (
    _BOOL_FALSE,
    _BOOL_MAYBE,
    _BOOL_TRUE,
    _bool_is_false,
    _bool_is_true,
)
from ..intervals.kernel import _CBoolInterval, _CInterval


def _decimal_digit_relation(
    constraints: tuple[_Relation, ...],
) -> _Relation | None:
    for constraint in constraints:
        if _decimal_digit_relation_parts(constraint) is not None:
            return constraint
    return None


def _decimal_digit_relation_is_false_on_boxes(
    relation: _Relation,
    boxes: tuple[_ChartDomain, ...],
    ops: _IntervalOps,
) -> bool:
    return _bool_is_false(_decimal_digit_relation_on_boxes(relation, boxes, ops))


def _decimal_digit_relation_on_boxes(
    relation: _Relation,
    boxes: tuple[_ChartDomain, ...],
    ops: _IntervalOps,
) -> _CBoolInterval:
    parts = _decimal_digit_relation_parts(relation)
    if parts is None:
        return _BOOL_MAYBE
    digit, satisfying_digits = parts

    possible_by_box = tuple(
        _decimal_digit_possible_values(digit, box.x, box.y, ops) for box in boxes
    )
    if any(possible is None or not possible for possible in possible_by_box):
        return _BOOL_MAYBE
    possible_by_box = cast(tuple[set[int], ...], possible_by_box)
    if all(satisfying_digits.isdisjoint(possible) for possible in possible_by_box):
        return _BOOL_FALSE
    if all(possible.issubset(satisfying_digits) for possible in possible_by_box):
        return _BOOL_TRUE
    return _BOOL_MAYBE


def _decimal_digit_scale_guard_relation(
    relation: _Relation,
    digit_relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _CBoolInterval | None:
    digit_parts = _decimal_digit_relation_parts(digit_relation)
    if digit_parts is None or relation.operator != ">=":
        return None
    digit, _ = digit_parts
    scale = _decimal_digit_scale_expr(digit)
    if (
        scale is None
        or not _is_floor_y_squared(relation.left)
        or not _ast_equivalent(relation.right, scale)
    ):
        return None

    if not math.isfinite(y.lo) or not math.isfinite(y.hi):
        return _BOOL_MAYBE
    first_y = math.floor(y.lo)
    last_y = math.floor(y.hi)
    if last_y < first_y or last_y - first_y + 1 > 128:
        return _BOOL_MAYBE
    if max(abs(first_y), abs(last_y)) > 2**26:
        return _BOOL_MAYBE

    scale_values = _decimal_digit_scale_constants(scale, x, y, ops)
    if scale_values is None or any(
        not value.is_integer() or value > 2**53 for value in scale_values
    ):
        return _BOOL_MAYBE
    scales = tuple(int(value) for value in scale_values)

    squares = tuple(integer_y * integer_y for integer_y in range(first_y, last_y + 1))
    if min(squares) >= max(scales):
        return _BOOL_TRUE
    if max(squares) < min(scales):
        return _BOOL_FALSE
    return _BOOL_MAYBE


def _decimal_digit_relation_parts(
    relation: _Relation,
) -> tuple[ast.AST, frozenset[int]] | None:
    if relation.operator != ">=":
        return None
    threshold = _constant_float(relation.right)
    if threshold is None or threshold != 1.0:
        return None

    mod_parts = _mod_call_parts(relation.left)
    if mod_parts is None:
        return None
    phase, modulus_node = mod_parts
    modulus = _constant_float(modulus_node)
    if modulus != 2.0:
        return None

    mask_parts = _decimal_digit_mask_parts(phase)
    if mask_parts is not None:
        digit, mask = mask_parts
        satisfying_digits = frozenset(
            digit_value for digit_value in range(10) if mask & (1 << digit_value)
        )
        return digit, satisfying_digits

    if not isinstance(phase, ast.BinOp) or not isinstance(phase.op, ast.Sub):
        return None
    constant = _constant_float(phase.left)
    if constant is None or not float(constant).is_integer():
        return None
    if not _is_decimal_digit_expr(phase.right):
        return None

    constant_parity = int(constant) % 2
    required_digit_parity = 1 - constant_parity
    satisfying_digits = frozenset(
        digit_value
        for digit_value in range(10)
        if digit_value % 2 == required_digit_parity
    )
    return phase.right, satisfying_digits


def _decimal_digit_mask_parts(node: ast.AST) -> tuple[ast.AST, int] | None:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Mult):
        return None

    for constant_node, power_node in (
        (node.left, node.right),
        (node.right, node.left),
    ):
        constant = _constant_float(constant_node)
        if (
            constant is None
            or constant < 0.0
            or not float(constant).is_integer()
            or not isinstance(power_node, ast.BinOp)
            or not isinstance(power_node.op, ast.Pow)
            or _constant_float(power_node.left) != 2.0
            or not isinstance(power_node.right, ast.UnaryOp)
            or not isinstance(power_node.right.op, ast.USub)
            or not _is_decimal_digit_expr(power_node.right.operand)
        ):
            continue
        return power_node.right.operand, int(constant)
    return None


def _is_decimal_digit_expr(node: ast.AST) -> bool:
    if (
        not isinstance(node, ast.Call)
        or not isinstance(node.func, ast.Name)
        or node.func.id != "floor"
        or len(node.args) != 1
        or node.keywords
    ):
        return False

    mod_parts = _mod_call_parts(node.args[0])
    if mod_parts is None:
        return False
    phase, modulus_node = mod_parts
    modulus = _constant_float(modulus_node)
    if modulus != 10.0:
        return False

    return (
        isinstance(phase, ast.BinOp)
        and isinstance(phase.op, ast.Div)
        and _is_floor_y_squared(phase.left)
    )


def _decimal_digit_possible_values(
    digit: ast.AST,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> set[int] | None:
    scale = _decimal_digit_scale_expr(digit)
    if scale is None:
        return None

    if not math.isfinite(y.lo) or not math.isfinite(y.hi):
        return None
    first_y = math.floor(y.lo)
    last_y = math.floor(y.hi)
    if last_y < first_y or last_y - first_y + 1 > 128:
        return None
    # Keep integer squares exactly representable as doubles. Larger inputs
    # fall back to the conservative general evaluator instead of guessing.
    if max(abs(first_y), abs(last_y)) > 2**26:
        return None

    scale_values = _decimal_digit_scale_constants(scale, x, y, ops)
    if scale_values is None:
        return None
    digits: set[int] = set()
    for value in scale_values:
        for integer_y in range(first_y, last_y + 1):
            square_integer = integer_y * integer_y
            if value.is_integer() and value <= 2**53:
                digits.add((square_integer // int(value)) % 10)
                continue
            square = ops.point(float(square_integer))
            quotient = ops.div(square, ops.point(value))
            if (
                ops.is_empty(quotient)
                or not math.isfinite(quotient.lo)
                or not math.isfinite(quotient.hi)
            ):
                return None
            first = math.floor(quotient.lo)
            last = math.floor(quotient.hi)
            if last < first or last - first + 1 > 128:
                return None
            for integer in range(first, last + 1):
                digits.add(integer % 10)
    return digits


def _decimal_digit_scale_constants(
    scale: ast.AST,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> tuple[float, ...] | None:
    # Tupper 2.11.2 / paper section 3: a numeric value does not establish its
    # domain. Both digit and scale-guard comparisons can certify whole-box
    # truth, so require totality before discarding the domain metadata. Defined
    # surviving branches alone do not cover inputs whose branches were removed.
    values = _eval_expr_set(scale, x, y, ops)
    if not _bool_is_true(values.defined) or not values.branches:
        return None
    constants: list[float] = []
    for branch in values.branches:
        value = branch.constant
        if (
            not _bool_is_true(branch.defined)
            or value is None
            or value <= 0.0
            or not math.isfinite(value)
        ):
            return None
        constants.append(value)
    return tuple(constants)


def _decimal_digit_scale_expr(digit: ast.AST) -> ast.AST | None:
    if not _is_decimal_digit_expr(digit):
        return None
    assert isinstance(digit, ast.Call)
    mod_parts = _mod_call_parts(digit.args[0])
    assert mod_parts is not None
    phase, _ = mod_parts
    assert isinstance(phase, ast.BinOp)
    return phase.right


def _is_floor_y_squared(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Pow)
        and isinstance(node.left, ast.Call)
        and isinstance(node.left.func, ast.Name)
        and node.left.func.id == "floor"
        and len(node.left.args) == 1
        and not node.left.keywords
        and _is_name(node.left.args[0], "y")
        and _constant_float(node.right) == 2.0
    )
