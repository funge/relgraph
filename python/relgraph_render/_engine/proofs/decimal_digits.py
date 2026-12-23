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
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _Relation | None:
    for constraint in constraints:
        parts = _decimal_digit_relation_parts(constraint)
        if parts is None:
            continue
        digit, _ = parts
        inputs = _decimal_digit_inputs(digit)
        # A structural match alone must not displace ordinary evaluation
        # when the cube or its scale lies outside the exact digit model.
        if inputs is None or (
            inputs[0] == 3 and _decimal_digit_possible_values(digit, x, y, ops) is None
        ):
            continue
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
    inputs = _decimal_digit_inputs(digit)
    if inputs is None:
        return None
    exponent, scale = inputs
    if _floor_y_power(relation.left) != exponent or not _ast_equivalent(
        relation.right, scale
    ):
        return None

    numerators = _floor_powers(y, exponent)
    if numerators is None:
        return _BOOL_MAYBE
    scale_values = _decimal_digit_scale_constants(scale, x, y, ops)
    if scale_values is None or any(
        not value.is_integer() or value > 2**53 for value in scale_values
    ):
        return _BOOL_MAYBE
    scales = tuple(int(value) for value in scale_values)

    if min(numerators) >= max(scales):
        return _BOOL_TRUE
    if max(numerators) < min(scales):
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
    if _decimal_digit_inputs(phase.right) is None:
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
            or _decimal_digit_inputs(power_node.right.operand) is None
        ):
            continue
        return power_node.right.operand, int(constant)
    return None


def _decimal_digit_inputs(node: ast.AST) -> tuple[int, ast.expr] | None:
    if (
        not isinstance(node, ast.Call)
        or not isinstance(node.func, ast.Name)
        or node.func.id != "floor"
        or len(node.args) != 1
        or node.keywords
    ):
        return None
    parts = _mod_call_parts(node.args[0])
    if parts is None:
        return None
    phase, modulus = parts
    if (
        _constant_float(modulus) != 10.0
        or not isinstance(phase, ast.BinOp)
        or not isinstance(phase.op, ast.Div)
    ):
        return None
    exponent = _floor_y_power(phase.left)
    return None if exponent is None else (exponent, phase.right)


def _floor_y_power(node: ast.AST) -> int | None:
    if (
        not isinstance(node, ast.BinOp)
        or not isinstance(node.op, ast.Pow)
        or not isinstance(node.left, ast.Call)
        or not isinstance(node.left.func, ast.Name)
        or node.left.func.id != "floor"
        or len(node.left.args) != 1
        or node.left.keywords
        or not _is_name(node.left.args[0], "y")
    ):
        return None
    exponent = _constant_float(node.right)
    return int(exponent) if exponent in (2.0, 3.0) else None


def _floor_powers(y: _CInterval, exponent: int) -> tuple[int, ...] | None:
    if not math.isfinite(y.lo) or not math.isfinite(y.hi):
        return None
    first, last = math.floor(y.lo), math.floor(y.hi)
    # Bound the discrete cover and keep every power exactly representable.
    limit = 2**26 if exponent == 2 else 2**17
    if last < first or last - first >= 128 or max(abs(first), abs(last)) > limit:
        return None
    return tuple(n**exponent for n in range(first, last + 1))


def _decimal_digit_possible_values(
    digit: ast.AST,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> set[int] | None:
    inputs = _decimal_digit_inputs(digit)
    if inputs is None:
        return None
    exponent, scale = inputs
    numerators = _floor_powers(y, exponent)
    if numerators is None:
        return None
    scale_values = _decimal_digit_scale_constants(scale, x, y, ops)
    if scale_values is None:
        return None
    digits: set[int] = set()
    for value in scale_values:
        if value.is_integer() and value <= 2**53:
            # floor(mod(q, 10)) = floor(q) mod 10, including negative cubes.
            divisor = int(value)
            digits.update((n // divisor) % 10 for n in numerators)
            continue
        if exponent != 2:
            return None
        for numerator in numerators:
            quotient = ops.div(ops.point(float(numerator)), ops.point(value))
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
