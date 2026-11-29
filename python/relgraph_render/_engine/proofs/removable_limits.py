# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast
from fractions import Fraction

from ..evaluation.context import _IntervalOps
from ..formulas.model import _Formula, _Relation
from .lattice import (
    _exact_point_arithmetic,
    _exact_point_fraction_bounded,
    _exact_point_literal,
    _exact_point_relation_satisfied,
)
from .sinc import _sinc_quotient_parts

_MAX_REMOVABLE_NODES = 128
_MAX_REMOVABLE_ALTERNATIVES = 256
_ExactAffineForm = tuple[Fraction, Fraction, Fraction]


def _removable_roots_bounded(roots: tuple[ast.AST, ...]) -> bool:
    pending = list(roots)
    seen = len(pending)
    if seen > _MAX_REMOVABLE_NODES:
        return False
    while pending:
        for child in ast.iter_child_nodes(pending.pop()):
            seen += 1
            if seen > _MAX_REMOVABLE_NODES:
                return False
            pending.append(child)
    return True


def _removable_alternative_bounded(alternative: tuple[_Relation, ...]) -> bool:
    roots: list[ast.AST] = []
    for relation in alternative:
        roots.extend((relation.left, relation.right))
        if relation.division_residual is not None:
            roots.extend(relation.division_residual)
        if len(roots) > _MAX_REMOVABLE_NODES:
            return False
    return _removable_roots_bounded(tuple(roots))


def _recognized_isolated_removable_limit_points(
    formula: _Formula,
    ops: _IntervalOps,
) -> tuple[tuple[Fraction, Fraction], ...]:
    """Certify optional sinc extensions at their exact rational intersections.

    Strict division remains undefined there. Unsupported or over-budget exact
    guards conservatively decline the optional point, never use a rounded one.
    """
    if len(formula.alternatives) > _MAX_REMOVABLE_ALTERNATIVES:
        return ()
    points: set[tuple[Fraction, Fraction]] = set()
    for alternative in formula.alternatives:
        # This bounds candidate extraction/AST equivalence as well as arithmetic.
        if not _removable_alternative_bounded(alternative):
            continue
        candidates = [
            (relation, parts)
            for relation in alternative
            if (parts := _sinc_quotient_parts(relation)) is not None
        ]
        if len(candidates) != 1:
            continue
        removable_relation, (phase, other) = candidates[0]
        if not _removable_roots_bounded((phase, other)):
            continue
        point = _exact_affine_intersection(phase, Fraction(0), other, Fraction(1))
        if point is None:
            continue
        if not all(
            _exact_point_relation_satisfied(constraint, point)
            for constraint in alternative
            if constraint is not removable_relation
        ):
            continue
        points.add(point)
    return tuple(sorted(points))


def _affine_operation(
    form: _ExactAffineForm, scalar: Fraction, operator: ast.operator
) -> _ExactAffineForm | None:
    values: list[Fraction] = []
    for coefficient in form:
        value = _exact_point_arithmetic(coefficient, scalar, operator)
        if value is None:
            return None
        values.append(value)
    return values[0], values[1], values[2]


def _bounded_removable_affine(node: ast.AST) -> _ExactAffineForm | None:
    zero = Fraction(0)
    if isinstance(node, ast.Constant):
        value = _exact_point_literal(node)
        return None if value is None else (value, zero, zero)
    if isinstance(node, ast.Name):
        if node.id == "x":
            return zero, Fraction(1), zero
        if node.id == "y":
            return zero, zero, Fraction(1)
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        form = _bounded_removable_affine(node.operand)
        if form is None or isinstance(node.op, ast.UAdd):
            return form
        return _affine_operation(form, Fraction(-1), ast.Mult())
    if not isinstance(node, ast.BinOp):
        return None
    # Both original operands must be total, even for multiplication/power zero.
    left = _bounded_removable_affine(node.left)
    right = _bounded_removable_affine(node.right)
    if left is None or right is None:
        return None
    if isinstance(node.op, (ast.Add, ast.Sub)):
        values: list[Fraction] = []
        for a, b in zip(left, right):
            value = _exact_point_arithmetic(a, b, node.op)
            if value is None:
                return None
            values.append(value)
        return values[0], values[1], values[2]
    if isinstance(node.op, ast.Mult):
        if right[1:] == (zero, zero):
            return _affine_operation(left, right[0], node.op)
        if left[1:] == (zero, zero):
            return _affine_operation(right, left[0], node.op)
        return None
    if isinstance(node.op, ast.Div):
        if right[1:] != (zero, zero) or right[0] == 0:
            return None
        return _affine_operation(left, right[0], node.op)
    if isinstance(node.op, ast.Pow) and right[1:] == (zero, zero):
        if right[0] == 0:
            return Fraction(1), zero, zero
        if right[0] == 1:
            return left
        if left[1:] == (zero, zero):
            value = _exact_point_arithmetic(left[0], right[0], node.op)
            return None if value is None else (value, zero, zero)
    return None


def _exact_affine_intersection(
    left: ast.AST,
    left_value: Fraction,
    right: ast.AST,
    right_value: Fraction,
) -> tuple[Fraction, Fraction] | None:
    if not _removable_roots_bounded((left, right)) or not all(
        _exact_point_fraction_bounded(v) for v in (left_value, right_value)
    ):
        return None
    left_form = _bounded_removable_affine(left)
    right_form = _bounded_removable_affine(right)
    if left_form is None or right_form is None:
        return None
    lc, lx, ly = left_form
    rc, rx, ry = right_form
    a = _exact_point_arithmetic(lx, ry, ast.Mult())
    b = _exact_point_arithmetic(ly, rx, ast.Mult())
    if a is None or b is None:
        return None
    determinant = _exact_point_arithmetic(a, b, ast.Sub())
    if determinant is None or determinant == 0:
        return None
    lt = _exact_point_arithmetic(left_value, lc, ast.Sub())
    rt = _exact_point_arithmetic(right_value, rc, ast.Sub())
    if lt is None or rt is None:
        return None
    points: list[Fraction] = []
    for first, second, third, fourth in ((lt, ry, ly, rt), (lx, rt, lt, rx)):
        a = _exact_point_arithmetic(first, second, ast.Mult())
        b = _exact_point_arithmetic(third, fourth, ast.Mult())
        if a is None or b is None:
            return None
        numerator = _exact_point_arithmetic(a, b, ast.Sub())
        if numerator is None:
            return None
        value = _exact_point_arithmetic(numerator, determinant, ast.Div())
        if value is None:
            return None
        points.append(value)
    return points[0], points[1]
