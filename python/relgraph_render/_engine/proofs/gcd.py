# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast
import math
from fractions import Fraction
from functools import lru_cache

from ..evaluation.context import _IntervalOps
from ..formulas.model import (
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _Relation,
    _exact_linear_form,
    _is_name,
)
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary


_GCD_RATIONAL_SECTION_MAX_DENOMINATOR = 4096

_GCD_RATIONAL_SECTION_MAX_NUMERATORS = 4096

_GCD_CONSTANT_MAX_NODES = 128

_GCD_CONSTANT_MAX_BITS = 4096


@lru_cache(maxsize=8192)
def _gcd_proof_constant(node: ast.AST) -> Fraction | None:
    """Certify a total rational constant within a local allocation budget.

    Tupper 2.7.3 / paper 3: a rounded unit or threshold changes the GCD proof.
    Check each child before reusing exact affine folding for its parent;
    unsupported syntax and exhausted budgets leave the ordinary evaluator.
    """
    for count, _ in enumerate(ast.walk(node), start=1):
        if count > _GCD_CONSTANT_MAX_NODES:
            return None

    def visit(candidate: ast.AST) -> Fraction | None:
        if isinstance(candidate, ast.Constant):
            if isinstance(candidate.value, int):
                if candidate.value.bit_length() > _GCD_CONSTANT_MAX_BITS:
                    return None
            elif not isinstance(candidate.value, float) or not math.isfinite(
                candidate.value
            ):
                return None
            # Decimal annotations are already exact integers; bound them
            # before constructing another Fraction in the shared folder.
            for attribute in (
                _EXACT_DECIMAL_NUMERATOR_ATTR,
                _EXACT_DECIMAL_DENOMINATOR_ATTR,
            ):
                part = getattr(candidate, attribute, None)
                if isinstance(part, int) and part.bit_length() > _GCD_CONSTANT_MAX_BITS:
                    return None
        elif isinstance(candidate, ast.UnaryOp) and isinstance(
            candidate.op,
            (ast.UAdd, ast.USub),
        ):
            if visit(candidate.operand) is None:
                return None
        elif isinstance(candidate, ast.BinOp) and isinstance(
            candidate.op,
            (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow),
        ):
            if visit(candidate.left) is None or visit(candidate.right) is None:
                return None
        else:
            return None
        form = _exact_linear_form(candidate)
        if form is None:
            return None
        value = form[0]  # Admitted syntax contains no variable or named leaves.
        if (
            max(value.numerator.bit_length(), value.denominator.bit_length())
            > _GCD_CONSTANT_MAX_BITS
        ):
            return None
        return value

    return visit(node)


def _gcd_x_one_relation_state(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> Ternary | None:
    """Classify a source-grounded ``y = gcd(x, 1)`` section when possible.

    With the real-valued GCD convention described in Tupper's thesis,
    a positive value of gcd(x, 1) is 1/n only when x=m/n in
    lowest terms.  Irrational x contributes the zero branch, so a box touching
    y=0 is marked present only when x has nonzero width. If denominator or
    numerator enumeration becomes large it returns None and leaves the
    ordinary interval evaluator conservative.
    """
    if relation.operator not in {"=", "=="}:
        return None
    if _is_name(relation.left, "y"):
        gcd_node = relation.right
    elif _is_name(relation.right, "y"):
        gcd_node = relation.left
    else:
        return None
    if not (
        isinstance(gcd_node, ast.Call)
        and isinstance(gcd_node.func, ast.Name)
        and gcd_node.func.id == "gcd"
        and len(gcd_node.args) == 2
        and not gcd_node.keywords
    ):
        return None
    first, second = gcd_node.args
    if _is_name(first, "x") and _gcd_proof_constant(second) == 1:
        pass
    elif _is_name(second, "x") and _gcd_proof_constant(first) == 1:
        pass
    else:
        return None

    if ops.is_empty(x) or ops.is_empty(y):
        return Ternary.ABSENT
    if y.hi < 0.0:
        return Ternary.ABSENT
    if y.lo <= 0.0:
        # The y=0 branch includes irrational x. A non-point x interval always
        # contains such a value, so this is a sound pixel existence proof.
        return Ternary.PRESENT if x.lo < x.hi else None
    if not all(math.isfinite(value) for value in (x.lo, x.hi, y.lo, y.hi)):
        return None

    y_lo = Fraction(y.lo)
    y_hi = Fraction(y.hi)
    denominator_min = max(1, math.ceil(Fraction(1, 1) / y_hi))
    denominator_max = math.floor(Fraction(1, 1) / y_lo)
    if denominator_max < denominator_min:
        return Ternary.ABSENT
    if denominator_max > _GCD_RATIONAL_SECTION_MAX_DENOMINATOR:
        return None

    x_lo = Fraction(x.lo)
    x_hi = Fraction(x.hi)
    for denominator in range(denominator_min, denominator_max + 1):
        numerator_min = math.ceil(x_lo * denominator)
        numerator_max = math.floor(x_hi * denominator)
        if numerator_max < numerator_min:
            continue
        if numerator_max - numerator_min + 1 > _GCD_RATIONAL_SECTION_MAX_NUMERATORS:
            return None
        if any(
            math.gcd(numerator, denominator) == 1
            for numerator in range(numerator_min, numerator_max + 1)
        ):
            return Ternary.PRESENT
    return Ternary.ABSENT


def _gcd_xy_greater_than_constant_relation(
    relation: _Relation,
) -> Fraction | None:
    """Return the positive threshold in ``gcd(x,y) > threshold``.

    Tupper describes GCD as the greatest common real-valued divisor.
    Under that convention every
    positive value has the form ``d`` at ``(x,y) = d*(m,n)``, where ``d > 0``
    and ``(m,n)`` is a primitive integer direction. A positive lower bound on
    ``d`` makes the relevant directions finite on every bounded box.
    """

    if relation.operator == ">":
        gcd_node = relation.left
        threshold_node = relation.right
    elif relation.operator == "<":
        gcd_node = relation.right
        threshold_node = relation.left
    else:
        return None
    if not (
        isinstance(gcd_node, ast.Call)
        and isinstance(gcd_node.func, ast.Name)
        and gcd_node.func.id == "gcd"
        and len(gcd_node.args) == 2
        and not gcd_node.keywords
        and _is_name(gcd_node.args[0], "x")
        and _is_name(gcd_node.args[1], "y")
    ):
        return None
    threshold = _gcd_proof_constant(threshold_node)
    return threshold if threshold is not None and threshold > 0 else None
