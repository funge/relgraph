# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast

import math

from fractions import (
    Fraction,
)

from ..evaluation.context import (
    _ChartDomain,
    _EvalResult,
    _EvalSet,
    _IntervalOps,
)

from ..evaluation.sets import (
    _eval_set_from_result,
)

from ..evaluation.comparisons import (
    _compare_eval_sets,
)

from ..evaluation.functions.core import (
    _eval_expr_set,
)

from ..formulas.model import (
    _PeriodicAbsTerm,
    _Relation,
    _exact_guard_constant,
    _reverse_comparison_operator,
)

from ..intervals.core import (
    _BOOL_FALSE,
    _BOOL_TRUE,
    _bool_and,
    _bool_is_false,
    _bool_or,
    _fraction_lower_float,
    _fraction_upper_float,
)

from ..intervals.kernel import (
    _CBoolInterval,
    _CInterval,
)


def _periodic_guard_section_boxes(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> tuple[_ChartDomain, ...] | None:
    guard = _positive_scaled_max_guard(relation)
    if guard is None:
        return None
    arguments, threshold, operator = guard
    if operator not in {"<", "<="} or threshold < 0:
        return None

    terms_with_thresholds: list[tuple[_PeriodicAbsTerm, Fraction]] = []
    for argument in arguments:
        decomposition = _periodic_abs_affine_terms(argument)
        if decomposition is None:
            return None
        argument_terms, constant = decomposition
        argument_threshold = threshold - constant
        if argument_threshold < 0 or (argument_threshold == 0 and operator == "<"):
            return ()
        terms_with_thresholds.extend(
            (term, argument_threshold) for term in argument_terms
        )
    if not terms_with_thresholds:
        return None

    x_sections = (x,)
    y_sections = (y,)
    for term, argument_threshold in terms_with_thresholds:
        if term.coefficient <= 0:
            return None
        radius = argument_threshold / term.coefficient
        sections = _periodic_abs_term_preimage_sections(term, radius, x, y, ops)
        if sections is None:
            return None
        if term.axis == "x":
            x_sections = _intersect_axis_sections(x_sections, sections, ops)
            if not x_sections:
                return ()
        else:
            y_sections = _intersect_axis_sections(y_sections, sections, ops)
            if not y_sections:
                return ()

    boxes = tuple(
        _ChartDomain(x_section, y_section)
        for x_section in x_sections
        for y_section in y_sections
    )
    if len(boxes) > 64:
        return None
    return boxes


def _positive_scaled_max_guard(
    relation: _Relation,
) -> tuple[tuple[ast.AST, ...], Fraction, str] | None:
    if relation.operator not in {"<", "<=", ">", ">="}:
        return None
    left_max = _positive_scaled_max_call(relation.left)
    if left_max is not None:
        scale, arguments = left_max
        threshold = _exact_guard_constant(relation.right)
        operator = relation.operator
    else:
        right_max = _positive_scaled_max_call(relation.right)
        if right_max is None:
            return None
        scale, arguments = right_max
        threshold = _exact_guard_constant(relation.left)
        operator = _reverse_comparison_operator(relation.operator)

    if threshold is None or scale <= 0:
        return None
    return (arguments, threshold / scale, operator)


def _periodic_abs_affine_terms(
    node: ast.AST,
) -> tuple[tuple[_PeriodicAbsTerm, ...], Fraction] | None:
    return _scaled_periodic_abs_affine_terms(node, Fraction(1))


def _scaled_periodic_abs_affine_terms(
    node: ast.AST,
    coefficient: Fraction,
) -> tuple[tuple[_PeriodicAbsTerm, ...], Fraction] | None:
    if coefficient < 0:
        return None

    constant = _exact_guard_constant(node)
    if constant is not None:
        return (), coefficient * constant

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _scaled_periodic_abs_affine_terms(node.operand, coefficient)

    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            left = _scaled_periodic_abs_affine_terms(node.left, coefficient)
            right = _scaled_periodic_abs_affine_terms(node.right, coefficient)
            if left is None or right is None:
                return None
            return left[0] + right[0], left[1] + right[1]

        if isinstance(node.op, ast.Sub):
            right_constant = _exact_guard_constant(node.right)
            if right_constant is None:
                return None
            left = _scaled_periodic_abs_affine_terms(node.left, coefficient)
            if left is None:
                return None
            return left[0], left[1] - coefficient * right_constant

        if isinstance(node.op, ast.Mult):
            left_constant = _exact_guard_constant(node.left)
            if left_constant is not None and left_constant >= 0:
                return _scaled_periodic_abs_affine_terms(
                    node.right,
                    coefficient * left_constant,
                )
            right_constant = _exact_guard_constant(node.right)
            if right_constant is not None and right_constant >= 0:
                return _scaled_periodic_abs_affine_terms(
                    node.left,
                    coefficient * right_constant,
                )
            return None

        if isinstance(node.op, ast.Div):
            denominator = _exact_guard_constant(node.right)
            if denominator is None or denominator <= 0:
                return None
            return _scaled_periodic_abs_affine_terms(
                node.left,
                coefficient / denominator,
            )

    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "abs"
        and len(node.args) == 1
        and not node.keywords
    ):
        mod_affine = _mod_axis_unit_affine(node.args[0])
        if mod_affine is None:
            return None
        axis, modulus, offset = mod_affine
        return (_PeriodicAbsTerm(axis, modulus, offset, coefficient),), Fraction(0)

    return None


def _periodic_abs_term_preimage_sections(
    term: _PeriodicAbsTerm,
    radius: Fraction,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> tuple[_CInterval, ...] | None:
    if radius < 0:
        return None
    if term.modulus <= 0:
        return None
    axis_interval = x if term.axis == "x" else y
    if not math.isfinite(axis_interval.lo) or not math.isfinite(axis_interval.hi):
        return None

    residue_lo = max(Fraction(0), -term.offset - radius)
    residue_hi = min(term.modulus, -term.offset + radius)
    if residue_lo > residue_hi:
        return ()

    # Tupper 2.10 / paper 8: pruning needs an outer cover. Plan the
    # closed residue bands exactly, then round only the final endpoints.
    axis_lo, axis_hi = Fraction(axis_interval.lo), Fraction(axis_interval.hi)
    first = math.ceil((axis_lo - residue_hi) / term.modulus)
    last = math.floor((axis_hi - residue_lo) / term.modulus)
    if last - first + 1 > 128:
        return None

    sections: list[_CInterval] = []
    for period in range(first, last + 1):
        lo = _fraction_lower_float(max(axis_lo, period * term.modulus + residue_lo))
        hi = _fraction_upper_float(min(axis_hi, period * term.modulus + residue_hi))
        section = ops.intersect(axis_interval, ops.make(lo, hi))
        if not ops.is_empty(section):
            sections.append(section)
    return tuple(sections)


def _intersect_axis_sections(
    left: tuple[_CInterval, ...],
    right: tuple[_CInterval, ...],
    ops: _IntervalOps,
) -> tuple[_CInterval, ...]:
    intersections: list[_CInterval] = []
    for left_section in left:
        for right_section in right:
            section = ops.intersect(left_section, right_section)
            if not ops.is_empty(section):
                intersections.append(section)
    return tuple(intersections)


def _max_comparison_relation(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _CBoolInterval | None:
    guard = _positive_scaled_max_guard(relation)
    if guard is None:
        return None
    arguments, threshold, operator = guard
    if operator in {"<", "<="}:
        for argument in arguments:
            periodic_comparison = _periodic_mod_guard_comparison(
                argument,
                threshold,
                operator,
                x,
                y,
                ops,
            )
            if periodic_comparison is not None and _bool_is_false(periodic_comparison):
                return _BOOL_FALSE
        return _bool_and(
            *(
                _generic_guard_argument_comparison(
                    argument, threshold, operator, x, y, ops
                )
                for argument in arguments
            )
        )

    # Tupper 2.11 / paper 3: max is strict in every argument. A true
    # disjunct supplies no permission to drop another argument's domain.
    values = tuple(_eval_expr_set(argument, x, y, ops) for argument in arguments)
    threshold_set = _guard_threshold_set(threshold, x, y, ops)
    return _bool_and(
        *(value.defined for value in values),
        _bool_or(
            *(
                _compare_eval_sets(value, threshold_set, operator, ops)
                for value in values
            )
        ),
    )


def _guard_threshold_set(
    threshold: Fraction,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _EvalSet:
    # The exact quotient need not be a binary64 point (e.g. 1/3).
    return _eval_set_from_result(
        _EvalResult(
            ops.make(
                _fraction_lower_float(threshold), _fraction_upper_float(threshold)
            ),
            _BOOL_TRUE,
            True,
            _ChartDomain(x, y),
        ),
        ops,
    )


def _generic_guard_argument_comparison(
    argument: ast.AST,
    threshold: Fraction,
    operator: str,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _CBoolInterval:
    threshold_set = _guard_threshold_set(threshold, x, y, ops)
    return _compare_eval_sets(
        _eval_expr_set(argument, x, y, ops),
        threshold_set,
        operator,
        ops,
    )


def _periodic_mod_guard_comparison(
    argument: ast.AST,
    threshold: Fraction,
    operator: str,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _CBoolInterval | None:
    if operator not in {"<", "<="}:
        return None

    lower_bound = _periodic_mod_guard_lower_bound(argument, x, y, ops)
    if lower_bound is None:
        return None
    if operator == "<" and lower_bound >= threshold:
        return _BOOL_FALSE
    if operator == "<=" and lower_bound > threshold:
        return _BOOL_FALSE
    return None


def _periodic_mod_guard_lower_bound(
    node: ast.AST,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> Fraction | None:
    constant = _exact_guard_constant(node)
    if constant is not None:
        return constant

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _periodic_mod_guard_lower_bound(node.operand, x, y, ops)

    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            left = _periodic_mod_guard_lower_bound(node.left, x, y, ops)
            right = _periodic_mod_guard_lower_bound(node.right, x, y, ops)
            if left is None or right is None:
                return None
            return left + right

        if isinstance(node.op, ast.Mult):
            left_constant = _exact_guard_constant(node.left)
            if left_constant is not None and left_constant >= 0:
                right = _periodic_mod_guard_lower_bound(node.right, x, y, ops)
                return None if right is None else left_constant * right
            right_constant = _exact_guard_constant(node.right)
            if right_constant is not None and right_constant >= 0:
                left = _periodic_mod_guard_lower_bound(node.left, x, y, ops)
                return None if left is None else right_constant * left
            return None

        if isinstance(node.op, ast.Div):
            denominator = _exact_guard_constant(node.right)
            if denominator is None or denominator <= 0:
                return None
            numerator = _periodic_mod_guard_lower_bound(node.left, x, y, ops)
            return None if numerator is None else numerator / denominator

    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "abs"
        and len(node.args) == 1
        and not node.keywords
    ):
        return _periodic_mod_abs_lower_bound(node.args[0], x, y, ops)

    return None


def _periodic_mod_abs_lower_bound(
    node: ast.AST,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> Fraction | None:
    mod_affine = _mod_axis_unit_affine(node)
    if mod_affine is None:
        return None
    axis, modulus, offset = mod_affine
    axis_interval = x if axis == "x" else y
    if not math.isfinite(axis_interval.lo) or not math.isfinite(axis_interval.hi):
        return None

    lo = Fraction(axis_interval.lo)
    hi = Fraction(axis_interval.hi)
    modulus_exact = modulus
    target = -offset
    first_quotient = math.floor(lo / modulus_exact)
    last_quotient = math.floor(hi / modulus_exact)
    if last_quotient - first_quotient >= 2:
        remainder_ranges = ((Fraction(0), modulus_exact),)
    elif first_quotient == last_quotient:
        remainder_ranges = (
            (
                lo - first_quotient * modulus_exact,
                hi - first_quotient * modulus_exact,
            ),
        )
    else:
        remainder_ranges = (
            (lo - first_quotient * modulus_exact, modulus_exact),
            (Fraction(0), hi - last_quotient * modulus_exact),
        )

    lower = min(
        _fraction_distance_to_interval(target, remainder_lo, remainder_hi)
        for remainder_lo, remainder_hi in remainder_ranges
    )
    return lower


def _fraction_distance_to_interval(
    value: Fraction,
    lo: Fraction,
    hi: Fraction,
) -> Fraction:
    if value < lo:
        return lo - value
    if value > hi:
        return value - hi
    return Fraction(0)


def _mod_axis_unit_affine(node: ast.AST) -> tuple[str, Fraction, Fraction] | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "mod"
        and len(node.args) == 2
        and not node.keywords
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id in {"x", "y"}
    ):
        modulus = _exact_guard_constant(node.args[1])
        if modulus is None or modulus == 0:
            return None
        return (node.args[0].id, abs(modulus), Fraction(0))

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.UAdd):
            return _mod_axis_unit_affine(node.operand)
        return None

    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left = _mod_axis_unit_affine(node.left)
        right = _mod_axis_unit_affine(node.right)
        left_constant = _exact_guard_constant(node.left)
        right_constant = _exact_guard_constant(node.right)
        if left is not None and right_constant is not None:
            sign = 1 if isinstance(node.op, ast.Add) else -1
            axis, modulus, offset = left
            return (axis, modulus, offset + sign * right_constant)
        if (
            right is not None
            and left_constant is not None
            and isinstance(node.op, ast.Add)
        ):
            axis, modulus, offset = right
            return (axis, modulus, left_constant + offset)
    return None


def _positive_scaled_max_call(
    node: ast.AST,
) -> tuple[Fraction, tuple[ast.AST, ...]] | None:
    direct = _max_call_arguments(node)
    if direct is not None:
        return (Fraction(1), direct)

    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Mult):
            left_constant = _exact_guard_constant(node.left)
            if left_constant is not None:
                right = _positive_scaled_max_call(node.right)
                if right is None:
                    return None
                scale, arguments = right
                return (left_constant * scale, arguments)
            right_constant = _exact_guard_constant(node.right)
            if right_constant is not None:
                left = _positive_scaled_max_call(node.left)
                if left is None:
                    return None
                scale, arguments = left
                return (right_constant * scale, arguments)
        if isinstance(node.op, ast.Div):
            denominator = _exact_guard_constant(node.right)
            if denominator is None or denominator == 0:
                return None
            numerator = _positive_scaled_max_call(node.left)
            if numerator is None:
                return None
            scale, arguments = numerator
            return (scale / denominator, arguments)
    return None


def _max_call_arguments(node: ast.AST) -> tuple[ast.AST, ...] | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "max"
        and len(node.args) >= 1
        and not node.keywords
    ):
        return tuple(node.args)
    return None
