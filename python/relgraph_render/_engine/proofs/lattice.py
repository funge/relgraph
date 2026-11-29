# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Contained exact-quarter candidates and bounded shared-point truth certificates."""

from __future__ import annotations
import ast
from dataclasses import dataclass
from fractions import Fraction
from typing import cast
import math
from ..evaluation.context import _EvalResult, _IntervalOps
from ..formulas.model import (
    _Formula,
    _Relation,
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
)
from ..formulas.lattice import (
    _joint_point_formula_eligible,
    _point_relations_resources,
    _point_relations_node_budget,
)
from ..intervals.kernel import _CInterval
from .relation_policy import _relation_sample_satisfies

_MAX_LATTICE_POINTS = 25
_MAX_LATTICE_BITS = 4096


@dataclass(frozen=True)
class _JointPointSearchResult:
    point: tuple[float, float] | None = None
    candidates: int = 0
    evaluations: int = 0
    relations: int = 0
    stop_reason: str = "geometry"


def _exact_quarter_axis(value: _CInterval) -> tuple[float, ...]:
    if (
        not math.isfinite(value.lo)
        or not math.isfinite(value.hi)
        or value.lo > value.hi
    ):
        return ()
    lo, hi = Fraction(value.lo), Fraction(value.hi)
    if (
        max(
            lo.numerator.bit_length() + hi.denominator.bit_length(),
            hi.numerator.bit_length() + lo.denominator.bit_length(),
        )
        + 3
        > _MAX_LATTICE_BITS
    ):
        return ()
    points: list[float] = []
    for index in range(5):
        # Round the exact weighted coordinate once, with Python's nearest-even
        # Fraction conversion. Endpoints belong to this already-contained box.
        candidate = float((lo * (4 - index) + hi * index) / 4)
        if (
            math.isfinite(candidate)
            and value.lo <= candidate <= value.hi
            and (not points or candidate != points[-1])
        ):
            points.append(candidate)
    return tuple(points)


def _exact_quarter_points(
    x: _CInterval, y: _CInterval
) -> tuple[tuple[float, float], ...]:
    return tuple(
        (px, py) for py in _exact_quarter_axis(y) for px in _exact_quarter_axis(x)
    )


def _joint_point_lattice_witness(
    formula: _Formula, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _JointPointSearchResult:
    if not _joint_point_formula_eligible(formula):
        return _JointPointSearchResult(stop_reason="admission")
    points = _exact_quarter_points(x, y)
    if not points:
        return _JointPointSearchResult()
    evaluations = relations = 0
    for px, py in points:
        if evaluations >= _MAX_LATTICE_POINTS:
            return _JointPointSearchResult(
                None, len(points), evaluations, relations, "point_budget"
            )
        evaluations += 1
        point_x, point_y = ops.point(px), ops.point(py)
        cache: dict[str, _EvalResult] = {}
        # One point and one local scalar cache for every conjunct/alternative.
        # Deliberately bypass the unbounded formula-level decimal specialization.
        for alternative in formula.alternatives:
            satisfied = True
            for relation in alternative:
                relations += 1
                if not _relation_sample_satisfies(
                    relation, ops, point_x, point_y, eval_cache=cache
                ):
                    satisfied = False
                    break
            if satisfied:
                return _JointPointSearchResult(
                    (px, py), len(points), evaluations, relations, "witness"
                )
    guided = _affine_guided_point_witness(formula, x, y, ops, excluded_points=points)
    return _JointPointSearchResult(
        guided.point,
        len(points) + guided.candidates,
        evaluations + guided.evaluations,
        relations + guided.relations,
        "witness" if guided.point is not None else "exhausted",
    )


@dataclass(frozen=True)
class _AffineGuardPointResult:
    point: tuple[float, float] | None = None
    original_alternative_index: int | None = None
    candidates: int = 0
    relation_checks: int = 0
    stop_reason: str = "admission"


def _bounded_fraction_compare(left: Fraction, right: Fraction) -> int | None:
    if (
        max(
            abs(left.numerator).bit_length() + right.denominator.bit_length(),
            abs(right.numerator).bit_length() + left.denominator.bit_length(),
        )
        + 1
        > _MAX_LATTICE_BITS
    ):
        return None
    return (left > right) - (left < right)


def _affine_guard_coordinate(
    lower: Fraction, upper: Fraction, lower_strict: bool, upper_strict: bool
) -> float | None:
    comparison = _bounded_fraction_compare(lower, upper)
    if (
        comparison is None
        or comparison > 0
        or (comparison == 0 and (lower_strict or upper_strict))
    ):
        return None
    if (
        max(
            abs(lower.numerator).bit_length() + upper.denominator.bit_length(),
            abs(upper.numerator).bit_length() + lower.denominator.bit_length(),
            lower.denominator.bit_length() + upper.denominator.bit_length(),
        )
        + 3
        > _MAX_LATTICE_BITS
    ):
        return None
    value = float((lower + upper) / 2)
    if not math.isfinite(value):
        return None
    exact = Fraction(value)
    lo = _bounded_fraction_compare(exact, lower)
    hi = _bounded_fraction_compare(exact, upper)
    if lo is None or hi is None:
        return None
    if lo < 0 or (lo == 0 and lower_strict):
        value = math.nextafter(value, math.inf)
    elif hi > 0 or (hi == 0 and upper_strict):
        value = math.nextafter(value, -math.inf)
    if not math.isfinite(value):
        return None
    exact = Fraction(value)
    lo = _bounded_fraction_compare(exact, lower)
    hi = _bounded_fraction_compare(exact, upper)
    if lo is None or hi is None or lo < 0 or hi > 0:
        return None
    if (lo == 0 and lower_strict) or (hi == 0 and upper_strict):
        return None
    return value


@dataclass
class _AffineAxisBounds:
    lower: Fraction
    upper: Fraction
    lower_strict: bool = False
    upper_strict: bool = False
    lower_nonbinary: bool = False
    upper_nonbinary: bool = False


def _affine_guard_candidate(
    alternative: tuple[_Relation, ...], x: _CInterval, y: _CInterval
) -> tuple[float, float] | None:
    bounds = [
        _AffineAxisBounds(Fraction(x.lo), Fraction(x.hi)),
        _AffineAxisBounds(Fraction(y.lo), Fraction(y.hi)),
    ]
    for relation in alternative:
        if relation.operator not in {"<", "<=", ">", ">="}:
            continue
        residual = relation.exact_linear_residual
        if residual is None:
            continue
        constant, x_coefficient, y_coefficient = residual
        if any(
            not isinstance(coefficient, Fraction)
            or max(
                abs(coefficient.numerator).bit_length(),
                coefficient.denominator.bit_length(),
            )
            > _MAX_LATTICE_BITS
            for coefficient in residual
        ):
            return None
        if bool(x_coefficient) == bool(y_coefficient):
            continue
        axis, scale = (0, x_coefficient) if x_coefficient else (1, y_coefficient)
        if (
            max(
                abs(constant.numerator).bit_length() + scale.denominator.bit_length(),
                constant.denominator.bit_length() + abs(scale.numerator).bit_length(),
            )
            + 1
            > _MAX_LATTICE_BITS
        ):
            return None
        root = -constant / scale
        lower = relation.operator in {">", ">="}
        if scale.numerator < 0:
            lower = not lower
        strict = relation.operator in {"<", ">"}
        bound = bounds[axis]
        current = bound.lower if lower else bound.upper
        comparison = _bounded_fraction_compare(root, current)
        if comparison is None:
            return None
        stronger = comparison > 0 if lower else comparison < 0
        if not stronger and comparison != 0:
            continue
        try:
            rounded = float(root)
        except OverflowError:
            return None
        if not math.isfinite(rounded):
            return None
        exact_comparison = _bounded_fraction_compare(Fraction(rounded), root)
        if exact_comparison is None:
            return None
        nonbinary = exact_comparison != 0
        if lower:
            if stronger:
                bound.lower, bound.lower_strict = root, strict
                bound.lower_nonbinary = nonbinary
            else:
                bound.lower_strict |= strict
        else:
            if stronger:
                bound.upper, bound.upper_strict = root, strict
                bound.upper_nonbinary = nonbinary
            else:
                bound.upper_strict |= strict
    if not any(b.lower_nonbinary or b.upper_nonbinary for b in bounds):
        return None
    points: list[float] = []
    for bound in bounds:
        point = _affine_guard_coordinate(
            bound.lower, bound.upper, bound.lower_strict, bound.upper_strict
        )
        if point is None:
            return None
        points.append(point)
    return points[0], points[1]


def _exact_affine_guard_witness(
    formula: _Formula, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _AffineGuardPointResult:
    """Hints choose one dyadic pair; only original scalar truth certifies it."""
    if (
        not 1 <= len(formula.alternatives) <= 8
        or not all(math.isfinite(v) for v in (x.lo, x.hi, y.lo, y.hi))
        or x.lo > x.hi
        or y.lo > y.hi
    ):
        return _AffineGuardPointResult()
    relations: list[_Relation] = []
    for alternative in formula.alternatives:
        if not alternative or len(relations) + len(alternative) > 16:
            return _AffineGuardPointResult()
        relations.extend(alternative)
    # Whole optional admission is bounded before any Fraction candidate work.
    if not _point_relations_node_budget(relations, max_nodes=256):
        return _AffineGuardPointResult()
    if not formula.supports_subpixel_sample_solution():
        return _AffineGuardPointResult()
    candidates = checks = 0
    for index, alternative in enumerate(formula.alternatives):
        if not _point_relations_resources(alternative, max_nodes=256):
            continue
        candidate = _affine_guard_candidate(alternative, x, y)
        if candidate is None:
            continue
        candidates += 1
        px, py = candidate
        if not (x.lo <= px <= x.hi and y.lo <= py <= y.hi):
            continue
        point_x, point_y = ops.point(px), ops.point(py)
        cache: dict[str, _EvalResult] = {}
        satisfied = True
        for relation in alternative:
            checks += 1
            if not _relation_sample_satisfies(
                relation, ops, point_x, point_y, eval_cache=cache
            ):
                satisfied = False
                break
        if satisfied:
            return _AffineGuardPointResult(
                candidate, index, candidates, checks, "witness"
            )
    return _AffineGuardPointResult(None, None, candidates, checks, "exhausted")


@dataclass(frozen=True)
class _ExactRationalAnchor:
    relation_index: int
    axis: str
    root: Fraction


@dataclass(frozen=True)
class _ExactRationalPointResult:
    point: tuple[Fraction, Fraction] | None = None
    original_alternative_index: int | None = None
    anchors: tuple[_ExactRationalAnchor, ...] = ()
    hints: int = 0
    candidates: int = 0
    relation_checks: int = 0
    stop_reason: str = "admission"


def _exact_point_fraction_bounded(value: Fraction) -> bool:
    return (
        max(abs(value.numerator).bit_length(), value.denominator.bit_length())
        <= _MAX_LATTICE_BITS
    )


def _exact_point_literal(node: ast.Constant) -> Fraction | None:
    if type(node.value) not in (int, float):
        return None
    if type(node.value) is int and abs(node.value).bit_length() > _MAX_LATTICE_BITS:
        return None
    numerator = getattr(node, _EXACT_DECIMAL_NUMERATOR_ATTR, None)
    denominator = getattr(node, _EXACT_DECIMAL_DENOMINATOR_ATTR, None)
    if numerator is not None or denominator is not None:
        if (
            type(numerator) is not int
            or type(denominator) is not int
            or denominator <= 0
            or max(abs(numerator).bit_length(), denominator.bit_length())
            > _MAX_LATTICE_BITS
        ):
            return None
        return Fraction(numerator, denominator)
    if type(node.value) is int:
        if abs(node.value).bit_length() > _MAX_LATTICE_BITS:
            return None
        return Fraction(node.value)
    if type(node.value) is float and math.isfinite(node.value):
        return Fraction(node.value)
    return None


def _exact_point_arithmetic(
    left: Fraction, right: Fraction, operator: ast.operator
) -> Fraction | None:
    if not (
        _exact_point_fraction_bounded(left) and _exact_point_fraction_bounded(right)
    ):
        return None
    ln, ld = abs(left.numerator).bit_length(), left.denominator.bit_length()
    rn, rd = abs(right.numerator).bit_length(), right.denominator.bit_length()
    if isinstance(operator, (ast.Add, ast.Sub)):
        required = max(ln + rd, rn + ld, ld + rd) + 1
    elif isinstance(operator, ast.Mult):
        required = max(ln + rn, ld + rd)
    elif isinstance(operator, ast.Div):
        if not right:
            return None
        required = max(ln + rd, ld + rn)
    elif isinstance(operator, ast.Pow):
        if right.denominator != 1 or not 0 <= right.numerator <= 8:
            return None
        required = max(1, ln * right.numerator, ld * right.numerator)
    else:
        return None
    if required > _MAX_LATTICE_BITS:
        return None
    if isinstance(operator, ast.Add):
        result = left + right
    elif isinstance(operator, ast.Sub):
        result = left - right
    elif isinstance(operator, ast.Mult):
        result = left * right
    elif isinstance(operator, ast.Div):
        result = left / right
    else:
        result = left**right.numerator
    return result if _exact_point_fraction_bounded(result) else None


def _exact_point_eval(
    node: ast.AST, point: tuple[Fraction, Fraction]
) -> Fraction | None:
    """Evaluate original operands at one exact pair; metadata never supplies truth."""
    if isinstance(node, ast.Constant):
        return _exact_point_literal(node)
    if isinstance(node, ast.Name):
        return point[0] if node.id == "x" else point[1] if node.id == "y" else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _exact_point_eval(node.operand, point)
        return (
            None
            if value is None
            else -value
            if isinstance(node.op, ast.USub)
            else value
        )
    if isinstance(node, ast.BinOp):
        # Evaluate BOTH original operands, including the base of a zero power.
        left = _exact_point_eval(node.left, point)
        right = _exact_point_eval(node.right, point)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Pow) and (
            not isinstance(node.right, ast.Constant)
            or type(node.right.value) is not int
            or not 0 <= node.right.value <= 8
            or right.denominator != 1
            or right.numerator != node.right.value
        ):
            return None
        return _exact_point_arithmetic(left, right, node.op)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"abs", "floor", "ceil"}
        and not node.keywords
        and len(node.args) == 1
    ):
        value = _exact_point_eval(node.args[0], point)
        if value is None:
            return None
        if node.func.id == "abs":
            return abs(value)
        integer = (
            value.numerator // value.denominator
            if node.func.id == "floor"
            else -((-value.numerator) // value.denominator)
        )
        return Fraction(integer)
    return None


def _exact_point_relation_satisfied(
    relation: _Relation, point: tuple[Fraction, Fraction]
) -> bool:
    left = _exact_point_eval(relation.left, point)
    right = _exact_point_eval(relation.right, point)
    if left is None or right is None:
        return False
    comparison = _bounded_fraction_compare(left, right)
    if comparison is None:
        return False
    if relation.operator in {"=", "=="}:
        return comparison == 0
    if relation.operator == "!=":
        return comparison != 0
    if relation.operator == "<":
        return comparison < 0
    if relation.operator == "<=":
        return comparison <= 0
    if relation.operator == ">":
        return comparison > 0
    if relation.operator == ">=":
        return comparison >= 0
    return False


def _exact_rational_equality_witness(
    formula: _Formula, x: _CInterval, y: _CInterval
) -> _ExactRationalPointResult:
    """A residual suggests a point; the complete original alternative certifies it."""
    if (
        not 1 <= len(formula.alternatives) <= 8
        or not all(math.isfinite(v) for v in (x.lo, x.hi, y.lo, y.hi))
        or x.lo > x.hi
        or y.lo > y.hi
    ):
        return _ExactRationalPointResult()
    relations: list[_Relation] = []
    for alternative in formula.alternatives:
        if not alternative or len(relations) + len(alternative) > 16:
            return _ExactRationalPointResult()
        relations.extend(alternative)
    if not _point_relations_node_budget(relations, max_nodes=256):
        return _ExactRationalPointResult()
    bounds = ((Fraction(x.lo), Fraction(x.hi)), (Fraction(y.lo), Fraction(y.hi)))
    hints = candidates = checks = 0
    for index, alternative in enumerate(formula.alternatives):
        coordinates: list[Fraction | None] = [None, None]
        anchors: list[_ExactRationalAnchor] = []
        nonbinary = False
        declined = False
        for relation_index, relation in enumerate(alternative):
            if relation.operator not in {"=", "=="}:
                continue
            hints += 1
            residual = relation.exact_linear_residual
            if residual is None:
                continue
            constant, x_coefficient, y_coefficient = residual
            if not all(
                isinstance(v, Fraction) and _exact_point_fraction_bounded(v)
                for v in residual
            ):
                declined = True
                break
            if bool(x_coefficient) == bool(y_coefficient):
                continue
            axis, coefficient = (
                (0, x_coefficient) if x_coefficient else (1, y_coefficient)
            )
            if coordinates[axis] is not None:
                continue
            root = _exact_point_arithmetic(-constant, coefficient, ast.Div())
            if root is None:
                declined = True
                break
            lo = _bounded_fraction_compare(root, bounds[axis][0])
            hi = _bounded_fraction_compare(root, bounds[axis][1])
            if lo is None or hi is None or lo < 0 or hi > 0:
                declined = True
                break
            rounded = float(root)
            comparison = _bounded_fraction_compare(root, Fraction(rounded))
            if comparison is None:
                declined = True
                break
            nonbinary |= comparison != 0
            coordinates[axis] = root
            anchors.append(_ExactRationalAnchor(relation_index, "xy"[axis], root))
        if declined or not nonbinary:
            continue
        for axis in range(2):
            if coordinates[axis] is None:
                total = _exact_point_arithmetic(
                    bounds[axis][0], bounds[axis][1], ast.Add()
                )
                coordinates[axis] = (
                    None
                    if total is None
                    else _exact_point_arithmetic(total, Fraction(2), ast.Div())
                )
        px, py = coordinates
        if px is None or py is None:
            continue
        point = px, py
        candidates += 1
        satisfied = True
        for relation in alternative:
            checks += 1
            if not _exact_point_relation_satisfied(relation, point):
                satisfied = False
                break
        if satisfied:
            return _ExactRationalPointResult(
                point, index, tuple(anchors), hints, candidates, checks, "witness"
            )
    return _ExactRationalPointResult(
        hints=hints,
        candidates=candidates,
        relation_checks=checks,
        stop_reason="exhausted",
    )


@dataclass(frozen=True)
class _ExactRationalAffineResult:
    point: tuple[Fraction, Fraction] | None = None
    original_alternative_index: int | None = None
    equality_indexes: tuple[int, ...] = ()
    coefficient_rows: tuple[tuple[Fraction, Fraction, Fraction], ...] = ()
    rank: int = 0
    hints: int = 0
    candidates: int = 0
    relation_checks: int = 0
    stop_reason: str = "admission"


def _oblique_rational_candidate(
    rows: list[tuple[int, tuple[Fraction, Fraction, Fraction]]],
    bounds: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]],
    *,
    require_nonbinary: bool = True,
) -> tuple[tuple[Fraction, Fraction], tuple[int, ...], int] | None:
    """Affine rows suggest geometry only; original predicates supply truth."""
    pivot = next((row for row in rows if row[1][1] and row[1][2]), None)
    if pivot is None:
        return None
    pivot_index, (c, a, b) = pivot
    independent = None
    determinant = None
    for index, (other_c, other_a, other_b) in rows:
        if index == pivot_index:
            continue
        left = _exact_point_arithmetic(a, other_b, ast.Mult())
        right = _exact_point_arithmetic(other_a, b, ast.Mult())
        if left is None or right is None:
            return None
        d = _exact_point_arithmetic(left, right, ast.Sub())
        if d is None:
            return None
        if d:
            independent = index, (other_c, other_a, other_b)
            determinant = d
            break
    if independent is not None and determinant is not None:
        index, (other_c, other_a, other_b) = independent
        left = _exact_point_arithmetic(b, other_c, ast.Mult())
        right = _exact_point_arithmetic(c, other_b, ast.Mult())
        bottom = _exact_point_arithmetic(c, other_a, ast.Mult())
        top = _exact_point_arithmetic(a, other_c, ast.Mult())
        if left is None or right is None or bottom is None or top is None:
            return None
        nx = _exact_point_arithmetic(left, right, ast.Sub())
        ny = _exact_point_arithmetic(bottom, top, ast.Sub())
        if nx is None or ny is None:
            return None
        px = _exact_point_arithmetic(nx, determinant, ast.Div())
        py = _exact_point_arithmetic(ny, determinant, ast.Div())
        indexes, rank = (pivot_index, index), 2
    else:
        preimages: list[Fraction] = []
        for endpoint in bounds[0]:
            product = _exact_point_arithmetic(a, endpoint, ast.Mult())
            if product is None:
                return None
            numerator = _exact_point_arithmetic(-c, product, ast.Sub())
            if numerator is None:
                return None
            value = _exact_point_arithmetic(numerator, b, ast.Div())
            if value is None:
                return None
            preimages.append(value)
        order = _bounded_fraction_compare(preimages[0], preimages[1])
        if order is None:
            return None
        lower, upper = preimages if order <= 0 else preimages[::-1]
        lo = _bounded_fraction_compare(lower, bounds[1][0])
        hi = _bounded_fraction_compare(upper, bounds[1][1])
        if lo is None or hi is None:
            return None
        lower = bounds[1][0] if lo < 0 else lower
        upper = bounds[1][1] if hi > 0 else upper
        overlap = _bounded_fraction_compare(lower, upper)
        if overlap is None or overlap > 0:
            return None
        total = _exact_point_arithmetic(lower, upper, ast.Add())
        if total is None:
            return None
        py = _exact_point_arithmetic(total, Fraction(2), ast.Div())
        if py is None:
            return None
        product = _exact_point_arithmetic(b, py, ast.Mult())
        if product is None:
            return None
        numerator = _exact_point_arithmetic(-c, product, ast.Sub())
        if numerator is None:
            return None
        px = _exact_point_arithmetic(numerator, a, ast.Div())
        indexes, rank = (pivot_index,), 1
    if px is None or py is None:
        return None
    nonbinary = False
    for coordinate, (lower, upper) in zip((px, py), bounds):
        lo = _bounded_fraction_compare(coordinate, lower)
        hi = _bounded_fraction_compare(coordinate, upper)
        if lo is None or hi is None or lo < 0 or hi > 0:
            return None
        rounded = float(coordinate)
        if not math.isfinite(rounded):
            return None
        comparison = _bounded_fraction_compare(coordinate, Fraction(rounded))
        if comparison is None:
            return None
        nonbinary |= comparison != 0
    return ((px, py), indexes, rank) if nonbinary or not require_nonbinary else None


def _exact_rational_affine_witness(
    formula: _Formula, x: _CInterval, y: _CInterval
) -> _ExactRationalAffineResult:
    """One bounded oblique candidate per original alternative, PRESENT only."""
    if (
        not 1 <= len(formula.alternatives) <= 8
        or not all(math.isfinite(v) for v in (x.lo, x.hi, y.lo, y.hi))
        or x.lo > x.hi
        or y.lo > y.hi
    ):
        return _ExactRationalAffineResult()
    relations: list[_Relation] = []
    for alternative in formula.alternatives:
        if not alternative or len(relations) + len(alternative) > 16:
            return _ExactRationalAffineResult()
        relations.extend(alternative)
    if not _point_relations_node_budget(relations, max_nodes=256):
        return _ExactRationalAffineResult()
    bounds = ((Fraction(x.lo), Fraction(x.hi)), (Fraction(y.lo), Fraction(y.hi)))
    hints = candidates = checks = 0
    for alternative_index, alternative in enumerate(formula.alternatives):
        rows: list[tuple[int, tuple[Fraction, Fraction, Fraction]]] = []
        declined = False
        for relation_index, relation in enumerate(alternative):
            if relation.operator not in {"=", "=="}:
                continue
            hints += 1
            residual = relation.exact_linear_residual
            if residual is None:
                continue
            if (
                not isinstance(residual, tuple)
                or len(residual) != 3
                or not all(
                    isinstance(value, Fraction) and _exact_point_fraction_bounded(value)
                    for value in residual
                )
            ):
                declined = True
                break
            rows.append((relation_index, residual))
        if declined:
            continue
        candidate = _oblique_rational_candidate(rows, bounds)
        if candidate is None:
            continue
        point, indexes, rank = candidate
        candidates += 1
        satisfied = True
        for relation in alternative:
            checks += 1
            if not _exact_point_relation_satisfied(relation, point):
                satisfied = False
                break
        if satisfied:
            coefficients = tuple(dict(rows)[index] for index in indexes)
            return _ExactRationalAffineResult(
                point,
                alternative_index,
                indexes,
                coefficients,
                rank,
                hints,
                candidates,
                checks,
                "witness",
            )
    return _ExactRationalAffineResult(
        hints=hints,
        candidates=candidates,
        relation_checks=checks,
        stop_reason="exhausted",
    )


def _affine_guided_candidate(
    alternative: tuple[_Relation, ...],
    x: _CInterval,
    y: _CInterval,
) -> tuple[float, float] | None:
    """Bounded affine hints; no equation or domain truth is inferred here."""
    rows: list[tuple[int, tuple[Fraction, Fraction, Fraction]]] = []
    for index, relation in enumerate(alternative):
        residual = relation.exact_linear_residual
        if relation.operator not in {"=", "=="} or residual is None:
            continue
        if not all(
            isinstance(value, Fraction) and _exact_point_fraction_bounded(value)
            for value in residual
        ):
            return None
        if residual[1] or residual[2]:
            rows.append((index, residual))
    if not rows:
        return None
    bounds = ((Fraction(x.lo), Fraction(x.hi)), (Fraction(y.lo), Fraction(y.hi)))
    if any(row[1][1] and row[1][2] for row in rows):
        result = _oblique_rational_candidate(rows, bounds, require_nonbinary=False)
        if result is None:
            return None
        point = result[0]
    else:
        coordinates: list[Fraction | None] = [None, None]
        for _, (constant, a, b) in rows:
            axis, coefficient = (0, a) if a else (1, b)
            if coordinates[axis] is None:
                coordinates[axis] = _exact_point_arithmetic(
                    -constant, coefficient, ast.Div()
                )
                if coordinates[axis] is None:
                    return None
        for axis, (lower, upper) in enumerate(bounds):
            if coordinates[axis] is None:
                total = _exact_point_arithmetic(lower, upper, ast.Add())
                if total is None:
                    return None
                coordinates[axis] = _exact_point_arithmetic(
                    total, Fraction(2), ast.Div()
                )
        px, py = coordinates
        if px is None or py is None:
            return None
        point = px, py
    rounded: list[float] = []
    for coordinate, (lower, upper) in zip(point, bounds):
        lo = _bounded_fraction_compare(coordinate, lower)
        hi = _bounded_fraction_compare(coordinate, upper)
        if lo is None or hi is None or lo < 0 or hi > 0:
            return None
        # Conversion is a proposal, never a certificate of the rational root.
        value = float(coordinate)
        if not math.isfinite(value) or not float(lower) <= value <= float(upper):
            return None
        rounded.append(value)
    return rounded[0], rounded[1]


def _affine_guided_point_witness(
    formula: _Formula,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    excluded_points: tuple[tuple[float, float], ...] = (),
) -> _JointPointSearchResult:
    """Tupper 4.2.4: every original conjunct must hold at one contained point."""
    if (
        not 1 <= len(formula.alternatives) <= 8
        or not _joint_point_formula_eligible(formula)
        or not all(math.isfinite(v) for v in (x.lo, x.hi, y.lo, y.hi))
        or x.lo > x.hi
        or y.lo > y.hi
    ):
        return _JointPointSearchResult(stop_reason="admission")
    candidates = checks = 0
    for alternative in formula.alternatives:
        if len(alternative) < 2:
            continue
        ops.cooperate()
        candidate = _affine_guided_candidate(alternative, x, y)
        if candidate is None or candidate in excluded_points:
            continue
        px, py = candidate
        if not (
            math.isfinite(px)
            and math.isfinite(py)
            and x.lo <= px <= x.hi
            and y.lo <= py <= y.hi
        ):
            continue
        candidates += 1
        point_x, point_y = ops.point(px), ops.point(py)
        cache: dict[str, _EvalResult] = {}
        for relation in alternative:
            ops.cooperate()
            checks += 1
            if not _relation_sample_satisfies(
                relation, ops, point_x, point_y, eval_cache=cache
            ):
                break
        else:
            return _JointPointSearchResult(
                candidate, candidates, candidates, checks, "witness"
            )
    return _JointPointSearchResult(None, candidates, candidates, checks, "exhausted")


_GCDAffinePointPlan = tuple[Fraction, Fraction, Fraction, Fraction]
_GCD_POINT_CALLS = frozenset(
    {
        "abs",
        "sqrt",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "ln",
        "log2",
        "log10",
        "floor",
        "ceil",
        "mod",
        "gcd",
        "min",
        "max",
    }
)


def _gcd_point_source_admitted(formula: _Formula) -> bool:
    from ..formulas.model import _bounded_numeric_constant, _constant_rational_exponent
    from ..formulas.syntax import _function_accepts_arity

    relations = formula.constraints
    if not formula.alternatives or any(not alt for alt in formula.alternatives):
        return False
    if not 1 <= len(relations) <= 8 or any(
        r.operator not in {"=", "==", "!=", "<", "<=", ">", ">="} for r in relations
    ):
        return False
    pending: list[tuple[ast.AST, int, bool]] = [
        (node, 0, False) for r in relations for node in (r.left, r.right)
    ]
    count = 0
    while pending:
        node, depth, function_name = pending.pop()
        count += 1
        if count > 128 or depth > 24:
            return False
        if isinstance(node, ast.Constant):
            literal = _exact_point_literal(node)
            if (
                literal is None
                or max(literal.numerator.bit_length(), literal.denominator.bit_length())
                > 256
            ):
                return False
        elif isinstance(node, ast.Name):
            if node.id not in (
                _GCD_POINT_CALLS if function_name else {"x", "y", "pi", "e"}
            ):
                return False
        elif isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in _GCD_POINT_CALLS
                or node.keywords
                or not _function_accepts_arity(node.func.id, len(node.args))
            ):
                return False
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                return False
            if isinstance(node.op, ast.Pow):
                exponent = _bounded_numeric_constant(node.right)
                if exponent is None or not (
                    exponent.denominator == 1
                    and abs(exponent.numerator) <= 8
                    or _constant_rational_exponent(node.right) is not None
                ):
                    return False
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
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
            if count + len(pending) >= 128:
                return False
            pending.append(
                (child, depth + 1, isinstance(node, ast.Call) and child is node.func)
            )
    return True


def _gcd_point_affine(node: ast.AST) -> tuple[Fraction, Fraction, Fraction] | None:
    zero = Fraction(0)
    if isinstance(node, ast.Constant):
        value = _exact_point_literal(node)
        return None if value is None else (value, zero, zero)
    if isinstance(node, ast.Name) and node.id in {"x", "y"}:
        return (zero, Fraction(node.id == "x"), Fraction(node.id == "y"))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        form = _gcd_point_affine(node.operand)
        if form is None:
            return None
        return (-form[0], -form[1], -form[2]) if isinstance(node.op, ast.USub) else form
    if not isinstance(node, ast.BinOp):
        return None
    left, right = _gcd_point_affine(node.left), _gcd_point_affine(node.right)
    if left is None or right is None:
        return None
    values: list[Fraction | None]
    if isinstance(node.op, (ast.Add, ast.Sub)):
        values = [_exact_point_arithmetic(a, b, node.op) for a, b in zip(left, right)]
    elif isinstance(node.op, ast.Mult) and right[1:] == (zero, zero):
        values = [_exact_point_arithmetic(v, right[0], node.op) for v in left]
    elif isinstance(node.op, ast.Mult) and left[1:] == (zero, zero):
        values = [_exact_point_arithmetic(v, left[0], node.op) for v in right]
    elif isinstance(node.op, ast.Div) and right[1:] == (zero, zero) and right[0]:
        values = [_exact_point_arithmetic(v, right[0], node.op) for v in left]
    else:
        return None
    if any(
        v is None or max(v.numerator.bit_length(), v.denominator.bit_length()) > 256
        for v in values
    ):
        return None
    return cast(tuple[Fraction, Fraction, Fraction], tuple(values))


def _gcd_affine_point_plan(formula: _Formula) -> _GCDAffinePointPlan | None:
    if not _gcd_point_source_admitted(formula):
        return None
    for r in formula.constraints:
        for root in (r.left, r.right):
            for node in ast.walk(root):
                if (
                    not isinstance(node, ast.Call)
                    or not isinstance(node.func, ast.Name)
                    or node.func.id != "gcd"
                ):
                    continue
                for argument, unit in (node.args, node.args[::-1]):
                    affine, constant = (
                        _gcd_point_affine(argument),
                        _gcd_point_affine(unit),
                    )
                    if (
                        affine is not None
                        and affine[1:] != (0, 0)
                        and constant is not None
                        and constant[1:] == (0, 0)
                        and constant[0]
                    ):
                        return (*affine, abs(constant[0]))
    return None


class _GCDPointBudget(Exception):
    pass


def _gcd_point_arithmetic(a: Fraction, b: Fraction, op: ast.operator) -> Fraction:
    result = _exact_point_arithmetic(a, b, op)
    if result is None:
        raise _GCDPointBudget
    return result


def _gcd_point_inside(value: Fraction, lo: Fraction, hi: Fraction) -> bool:
    first, second = (
        _bounded_fraction_compare(value, lo),
        _bounded_fraction_compare(value, hi),
    )
    if first is None or second is None:
        raise _GCDPointBudget
    return first >= 0 and second <= 0


def _gcd_affine_point_candidates(
    plan: _GCDAffinePointPlan, x: _CInterval, y: _CInterval
) -> tuple[tuple[float, float], ...]:
    if (
        not all(math.isfinite(v) for v in (x.lo, x.hi, y.lo, y.hi))
        or x.lo > x.hi
        or y.lo > y.hi
    ):
        return ()
    if any(
        type(v) is not Fraction
        or max(v.numerator.bit_length(), v.denominator.bit_length()) > 256
        for v in plan
    ):
        return ()
    c, a, b, unit = plan
    if not unit or not (a or b):
        return ()
    add, sub, mul, div = ast.Add(), ast.Sub(), ast.Mult(), ast.Div()
    calc = _gcd_point_arithmetic
    xl, xh, yl, yh = map(Fraction, (x.lo, x.hi, y.lo, y.hi))
    points: list[tuple[float, float]] = []
    try:
        mx, my = (
            calc(calc(xl, xh, add), Fraction(2), div),
            calc(calc(yl, yh, add), Fraction(2), div),
        )
        middle = calc(c, calc(calc(a, mx, mul), calc(b, my, mul), add), add)
        seen_lines: set[Fraction] = set()
        for denominator in range(1, 5):
            step = calc(abs(unit), Fraction(denominator), div)
            quotient = calc(middle, step, div)
            for k in dict.fromkeys((math.floor(quotient), math.ceil(quotient))):
                line = calc(step, Fraction(k), mul)
                if line in seen_lines:
                    continue
                seen_lines.add(line)
                target = calc(line, c, sub)
                vertices: list[tuple[Fraction, Fraction]] = []
                if b:
                    for px in (xl, xh):
                        py = calc(calc(target, calc(a, px, mul), sub), b, div)
                        if _gcd_point_inside(py, yl, yh):
                            vertices.append((px, py))
                if a:
                    for py in (yl, yh):
                        px = calc(calc(target, calc(b, py, mul), sub), a, div)
                        if _gcd_point_inside(px, xl, xh):
                            vertices.append((px, py))
                if not vertices:
                    continue
                sx = sy = Fraction(0)
                for px, py in vertices:
                    sx, sy = calc(sx, px, add), calc(sy, py, add)
                center = (
                    calc(sx, Fraction(len(vertices)), div),
                    calc(sy, Fraction(len(vertices)), div),
                )
                for orientation in (0, 1):
                    if not (b if orientation == 0 else a):
                        continue
                    try:
                        fixed = float(center[orientation])
                        coefficient, solved_coefficient = (
                            (a, b) if orientation == 0 else (b, a)
                        )
                        exact = calc(
                            calc(target, calc(coefficient, Fraction(fixed), mul), sub),
                            solved_coefficient,
                            div,
                        )
                        solved = float(exact)
                    except OverflowError:
                        continue
                    px, py = (fixed, solved) if orientation == 0 else (solved, fixed)
                    if (
                        not math.isfinite(px)
                        or not math.isfinite(py)
                        or Fraction(solved) != exact
                    ):
                        continue
                    if not (
                        _gcd_point_inside(Fraction(px), xl, xh)
                        and _gcd_point_inside(Fraction(py), yl, yh)
                    ):
                        continue
                    actual = calc(
                        calc(a, Fraction(px), mul), calc(b, Fraction(py), mul), add
                    )
                    if actual == target and (px, py) not in points:
                        points.append((px, py))
                        break
    except _GCDPointBudget:
        return ()
    return tuple(points)


def _gcd_affine_point_witness(
    formula: _Formula,
    plan: _GCDAffinePointPlan,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _JointPointSearchResult:
    from ..evaluation.functions.core import _eval_expr_set
    from ..evaluation.comparisons import _compare_eval_sets
    from ..intervals.core import _bool_is_true

    if (
        type(ops) is not _IntervalOps
        or ops._eval_set_scope is not None
        or not _gcd_point_source_admitted(formula)
    ):
        return _JointPointSearchResult(stop_reason="admission")
    points = _gcd_affine_point_candidates(plan, x, y)
    evaluations = relations = 0
    for px, py in points:
        ops.cooperate()
        evaluations += 1
        point_x, point_y = ops.point(px), ops.point(py)
        for alternative in formula.alternatives:
            satisfied = True
            for relation in alternative:
                ops.cooperate()
                relations += 1
                left = _eval_expr_set(relation.left, point_x, point_y, ops)
                right = _eval_expr_set(relation.right, point_x, point_y, ops)
                if not _bool_is_true(
                    _compare_eval_sets(left, right, relation.operator, ops)
                ):
                    satisfied = False
                    break
            if satisfied:
                return _JointPointSearchResult(
                    (px, py), len(points), evaluations, relations, "witness"
                )
    return _JointPointSearchResult(
        None, len(points), evaluations, relations, "exhausted"
    )
