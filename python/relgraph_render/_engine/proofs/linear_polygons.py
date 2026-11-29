# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Complete necessary polygon unions and original contained presence proofs."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction

from ..evaluation import linear_pieces as pieces
from ..evaluation.context import _IntervalOps
from ..evaluation.functions.core import _eval_expr, _eval_expr_set
from ..formulas.model import _Formula, _Relation
from ..intervals.core import _bool_is_true
from ..intervals.kernel import _CInterval
from ..intervals.linear_bounds import _LinearBounds, _linear_sub
from ..intervals.linear_constraints import (
    _LinearConstraintBudget,
    _LinearConstraintCell,
    _LinearConstraintLimit,
    _LinearHalfplane,
    _constraint_add,
    _constraint_check,
    _constraint_clip,
    _constraint_cmp,
    _constraint_div,
    _constraint_mul,
    _constraint_square,
    _constraint_sub,
    _constraint_value,
)
from .geometry import _midpoint
from .relation_policy import _relation_relation
from .witnesses import _formula_point_sample_satisfies


@dataclass(frozen=True)
class _LinearPolygonCell:
    alternative: int
    geometry: _LinearConstraintCell
    piece: pieces._LinearPiece
    relaxed_guards: tuple[pieces._LinearGuard, ...]


@dataclass(frozen=True)
class _LinearPolygonAlternative:
    relations: tuple[_Relation, ...]
    residual_rows: tuple[tuple[pieces._LinearPieceRelationRow, ...], ...]
    domain_absent: bool = False


@dataclass(frozen=True)
class _LinearPolygonCertificate:
    formula: _Formula
    attempt: pieces._LinearPieceAttempt
    alternatives: tuple[_LinearPolygonAlternative, ...]
    cells: tuple[_LinearPolygonCell, ...]
    budget: _LinearConstraintBudget


@dataclass(frozen=True)
class _LinearPolygonPresence:
    kind: str
    point: tuple[float, float] | None = None
    endpoints: tuple[tuple[float, float], tuple[float, float]] | None = None
    alternative: int | None = None


def _polygon_coefficients(
    values: tuple[float, float, float], budget: _LinearConstraintBudget
) -> tuple[Fraction, Fraction, Fraction]:
    budget.charge("operations", 3)
    return (
        _constraint_check(Fraction(values[0]), budget),
        _constraint_check(Fraction(values[1]), budget),
        _constraint_check(Fraction(values[2]), budget),
    )


def _polygon_negate(
    values: tuple[Fraction, Fraction, Fraction], budget: _LinearConstraintBudget
) -> tuple[Fraction, Fraction, Fraction]:
    return (
        _constraint_mul(values[0], Fraction(-1), budget),
        _constraint_mul(values[1], Fraction(-1), budget),
        _constraint_mul(values[2], Fraction(-1), budget),
    )


def _polygon_piece_bounds(
    piece: pieces._LinearPiece, budget: _LinearConstraintBudget
) -> _LinearBounds:
    bounds = pieces._linear_piece_linear_bounds(piece)
    if bounds is None:
        budget.decline("piece_projection")
    assert bounds is not None
    return bounds


def _polygon_relation_planes(
    bounds: _LinearBounds, operator: str, budget: _LinearConstraintBudget
) -> tuple[tuple[_LinearHalfplane, ...], ...]:
    lo = _polygon_coefficients(bounds.lower, budget)
    hi = _polygon_coefficients(bounds.upper, budget)
    if operator in {"=", "=="}:
        return ((_LinearHalfplane(_polygon_negate(lo, budget)), _LinearHalfplane(hi)),)
    if operator in {"<", "<="}:
        return ((_LinearHalfplane(_polygon_negate(lo, budget), operator == "<"),),)
    if operator in {">", ">="}:
        return ((_LinearHalfplane(hi, operator == ">"),),)
    if operator == "!=":
        return (
            (_LinearHalfplane(_polygon_negate(lo, budget), True),),
            (_LinearHalfplane(hi, True),),
        )
    budget.decline("relation_operator")
    return ()


def _polygon_cover_bounds(
    attempt: pieces._LinearPieceAttempt,
    cover: pieces._LinearPieceCover,
    piece: pieces._LinearPiece,
    budget: _LinearConstraintBudget,
) -> _LinearBounds:
    if not pieces._linear_piece_valid_cover(attempt, cover):
        budget.decline("incomplete_source_cover")
    compatible: list[_LinearBounds] = []
    for child in cover.pieces:
        budget.charge("joins")
        merged = pieces._linear_piece_merge(piece, child, attempt)
        if attempt.decline_reason is not None:
            budget.decline(attempt.decline_reason)
        if merged is not None:
            bounds = pieces._linear_piece_linear_bounds(child)
            if bounds is None:
                budget.decline("guard_source_projection")
            assert bounds is not None
            compatible.append(bounds)
    if not compatible:
        budget.decline("empty_guard_source")
    # The complete source cover covers every original defined point of the row.
    # Assignment-incompatible cells cannot contain that point. At least one of
    # the remaining conditional members therefore applies there; coefficient
    # hulls enclose that member on the nonnegative original monomial basis.
    # This discharges the UNION, never an individual child's cell condition.
    lower = list(compatible[0].lower)
    upper = list(compatible[0].upper)
    for bounds in compatible[1:]:
        for i in range(3):
            if (
                _constraint_cmp(Fraction(bounds.lower[i]), Fraction(lower[i]), budget)
                < 0
            ):
                lower[i] = bounds.lower[i]
            if (
                _constraint_cmp(Fraction(bounds.upper[i]), Fraction(upper[i]), budget)
                > 0
            ):
                upper[i] = bounds.upper[i]
    return _LinearBounds(
        attempt.basis, (lower[0], lower[1], lower[2]), (upper[0], upper[1], upper[2])
    )


def _polygon_guard_planes(
    attempt: pieces._LinearPieceAttempt,
    piece: pieces._LinearPiece,
    budget: _LinearConstraintBudget,
) -> tuple[tuple[_LinearHalfplane, ...], tuple[pieces._LinearGuard, ...]]:
    result: list[_LinearHalfplane] = []
    relaxed: list[pieces._LinearGuard] = []
    for guard in piece.guards:
        # Authenticated section planes may name a derived exact parameter,
        # which deliberately has no AST source node.
        if guard.kind in {"zero", "section"}:
            if not pieces._linear_piece_section_guard_valid(attempt, guard):
                budget.decline("section_guard")
            assert guard.site is not None
            phase = attempt.section_phases[guard.site]
            result.append(
                _LinearHalfplane(
                    phase if guard.choice == 0 else _polygon_negate(phase, budget),
                    guard.choice == 1,
                )
            )
            if len(result) > 28:
                budget.decline("source_halfplanes")
            continue
        if any(key not in attempt.source_nodes for key in guard.sources):
            budget.decline("missing_guard_source")
        if guard.kind == "defined":
            continue
        if guard.kind == "domain":
            if not pieces._linear_piece_domain_guard_valid(attempt, guard):
                budget.decline("domain_guard")
            assert guard.site is not None
            result.append(_LinearHalfplane(attempt.domain_cuts[guard.site].plane))
            if len(result) > 28:
                budget.decline("source_halfplanes")
            continue
        source_bounds = []
        for key in guard.sources:
            cover = pieces._linear_piece_build(attempt, attempt.source_nodes[key])
            if cover is None:
                budget.decline("guard_source_bounds")
            assert cover is not None
            source_bounds.append(_polygon_cover_bounds(attempt, cover, piece, budget))
        if guard.kind == "nonzero":
            relaxed.append(guard)
            continue  # Necessary outer enlargement only; never a presence proof.
        bounds = source_bounds[0]
        if guard.kind == "order":
            if len(source_bounds) != 2:
                budget.decline("order_guard")
            residual = _linear_sub(bounds, source_bounds[1], attempt.ops)
            if residual is None:
                budget.decline("order_bounds")
            assert residual is not None
            result.extend(_polygon_relation_planes(residual, guard.operator, budget)[0])
        else:
            lo = _polygon_coefficients(bounds.lower, budget)
            hi = _polygon_coefficients(bounds.upper, budget)
            cut = _constraint_check(Fraction(guard.cut or 0), budget)
            if guard.kind == "floor":
                result.append(
                    _LinearHalfplane(
                        (_constraint_sub(hi[0], cut, budget), hi[1], hi[2])
                    )
                )
                minus = _polygon_negate(lo, budget)
                result.append(
                    _LinearHalfplane(
                        (
                            _constraint_add(
                                minus[0],
                                _constraint_add(cut, Fraction(1), budget),
                                budget,
                            ),
                            minus[1],
                            minus[2],
                        ),
                        True,
                    )
                )
            elif guard.kind in {"abs", "ln", "sqrt"} and guard.operator in {">=", ">"}:
                result.append(_LinearHalfplane(hi, guard.operator == ">"))
            elif guard.kind == "abs" and guard.operator == "<":
                result.append(_LinearHalfplane(_polygon_negate(lo, budget), True))
            else:
                budget.decline("guard_metadata")
        if len(result) > 28:
            budget.decline("source_halfplanes")
    return tuple(result), tuple(relaxed)


def _linear_polygon_certificate(
    formula: _Formula, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _LinearPolygonCertificate | None:
    if (
        not 1 <= len(formula.alternatives) <= 8
        or sum(len(a) for a in formula.alternatives) > 8
        or any(not alternative for alternative in formula.alternatives)
    ):
        return None
    roots = tuple(
        node
        for alt in formula.alternatives
        for relation in alt
        for node in (relation.left, relation.right)
    )
    attempt = pieces._linear_piece_attempt(
        roots, x, y, ops, require_piece_feature=False
    )
    if attempt is None or x.lo >= x.hi or y.lo >= y.hi:
        return None
    budget = pieces._linear_piece_geometry(attempt)
    attempt.defer_retained = True
    certificate = _linear_polygon_certificate_attempt(formula, attempt, budget)
    if (
        certificate is not None
        and certificate.cells
        and any(
            row.comparison.lo != row.comparison.hi
            for alternative in certificate.alternatives
            for rows in alternative.residual_rows
            for row in rows
        )
        and pieces._linear_piece_enable_retained(attempt)
    ):
        return _linear_polygon_certificate_attempt(formula, attempt, budget)
    return certificate


def _polygon_domain_absent(
    relations: tuple[_Relation, ...],
    attempt: pieces._LinearPieceAttempt,
    budget: _LinearConstraintBudget,
) -> bool:
    """Prove a branch empty from original affine domains, never its presence."""
    owner = pieces._linear_piece_polynomial_owner(attempt)
    memo: dict[ast.AST, pieces._ExactAffine | None] = {}
    domains: list[tuple[ast.AST, bool]] = []
    for relation in relations:
        for root in (relation.left, relation.right):
            for node in ast.walk(root):
                budget.charge("operations")
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id in {"sqrt", "ln"}
                    and len(node.args) == 1
                    and not node.keywords
                ):
                    domains.append((node.args[0], node.func.id == "ln"))
    if not domains:
        return False
    planes: list[_LinearHalfplane] = []

    def phase(form: pieces._ExactAffine) -> tuple[Fraction, Fraction, Fraction]:
        c, dx, dy = form
        xl, xh = map(Fraction, attempt.basis.x)
        yl, yh = map(Fraction, attempt.basis.y)
        return (
            _constraint_add(
                c,
                _constraint_add(
                    _constraint_mul(dx, xl, budget),
                    _constraint_mul(dy, yl, budget),
                    budget,
                ),
                budget,
            ),
            _constraint_mul(dx, _constraint_sub(xh, xl, budget), budget),
            _constraint_mul(dy, _constraint_sub(yh, yl, budget), budget),
        )

    for node, strict in domains:
        form = pieces._linear_piece_exact_phase(node, owner, memo)
        if form is not None:
            planes.append(_LinearHalfplane(phase(form), strict))
    if not planes:
        return False
    for relation in relations:
        # Cached exact affine residual is total on the original defined domain.
        form = relation.exact_linear_residual
        if form is None or relation.operator == "!=":
            continue
        coefficients = phase(form)
        if relation.operator in {"=", "==", ">", ">="}:
            planes.append(_LinearHalfplane(coefficients, relation.operator == ">"))
        if relation.operator in {"=", "==", "<", "<="}:
            planes.append(
                _LinearHalfplane(
                    _polygon_negate(coefficients, budget), relation.operator == "<"
                )
            )
    if len(planes) > 28:
        budget.decline("domain_halfplanes")
    cell = _constraint_clip(_constraint_square(), tuple(planes), budget, maximum=32)
    return cell is not None and not cell.feasible


def _polygon_necessary_planes(
    relations: tuple[_Relation, ...],
    attempt: pieces._LinearPieceAttempt,
    budget: _LinearConstraintBudget,
) -> tuple[_LinearHalfplane, ...]:
    """Outer consequences only; original rows still own domains and presence."""
    owner = pieces._linear_piece_polynomial_owner(attempt)
    memo: dict[ast.AST, pieces._QuotientPolynomial | None] = {}
    residuals: list[tuple[pieces._QuotientCoefficients, bool]] = []
    planes: list[_LinearHalfplane] = []

    def zero_bases(node: ast.AST) -> tuple[ast.AST, ...] | None:
        owner.charge()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = zero_bases(node.left), zero_bases(node.right)
            return None if left is None or right is None else left + right
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Pow)
            and isinstance(node.right, ast.Constant)
            and type(node.right.value) is int
            and node.right.value in {2, 4}
        ):
            return (node.left,)
        return None

    for relation in relations:
        if relation.operator not in {"=", "==", "!="}:
            continue
        left = pieces._quotient_exact(relation.left, owner, memo)
        right = pieces._quotient_exact(relation.right, owner, memo)
        # This recognizer checks both children even for 0*f and f^0. Variable
        # denominators and partial calls decline rather than erase their holes.
        if left is None or right is None:
            continue
        residual = pieces._quotient_add(left, right, owner, subtract=True)
        if residual:
            pivot = residual[min(residual)]
            normalized = tuple(
                (term, pieces._polynomial_fraction_op(value, pivot, "div", owner))
                for term, value in sorted(residual.items())
            )
        else:
            normalized = ()
        equality = relation.operator in {"=", "=="}
        if (not equality and not normalized) or any(
            other == normalized and other_equality != equality
            for other, other_equality in residuals
        ):
            return (_LinearHalfplane((Fraction(-1), Fraction(0), Fraction(0))),)
        residuals.append((normalized, equality))
        if not equality:
            continue
        source = relation.left if not right else relation.right if not left else None
        bases = None if source is None else zero_bases(source)
        for base in bases or ():
            polynomial = pieces._quotient_exact(base, owner, memo)
            if polynomial is None or any(sum(term) > 1 for term in polynomial):
                continue
            c, dx, dy = (
                polynomial.get(term, Fraction(0)) for term in ((0, 0), (1, 0), (0, 1))
            )
            xl, xh = (Fraction(value) for value in attempt.basis.x)
            yl, yh = (Fraction(value) for value in attempt.basis.y)
            phase = (
                _constraint_add(
                    c,
                    _constraint_add(
                        _constraint_mul(dx, xl, budget),
                        _constraint_mul(dy, yl, budget),
                        budget,
                    ),
                    budget,
                ),
                _constraint_mul(dx, _constraint_sub(xh, xl, budget), budget),
                _constraint_mul(dy, _constraint_sub(yh, yl, budget), budget),
            )
            planes.extend(
                (
                    _LinearHalfplane(phase),
                    _LinearHalfplane(_polygon_negate(phase, budget)),
                )
            )
            if len(planes) > 24:
                budget.decline("necessary_halfplanes")
    return tuple(planes)


def _linear_polygon_certificate_attempt(
    formula: _Formula,
    attempt: pieces._LinearPieceAttempt,
    budget: _LinearConstraintBudget,
) -> _LinearPolygonCertificate | None:
    alternatives: list[_LinearPolygonAlternative] = []
    cells: list[_LinearPolygonCell] = []
    try:
        # ALL rows remain available for sign bounds before geometric pruning.
        for relations in formula.alternatives:
            if _polygon_domain_absent(relations, attempt, budget):
                for relation in relations:
                    attempt.key(relation.left)
                    attempt.key(relation.right)
                alternatives.append(
                    _LinearPolygonAlternative(
                        relations, tuple(() for _ in relations), domain_absent=True
                    )
                )
                continue
            rows = []
            for relation in relations:
                family = pieces._linear_piece_relation_rows(attempt, relation)
                if (
                    family is None
                    or len(family) > 8
                    or any(
                        not isinstance(row, pieces._LinearPieceRelationRow)
                        or not pieces._linear_piece_valid(row.piece, attempt)
                        for row in family
                    )
                    or attempt.decline_reason is not None
                ):
                    return None
                rows.append(family)
            alternatives.append(_LinearPolygonAlternative(relations, tuple(rows)))
        for index, alternative in enumerate(alternatives):
            if alternative.domain_absent:
                continue
            necessary = _polygon_necessary_planes(
                alternative.relations, attempt, budget
            )
            initial = _constraint_clip(
                _constraint_square(), necessary, budget, maximum=32
            )
            if initial is None:
                return None
            joined: list[tuple[pieces._LinearPiece | None, _LinearConstraintCell]] = (
                [(None, initial)] if initial.feasible else []
            )
            for relation, family in zip(
                alternative.relations, alternative.residual_rows
            ):
                next_rows: list[
                    tuple[pieces._LinearPiece | None, _LinearConstraintCell]
                ] = []
                for old_piece, old_cell in joined:
                    for row in family:
                        budget.charge("joins")
                        if old_piece is None:
                            merged_piece = row.piece
                        else:
                            merged = pieces._linear_piece_merge(
                                old_piece, row.piece, attempt
                            )
                            if attempt.decline_reason is not None:
                                return None
                            if merged is None:
                                continue
                            merged_piece = pieces._linear_piece_make(
                                attempt, row.piece.bounds, merged[0], merged[1]
                            )
                        for planes in _polygon_relation_planes(
                            _polygon_piece_bounds(row.piece, budget),
                            relation.operator,
                            budget,
                        ):
                            cell = _constraint_clip(
                                old_cell, planes, budget, maximum=32
                            )
                            if cell is None:
                                return None
                            if cell.feasible:
                                if len(next_rows) == 64:
                                    budget.decline("joined_cells")
                                next_rows.append((merged_piece, cell))
                joined = next_rows
            for piece, cell in joined:
                assert piece is not None
                planes, relaxed = _polygon_guard_planes(attempt, piece, budget)
                constrained = _constraint_clip(cell, planes, budget, maximum=32)
                if constrained is None:
                    return None
                if constrained.feasible:
                    if len(cells) == 64:
                        budget.decline("complete_union_cells")
                    cells.append(_LinearPolygonCell(index, constrained, piece, relaxed))
        if attempt.decline_reason is not None:
            return None
        return _LinearPolygonCertificate(
            formula, attempt, tuple(alternatives), tuple(cells), budget
        )
    except _LinearConstraintLimit, pieces._PolynomialDecline:
        return None


def _polygon_parameters(
    certificate: _LinearPolygonCertificate, point: tuple[float, float]
) -> tuple[Fraction, Fraction]:
    basis, budget = certificate.attempt.basis, certificate.budget
    x = _constraint_div(
        _constraint_sub(Fraction(point[0]), Fraction(basis.x[0]), budget),
        _constraint_sub(Fraction(basis.x[1]), Fraction(basis.x[0]), budget),
        budget,
    )
    y = _constraint_div(
        _constraint_sub(Fraction(point[1]), Fraction(basis.y[0]), budget),
        _constraint_sub(Fraction(basis.y[1]), Fraction(basis.y[0]), budget),
        budget,
    )
    return x, y


def _polygon_residual_plane(
    rows: tuple[pieces._LinearPieceRelationRow, ...], budget: _LinearConstraintBudget
) -> tuple[_LinearHalfplane, _LinearHalfplane] | None:
    if not rows:
        return None
    lower = list(
        _polygon_coefficients(
            _polygon_piece_bounds(rows[0].piece, budget).lower, budget
        )
    )
    upper = list(
        _polygon_coefficients(
            _polygon_piece_bounds(rows[0].piece, budget).upper, budget
        )
    )
    for row in rows[1:]:
        lo = _polygon_coefficients(
            _polygon_piece_bounds(row.piece, budget).lower, budget
        )
        hi = _polygon_coefficients(
            _polygon_piece_bounds(row.piece, budget).upper, budget
        )
        for i in range(3):
            if _constraint_cmp(lo[i], lower[i], budget) < 0:
                lower[i] = lo[i]
            if _constraint_cmp(hi[i], upper[i], budget) > 0:
                upper[i] = hi[i]
    return (
        _LinearHalfplane((lower[0], lower[1], lower[2])),
        _LinearHalfplane((upper[0], upper[1], upper[2])),
    )


def _linear_polygon_presence(
    certificate: _LinearPolygonCertificate,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _LinearPolygonPresence | None:
    if (
        ops is not certificate.attempt.ops
        or ops._eval_set_scope is not None
        or ops.is_empty(x)
        or ops.is_empty(y)
    ):
        return None
    corners = ((x.lo, y.lo), (x.lo, y.hi), (x.hi, y.lo), (x.hi, y.hi))
    candidates = tuple(dict.fromkeys((*corners, (_midpoint(x), _midpoint(y)))))
    budget = certificate.budget
    for point in candidates:
        budget.charge("common_points")
        if (
            x.lo <= point[0] <= x.hi
            and y.lo <= point[1] <= y.hi
            and _formula_point_sample_satisfies(certificate.formula, ops, *point)
        ):
            return _LinearPolygonPresence("point", point=point)
    for index, alternative in enumerate(certificate.alternatives):
        equations = [
            i
            for i, relation in enumerate(alternative.relations)
            if relation.operator in {"=", "=="}
        ]
        if len(equations) != 1:
            continue
        equality_index = equations[0]
        eligible = True
        for i, relation in enumerate(alternative.relations):
            budget.charge("inner_scans")
            left, right = (
                _eval_expr_set(relation.left, x, y, ops),
                _eval_expr_set(relation.right, x, y, ops),
            )
            if not (_bool_is_true(left.defined) and _bool_is_true(right.defined)):
                eligible = False
                break
            if i == equality_index:
                eligible &= left.continuous and right.continuous
            else:
                eligible &= _bool_is_true(_relation_relation(relation, x, y, ops))
            if not eligible:
                break
        if not eligible:
            continue
        planes = _polygon_residual_plane(
            alternative.residual_rows[equality_index], budget
        )
        if planes is None:
            continue
        relation = alternative.relations[equality_index]
        signs: list[tuple[tuple[float, float], int]] = []
        for point in tuple(dict.fromkeys(corners)):
            parameters = _polygon_parameters(certificate, point)
            lo, hi = (
                _constraint_value(planes[0], parameters, budget),
                _constraint_value(planes[1], parameters, budget),
            )
            sign = 1 if lo.numerator > 0 else -1 if hi.numerator < 0 else 0
            if not sign:
                continue
            budget.charge("endpoints", 2)
            px, py = ops.point(point[0]), ops.point(point[1])
            left, right = (
                _eval_expr(relation.left, px, py, ops),
                _eval_expr(relation.right, px, py, ops),
            )
            if not (_bool_is_true(left.defined) and _bool_is_true(right.defined)):
                continue
            residual = ops.sub(left.interval, right.interval)
            if (sign == 1 and residual.lo > 0) or (sign == -1 and residual.hi < 0):
                for other, other_sign in signs:
                    if sign != other_sign:
                        return _LinearPolygonPresence(
                            "sign", endpoints=(other, point), alternative=index
                        )
                signs.append((point, sign))
    return None
