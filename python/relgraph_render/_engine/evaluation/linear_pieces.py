# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Complete, bounded guarded LINEAR covers for original comparisons only."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field, replace
from fractions import Fraction

from ..formulas.model import (
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _bounded_numeric_constant,
    _constant_integer,
    _expression_cache_key,
    _expression_cache_key_uncached,
    _Relation,
)
from ..intervals.core import (
    _BOOL_FALSE,
    _BOOL_TRUE,
    _bool_and,
    _bool_is_false,
    _bool_is_true,
)
from ..intervals.kernel import _CBoolInterval, _CInterval
from ..intervals.conditional_bounds import (
    _CONDITIONAL_LEGACY,
    _CONDITIONAL_NAMES,
    _ENDPOINT_NAMES,
    _EndpointCapability,
    _ConditionalBounds,
    _ConditionalCell,
    _ExactAffine,
    _QuadraticDemand,
    _conditional_quadratic_capability,
    _conditional_quadratic_chart,
    _conditional_chart,
    _conditional_domain,
    _conditional_closed_domain,
    _conditional_endpoint_capability,
    _conditional_endpoint_chart,
    _conditional_capability,
    _conditional_extent,
    _conditional_extrema,
    _conditional_linear_ordered,
    _conditional_linear_range,
    _conditional_old_chart,
)
from ..intervals.linear_constraints import (
    _LinearConstraintBudget,
    _LinearConstraintCell,
    _LinearConstraintLimit,
    _LinearHalfplane,
    _constraint_clip,
    _constraint_cmp,
    _constraint_square,
)
from ..intervals.linear_bounds import (
    _linear_add,
    _linear_basis,
    _linear_constant,
    _linear_coordinate,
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
    _linear_exp,
    _linear_ln,
    _linear_ordered,
    _linear_ordered_in_attempt,
    _LinearOrderReceipt,
    _linear_product,
    _linear_project,
    _linear_rational_op,
    _linear_quotient,
    _linear_range,
    _linear_scale,
    _linear_sin,
    _linear_sqrt,
    _linear_sub,
    _LinearBasis,
    _LinearBounds,
)
from ..intervals.polynomial_bounds import (
    _polynomial_combine,
    _polynomial_fraction_op,
    _polynomial_native,
    _polynomial_fraction,
    _polynomial_coefficient_range,
    _polynomial_point,
    _POLYNOMIAL_TERMS,
    _polynomial_from_linear,
    _polynomial_power,
    _polynomial_product,
    _polynomial_range,
    _polynomial_scale,
    _polynomial_to_linear,
    _polynomial_unary,
    _polynomial_valid,
    _PolynomialAttempt,
    _PolynomialBounds,
    _PolynomialDecline,
)
from .comparisons import _compare_intervals
from .context import (
    _SOURCE_PREPARATION_MAX_ENTRIES,
    _QuotientSourceStep,
    _QuotientSourceCandidate,
    _QuotientSourcePreparation,
)
from .context import _EvalResult, _EvalSet, _IntervalOps
from .functions.core import _eval_expr, _LocalEvalCache
from .polynomial_bounds import (
    _polynomial_build,
    _polynomial_numeric_constant,
    _polynomial_source_fits,
)


type _PieceBounds = _LinearBounds | _PolynomialBounds | _ConditionalBounds


@dataclass(frozen=True)
class _LinearGuard:
    kind: str
    sources: tuple[str, ...]
    operator: str
    cut: int | Fraction | None = None
    site: int | None = None
    choice: int | None = None


@dataclass(frozen=True)
class _LinearPiece:
    attempt: _LinearPieceAttempt
    bounds: _PieceBounds
    guards: tuple[_LinearGuard, ...]
    assignments: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class _LinearPieceCover:
    attempt: _LinearPieceAttempt
    pieces: tuple[_LinearPiece, ...]
    complete: bool = True
    source: str | None = None


@dataclass(frozen=True)
class _SectionLeaf:
    conditions: tuple[tuple[Fraction, int], ...]
    geometry: _LinearConstraintCell


@dataclass(frozen=True)
class _SectionRangeLeaf:
    # Temporary regular-partition metadata, never a conditional proof cell.
    conditions: tuple[tuple[Fraction, int], ...]
    extent: tuple[Fraction, Fraction]


@dataclass(frozen=True)
class _SectionPlan:
    source: str
    phase: _ExactAffine
    leaves: tuple[_SectionLeaf, ...]
    domain_assignments: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class _SectionDomain:
    attempt: _LinearPieceAttempt
    basis: _LinearBasis
    source: str
    phase: _ExactAffine
    extent: tuple[float, float]
    name: str
    mode: str = "smooth"


@dataclass(frozen=True)
class _QuadraticPhase:
    attempt: _LinearPieceAttempt
    basis: _LinearBasis
    ops: _IntervalOps
    source: str
    original: ast.AST
    original_phase: _ExactAffine
    phase: _ExactAffine
    demand: _QuadraticDemand
    cut_source: str | None = None
    plan: _SectionPlan | None = None
    assignments: tuple[tuple[tuple[int, int], ...], ...] = ((),)


@dataclass(frozen=True)
class _WideFloorProof:
    attempt: _LinearPieceAttempt
    basis: _LinearBasis
    box: tuple[tuple[float, float], tuple[float, float]]
    ops: _IntervalOps
    source: str
    original: ast.AST
    child_source: str
    original_phase: _ExactAffine
    phase: _ExactAffine
    extent: tuple[Fraction, Fraction]
    child: _LinearPieceCover
    cover: _LinearPieceCover


@dataclass(frozen=True)
class _SectionCut:
    source: str
    phase: _ExactAffine
    cut: Fraction
    plane: _ExactAffine


@dataclass(frozen=True)
class _DomainCut:
    source: str
    phase: _ExactAffine
    signature: str
    cut: Fraction
    lower: bool
    plane: _ExactAffine


@dataclass(frozen=True)
class _PartialDomain:
    attempt: _LinearPieceAttempt
    basis: _LinearBasis
    source: str
    name: str
    phase: _ExactAffine
    extent: tuple[float, float]
    signature: str
    assignments: tuple[tuple[int, int], ...]
    geometry: _LinearConstraintCell
    mode: str = "partial"


type _SectionKey = tuple[_ExactAffine, tuple[tuple[Fraction, int], ...]]
type _SiteDescriptor = (
    tuple[str, tuple[str, ...]]
    | tuple[str, tuple[str, ...], _ExactAffine, Fraction]
    | tuple[str, tuple[str, ...], _ExactAffine, str, Fraction, bool]
)


@dataclass(eq=False)
class _LinearPieceAttempt:
    basis: _LinearBasis
    ops: _IntervalOps
    order_receipts: dict[int, _LinearOrderReceipt] = field(default_factory=dict)
    memo: dict[str, _LinearPieceCover | None] = field(default_factory=dict)
    source_nodes: dict[str, ast.AST] = field(default_factory=dict)
    prefix_keys: dict[ast.AST, str] = field(default_factory=dict)
    sites: dict[_SiteDescriptor, int] = field(default_factory=dict)
    expansions: int = 0
    pair_checks: int = 0
    decline_reason: str | None = None
    polynomial_attempt: _PolynomialAttempt | None = None
    polynomial_memo: dict[ast.AST, _PolynomialBounds] = field(default_factory=dict)
    roots: tuple[ast.AST, ...] = ()
    retained: bool = False
    defer_retained: bool = False
    retained_memo: dict[str, _LinearPieceCover | None] = field(default_factory=dict)
    geometry_budget: _LinearConstraintBudget | None = None
    section_calls: dict[ast.AST, _SectionPlan] = field(default_factory=dict)
    section_domains: dict[ast.AST, _SectionDomain] = field(default_factory=dict)
    endpoint_calls: set[ast.AST] = field(default_factory=set)
    partial_domains: dict[ast.AST, _PartialDomain] = field(default_factory=dict)
    domain_cuts: dict[int, _DomainCut] = field(default_factory=dict)
    partial_capabilities: dict[
        tuple[
            _ExactAffine, str, tuple[tuple[int, int], ...], _LinearConstraintCell, str
        ],
        _EndpointCapability,
    ] = field(default_factory=dict)
    partial_candidates: set[
        tuple[_ExactAffine, str, tuple[tuple[int, int], ...], _LinearConstraintCell]
    ] = field(default_factory=set)
    endpoint_capabilities: dict[tuple[_SectionKey, str], _EndpointCapability] = field(
        default_factory=dict
    )
    quotient_source: _QuotientSourcePreparation | None = None
    quotient_proofs: dict[str, _QuotientProof] = field(default_factory=dict)
    quotient_manifest: tuple[_QuotientProof, ...] = ()
    quotient_payloads: dict[str, _PolynomialBounds] = field(default_factory=dict)
    quotient_subtrees: set[ast.AST] = field(default_factory=set)
    section_subtrees: set[ast.AST] = field(default_factory=set)
    quadratic_calls: dict[ast.Call, _QuadraticPhase] = field(default_factory=dict)
    quadratic_manifest: tuple[tuple[ast.Call, _QuadraticPhase], ...] | None = None
    wide_floor_calls: dict[ast.Call, _WideFloorProof] = field(default_factory=dict)
    wide_floor_manifest: tuple[tuple[ast.Call, _WideFloorProof], ...] = ()
    quadratic_capabilities: dict[
        tuple[_ExactAffine, tuple[tuple[Fraction, int], ...], _QuadraticDemand], bool
    ] = field(default_factory=dict)
    section_phases: dict[int, _ExactAffine] = field(default_factory=dict)
    section_cuts: dict[int, _SectionCut] = field(default_factory=dict)
    section_capabilities: dict[tuple[_SectionKey, str], bool] = field(
        default_factory=dict
    )
    section_candidates: set[_SectionKey] = field(default_factory=set)
    cells: dict[tuple[tuple[int, int], ...], _ConditionalCell] = field(
        default_factory=dict
    )

    @property
    def cover_memo(self) -> dict[str, _LinearPieceCover | None]:
        return self.retained_memo if self.retained else self.memo

    def decline(self, reason: str) -> None:
        if self.decline_reason is None:
            self.decline_reason = reason

    def charge(self, count: int = 1) -> bool:
        if self.expansions + count > 1024:
            self.decline("attempt_expansions")
            return False
        self.expansions += count
        return True

    def key(self, node: ast.AST) -> str:
        key = self.prefix_keys.get(node)
        if key is None:
            key = _expression_cache_key(node)
        self.source_nodes.setdefault(key, node)
        return key

    def site(
        self,
        kind: str,
        sources: tuple[str, ...],
        phase_cut: tuple[_ExactAffine, Fraction] | None = None,
    ) -> int | None:
        descriptor: _SiteDescriptor = (
            (kind, sources)
            if phase_cut is None
            else (kind, sources, phase_cut[0], phase_cut[1])
        )
        if descriptor not in self.sites:
            if len(self.sites) == 8:
                self.decline("cut_sites")
                return None
            self.sites[descriptor] = len(self.sites)
        return self.sites[descriptor]


def _linear_piece_source_fits(
    roots: tuple[ast.AST, ...],
    *,
    require_piece_feature: bool = True,
    quotient_presence: list[bool] | None = None,
) -> bool:
    if len(roots) > 16:
        return False
    pending = [(root, False) for root in roots]
    visited = 0
    feature = False
    variadic = False
    while pending:
        node, in_denominator = pending.pop()
        if (
            in_denominator
            and isinstance(node, ast.Name)
            and node.id in {"x", "y"}
            and quotient_presence is not None
        ):
            quotient_presence[0] = True
        visited += 1
        if visited > 128:
            return False
        if isinstance(node, ast.Constant):
            if type(node.value) not in {int, float}:
                return False
            if isinstance(node.value, int) and node.value.bit_length() > 4096:
                return False
            if isinstance(node.value, float) and not math.isfinite(node.value):
                return False
            numerator = getattr(node, _EXACT_DECIMAL_NUMERATOR_ATTR, None)
            denominator = getattr(node, _EXACT_DECIMAL_DENOMINATOR_ATTR, None)
            if numerator is not None or denominator is not None:
                if type(numerator) is not int or type(denominator) is not int:
                    return False
                if (
                    numerator.bit_length() > 4096
                    or denominator.bit_length() > 4096
                    or denominator <= 0
                ):
                    return False
        elif isinstance(node, ast.Call):
            if len(node.args) + len(node.keywords) > 128 - visited - len(pending):
                return False
            if not isinstance(node.func, ast.Name) or node.keywords:
                return False
            name = node.func.id
            if name not in {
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
                "floor",
                "abs",
                "min",
                "max",
            }:
                return False
            if name in {"min", "max"}:
                if not 2 <= len(node.args) <= 4:
                    return False
                variadic |= len(node.args) > 2
            elif len(node.args) != 1:
                return False
            feature |= name in _CONDITIONAL_NAMES | {"floor", "abs", "min", "max"}
        elif isinstance(node, ast.BinOp):
            feature |= isinstance(node.op, ast.Div)
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                return False
            if isinstance(node.op, ast.Pow):
                if (
                    not isinstance(node.right, ast.Constant)
                    or type(node.right.value) is not int
                    or not 0 <= node.right.value <= 4
                ):
                    return False
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return False
        elif isinstance(node, ast.Name):
            if node.id not in {
                "x",
                "y",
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
                "floor",
                "abs",
                "min",
                "max",
            }:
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
            if visited + len(pending) >= 128:
                return False
            pending.append(
                (
                    child,
                    in_denominator
                    or (
                        isinstance(node, ast.BinOp)
                        and isinstance(node.op, ast.Div)
                        and child is node.right
                    ),
                )
            )
    # Charge every walk occurrence of all proper binary prefixes before making
    # any synthetic AST or structural/decimal key. Shared children count again.
    if not variadic:
        return feature or not require_piece_feature
    nodes = [node for root in roots for node in ast.walk(root)]
    sizes: dict[int, int] = {}
    reserved = 0
    for node in reversed(nodes):
        sizes[id(node)] = 1 + sum(
            sizes[id(child)] for child in ast.iter_child_nodes(node)
        )
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"min", "max"}
            and len(node.args) > 2
        ):
            prefix_size = sizes[id(node.args[0])]
            for argument in node.args[1:-1]:
                prefix_size = 3 + prefix_size + sizes[id(argument)]
                reserved += prefix_size
                if visited + reserved > 128:
                    return False
    return feature or not require_piece_feature


def _linear_piece_attempt(
    roots: tuple[ast.AST, ...],
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    require_piece_feature: bool = True,
) -> _LinearPieceAttempt | None:
    if ops._eval_set_scope is not None or len(roots) > 16:
        return None
    eligible = bool(roots) and all(
        ops._source_preparation_nodes.get(id(root)) is root for root in roots
    )
    key = (roots, require_piece_feature)
    admission = ops._piece_source_admission.get(key) if eligible else None
    if admission is None:
        quotient_presence = [False]
        fits = _linear_piece_source_fits(
            roots,
            require_piece_feature=require_piece_feature,
            quotient_presence=quotient_presence,
        )
        admission = (fits, quotient_presence[0])
        if eligible:
            if len(ops._piece_source_admission) >= _SOURCE_PREPARATION_MAX_ENTRIES:
                ops._piece_source_admission.clear()
            ops._piece_source_admission[key] = admission
    fits, has_quotient = admission
    if not fits:
        return None
    basis = _linear_basis(x, y)
    if basis is None:
        return None
    attempt = _LinearPieceAttempt(basis, ops, roots=roots)
    # Nonquotient attempts retain their existing owners, charges and pathways.
    if has_quotient:
        try:
            attempt.quotient_source = _quotient_prepare_source(attempt)
        except _PolynomialDecline:
            _linear_piece_active(attempt)
            return None
    if (
        attempt.quotient_source is None or attempt.quotient_source.conditional
    ) and not _linear_piece_prepare_sections(attempt):
        return None
    if not _linear_piece_prepare_quotients(attempt):
        return None
    if (
        require_piece_feature
        and not attempt.section_calls
        and not attempt.quotient_proofs
        and not (
            attempt.quotient_source.legacy_feature
            if attempt.quotient_source is not None
            else any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"floor", "abs", "min", "max"}
                for root in roots
                for node in ast.walk(root)
            )
        )
    ):
        return None
    return attempt


def _linear_piece_active(attempt: _LinearPieceAttempt) -> bool:
    if (attempt.wide_floor_calls or attempt.wide_floor_manifest) and (
        len(attempt.wide_floor_calls) != len(attempt.wide_floor_manifest)
        or any(
            attempt.wide_floor_calls.get(node) is not proof
            for node, proof in attempt.wide_floor_manifest
        )
    ):
        attempt.decline("wide_floor_identity")
    if attempt.quadratic_manifest is not None and (
        len(attempt.quadratic_calls) != len(attempt.quadratic_manifest)
        or any(
            attempt.quadratic_calls.get(node) is not proof
            or attempt.section_calls.get(node) is not proof.plan
            for node, proof in attempt.quadratic_manifest
        )
    ):
        attempt.decline("quadratic_identity")
    if (
        attempt.geometry_budget is not None
        and attempt.geometry_budget.reason is not None
    ):
        attempt.decline("geometry_" + attempt.geometry_budget.reason)
    polynomial = attempt.polynomial_attempt
    if polynomial is not None and (
        polynomial.basis is not attempt.basis
        or polynomial.ops is not attempt.ops
        or polynomial.decline_reason is not None
    ):
        attempt.decline(
            "polynomial_" + (polynomial.decline_reason or "identity_or_decline")
        )
    return attempt.decline_reason is None


def _linear_piece_polynomial_owner(attempt: _LinearPieceAttempt) -> _PolynomialAttempt:
    if not _linear_piece_active(attempt):
        raise _PolynomialDecline
    if attempt.polynomial_attempt is None:
        attempt.polynomial_attempt = _PolynomialAttempt(attempt.basis, attempt.ops)
    return attempt.polynomial_attempt


def _linear_piece_geometry(attempt: _LinearPieceAttempt) -> _LinearConstraintBudget:
    if attempt.geometry_budget is None:
        attempt.geometry_budget = _LinearConstraintBudget(
            control=attempt.ops._cooperative_control
        )
    return attempt.geometry_budget


def _linear_piece_exact_phase(
    node: ast.AST, owner: _PolynomialAttempt, memo: dict[ast.AST, _ExactAffine | None]
) -> _ExactAffine | None:
    if node in memo:
        return memo[node]
    owner.charge()
    zero = Fraction(0)
    result: tuple[Fraction, ...] | None = None
    if isinstance(node, ast.Constant):
        constant = _polynomial_numeric_constant(node, owner)
        if constant is not None:
            result = (constant, zero, zero)
    elif isinstance(node, ast.Name) and node.id in {"x", "y"}:
        result = (zero, Fraction(node.id == "x"), Fraction(node.id == "y"))
    elif isinstance(node, ast.UnaryOp):
        child = _linear_piece_exact_phase(node.operand, owner, memo)
        if child is not None:
            result = (
                child
                if isinstance(node.op, ast.UAdd)
                else tuple(
                    _polynomial_fraction_op(c, Fraction(-1), "mul", owner)
                    for c in child
                )
            )
    elif isinstance(node, ast.BinOp):
        left = _linear_piece_exact_phase(node.left, owner, memo)
        right = _linear_piece_exact_phase(node.right, owner, memo)
        if left is not None and right is not None:
            if isinstance(node.op, (ast.Add, ast.Sub)):
                result = tuple(
                    _polynomial_fraction_op(
                        a, b, "add" if isinstance(node.op, ast.Add) else "sub", owner
                    )
                    for a, b in zip(left, right)
                )
            elif isinstance(node.op, ast.Mult):
                if right[1:] == (zero, zero):
                    result = tuple(
                        _polynomial_fraction_op(c, right[0], "mul", owner) for c in left
                    )
                elif left[1:] == (zero, zero):
                    result = tuple(
                        _polynomial_fraction_op(c, left[0], "mul", owner) for c in right
                    )
            elif (
                isinstance(node.op, ast.Div)
                and right[1:] == (zero, zero)
                and right[0] != 0
            ):
                result = tuple(
                    _polynomial_fraction_op(c, right[0], "div", owner) for c in left
                )
            elif isinstance(node.op, ast.Pow) and right[1:] == (zero, zero):
                if right[0] == 0:
                    result = (Fraction(1), zero, zero)
                elif right[0] == 1:
                    result = left
                elif left[1:] == (zero, zero) and right[0] in {2, 3, 4}:
                    value = Fraction(1)
                    for _ in range(int(right[0])):
                        value = _polynomial_fraction_op(value, left[0], "mul", owner)
                    result = (value, zero, zero)
    affine = None if result is None else (result[0], result[1], result[2])
    memo[node] = affine
    return affine


def _linear_piece_quadratic_source(
    node: ast.AST,
    owner: _PolynomialAttempt,
    memo: dict[ast.AST, _ExactAffine | None],
) -> tuple[ast.AST | None, _ExactAffine | None, Fraction, Fraction] | None:
    """One explicit affine square with total variable-free rational wrappers."""
    owner.charge()
    zero = Fraction(0)
    if isinstance(node, ast.Constant):
        constant = _polynomial_numeric_constant(node, owner)
        return None if constant is None else (None, None, zero, constant)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        child = _linear_piece_quadratic_source(node.operand, owner, memo)
        if child is None or isinstance(node.op, ast.UAdd):
            return child
        original, phase, a, c = child
        return (
            original,
            phase,
            _polynomial_fraction_op(a, Fraction(-1), "mul", owner),
            _polynomial_fraction_op(c, Fraction(-1), "mul", owner),
        )
    if not isinstance(node, ast.BinOp):
        return None
    if isinstance(node.op, ast.Pow):
        if (
            not isinstance(node.right, ast.Constant)
            or type(node.right.value) is not int
            or not 0 <= node.right.value <= 4
            or _polynomial_numeric_constant(node.right, owner) != node.right.value
        ):
            return None
        if node.right.value == 2:
            phase = _linear_piece_exact_phase(node.left, owner, memo)
            if phase is not None and phase[1:] != (zero, zero):
                return node.left, phase, Fraction(1), zero
        child = _linear_piece_quadratic_source(node.left, owner, memo)
        if child is None or child[0] is not None:
            return None
        value = Fraction(1)
        for _ in range(node.right.value):
            value = _polynomial_fraction_op(value, child[3], "mul", owner)
        return None, None, zero, value
    left = _linear_piece_quadratic_source(node.left, owner, memo)
    right = _linear_piece_quadratic_source(node.right, owner, memo)
    if left is None or right is None or (left[0] is not None and right[0] is not None):
        return None
    original, phase = left[:2] if left[0] is not None else right[:2]
    if isinstance(node.op, (ast.Add, ast.Sub)):
        operation = "add" if isinstance(node.op, ast.Add) else "sub"
        a = _polynomial_fraction_op(left[2], right[2], operation, owner)
        c = _polynomial_fraction_op(left[3], right[3], operation, owner)
    elif isinstance(node.op, ast.Mult):
        a = _polynomial_fraction_op(
            left[2] if left[0] is not None else right[2],
            right[3] if left[0] is not None else left[3],
            "mul",
            owner,
        )
        c = _polynomial_fraction_op(left[3], right[3], "mul", owner)
    elif isinstance(node.op, ast.Div) and right[0] is None and right[3] != 0:
        a = _polynomial_fraction_op(left[2], right[3], "div", owner)
        c = _polynomial_fraction_op(left[3], right[3], "div", owner)
    else:
        return None
    return original, phase, a, c


def _linear_piece_univariate_quadratic_source(
    node: ast.AST, owner: _PolynomialAttempt
) -> tuple[ast.AST, _ExactAffine, Fraction, Fraction] | None:
    """Authenticate a total degree-two source before completing its square."""
    zero, one = Fraction(0), Fraction(1)

    def parse(
        current: ast.AST,
    ) -> tuple[tuple[Fraction, Fraction, Fraction], str | None, int] | None:
        owner.charge()
        if isinstance(current, ast.Constant):
            value = _polynomial_numeric_constant(current, owner)
            return None if value is None else ((value, zero, zero), None, 0)
        if isinstance(current, ast.Name) and current.id in {"x", "y"}:
            return (zero, one, zero), current.id, 1
        if isinstance(current, ast.UnaryOp) and isinstance(
            current.op, (ast.UAdd, ast.USub)
        ):
            child = parse(current.operand)
            if child is None or isinstance(current.op, ast.UAdd):
                return child
            values, variable, degree = child
            c, b, a = (
                _polynomial_fraction_op(value, -one, "mul", owner) for value in values
            )
            return (c, b, a), variable, degree
        if not isinstance(current, ast.BinOp):
            return None
        # Authenticate both operands even for zero products and exponent zero.
        left, right = parse(current.left), parse(current.right)
        if left is None or right is None:
            return None
        lv, lx, ld = left
        rv, rx, rd = right
        if lx is not None and rx is not None and lx != rx:
            return None
        variable = lx if lx is not None else rx
        if isinstance(current.op, (ast.Add, ast.Sub)):
            operation = "add" if isinstance(current.op, ast.Add) else "sub"
            c, b, a = (
                _polynomial_fraction_op(x, y, operation, owner) for x, y in zip(lv, rv)
            )
            return (c, b, a), variable, max(ld, rd)
        if isinstance(current.op, ast.Div) and rx is None and rv[0] != 0:
            c, b, a = (
                _polynomial_fraction_op(value, rv[0], "div", owner) for value in lv
            )
            return (c, b, a), variable, ld
        if isinstance(current.op, ast.Mult):
            if ld + rd > 2:
                return None
            result = [zero, zero, zero]
            for i in range(ld + 1):
                for j in range(rd + 1):
                    product = _polynomial_fraction_op(lv[i], rv[j], "mul", owner)
                    result[i + j] = _polynomial_fraction_op(
                        result[i + j], product, "add", owner
                    )
            return (result[0], result[1], result[2]), variable, ld + rd
        if (
            isinstance(current.op, ast.Pow)
            and isinstance(current.right, ast.Constant)
            and type(current.right.value) is int
            and 0 <= current.right.value <= 4
            and rv == (Fraction(current.right.value), zero, zero)
        ):
            exponent = current.right.value
            if ld * exponent > 2:
                return None
            if exponent == 0:
                return (one, zero, zero), variable, 0
            if exponent == 1:
                return lv, variable, ld
            if ld == 0:
                value = one
                for _ in range(exponent):
                    value = _polynomial_fraction_op(value, lv[0], "mul", owner)
                return (value, zero, zero), variable, 0
            # The only remaining case is a linear source squared.
            c = _polynomial_fraction_op(lv[0], lv[0], "mul", owner)
            b = _polynomial_fraction_op(
                _polynomial_fraction_op(lv[0], lv[1], "mul", owner),
                Fraction(2),
                "mul",
                owner,
            )
            a = _polynomial_fraction_op(lv[1], lv[1], "mul", owner)
            return (c, b, a), variable, 2
        return None

    recognized = parse(node)
    if recognized is None:
        return None
    (c, b, a), variable, _ = recognized
    if variable is None or a == 0:
        return None
    shift = _polynomial_fraction_op(
        b, _polynomial_fraction_op(Fraction(2), a, "mul", owner), "div", owner
    )
    offset = _polynomial_fraction_op(
        c,
        _polynomial_fraction_op(
            a, _polynomial_fraction_op(shift, shift, "mul", owner), "mul", owner
        ),
        "sub",
        owner,
    )
    return (
        node,
        (shift, Fraction(variable == "x"), Fraction(variable == "y")),
        a,
        offset,
    )


def _linear_piece_admitted_quadratic_source(
    node: ast.AST,
    owner: _PolynomialAttempt,
    memo: dict[ast.AST, _ExactAffine | None],
) -> tuple[ast.AST | None, _ExactAffine | None, Fraction, Fraction] | None:
    explicit = _linear_piece_quadratic_source(node, owner, memo)
    if explicit is not None and explicit[0] is not None and explicit[2] != 0:
        return explicit
    return _linear_piece_univariate_quadratic_source(node, owner)


def _linear_piece_quadratic_capable(
    attempt: _LinearPieceAttempt,
    demand: _QuadraticDemand,
    phase: _ExactAffine,
    leaf: _SectionLeaf | _SectionRangeLeaf,
) -> bool:
    owner = _linear_piece_polynomial_owner(attempt)
    owner.charge()
    key = (phase, leaf.conditions, demand)
    if key not in attempt.quadratic_capabilities:
        extent = _linear_piece_section_extent(attempt, phase, leaf)
        attempt.quadratic_capabilities[key] = (
            _conditional_quadratic_capability(demand, extent, owner) is not None
        )
    return attempt.quadratic_capabilities[key]


def _linear_piece_quadratic_valid(attempt: _LinearPieceAttempt, node: ast.Call) -> bool:
    proof = attempt.quadratic_calls[node]
    if not _linear_piece_source_fits((node,), require_piece_feature=False):
        attempt.decline("quadratic_identity")
        return False
    owner = _linear_piece_polynomial_owner(attempt)
    plan = attempt.section_calls.get(node)
    recognized = _linear_piece_admitted_quadratic_source(node.args[0], owner, {})
    if (
        proof.attempt is not attempt
        or proof.basis is not attempt.basis
        or proof.ops is not attempt.ops
        or proof.source != _expression_cache_key_uncached(node)
        or not isinstance(node.func, ast.Name)
        or node.func.id != proof.demand[0]
        or recognized is None
        or recognized[0] is not proof.original
        or recognized[1] != proof.original_phase
        or recognized[2:] != proof.demand[1:]
        or (
            plan is not None
            and (plan.phase != proof.phase or plan.source != proof.cut_source)
        )
    ):
        attempt.decline("quadratic_identity")
        return False
    c, dx, dy = proof.original_phase
    xl, xh = map(Fraction, attempt.basis.x)
    yl, yh = map(Fraction, attempt.basis.y)
    mapped = (
        _polynomial_fraction_op(
            _polynomial_fraction_op(
                c, _polynomial_fraction_op(dx, xl, "mul", owner), "add", owner
            ),
            _polynomial_fraction_op(dy, yl, "mul", owner),
            "add",
            owner,
        ),
        _polynomial_fraction_op(
            dx, _polynomial_fraction_op(xh, xl, "sub", owner), "mul", owner
        ),
        _polynomial_fraction_op(
            dy, _polynomial_fraction_op(yh, yl, "sub", owner), "mul", owner
        ),
    )
    if mapped != proof.phase:
        attempt.decline("quadratic_identity")
        return False
    return True


# These dictionaries describe TOTAL exact source polynomials, never interval values.
type _QuotientPolynomial = dict[tuple[int, int], Fraction]
type _QuotientCoefficients = tuple[tuple[tuple[int, int], Fraction], ...]


@dataclass(frozen=True)
class _QuotientProof:
    attempt: _LinearPieceAttempt
    basis: _LinearBasis
    source: str
    numerator_source: str
    denominator_source: str
    numerator: _QuotientCoefficients
    denominator: _ExactAffine
    mapped_denominator: _ExactAffine
    kind: str
    quotient: _QuotientCoefficients
    vertices: tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]
    limits: tuple[Fraction, Fraction] | None


def _quotient_add(
    a: _QuotientPolynomial,
    b: _QuotientPolynomial,
    owner: _PolynomialAttempt,
    *,
    subtract: bool = False,
) -> _QuotientPolynomial:
    result = dict(a)
    for term, value in b.items():
        result[term] = _polynomial_fraction_op(
            result.get(term, Fraction(0)), value, "sub" if subtract else "add", owner
        )
        if not result[term]:
            del result[term]
    return result


def _quotient_product(
    a: _QuotientPolynomial,
    b: _QuotientPolynomial,
    owner: _PolynomialAttempt,
) -> _QuotientPolynomial | None:
    result: _QuotientPolynomial = {}
    owner.charge()
    for (i, j), av in a.items():
        for (k, l), bv in b.items():
            owner.charge()
            if i + j + k + l > 8:
                return None
            term = (i + k, j + l)
            value = _polynomial_fraction_op(av, bv, "mul", owner)
            result[term] = _polynomial_fraction_op(
                result.get(term, Fraction(0)), value, "add", owner
            )
            if not result[term]:
                del result[term]
    return result


def _quotient_exact(
    node: ast.AST,
    owner: _PolynomialAttempt,
    memo: dict[ast.AST, _QuotientPolynomial | None],
) -> _QuotientPolynomial | None:
    if node in memo:
        return memo[node]
    owner.charge()
    result: _QuotientPolynomial | None = None
    if isinstance(node, ast.Constant):
        value = _polynomial_numeric_constant(node, owner)
        if value is not None:
            result = {(0, 0): value} if value else {}
    elif isinstance(node, ast.Name) and node.id in {"x", "y"}:
        result = {(1, 0) if node.id == "x" else (0, 1): Fraction(1)}
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        child = _quotient_exact(node.operand, owner, memo)
        if child is not None:
            result = (
                child
                if isinstance(node.op, ast.UAdd)
                else _quotient_add({}, child, owner, subtract=True)
            )
    elif isinstance(node, ast.BinOp):
        # Both children are checked even for 0*child and child**0.
        left = _quotient_exact(node.left, owner, memo)
        right = _quotient_exact(node.right, owner, memo)
        if left is not None and right is not None:
            if isinstance(node.op, (ast.Add, ast.Sub)):
                result = _quotient_add(
                    left, right, owner, subtract=isinstance(node.op, ast.Sub)
                )
            elif isinstance(node.op, ast.Mult):
                result = _quotient_product(left, right, owner)
            elif isinstance(node.op, ast.Div) and set(right) == {(0, 0)}:
                result = {
                    term: _polynomial_fraction_op(value, right[(0, 0)], "div", owner)
                    for term, value in left.items()
                }
            elif (
                isinstance(node.op, ast.Pow)
                and isinstance(node.right, ast.Constant)
                and type(node.right.value) is int
                and 0 <= node.right.value <= 4
                and right
                == ({(0, 0): Fraction(node.right.value)} if node.right.value else {})
            ):
                result = {(0, 0): Fraction(1)}
                for _ in range(node.right.value):
                    if result is not None:
                        result = _quotient_product(result, left, owner)
    memo[node] = result
    return result


def _quotient_affine_values(
    phase: _ExactAffine,
    basis: _LinearBasis,
    owner: _PolynomialAttempt,
) -> tuple[tuple[Fraction, Fraction, Fraction], ...]:
    result = []
    for x, y in (
        (basis.x[0], basis.y[0]),
        (basis.x[1], basis.y[0]),
        (basis.x[1], basis.y[1]),
        (basis.x[0], basis.y[1]),
    ):
        owner.charge()
        px, py = Fraction(x), Fraction(y)
        value = _polynomial_fraction_op(
            phase[0], _polynomial_fraction_op(phase[1], px, "mul", owner), "add", owner
        )
        value = _polynomial_fraction_op(
            value, _polynomial_fraction_op(phase[2], py, "mul", owner), "add", owner
        )
        result.append((px, py, value))
    return tuple(result)


def _quotient_factor(
    numerator: _QuotientPolynomial,
    denominator: _ExactAffine,
    owner: _PolynomialAttempt,
) -> _QuotientPolynomial | None:
    c, dx, dy = denominator
    if dx == dy == 0:
        return None
    divisor = {(0, 0): c, (1, 0): dx, (0, 1): dy}
    divisor = {term: value for term, value in divisor.items() if value}
    # Lexicographic division by an affine polynomial terminates on degree<=5.
    pivot = (1, 0) if dx else (0, 1)
    remainder = dict(numerator)
    quotient: _QuotientPolynomial = {}
    while remainder:
        owner.charge()
        lead = max(remainder)
        if lead[0] < pivot[0] or lead[1] < pivot[1]:
            return None
        term = (lead[0] - pivot[0], lead[1] - pivot[1])
        if sum(term) > 4:
            return None
        coefficient = _polynomial_fraction_op(
            remainder[lead], divisor[pivot], "div", owner
        )
        quotient[term] = _polynomial_fraction_op(
            quotient.get(term, Fraction(0)), coefficient, "add", owner
        )
        product = _quotient_product({term: coefficient}, divisor, owner)
        assert product is not None
        remainder = _quotient_add(remainder, product, owner, subtract=True)
    return quotient


def _quotient_vertex_limits(
    vertices: tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...],
    owner: _PolynomialAttempt,
) -> tuple[Fraction, Fraction] | None:
    owner.charge()
    ds = [v[3] for v in vertices]
    if any(d < 0 for d in ds) and any(d > 0 for d in ds):
        return None
    ratios = []
    for _, _, numerator, denominator in vertices:
        owner.charge()
        if not denominator:
            if numerator:
                return None
        else:
            ratios.append(_polynomial_fraction_op(numerator, denominator, "div", owner))
    if not ratios:
        return None
    lo = hi = ratios[0]
    for ratio in ratios[1:]:
        # Checked subtraction supplies ordering without unchecked crossproducts.
        if _polynomial_fraction_op(ratio, lo, "sub", owner) < 0:
            lo = ratio
        if _polynomial_fraction_op(ratio, hi, "sub", owner) > 0:
            hi = ratio
    return lo, hi


def _quotient_old_range(
    attempt: _LinearPieceAttempt,
    node: ast.AST,
    polynomial: bool,
) -> tuple[float, float] | None:
    """Nonthrowing domain-applicability probe; real arithmetic failures stay sticky.

    Probe nested denominators before any old reciprocal is executed. Returning
    None here means a finite formal range touches zero, never a caught failure.
    """
    owner = _linear_piece_polynomial_owner(attempt)
    for child in ast.walk(node):
        owner.charge()
        if isinstance(child, ast.BinOp) and isinstance(child.op, ast.Div):
            extent = _quotient_old_range(attempt, child.right, polynomial)
            if extent is None or extent[0] <= 0 <= extent[1]:
                return None
    if polynomial:
        value = _polynomial_build(node, owner, attempt.polynomial_memo)
        lower = _polynomial_coefficient_range(
            tuple(_polynomial_point(c, owner) for c in value.lower), owner
        )
        upper = _polynomial_coefficient_range(
            tuple(_polynomial_point(c, owner) for c in value.upper), owner
        )
        return min(lower.lo, upper.lo), max(lower.hi, upper.hi)
    cover = _linear_piece_build(attempt, node)
    if cover is None or len(cover.pieces) != 1:
        attempt.decline("quotient_old_operand")
        raise _PolynomialDecline
    extent = _linear_piece_range(cover.pieces[0].bounds, attempt)
    if extent is None:
        attempt.decline("quotient_old_range")
        raise _PolynomialDecline
    return extent.lo, extent.hi


def _quotient_simple_source(
    node: ast.AST, owner: _PolynomialAttempt
) -> tuple[_QuotientSourceStep, ...] | None:
    """Compile syntax only, after excluding every constant-only composite."""

    def eligible(current: ast.AST) -> tuple[bool, bool]:
        owner.charge()
        if isinstance(current, ast.Constant):
            return type(current.value) in (int, float), False
        if isinstance(current, ast.Name):
            return current.id in {"x", "y"}, True
        if isinstance(current, ast.UnaryOp) and isinstance(
            current.op, (ast.UAdd, ast.USub)
        ):
            valid, variable = eligible(current.operand)
            return valid and variable, variable
        if isinstance(current, ast.BinOp) and isinstance(
            current.op, (ast.Add, ast.Sub)
        ):
            left, lv = eligible(current.left)
            right, rv = eligible(current.right)
            return left and right and (lv or rv), lv or rv
        return False, False

    if not eligible(node)[0]:
        return None
    steps: list[_QuotientSourceStep] = []

    def compile(current: ast.AST) -> bool:
        owner.charge()
        if isinstance(current, ast.Constant):
            scalar = _polynomial_numeric_constant(current, owner)
            if scalar is None:
                return False
            steps.append(_QuotientSourceStep("constant", scalar))
        elif isinstance(current, ast.Name):
            steps.append(_QuotientSourceStep(current.id))
        elif isinstance(current, ast.UnaryOp):
            if not compile(current.operand):
                return False
            steps.append(
                _QuotientSourceStep(
                    "positive" if isinstance(current.op, ast.UAdd) else "negative"
                )
            )
        else:
            assert isinstance(current, ast.BinOp)
            left, right = compile(current.left), compile(current.right)
            if not left or not right:
                return False
            steps.append(
                _QuotientSourceStep("add" if isinstance(current.op, ast.Add) else "sub")
            )
        return True

    return tuple(steps) if compile(node) else None


def _quotient_nonzero_scalar_source(node: ast.AST, owner: _PolynomialAttempt) -> bool:
    """A total nonzero scalar fact, without polynomial or scalar products."""
    owner.charge()
    if isinstance(node, ast.Constant):
        value = _polynomial_numeric_constant(node, owner)
        return value is not None and value.numerator != 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _quotient_nonzero_scalar_source(node.operand, owner)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        left = _quotient_nonzero_scalar_source(node.left, owner)
        right = _quotient_nonzero_scalar_source(node.right, owner)
        return left and right
    return False


def _quotient_prepare_source_uncached(
    attempt: _LinearPieceAttempt, owner: _PolynomialAttempt
) -> _QuotientSourcePreparation:
    candidates: list[_QuotientSourceCandidate] = []
    conditional = legacy = False
    visited = 0
    for root in attempt.roots:
        for node in ast.walk(root):
            owner.charge()
            visited += 1
            if visited > 128:
                owner.decline_reason = "source_nodes"
                raise _PolynomialDecline
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                conditional |= node.func.id in _CONDITIONAL_NAMES
                legacy |= node.func.id in {"floor", "abs", "min", "max"}
            if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Div):
                continue
            variable = False
            for child in ast.walk(node.right):
                owner.charge()
                variable |= isinstance(child, ast.Name) and child.id in {"x", "y"}
            if variable:
                candidates.append(
                    _QuotientSourceCandidate(
                        node,
                        node.left,
                        node.right,
                        _quotient_simple_source(node.right, owner),
                        _quotient_nonzero_scalar_source(node.left, owner),
                    )
                )
    return _QuotientSourcePreparation(
        attempt.roots, tuple(candidates), conditional, legacy
    )


def _quotient_prepare_source(
    attempt: _LinearPieceAttempt,
) -> _QuotientSourcePreparation:
    owner = _linear_piece_polynomial_owner(attempt)
    owner.charge(len(attempt.roots) + 1)
    ops = attempt.ops
    eligible = bool(attempt.roots) and all(
        ops._source_preparation_nodes.get(id(root)) is root for root in attempt.roots
    )
    prepared = ops._quotient_source_preparation.get(attempt.roots) if eligible else None
    if prepared is not None:
        owner.charge(len(prepared.candidates))
        if prepared.roots == attempt.roots and all(
            item.node.left is item.numerator and item.node.right is item.denominator
            for item in prepared.candidates
        ):
            return prepared
    prepared = _quotient_prepare_source_uncached(attempt, owner)
    if eligible:
        if len(ops._quotient_source_preparation) >= _SOURCE_PREPARATION_MAX_ENTRIES:
            ops._quotient_source_preparation.clear()
        ops._quotient_source_preparation[attempt.roots] = prepared
    return prepared


def _quotient_simple_values(
    steps: tuple[_QuotientSourceStep, ...], owner: _PolynomialAttempt
) -> tuple[_CInterval, ...]:
    stack: list[tuple[_CInterval, ...]] = []
    for step in steps:
        owner.charge()
        operation = step.operation
        if operation == "constant":
            assert step.scalar is not None
            value = _polynomial_fraction(step.scalar, owner)
            zero = _polynomial_point(0.0, owner)
            stack.append((value, zero, zero))
        elif operation in {"x", "y"}:
            lo, hi = owner.basis.x if operation == "x" else owner.basis.y
            origin = _polynomial_point(lo, owner)
            width = _polynomial_native(
                "sub", _polynomial_point(hi, owner), origin, owner
            )
            zero = _polynomial_point(0.0, owner)
            stack.append(
                (origin, width, zero) if operation == "x" else (origin, zero, width)
            )
        elif operation in {"positive", "negative"}:
            if operation == "negative":
                child = stack.pop()
                minus = _polynomial_point(-1.0, owner)
                stack.append(
                    tuple(_polynomial_native("mul", c, minus, owner) for c in child)
                )
        else:
            assert operation in {"add", "sub"}
            right, left = stack.pop(), stack.pop()
            stack.append(
                tuple(
                    _polynomial_native(operation, a, b, owner)
                    for a, b in zip(left, right)
                )
            )
    assert len(stack) == 1
    return stack[0]


def _quotient_simple_extent(
    values: tuple[_CInterval, ...], owner: _PolynomialAttempt
) -> tuple[float, float]:
    # Both old coefficient planes are enclosed. Preserve the adaptive affine
    # Bernstein constant/x/y order, explicit mul1/add0, and LINEAR extrema.
    total, one = _polynomial_point(0.0, owner), _polynomial_point(1.0, owner)
    for index, value in enumerate(values):
        owner.charge()
        if index:
            value = owner.ops.make(min(0.0, value.lo), max(0.0, value.hi))
        term = _polynomial_native("mul", value, one, owner)
        total = _polynomial_native("add", total, term, owner)
    return total.lo, total.hi


def _quotient_simple_old_range(
    node: ast.AST, owner: _PolynomialAttempt
) -> tuple[float, float] | None:
    steps = _quotient_simple_source(node, owner)
    return (
        None
        if steps is None
        else _quotient_simple_extent(_quotient_simple_values(steps, owner), owner)
    )


def _quotient_strict_crossing(
    values: tuple[_CInterval, ...], owner: _PolynomialAttempt
) -> bool:
    """Use only after the old gate is finite and inconclusive, on its coefficients."""
    c, dx, dy = values
    negative, positive = c.hi < 0, c.lo > 0
    zero = c.lo == 0 and c.hi == 0
    # Every prefix is contained in the corresponding already-finite gate
    # prefix. No new physical-endpoint expression or alternative summation.
    cx = _polynomial_native("add", c, dx, owner)
    negative |= cx.hi < 0
    positive |= cx.lo > 0
    zero |= cx.lo == 0 and cx.hi == 0
    owner.charge()
    if (negative and positive) or (zero and (negative or positive)):
        return True
    cy = _polynomial_native("add", c, dy, owner)
    negative |= cy.hi < 0
    positive |= cy.lo > 0
    zero |= cy.lo == 0 and cy.hi == 0
    owner.charge()
    if (negative and positive) or (zero and (negative or positive)):
        return True
    cxy = _polynomial_native("add", cx, dy, owner)
    owner.charge()
    negative |= cxy.hi < 0
    positive |= cxy.lo > 0
    zero |= cxy.lo == 0 and cxy.hi == 0
    # A singleton zero and a nonzero corner exclude both bounded branches for
    # a total nonzero scalar numerator, while excluding the all-zero EMPTY case.
    return (negative and positive) or (zero and (negative or positive))


def _quotient_old_polynomial_nodes(attempt: _LinearPieceAttempt) -> set[ast.AST]:
    """Discover old islands only when an inconclusive old-range probe needs them."""
    owner = _linear_piece_polynomial_owner(attempt)
    result: set[ast.AST] = set()
    pending = list(attempt.roots)
    while pending:
        original = pending.pop()
        owner.charge()
        if original not in attempt.section_subtrees and _linear_piece_polynomial_source(
            original
        ):
            for child in ast.walk(original):
                owner.charge()
                result.add(child)
        else:
            pending.extend(ast.iter_child_nodes(original))
    return result


def _linear_piece_prepare_quotients(attempt: _LinearPieceAttempt) -> bool:
    prepared = attempt.quotient_source
    if prepared is None:
        # Direct helper callers and nonquotient attempts keep the old empty
        # fast exit without allocating a new polynomial owner.
        if not any(
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and any(
                isinstance(child, ast.Name) and child.id in {"x", "y"}
                for child in ast.walk(node.right)
            )
            for root in attempt.roots
            for node in ast.walk(root)
        ):
            return True
    try:
        owner = _linear_piece_polynomial_owner(attempt)
        if prepared is None:
            prepared = _quotient_prepare_source(attempt)
            attempt.quotient_source = prepared
        old_polynomial_nodes: set[ast.AST] | None = None
        polynomials: dict[ast.AST, _QuotientPolynomial | None] = {}
        for item in prepared.candidates:
            owner.charge()
            node = item.node
            if (
                item.nonzero_scalar
                and isinstance(item.denominator, ast.Name)
                and item.denominator.id in {"x", "y"}
            ):
                lo, hi = (
                    attempt.basis.x if item.denominator.id == "x" else attempt.basis.y
                )
                if (
                    math.isfinite(lo)
                    and math.isfinite(hi)
                    and lo <= 0 <= hi
                    and lo < hi
                ):
                    # Original coordinate attains zero and a nonzero value:
                    # neither bounded branch nor EMPTY can apply. No sound old
                    # whole-box denominator enclosure can strictly separate.
                    continue
            if item.simple is not None:
                values = _quotient_simple_values(item.simple, owner)
                simple_extent = _quotient_simple_extent(values, owner)
                if simple_extent[0] > 0 or simple_extent[1] < 0:
                    # Existing OLD success remains first, without corner work.
                    continue
                if item.nonzero_scalar and _quotient_strict_crossing(values, owner):
                    # Strict true signs disprove factor, one-sign B and EMPTY.
                    continue
            source = attempt.key(node)
            if source in attempt.quotient_proofs:
                continue
            exact_d = _quotient_exact(node.right, owner, polynomials)
            if exact_d is None or any(sum(term) > 1 for term in exact_d):
                continue
            denominator = (
                exact_d.get((0, 0), Fraction(0)),
                exact_d.get((1, 0), Fraction(0)),
                exact_d.get((0, 1), Fraction(0)),
            )
            values = _quotient_affine_values(denominator, attempt.basis, owner)
            # Sign tests allocate no Fraction comparison cross-products. Exact
            # zero contact disproves separation of every sound OLD envelope.
            negative = any(value[2].numerator < 0 for value in values)
            positive = any(value[2].numerator > 0 for value in values)
            zero = any(value[2].numerator == 0 for value in values)
            reaches_zero = zero or (negative and positive)
            if not reaches_zero:
                if old_polynomial_nodes is None:
                    old_polynomial_nodes = _quotient_old_polynomial_nodes(attempt)
                old_extent = _quotient_old_range(
                    attempt,
                    node.right,
                    attempt.retained or node in old_polynomial_nodes,
                )
                if old_extent is not None and (old_extent[0] > 0 or old_extent[1] < 0):
                    # No factor/vertex certificate work on applicable OLD range.
                    continue
            numerator = _quotient_exact(node.left, owner, polynomials)
            if numerator is None or any(sum(term) > 5 for term in numerator):
                continue
            if (
                reaches_zero
                and (negative or positive)
                and set(numerator) == {(0, 0)}
                and numerator[(0, 0)] != 0
            ):
                # A nonzero constant has no affine factor. Crossing D fails B's
                # one-sign rule; weak-sign zero contact fails its zero-vertex
                # obligation. All-zero D and zero P deliberately bypass this.
                continue
            c, dx, dy = denominator
            mapped = (
                values[0][2],
                _polynomial_fraction_op(values[1][2], values[0][2], "sub", owner),
                _polynomial_fraction_op(values[3][2], values[0][2], "sub", owner),
            )
            quotient: _QuotientPolynomial = {}
            vertices: tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...] = ()
            limits = None
            if all(value[2] == 0 for value in values):
                kind = "empty"
            else:
                if dx == dy == 0:
                    continue
                factor = _quotient_factor(numerator, denominator, owner)
                if factor is not None:
                    # A faulty division result cannot publish a false identity.
                    d = {
                        term: value
                        for term, value in (((0, 0), c), ((1, 0), dx), ((0, 1), dy))
                        if value
                    }
                    if _quotient_product(factor, d, owner) != numerator:
                        attempt.decline("quotient_identity")
                        return False
                    kind, quotient = "factor", factor
                elif all(sum(term) <= 1 for term in numerator):
                    p = tuple(
                        numerator.get(term, Fraction(0))
                        for term in ((0, 0), (1, 0), (0, 1))
                    )
                    pv = _quotient_affine_values(
                        (p[0], p[1], p[2]), attempt.basis, owner
                    )
                    vertices = tuple(
                        (x, y, pvalue, dvalue)
                        for (x, y, pvalue), (_, _, dvalue) in zip(pv, values)
                    )
                    limits = _quotient_vertex_limits(vertices, owner)
                    if limits is None:
                        continue
                    kind = "vertices"
                else:
                    continue
            proof = _QuotientProof(
                attempt,
                attempt.basis,
                source,
                attempt.key(node.left),
                attempt.key(node.right),
                tuple(sorted(numerator.items())),
                denominator,
                mapped,
                kind,
                tuple(sorted(quotient.items())),
                vertices,
                limits,
            )
            attempt.quotient_proofs[source] = proof
            attempt.quotient_manifest += (proof,)
        if attempt.quotient_proofs:
            for root in attempt.roots:
                for node in reversed(list(ast.walk(root))):
                    owner.charge()
                    if (
                        isinstance(node, ast.BinOp)
                        and isinstance(node.op, ast.Div)
                        and attempt.key(node) in attempt.quotient_proofs
                    ) or any(
                        child in attempt.quotient_subtrees
                        for child in ast.iter_child_nodes(node)
                    ):
                        attempt.quotient_subtrees.add(node)
            attempt.retained = True
        return True
    except _PolynomialDecline:
        _linear_piece_active(attempt)
        return False


def _linear_piece_quotient_valid(
    attempt: _LinearPieceAttempt, proof: _QuotientProof
) -> bool:
    owner = _linear_piece_polynomial_owner(attempt)
    owner.charge()
    node = attempt.source_nodes.get(proof.source)
    valid = (
        proof.attempt is attempt
        and proof.basis is attempt.basis
        and any(proof is expected for expected in attempt.quotient_manifest)
        and attempt.quotient_proofs.get(proof.source) is proof
        and isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Div)
    )
    if valid:
        assert isinstance(node, ast.BinOp)
        for source_node, key in (
            (node, proof.source),
            (node.left, proof.numerator_source),
            (node.right, proof.denominator_source),
        ):
            for _ in ast.walk(source_node):
                owner.charge()
            if _expression_cache_key_uncached(source_node) != key:
                valid = False
    if not valid:
        attempt.decline("quotient_certificate")
    return valid


def _quotient_mapped(
    coefficients: _QuotientCoefficients,
    owner: _PolynomialAttempt,
) -> _QuotientPolynomial:
    xl, xh = map(Fraction, owner.basis.x)
    yl, yh = map(Fraction, owner.basis.y)
    coordinates = (
        {(0, 0): xl, (1, 0): _polynomial_fraction_op(xh, xl, "sub", owner)},
        {(0, 0): yl, (0, 1): _polynomial_fraction_op(yh, yl, "sub", owner)},
    )
    powers = []
    for coordinate in coordinates:
        axis = [{(0, 0): Fraction(1)}]
        for _ in range(4):
            product = _quotient_product(axis[-1], coordinate, owner)
            assert product is not None
            axis.append(product)
        powers.append(axis)
    result: _QuotientPolynomial = {}
    for (i, j), value in coefficients:
        owner.charge()
        product = _quotient_product(powers[0][i], powers[1][j], owner)
        assert product is not None
        scaled = {
            term: _polynomial_fraction_op(c, value, "mul", owner)
            for term, c in product.items()
        }
        result = _quotient_add(result, scaled, owner)
    return result


def _linear_piece_quotient(
    attempt: _LinearPieceAttempt, proof: _QuotientProof
) -> _LinearPieceCover | None:
    if not _linear_piece_quotient_valid(attempt, proof):
        return None
    if proof.kind == "empty":
        return _linear_piece_cover(attempt, [])
    owner = _linear_piece_polynomial_owner(attempt)
    if proof.kind == "factor":
        mapped = _quotient_mapped(proof.quotient, owner)
        coefficients = tuple(
            _polynomial_fraction(mapped.get(term, Fraction(0)), owner)
            for term in _POLYNOMIAL_TERMS
        )
        value = _PolynomialBounds(
            owner,
            attempt.basis,
            tuple(v.lo for v in coefficients),
            tuple(v.hi for v in coefficients),
        )
    else:
        assert proof.limits is not None
        lo = _polynomial_fraction(proof.limits[0], owner)
        hi = _polynomial_fraction(proof.limits[1], owner)
        value = _PolynomialBounds(
            owner, attempt.basis, (lo.lo, *((0.0,) * 14)), (hi.hi, *((0.0,) * 14))
        )
    attempt.quotient_payloads[proof.source] = value
    guards = (
        _LinearGuard("defined", (proof.source,), "defined"),
        _LinearGuard("nonzero", (proof.denominator_source,), "!=", 0),
    )
    return _linear_piece_cover(
        attempt, [_linear_piece_make(attempt, value, guards, ())]
    )


def _linear_piece_quotient_cover_valid(
    attempt: _LinearPieceAttempt, cover: _LinearPieceCover
) -> bool:
    if not attempt.quotient_manifest or cover.source is None:
        return True
    node = attempt.source_nodes.get(cover.source)
    if node is None:
        attempt.decline("quotient_source")
        return False
    owner = _linear_piece_polynomial_owner(attempt)
    sources = set()
    for child in ast.walk(node):
        owner.charge()
        if isinstance(child, ast.BinOp) and isinstance(child.op, ast.Div):
            sources.add(attempt.key(child))
    for proof in attempt.quotient_manifest:
        owner.charge()
        if proof.source not in sources:
            continue
        if not _linear_piece_quotient_valid(attempt, proof):
            return False
        if proof.kind == "empty":
            if cover.pieces:
                attempt.decline("quotient_empty_domain")
                return False
            continue
        required = (
            _LinearGuard("defined", (proof.source,), "defined"),
            _LinearGuard("nonzero", (proof.denominator_source,), "!=", 0),
        )
        if any(any(g not in piece.guards for g in required) for piece in cover.pieces):
            attempt.decline("quotient_guard")
            return False
        if cover.source == proof.source and (
            len(cover.pieces) != 1
            or cover.pieces[0].assignments
            or cover.pieces[0].bounds is not attempt.quotient_payloads.get(proof.source)
        ):
            attempt.decline("quotient_complete_source")
            return False
    return True


def _linear_piece_section_split(
    attempt: _LinearPieceAttempt,
    phase: _ExactAffine,
    leaf: _SectionLeaf,
    cut: Fraction,
) -> tuple[_SectionLeaf, _SectionLeaf]:
    owner = _linear_piece_polynomial_owner(attempt)
    budget = _linear_piece_geometry(attempt)
    plane = (_polynomial_fraction_op(phase[0], cut, "sub", owner), phase[1], phase[2])
    children = []
    for choice in (0, 1):
        owner.charge()
        coefficients = plane if choice == 0 else tuple(-c for c in plane)
        geometry = _constraint_clip(
            leaf.geometry,
            (
                _LinearHalfplane(
                    (coefficients[0], coefficients[1], coefficients[2]), choice == 1
                ),
            ),
            budget,
        )
        if geometry is None or not geometry.feasible:
            budget.decline(budget.reason or "section_split")
        assert geometry is not None
        children.append(_SectionLeaf((*leaf.conditions, (cut, choice)), geometry))
    return children[0], children[1]


def _linear_piece_section_extent(
    attempt: _LinearPieceAttempt,
    phase: _ExactAffine,
    leaf: _SectionLeaf | _SectionRangeLeaf,
) -> _CInterval:
    owner = _linear_piece_polynomial_owner(attempt)
    if isinstance(leaf, _SectionLeaf):
        cell = _ConditionalCell(owner, attempt.basis, (), leaf.geometry)
        return _conditional_extent(phase, cell, _linear_piece_geometry(attempt))
    # Each temporary leaf is rooted in this phase's original square image and
    # restricted only by its own recorded cuts. Keep the existing outward
    # conversion; strict membership belongs to the eventual geometric cell.
    lower = _polynomial_fraction(leaf.extent[0], owner)
    upper = _polynomial_fraction(leaf.extent[1], owner)
    owner.charge()
    return attempt.ops.make(lower.lo, upper.hi)


def _linear_piece_section_range_split(
    attempt: _LinearPieceAttempt, leaf: _SectionRangeLeaf, cut: Fraction
) -> tuple[_SectionRangeLeaf, _SectionRangeLeaf]:
    # The caller checked a strictly interior cut with the bounded comparator.
    owner = _linear_piece_polynomial_owner(attempt)
    owner.charge()
    positive = _SectionRangeLeaf((*leaf.conditions, (cut, 0)), (cut, leaf.extent[1]))
    owner.charge()
    negative = _SectionRangeLeaf((*leaf.conditions, (cut, 1)), (leaf.extent[0], cut))
    return positive, negative


def _linear_piece_section_capable(
    attempt: _LinearPieceAttempt,
    name: str,
    phase: _ExactAffine,
    leaf: _SectionLeaf | _SectionRangeLeaf,
) -> bool:
    owner = _linear_piece_polynomial_owner(attempt)
    owner.charge()
    key = ((phase, leaf.conditions), name)
    if key not in attempt.section_capabilities:
        extent = _linear_piece_section_extent(attempt, phase, leaf)
        attempt.section_capabilities[key] = (
            _conditional_capability(name, extent, owner) is not None
        )
    return attempt.section_capabilities[key]


def _linear_piece_endpoint_capable(
    attempt: _LinearPieceAttempt,
    name: str,
    phase: _ExactAffine,
    leaf: _SectionLeaf | _SectionRangeLeaf,
) -> _EndpointCapability:
    # Separate mode namespace: a strict-smooth negative cannot poison this cache.
    owner = _linear_piece_polynomial_owner(attempt)
    owner.charge()
    key = ((phase, leaf.conditions), name)
    if key not in attempt.endpoint_capabilities:
        extent = _linear_piece_section_extent(attempt, phase, leaf)
        attempt.endpoint_capabilities[key] = _conditional_endpoint_capability(
            name, extent, owner
        )
    return attempt.endpoint_capabilities[key]


def _linear_piece_register_section(
    attempt: _LinearPieceAttempt, source: str, phase: _ExactAffine, cut: Fraction
) -> int:
    owner = _linear_piece_polynomial_owner(attempt)
    site = attempt.site(
        "zero" if cut == 0 else "section",
        (source,),
        None if cut == 0 else (phase, cut),
    )
    if site is None:
        raise _PolynomialDecline
    plane = (_polynomial_fraction_op(phase[0], cut, "sub", owner), phase[1], phase[2])
    record = _SectionCut(source, phase, cut, plane)
    previous = attempt.section_cuts.get(site)
    if previous is not None and previous != record:
        attempt.decline("section_identity")
        raise _PolynomialDecline
    attempt.section_cuts[site] = record
    attempt.section_phases[site] = plane
    return site


def _linear_piece_planned_site(
    attempt: _LinearPieceAttempt, plan: _SectionPlan, cut: Fraction
) -> int:
    """Resolve the frozen cut inventory; construction cannot repair metadata."""
    owner = _linear_piece_polynomial_owner(attempt)
    owner.charge()
    descriptor: _SiteDescriptor = (
        ("zero", (plan.source,))
        if cut == 0
        else ("section", (plan.source,), plan.phase, cut)
    )
    site = attempt.sites.get(descriptor)
    record = None if site is None else attempt.section_cuts.get(site)
    if (
        record is None
        or record.source != plan.source
        or record.phase != plan.phase
        or record.cut != cut
        or attempt.section_phases.get(site) != record.plane
    ):
        attempt.decline("section_identity")
        raise _PolynomialDecline
    assert site is not None
    return site


def _linear_piece_section_guard_valid(
    attempt: _LinearPieceAttempt, guard: _LinearGuard
) -> bool:
    if guard.site is None or guard.choice not in {0, 1}:
        return False
    record = attempt.section_cuts.get(guard.site)
    if record is None:
        return False
    descriptor: _SiteDescriptor = (
        ("zero", (record.source,))
        if record.cut == 0
        else ("section", (record.source,), record.phase, record.cut)
    )
    return (
        guard.kind == ("zero" if record.cut == 0 else "section")
        and guard.sources == (record.source,)
        and guard.cut == record.cut
        and guard.operator == (">=" if guard.choice == 0 else "<")
        and attempt.sites.get(descriptor) == guard.site
        and attempt.section_phases.get(guard.site) == record.plane
    )


def _linear_piece_partition(
    attempt: _LinearPieceAttempt,
    source: str,
    phase: _ExactAffine,
    names: tuple[str, ...],
    *,
    endpoint_names: frozenset[str] = frozenset(),
    quadratic_demands: tuple[_QuadraticDemand, ...] = (),
) -> _SectionPlan:
    owner = _linear_piece_polynomial_owner(attempt)
    budget = _linear_piece_geometry(attempt)
    whole = _SectionLeaf((), _constraint_square())
    lo, hi = _conditional_extrema(phase, whole.geometry, budget)
    leaves = [_SectionRangeLeaf((), (lo, hi))]
    splits: list[tuple[tuple[tuple[Fraction, int], ...], Fraction]] = []
    if (
        _constraint_cmp(lo, Fraction(0), budget) < 0
        and _constraint_cmp(Fraction(0), hi, budget) < 0
    ):
        _linear_piece_register_section(attempt, source, phase, Fraction(0))
        positive, negative = _linear_piece_section_range_split(
            attempt, leaves[0], Fraction(0)
        )
        splits.append(((), Fraction(0)))
        leaves = [negative, positive]
    index = 0
    while index < len(leaves):
        owner.charge()
        leaf = leaves[index]
        key = (phase, leaf.conditions)
        if key not in attempt.section_candidates:
            if len(attempt.section_candidates) + len(attempt.partial_candidates) == 24:
                attempt.decline("section_candidates")
                raise _PolynomialDecline
            attempt.section_candidates.add(key)
        # Evaluate every frozen demand, not just a short-circuit prefix.
        available = []
        terminal = False
        for name in names:
            if name in endpoint_names:
                capability = _linear_piece_endpoint_capable(attempt, name, phase, leaf)
                available.append(isinstance(capability, tuple))
                terminal |= capability is None or capability == "contact"
            else:
                available.append(
                    _linear_piece_section_capable(attempt, name, phase, leaf)
                )
        for demand in quadratic_demands:
            available.append(
                _linear_piece_quadratic_capable(attempt, demand, phase, leaf)
            )
        if terminal:
            # No bisection/retry can create the missing represented contact.
            attempt.decline("endpoint_contact")
            raise _PolynomialDecline
        if all(available):
            index += 1
            continue
        if len(leaves) == 8:
            attempt.decline("section_pieces")
            raise _PolynomialDecline
        lo, hi = leaf.extent
        cut = _polynomial_fraction_op(
            _polynomial_fraction_op(lo, hi, "add", owner), Fraction(2), "div", owner
        )
        if (
            _constraint_cmp(lo, cut, budget) >= 0
            or _constraint_cmp(cut, hi, budget) >= 0
        ):
            attempt.decline("section_midpoint")
            raise _PolynomialDecline
        _linear_piece_register_section(attempt, source, phase, cut)
        positive, negative = _linear_piece_section_range_split(attempt, leaf, cut)
        splits.append((leaf.conditions, cut))
        leaves[index : index + 1] = [negative, positive]
    # Materialize only a complete phase plan, replaying each original split
    # once. This preserves exact vertex order and strict halfplanes without
    # rebuilding shared prefixes independently for every terminal leaf.
    geometry: dict[tuple[tuple[Fraction, int], ...], _SectionLeaf] = {(): whole}
    for conditions, cut in splits:
        parent = geometry.pop(conditions)
        positive, negative = _linear_piece_section_split(attempt, phase, parent, cut)
        geometry[positive.conditions] = positive
        geometry[negative.conditions] = negative
    return _SectionPlan(
        source, phase, tuple(geometry[leaf.conditions] for leaf in leaves)
    )


def _linear_piece_domain_signature(name: str) -> str:
    return (
        "nonnegative" if name == "sqrt" else "above_one" if name == "acosh" else "unit"
    )


def _linear_piece_domain_boundaries(
    signature: str,
) -> tuple[tuple[Fraction, bool], ...]:
    if signature == "nonnegative":
        return ((Fraction(0), True),)
    if signature == "above_one":
        return ((Fraction(1), True),)
    if signature == "unit":
        return ((Fraction(-1), True), (Fraction(1), False))
    return ()


def _linear_piece_domain_plane(
    attempt: _LinearPieceAttempt, phase: _ExactAffine, cut: Fraction, lower: bool
) -> _ExactAffine:
    owner = _linear_piece_polynomial_owner(attempt)
    constant = _polynomial_fraction_op(phase[0], cut, "sub", owner)
    return (
        (constant, phase[1], phase[2]) if lower else (-constant, -phase[1], -phase[2])
    )


def _linear_piece_domain_geometry(
    attempt: _LinearPieceAttempt, phase: _ExactAffine, signature: str
) -> _LinearConstraintCell:
    budget = _linear_piece_geometry(attempt)
    boundaries = _linear_piece_domain_boundaries(signature)
    if not boundaries:
        budget.decline("partial_domain_identity")
    geometry = _constraint_square()
    for cut, lower in boundaries:
        clipped = _constraint_clip(
            geometry,
            (_LinearHalfplane(_linear_piece_domain_plane(attempt, phase, cut, lower)),),
            budget,
        )
        if clipped is None:
            budget.decline(budget.reason or "partial_domain_clip")
        assert clipped is not None
        geometry = clipped
    return geometry


def _linear_piece_domain_site(
    attempt: _LinearPieceAttempt,
    source: str,
    phase: _ExactAffine,
    signature: str,
    cut: Fraction,
    lower: bool,
) -> int:
    # Full phase/domain identity makes one required site an injective witness
    # for each partial group. Equal planes from different phases do not alias.
    descriptor: _SiteDescriptor = ("domain", (source,), phase, signature, cut, lower)
    if descriptor not in attempt.sites:
        if len(attempt.sites) == 8:
            attempt.decline("cut_sites")
            raise _PolynomialDecline
        attempt.sites[descriptor] = len(attempt.sites)
    site = attempt.sites[descriptor]
    record = _DomainCut(
        source,
        phase,
        signature,
        cut,
        lower,
        _linear_piece_domain_plane(attempt, phase, cut, lower),
    )
    previous = attempt.domain_cuts.get(site)
    if previous is not None and previous != record:
        attempt.decline("partial_domain_identity")
        raise _PolynomialDecline
    attempt.domain_cuts[site] = record
    return site


def _linear_piece_domain_guard_valid(
    attempt: _LinearPieceAttempt, guard: _LinearGuard
) -> bool:
    record = attempt.domain_cuts.get(guard.site) if guard.site is not None else None
    if record is None:
        return False
    descriptor: _SiteDescriptor = (
        "domain",
        (record.source,),
        record.phase,
        record.signature,
        record.cut,
        record.lower,
    )
    return (
        guard.kind == "domain"
        and guard.choice == 0
        and guard.operator == ">="
        and guard.sources == (record.source,)
        and guard.cut == record.cut
        and (record.cut, record.lower)
        in _linear_piece_domain_boundaries(record.signature)
        and attempt.sites.get(descriptor) == guard.site
        and record.plane
        == _linear_piece_domain_plane(attempt, record.phase, record.cut, record.lower)
    )


def _linear_piece_partial_capable(
    attempt: _LinearPieceAttempt,
    phase: _ExactAffine,
    signature: str,
    assignments: tuple[tuple[int, int], ...],
    leaf: _SectionLeaf,
    name: str,
) -> _EndpointCapability:
    owner = _linear_piece_polynomial_owner(attempt)
    owner.charge()
    candidate = (phase, signature, assignments, leaf.geometry)
    if candidate not in attempt.partial_candidates:
        if len(attempt.partial_candidates) + len(attempt.section_candidates) == 24:
            attempt.decline("section_candidates")
            raise _PolynomialDecline
        attempt.partial_candidates.add(candidate)
    key = (*candidate, name)
    if key not in attempt.partial_capabilities:
        extent = _conditional_extent(
            phase,
            _ConditionalCell(owner, attempt.basis, assignments, leaf.geometry),
            _linear_piece_geometry(attempt),
        )
        attempt.partial_capabilities[key] = _conditional_endpoint_capability(
            name, extent, owner
        )
    return attempt.partial_capabilities[key]


def _linear_piece_partial_plan(
    attempt: _LinearPieceAttempt,
    source: str,
    phase: _ExactAffine,
    signature: str,
    names: tuple[str, ...],
) -> tuple[_SectionPlan, _LinearConstraintCell] | None:
    geometry = _linear_piece_domain_geometry(attempt, phase, signature)
    if not geometry.feasible:
        return _SectionPlan(source, phase, ()), geometry
    budget = _linear_piece_geometry(attempt)
    lo, hi = _conditional_extrema(phase, _constraint_square(), budget)
    assignments = []
    for cut, lower in _linear_piece_domain_boundaries(signature):
        required = (
            _constraint_cmp(lo, cut, budget) < 0
            if lower
            else _constraint_cmp(hi, cut, budget) > 0
        )
        if required:
            assignments.append(
                (
                    _linear_piece_domain_site(
                        attempt, source, phase, signature, cut, lower
                    ),
                    0,
                )
            )
    if not assignments:
        attempt.decline("partial_domain_identity")
        raise _PolynomialDecline
    selected = tuple(sorted(assignments))
    whole = _SectionLeaf((), geometry)
    capabilities = [
        _linear_piece_partial_capable(attempt, phase, signature, selected, whole, name)
        for name in names
    ]
    if any(c is None or c == "contact" for c in capabilities):
        return None
    leaves = (whole,)
    if any(c == "split" for c in capabilities):
        _linear_piece_register_section(attempt, source, phase, Fraction(0))
        leaves = _linear_piece_section_split(attempt, phase, whole, Fraction(0))
        capabilities = [
            _linear_piece_partial_capable(
                attempt, phase, signature, selected, leaf, name
            )
            for leaf in leaves
            for name in names
        ]
        if not all(isinstance(c, tuple) for c in capabilities):
            return None
    return _SectionPlan(source, phase, leaves, selected), geometry


def _linear_piece_partial_original_phase(
    attempt: _LinearPieceAttempt, node: ast.Call
) -> _ExactAffine | None:
    owner = _linear_piece_polynomial_owner(attempt)
    phase = _linear_piece_exact_phase(node.args[0], owner, {})
    if phase is None:
        return None
    c, dx, dy = phase
    xl, xh = map(Fraction, attempt.basis.x)
    yl, yh = map(Fraction, attempt.basis.y)
    constant = _polynomial_fraction_op(
        c, _polynomial_fraction_op(dx, xl, "mul", owner), "add", owner
    )
    constant = _polynomial_fraction_op(
        constant, _polynomial_fraction_op(dy, yl, "mul", owner), "add", owner
    )
    return (
        constant,
        _polynomial_fraction_op(
            dx, _polynomial_fraction_op(xh, xl, "sub", owner), "mul", owner
        ),
        _polynomial_fraction_op(
            dy, _polynomial_fraction_op(yh, yl, "sub", owner), "mul", owner
        ),
    )


def _linear_piece_partial_domain(
    attempt: _LinearPieceAttempt, node: ast.Call
) -> _PartialDomain | None:
    proof = attempt.partial_domains.get(node)
    plan = attempt.section_calls.get(node)
    assert isinstance(node.func, ast.Name)
    if (
        not isinstance(proof, _PartialDomain)
        or proof.attempt is not attempt
        or proof.basis is not attempt.basis
        or proof.source != attempt.key(node)
        or proof.name != node.func.id
        or proof.name not in _ENDPOINT_NAMES
        or proof.mode != "partial"
        or plan is None
        or proof.phase != plan.phase
        or proof.signature != _linear_piece_domain_signature(proof.name)
        or proof.assignments != plan.domain_assignments
    ):
        attempt.decline("partial_domain_identity")
        return None
    owner = _linear_piece_polynomial_owner(attempt)
    extent = _conditional_extent(
        proof.phase,
        _ConditionalCell(owner, attempt.basis, (), _constraint_square()),
        _linear_piece_geometry(attempt),
    )
    geometry = _linear_piece_domain_geometry(attempt, proof.phase, proof.signature)
    if (
        _linear_piece_partial_original_phase(attempt, node) != proof.phase
        or (extent.lo, extent.hi) != proof.extent
        or geometry != proof.geometry
    ):
        attempt.decline("partial_domain_identity")
        return None
    if not geometry.feasible:
        if plan.leaves or proof.assignments:
            attempt.decline("partial_domain_identity")
            return None
        return proof
    if not proof.assignments:
        attempt.decline("partial_domain_identity")
        return None
    whole_lo, whole_hi = _conditional_extrema(
        proof.phase, _constraint_square(), _linear_piece_geometry(attempt)
    )
    required = {
        (cut, lower)
        for cut, lower in _linear_piece_domain_boundaries(proof.signature)
        if (
            _constraint_cmp(whole_lo, cut, _linear_piece_geometry(attempt)) < 0
            if lower
            else _constraint_cmp(whole_hi, cut, _linear_piece_geometry(attempt)) > 0
        )
    }
    actual = set()
    for site, choice in proof.assignments:
        record = attempt.domain_cuts.get(site)
        if (
            choice != 0
            or record is None
            or record.source != plan.source
            or record.phase != proof.phase
            or record.signature != proof.signature
            or not _linear_piece_domain_guard_valid(
                attempt,
                _LinearGuard("domain", (record.source,), ">=", record.cut, site, 0),
            )
        ):
            attempt.decline("partial_domain_identity")
            return None
        actual.add((record.cut, record.lower))
    if actual != required or len(actual) != len(proof.assignments):
        attempt.decline("partial_domain_identity")
        return None
    # The frozen leaves are the full legal region or its exact zero partition.
    expected = (_SectionLeaf((), geometry),)
    lo, hi = _conditional_extrema(
        proof.phase, geometry, _linear_piece_geometry(attempt)
    )
    if (
        proof.name in {"asin", "acos"}
        and _constraint_cmp(lo, Fraction(0), _linear_piece_geometry(attempt)) < 0
        and _constraint_cmp(hi, Fraction(0), _linear_piece_geometry(attempt)) > 0
    ):
        expected = _linear_piece_section_split(
            attempt, proof.phase, expected[0], Fraction(0)
        )
    if plan.leaves != expected:
        attempt.decline("partial_domain_identity")
        return None
    return proof


def _linear_piece_partial_unary(
    attempt: _LinearPieceAttempt, node: ast.Call, child: _LinearPieceCover
) -> _LinearPieceCover | None:
    try:
        proof = _linear_piece_partial_domain(attempt, node)
        if proof is None:
            return None
        plan = attempt.section_calls[node]
        results = []
        for piece in child.pieces:
            for leaf in plan.leaves:
                if not attempt.charge():
                    return None
                assignments = dict(piece.assignments)
                guards = list(piece.guards)
                demands = list(proof.assignments)
                for cut, choice in leaf.conditions:
                    demands.append(
                        (_linear_piece_planned_site(attempt, plan, cut), choice)
                    )
                compatible = True
                for site, choice in demands:
                    if site in assignments and assignments[site] != choice:
                        compatible = False
                        break
                    assignments[site] = choice
                    if site in attempt.domain_cuts:
                        record = attempt.domain_cuts[site]
                        guard = _LinearGuard(
                            "domain", (record.source,), ">=", record.cut, site, 0
                        )
                    else:
                        record_cut = attempt.section_cuts[site]
                        guard = _LinearGuard(
                            "zero" if record_cut.cut == 0 else "section",
                            (plan.source,),
                            ">=" if choice == 0 else "<",
                            record_cut.cut,
                            site,
                            choice,
                        )
                    if guard not in guards:
                        guards.append(guard)
                if not compatible:
                    continue
                selected = tuple(sorted(assignments.items()))
                cell = _linear_piece_cell(attempt, selected)
                if cell is None:
                    attempt.decline("partial_domain_identity")
                    return None
                if not cell.geometry.feasible:
                    continue
                conditional = _conditional_endpoint_chart(
                    proof.name, proof.phase, cell, _linear_piece_geometry(attempt)
                )
                if conditional is None:
                    attempt.decline("partial_chart")
                    return None
                # Domain assignments are never discharged by a no-zero-cut leaf.
                results.append(
                    _linear_piece_make(attempt, conditional, tuple(guards), selected)
                )
        return _linear_piece_cover(attempt, results)
    except _PolynomialDecline, _LinearConstraintLimit:
        _linear_piece_active(attempt)
        return None


def _linear_piece_prepare_sections(attempt: _LinearPieceAttempt) -> bool:
    candidates = [
        node
        for root in attempt.roots
        for node in ast.walk(root)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _CONDITIONAL_NAMES
    ]
    if not candidates:
        return True
    try:
        owner = _linear_piece_polynomial_owner(attempt)
        budget = _linear_piece_geometry(attempt)
        memo: dict[ast.AST, _ExactAffine | None] = {}
        sources: dict[_ExactAffine, str] = {}
        remaining: dict[_ExactAffine, list[ast.Call]] = {}
        partial: dict[
            tuple[_ExactAffine, str], list[tuple[ast.Call, tuple[float, float]]]
        ] = {}
        whole = _SectionLeaf((), _constraint_square())
        for node in candidates:
            owner.charge()
            assert isinstance(node, ast.Call)
            phase = _linear_piece_exact_phase(node.args[0], owner, memo)
            quadratic = None
            if phase is None:
                # Bounded shape check before rational source authentication.
                # Products admit expanded quadratics without global rewriting.
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id in {"sin", "cos"}
                    and (
                        any(
                            isinstance(part, ast.BinOp)
                            and isinstance(part.op, ast.Pow)
                            and isinstance(part.right, ast.Constant)
                            and type(part.right.value) is int
                            and part.right.value == 2
                            for part in ast.walk(node.args[0])
                        )
                        or (
                            len(
                                {
                                    part.id
                                    for part in ast.walk(node.args[0])
                                    if isinstance(part, ast.Name)
                                    and part.id in {"x", "y"}
                                }
                            )
                            == 1
                            and any(
                                isinstance(part, ast.BinOp)
                                and isinstance(part.op, ast.Mult)
                                for part in ast.walk(node.args[0])
                            )
                        )
                    )
                ):
                    quadratic = _linear_piece_admitted_quadratic_source(
                        node.args[0], owner, memo
                    )
                if (
                    quadratic is None
                    or quadratic[0] is None
                    or quadratic[1] is None
                    or quadratic[2] == 0
                ):
                    continue
                phase = quadratic[1]
            c, dx, dy = phase
            xl, xh = map(Fraction, attempt.basis.x)
            yl, yh = map(Fraction, attempt.basis.y)
            constant = _polynomial_fraction_op(
                c, _polynomial_fraction_op(dx, xl, "mul", owner), "add", owner
            )
            constant = _polynomial_fraction_op(
                constant, _polynomial_fraction_op(dy, yl, "mul", owner), "add", owner
            )
            mapped = (
                constant,
                _polynomial_fraction_op(
                    dx, _polynomial_fraction_op(xh, xl, "sub", owner), "mul", owner
                ),
                _polynomial_fraction_op(
                    dy, _polynomial_fraction_op(yh, yl, "sub", owner), "mul", owner
                ),
            )
            assert isinstance(node.func, ast.Name)
            name = node.func.id
            if quadratic is not None:
                original, original_phase, a, c = quadratic
                assert original is not None and original_phase is not None
                demand = (name, a, c)
                attempt.quadratic_calls[node] = _QuadraticPhase(
                    attempt,
                    attempt.basis,
                    attempt.ops,
                    attempt.key(node),
                    original,
                    original_phase,
                    mapped,
                    demand,
                )
                operand = _polynomial_build(
                    node.args[0], owner, attempt.polynomial_memo
                )
                if _conditional_old_chart(name, operand, owner):
                    continue
                parameter_source = (
                    "quadratic-parameter:" + repr(original_phase)
                    if original is node.args[0]
                    else attempt.key(original)
                )
                source = sources.setdefault(mapped, parameter_source)
                if _linear_piece_quadratic_capable(attempt, demand, mapped, whole):
                    attempt.section_calls[node] = _SectionPlan(source, mapped, (whole,))
                else:
                    remaining.setdefault(mapped, []).append(node)
                continue
            if name not in _CONDITIONAL_LEGACY:
                extent = _conditional_extent(
                    mapped,
                    _ConditionalCell(owner, attempt.basis, (), whole.geometry),
                    budget,
                )
                if not _conditional_domain(name, extent, owner):
                    # Only the separate finite continuous domain may add charts.
                    # Ineligibility leaves existing ordinary/empty-domain owners.
                    if not _conditional_closed_domain(name, extent, owner):
                        if name in _ENDPOINT_NAMES:
                            signature = _linear_piece_domain_signature(name)
                            partial.setdefault((mapped, signature), []).append(
                                (node, (extent.lo, extent.hi))
                            )
                            sources.setdefault(mapped, attempt.key(node.args[0]))
                        continue
                    capability = _linear_piece_endpoint_capable(
                        attempt, name, mapped, whole
                    )
                    if capability is None or capability == "contact":
                        continue
                    attempt.section_domains[node] = _SectionDomain(
                        attempt,
                        attempt.basis,
                        attempt.key(node),
                        mapped,
                        (extent.lo, extent.hi),
                        name,
                        "endpoint",
                    )
                    attempt.endpoint_calls.add(node)
                    source = sources.setdefault(mapped, attempt.key(node.args[0]))
                    if isinstance(capability, tuple):
                        attempt.section_calls[node] = _SectionPlan(
                            source, mapped, (whole,)
                        )
                    else:
                        remaining.setdefault(mapped, []).append(node)
                    continue
                attempt.section_domains[node] = _SectionDomain(
                    attempt,
                    attempt.basis,
                    attempt.key(node),
                    mapped,
                    (extent.lo, extent.hi),
                    name,
                )
            operand = _polynomial_build(node.args[0], owner, attempt.polynomial_memo)
            if _conditional_old_chart(name, operand, owner):
                continue
            source = sources.setdefault(mapped, attempt.key(node.args[0]))
            lo, hi = _conditional_extrema(mapped, whole.geometry, budget)
            if name in _CONDITIONAL_LEGACY and lo < 0 < hi:
                zero_leaves = _linear_piece_section_split(
                    attempt, mapped, whole, Fraction(0)
                )
                available = [
                    _linear_piece_section_capable(attempt, name, mapped, leaf)
                    for leaf in zero_leaves
                ]
                if all(available):
                    _linear_piece_register_section(attempt, source, mapped, Fraction(0))
                    attempt.section_calls[node] = _SectionPlan(
                        source, mapped, zero_leaves
                    )
                    continue
            if _linear_piece_section_capable(attempt, name, mapped, whole):
                attempt.section_calls[node] = _SectionPlan(source, mapped, (whole,))
                continue
            remaining.setdefault(mapped, []).append(node)
        for (phase, signature), calls in partial.items():
            names = tuple(
                sorted(
                    {
                        node.func.id
                        for node, _ in calls
                        if isinstance(node.func, ast.Name)
                    }
                )
            )
            planned = _linear_piece_partial_plan(
                attempt, sources[phase], phase, signature, names
            )
            if planned is None:
                continue  # Finite contact unavailable; retain the established fallback.
            plan, geometry = planned
            for node, extent in calls:
                owner.charge()
                assert isinstance(node.func, ast.Name)
                attempt.partial_domains[node] = _PartialDomain(
                    attempt,
                    attempt.basis,
                    attempt.key(node),
                    node.func.id,
                    phase,
                    extent,
                    signature,
                    plan.domain_assignments,
                    geometry,
                )
                attempt.section_calls[node] = plan
        if len(remaining) > 8:
            attempt.decline("cut_sites")
            return False
        for phase, nodes in remaining.items():
            owner.charge()
            names = tuple(
                sorted(
                    {
                        node.func.id
                        for node in nodes
                        if isinstance(node.func, ast.Name)
                        and node not in attempt.quadratic_calls
                    }
                )
            )
            endpoint_names = frozenset(
                node.func.id
                for node in nodes
                if node in attempt.endpoint_calls and isinstance(node.func, ast.Name)
            )
            quadratic_demands = tuple(
                sorted(
                    {
                        attempt.quadratic_calls[node].demand
                        for node in nodes
                        if node in attempt.quadratic_calls
                    }
                )
            )
            plan = (
                _linear_piece_partition(
                    attempt,
                    sources[phase],
                    phase,
                    names,
                    endpoint_names=endpoint_names,
                    quadratic_demands=quadratic_demands,
                )
                if quadratic_demands
                else _linear_piece_partition(
                    attempt, sources[phase], phase, names, endpoint_names=endpoint_names
                )
                if endpoint_names
                else _linear_piece_partition(attempt, sources[phase], phase, names)
            )
            for node in nodes:
                owner.charge()
                attempt.section_calls[node] = plan
        if attempt.quadratic_calls:
            for node, proof in tuple(attempt.quadratic_calls.items()):
                plan = attempt.section_calls.get(node)
                assignments = (
                    ((),)
                    if plan is None
                    else tuple(
                        tuple(
                            sorted(
                                (_linear_piece_planned_site(attempt, plan, cut), choice)
                                for cut, choice in leaf.conditions
                            )
                        )
                        for leaf in plan.leaves
                    )
                )
                attempt.quadratic_calls[node] = replace(
                    proof,
                    cut_source=None if plan is None else plan.source,
                    plan=plan,
                    assignments=assignments,
                )
            attempt.quadratic_manifest = tuple(attempt.quadratic_calls.items())
        if attempt.section_calls or attempt.quadratic_calls:
            for root in attempt.roots:
                nodes = list(ast.walk(root))
                for node in reversed(nodes):
                    owner.charge()
                    if (
                        node in attempt.section_calls
                        or node in attempt.quadratic_calls
                        or any(
                            child in attempt.section_subtrees
                            for child in ast.iter_child_nodes(node)
                        )
                    ):
                        attempt.section_subtrees.add(node)
            attempt.retained = True
        return True
    except _PolynomialDecline, _LinearConstraintLimit:
        _linear_piece_active(attempt)
        return False


def _linear_piece_cell(
    attempt: _LinearPieceAttempt, assignments: tuple[tuple[int, int], ...]
) -> _ConditionalCell | None:
    selected = tuple(
        (site, choice)
        for site, choice in assignments
        if site in attempt.section_phases or site in attempt.domain_cuts
    )
    if not selected:
        return None
    cached = attempt.cells.get(selected)
    if cached is not None:
        return cached
    budget = _linear_piece_geometry(attempt)
    square = _constraint_square()

    def valid_prefix(
        prefix: tuple[tuple[int, int], ...], cell: _ConditionalCell
    ) -> bool:
        if (
            type(cell) is not _ConditionalCell
            or type(cell.geometry) is not _LinearConstraintCell
            or attempt.polynomial_attempt is None
            or cell.attempt is not attempt.polynomial_attempt
            or cell.basis is not attempt.basis
            or cell.assignments != prefix
            or attempt.cells.get(prefix) is not cell
            or not _linear_piece_active(attempt)
        ):
            return False
        planes = list(square.halfplanes)
        for site, choice in prefix:
            if choice not in {0, 1}:
                return False
            if site in attempt.domain_cuts:
                if choice != 0:
                    return False
                phase = attempt.domain_cuts[site].plane
            elif site in attempt.section_phases:
                phase = attempt.section_phases[site]
            else:
                return False
            coefficients = phase if choice == 0 else (-phase[0], -phase[1], -phase[2])
            planes.append(_LinearHalfplane(coefficients, choice == 1))
        return cell.geometry.halfplanes == tuple(planes)

    geometry = square
    reused: tuple[tuple[tuple[int, int], ...], _ConditionalCell] | None = None
    for length in range(len(selected) - 1, 0, -1):
        prefix = selected[:length]
        cell = attempt.cells.get(prefix)
        if cell is not None and valid_prefix(prefix, cell):
            # Same owned ordered intersection, including its closed vertices.
            geometry = cell.geometry
            reused = (prefix, cell)
            break
    suffix = selected if reused is None else selected[len(reused[0]) :]
    for site, choice in suffix:
        if choice not in {0, 1}:
            budget.decline("section_choice")
        budget.charge("operations", 3)
        if site in attempt.domain_cuts:
            if choice != 0:
                budget.decline("domain_choice")
            phase = attempt.domain_cuts[site].plane
        else:
            phase = attempt.section_phases[site]
        coefficients = phase if choice == 0 else (-phase[0], -phase[1], -phase[2])
        clipped = _constraint_clip(
            geometry, (_LinearHalfplane(coefficients, choice == 1),), budget
        )
        if clipped is None:
            budget.decline(budget.reason or "section_clip")
        assert clipped is not None
        geometry = clipped
    if reused is not None and not valid_prefix(*reused):
        # Cooperation during suffix clipping cannot launder stale prefix geometry.
        budget.decline("prefix_cell_identity")
    result = _ConditionalCell(
        _linear_piece_polynomial_owner(attempt), attempt.basis, selected, geometry
    )
    attempt.cells[selected] = result
    return result


def _linear_piece_make(
    attempt: _LinearPieceAttempt,
    bounds: _PieceBounds,
    guards: tuple[_LinearGuard, ...],
    assignments: tuple[tuple[int, int], ...],
) -> _LinearPiece:
    if isinstance(bounds, _ConditionalBounds) and (
        bounds.cell.attempt is not attempt.polynomial_attempt
        or bounds.cell.basis is not attempt.basis
        or attempt.cells.get(bounds.cell.assignments) is not bounds.cell
        or any(
            dict(assignments).get(site) != choice
            for site, choice in bounds.cell.assignments
        )
    ):
        attempt.decline("conditional_transport")
        raise _PolynomialDecline
    cell = _linear_piece_cell(attempt, assignments)
    if cell is not None:
        bounds = _ConditionalBounds(
            cell, bounds.value if isinstance(bounds, _ConditionalBounds) else bounds
        )
    return _LinearPiece(attempt, bounds, guards, assignments)


def _linear_piece_polynomial_bounds(
    bounds: _PieceBounds, attempt: _LinearPieceAttempt
) -> _PolynomialBounds:
    owner = _linear_piece_polynomial_owner(attempt)
    value = bounds.value if isinstance(bounds, _ConditionalBounds) else bounds
    return (
        value
        if isinstance(value, _PolynomialBounds)
        else _polynomial_from_linear(value, owner)
    )


def _linear_piece_linear_bounds(piece: _LinearPiece) -> _LinearBounds | None:
    attempt = piece.attempt
    if not _linear_piece_valid(piece, attempt) or not _linear_piece_active(attempt):
        attempt.decline("piece_metadata")
        return None
    value = (
        piece.bounds.value
        if isinstance(piece.bounds, _ConditionalBounds)
        else piece.bounds
    )
    if isinstance(value, _LinearBounds):
        return value
    try:
        return _polynomial_to_linear(value, _linear_piece_polynomial_owner(attempt))
    except _PolynomialDecline:
        _linear_piece_active(attempt)
        return None


def _linear_piece_range(
    bounds: _PieceBounds, attempt: _LinearPieceAttempt
) -> _CInterval | None:
    try:
        if isinstance(bounds, _ConditionalBounds):
            value = bounds.value
            linear = (
                value
                if isinstance(value, _LinearBounds)
                else _polynomial_to_linear(
                    value, _linear_piece_polynomial_owner(attempt)
                )
            )
            return _conditional_linear_range(
                linear, bounds.cell, _linear_piece_geometry(attempt)
            )
        if isinstance(bounds, _LinearBounds):
            return _linear_range(bounds, attempt.ops)
        return _polynomial_range(bounds, _linear_piece_polynomial_owner(attempt))
    except _PolynomialDecline, _LinearConstraintLimit:
        _linear_piece_active(attempt)
        return None


def _linear_piece_scale(
    bounds: _PieceBounds, scalar: Fraction, attempt: _LinearPieceAttempt
) -> _PieceBounds | None:
    if isinstance(bounds, _ConditionalBounds):
        scaled = _linear_piece_scale(bounds.value, scalar, attempt)
        assert not isinstance(scaled, _ConditionalBounds)
        return None if scaled is None else _ConditionalBounds(bounds.cell, scaled)
    if isinstance(bounds, _LinearBounds):
        return _linear_scale(bounds, scalar, attempt.ops)
    try:
        return _polynomial_scale(
            bounds, scalar, _linear_piece_polynomial_owner(attempt)
        )
    except _PolynomialDecline:
        _linear_piece_active(attempt)
        return None


def _linear_piece_enable_retained(attempt: _LinearPieceAttempt) -> bool:
    if attempt.retained or not _linear_piece_active(attempt):
        return False
    # Admission is already bounded. This is a source capability check, not a
    # numerical/model heuristic or a cache of any range/failed proof.
    guarded = nonlinear = False
    for root in attempt.roots:
        for node in ast.walk(root):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                guarded |= node.func.id in {"abs", "floor", "min", "max"}
                nonlinear |= node.func.id in {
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
            nonlinear |= isinstance(node, (ast.Mult, ast.Div, ast.Pow))
    if not guarded or not nonlinear:
        return False
    attempt.retained = True
    return True


def _linear_piece_valid(piece: _LinearPiece, attempt: _LinearPieceAttempt) -> bool:
    if piece.attempt is not attempt or not _linear_piece_active(attempt):
        return False
    bounds = piece.bounds
    domain_assignments = tuple(
        (site, choice)
        for site, choice in piece.assignments
        if site in attempt.domain_cuts
    )
    if domain_assignments and not isinstance(bounds, _ConditionalBounds):
        return False  # A partial value is never an ordinary whole-square payload.
    if isinstance(bounds, _ConditionalBounds):
        cell = bounds.cell
        if (
            cell.attempt is not attempt.polynomial_attempt
            or cell.basis is not attempt.basis
            or attempt.cells.get(cell.assignments) is not cell
            or not cell.geometry.feasible
            or (
                domain_assignments
                and cell.assignments
                != tuple(
                    (site, choice)
                    for site, choice in piece.assignments
                    if site in attempt.section_phases or site in attempt.domain_cuts
                )
            )
            or any(choice not in {0, 1} for _, choice in cell.assignments)
            or any(
                dict(piece.assignments).get(site) != choice
                for site, choice in cell.assignments
            )
            or any(
                not any(
                    g.site == site
                    and g.choice == choice
                    and (
                        _linear_piece_domain_guard_valid(attempt, g)
                        if site in attempt.domain_cuts
                        else _linear_piece_section_guard_valid(attempt, g)
                    )
                    for g in piece.guards
                )
                for site, choice in cell.assignments
            )
        ):
            return False
        value = bounds.value
    else:
        cell = None
        value = bounds
    if (
        not isinstance(value, (_LinearBounds, _PolynomialBounds))
        or value.basis is not attempt.basis
    ):
        return False
    try:
        if isinstance(value, _LinearBounds):
            if not (
                _linear_ordered_in_attempt(value, attempt.order_receipts)
                if cell is None
                else _conditional_linear_ordered(
                    value, cell, _linear_piece_geometry(attempt)
                )
            ):
                return False
        elif attempt.polynomial_attempt is None or not _polynomial_valid(
            value, attempt.polynomial_attempt
        ):
            return False
    except _LinearConstraintLimit:
        _linear_piece_active(attempt)
        return False
    if len(piece.guards) > 16 or len(piece.assignments) > 8:
        return False
    assignments = dict(piece.assignments)
    if len(assignments) != len(piece.assignments):
        return False
    for site, choice in piece.assignments:
        if site not in attempt.sites.values() or not any(
            g.site == site and g.choice == choice for g in piece.guards
        ):
            return False
    return all(
        g.site is None or assignments.get(g.site) == g.choice for g in piece.guards
    )


def _linear_piece_cover(
    attempt: _LinearPieceAttempt, pieces: list[_LinearPiece]
) -> _LinearPieceCover | None:
    if not _linear_piece_active(attempt):
        return None
    if len(pieces) > 8:
        attempt.decline("pieces")
        return None
    if not all(_linear_piece_valid(p, attempt) for p in pieces):
        attempt.decline("piece_metadata")
        return None
    return _LinearPieceCover(attempt, tuple(pieces))


def _linear_piece_merge(
    left: _LinearPiece, right: _LinearPiece, attempt: _LinearPieceAttempt
) -> tuple[tuple[_LinearGuard, ...], tuple[tuple[int, int], ...]] | None:
    if not _linear_piece_valid(left, attempt) or not _linear_piece_valid(
        right, attempt
    ):
        attempt.decline("piece_metadata")
        return None
    assignments = dict(left.assignments)
    for site, choice in right.assignments:
        if site in assignments and assignments[site] != choice:
            return None  # Deterministic same-cut incompatibility, not a failed cover.
        assignments[site] = choice
    guards = list(left.guards)
    for guard in right.guards:
        if guard not in guards:
            if len(guards) == 16:
                attempt.decline("guards")
                return None
            guards.append(guard)
    merged_assignments = tuple(sorted(assignments.items()))
    try:
        cell = _linear_piece_cell(attempt, merged_assignments)
    except _PolynomialDecline, _LinearConstraintLimit:
        _linear_piece_active(attempt)
        return None
    if cell is not None and not cell.geometry.feasible:
        return None
    return tuple(guards), merged_assignments


def _linear_piece_cut(
    piece: _LinearPiece, bounds: _PieceBounds, guard: _LinearGuard
) -> _LinearPiece | None:
    attempt = piece.attempt
    assert guard.site is not None and guard.choice is not None
    assignments = dict(piece.assignments)
    if guard.site in assignments and assignments[guard.site] != guard.choice:
        return None
    assignments[guard.site] = guard.choice
    guards = piece.guards if guard in piece.guards else (*piece.guards, guard)
    if len(guards) > 16:
        attempt.decline("guards")
        return None
    result = _linear_piece_make(
        attempt, bounds, guards, tuple(sorted(assignments.items()))
    )
    if not _linear_piece_valid(result, attempt):
        attempt.decline("piece_metadata")
        return None
    return result


def _linear_piece_valid_cover(
    attempt: _LinearPieceAttempt, cover: _LinearPieceCover
) -> bool:
    if not _linear_piece_active(attempt):
        return False
    if cover.attempt is not attempt or cover.complete is not True:
        attempt.decline("incomplete_or_foreign_cover")
        return False
    if len(cover.pieces) > 8:
        attempt.decline("pieces")
        return False
    for _, proof in attempt.wide_floor_manifest:
        if cover.source == proof.source and cover is not proof.cover:
            attempt.decline("wide_floor_cover_identity")
            return False
    if attempt.quadratic_manifest is not None:
        for _, proof in attempt.quadratic_manifest:
            if cover.source == proof.source and (
                len(cover.pieces) != len(proof.assignments)
                or {piece.assignments for piece in cover.pieces}
                != set(proof.assignments)
            ):
                attempt.decline("quadratic_cover_identity")
                return False
    if not all(_linear_piece_valid(piece, attempt) for piece in cover.pieces):
        attempt.decline("piece_metadata")
        return False
    try:
        return _linear_piece_quotient_cover_valid(attempt, cover)
    except _PolynomialDecline:
        _linear_piece_active(attempt)
        return False


def _linear_piece_cached(
    attempt: _LinearPieceAttempt, key: str, current: ast.AST | None = None
) -> _LinearPieceCover | None:
    cached = attempt.cover_memo[key]
    if cached is None or not _linear_piece_valid_cover(attempt, cached):
        return None
    if cached.source != key:
        attempt.decline("source_cover_identity")
        return None
    if attempt.wide_floor_manifest:
        original = current if current is not None else attempt.source_nodes.get(key)
        if (
            original is None
            or not _linear_piece_source_fits((original,), require_piece_feature=False)
            or _expression_cache_key_uncached(original) != key
            or not all(
                _linear_piece_wide_floor_valid(attempt, node, proof)
                for node, proof in attempt.wide_floor_manifest
            )
        ):
            attempt.decline("wide_floor_identity")
            return None
    if attempt.quadratic_manifest is not None:
        # The ordinary structural key is cached by AST identity. Recheck the
        # bounded original source before accepting any quadratic ancestor hit.
        original = attempt.source_nodes.get(key)
        if (
            original is None
            or not _linear_piece_source_fits((original,), require_piece_feature=False)
            or _expression_cache_key_uncached(original) != key
        ):
            attempt.decline("quadratic_identity")
            return None
        for node, _ in attempt.quadratic_manifest:
            if not _linear_piece_quadratic_valid(attempt, node):
                return None
    if (
        attempt.wide_floor_manifest or attempt.quadratic_manifest
    ) and not _linear_piece_source_final(
        attempt, key, current if current is not None else attempt.source_nodes.get(key)
    ):
        return None
    return cached


def _linear_piece_pair_budget(
    attempt: _LinearPieceAttempt, left: _LinearPieceCover, right: _LinearPieceCover
) -> bool:
    if not _linear_piece_valid_cover(attempt, left) or not _linear_piece_valid_cover(
        attempt, right
    ):
        return False
    if (
        len(left.pieces) > 8
        or len(right.pieces) > 8
        or len(left.pieces) * len(right.pieces) > 64
    ):
        attempt.decline("pair_candidates")
        return False
    return True


def _linear_piece_binary(
    attempt: _LinearPieceAttempt,
    node: ast.BinOp,
    left: _LinearPieceCover,
    right: _LinearPieceCover,
) -> _LinearPieceCover | None:
    if not _linear_piece_pair_budget(attempt, left, right):
        return None
    pieces: list[_LinearPiece] = []
    for a in left.pieces:
        for b in right.pieces:
            attempt.pair_checks += 1
            if not attempt.charge():
                return None
            merged = _linear_piece_merge(a, b, attempt)
            if attempt.decline_reason is not None:
                return None
            if merged is None:
                continue
            guards, assignments = merged
            if isinstance(node.op, ast.Div):
                interval = _linear_piece_range(b.bounds, attempt)
                if interval is None:
                    attempt.decline("denominator_range")
                    return None
                if interval.lo == interval.hi == 0.0:
                    continue
                if interval.lo <= 0.0 <= interval.hi:
                    attempt.decline("mixed_denominator")
                    return None
                guard = _LinearGuard("nonzero", (attempt.key(node.right),), "!=", 0)
                guards = (*guards, guard) if guard not in guards else guards
            if len(guards) > 16:
                attempt.decline("guards")
                return None
            if attempt.retained:
                try:
                    owner = _linear_piece_polynomial_owner(attempt)
                    pa = _linear_piece_polynomial_bounds(a.bounds, attempt)
                    pb = _linear_piece_polynomial_bounds(b.bounds, attempt)
                    if isinstance(node.op, (ast.Add, ast.Sub)):
                        bounds = _polynomial_combine(
                            pa,
                            pb,
                            "add" if isinstance(node.op, ast.Add) else "sub",
                            owner,
                        )
                    elif isinstance(node.op, ast.Mult):
                        scalar = _polynomial_numeric_constant(node.left, owner)
                        operand = pb
                        if scalar is None:
                            scalar = _polynomial_numeric_constant(node.right, owner)
                            operand = pa
                        bounds = (
                            _polynomial_product(pa, pb, owner)
                            if scalar is None
                            else _polynomial_scale(operand, scalar, owner)
                        )
                    else:
                        scalar = _polynomial_numeric_constant(node.right, owner)
                        bounds = (
                            _polynomial_product(
                                pa, _polynomial_unary("reciprocal", pb, owner), owner
                            )
                            if scalar is None
                            else _polynomial_scale(
                                pa,
                                _polynomial_fraction_op(
                                    Fraction(1), scalar, "div", owner
                                ),
                                owner,
                            )
                        )
                except _PolynomialDecline:
                    _linear_piece_active(attempt)
                    return None
            else:
                assert isinstance(a.bounds, _LinearBounds)
                assert isinstance(b.bounds, _LinearBounds)
                if isinstance(node.op, ast.Add):
                    bounds = _linear_add(a.bounds, b.bounds, attempt.ops)
                elif isinstance(node.op, ast.Sub):
                    bounds = _linear_sub(a.bounds, b.bounds, attempt.ops)
                elif isinstance(node.op, ast.Mult):
                    scalar = _bounded_numeric_constant(node.left)
                    operand = b.bounds
                    if scalar is None:
                        scalar = _bounded_numeric_constant(node.right)
                        operand = a.bounds
                    bounds = (
                        _linear_product(a.bounds, b.bounds, attempt.ops)
                        if scalar is None
                        else _linear_scale(operand, scalar, attempt.ops)
                    )
                else:
                    scalar = _bounded_numeric_constant(node.right)
                    bounds = (
                        _linear_quotient(a.bounds, b.bounds, attempt.ops)
                        if scalar is None
                        else _linear_scale(a.bounds, Fraction(1) / scalar, attempt.ops)
                    )
            if bounds is None:
                attempt.decline("numeric_bounds")
                return None
            pieces.append(_linear_piece_make(attempt, bounds, guards, assignments))
            if len(pieces) > 8:
                attempt.decline("pieces")
                return None
    return _linear_piece_cover(attempt, pieces)


def _linear_piece_wide_floor_source(
    attempt: _LinearPieceAttempt,
    node: ast.Call,
    child: _LinearPieceCover,
    owner: _PolynomialAttempt | None = None,
) -> tuple[_ExactAffine, _ExactAffine, tuple[Fraction, Fraction]] | None:
    """Total original syntax and exact box extrema; preflight is uncharged."""
    if (
        not _linear_piece_source_fits((node,), require_piece_feature=False)
        or not isinstance(node.func, ast.Name)
        or node.func.id != "floor"
        or len(node.args) != 1
        or node.keywords
        or child.attempt is not attempt
        or child.complete is not True
        or len(child.pieces) != 1
    ):
        return None
    piece = child.pieces[0]
    if isinstance(piece.bounds, _ConditionalBounds) or piece.assignments:
        return None
    zero = Fraction(0)
    denominators: set[ast.AST] = set()

    def operation(a: Fraction, b: Fraction, name: str) -> Fraction | None:
        if owner is not None:
            return _polynomial_fraction_op(a, b, name, owner)
        return _linear_rational_op(
            a, -b if name == "sub" else b, "add" if name == "sub" else name
        )

    def exact(values: tuple[Fraction | None, ...]) -> _ExactAffine | None:
        a, b, c = values
        if a is None or b is None or c is None:
            return None
        return a, b, c

    def phase(current: ast.AST) -> tuple[_ExactAffine, bool] | None:
        if owner is not None:
            owner.charge()
        if isinstance(current, ast.Constant):
            value = (
                _bounded_numeric_constant(current)
                if owner is None
                else _polynomial_numeric_constant(current, owner)
            )
            return None if value is None else ((value, zero, zero), True)
        if isinstance(current, ast.Name) and current.id in {"x", "y"}:
            return (
                zero,
                Fraction(current.id == "x"),
                Fraction(current.id == "y"),
            ), False
        if isinstance(current, ast.UnaryOp) and isinstance(
            current.op, (ast.UAdd, ast.USub)
        ):
            result = phase(current.operand)
            if result is None or isinstance(current.op, ast.UAdd):
                return result
            values = tuple(operation(c, Fraction(-1), "mul") for c in result[0])
            signed = exact(values)
            return None if signed is None else (signed, result[1])
        if not isinstance(current, ast.BinOp) or not isinstance(
            current.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            return None
        left, right = phase(current.left), phase(current.right)
        if left is None or right is None:
            return None
        a, scalar_a = left
        b, scalar_b = right
        if isinstance(current.op, (ast.Add, ast.Sub)):
            name = "add" if isinstance(current.op, ast.Add) else "sub"
            values = tuple(operation(x, y, name) for x, y in zip(a, b))
        elif isinstance(current.op, ast.Mult) and (scalar_a or scalar_b):
            values = tuple(
                operation(c, b[0] if scalar_b else a[0], "mul")
                for c in (a if scalar_b else b)
            )
        elif isinstance(current.op, ast.Div) and scalar_b and b[0] != 0:
            denominators.add(current.right)
            values = tuple(operation(c, b[0], "div") for c in a)
        else:
            return None
        combined = exact(values)
        return None if combined is None else (combined, scalar_a and scalar_b)

    recognized = phase(node.args[0])
    if recognized is None or recognized[0][1:] == (zero, zero):
        return None
    original = recognized[0]
    sources = {
        _expression_cache_key_uncached(current)
        for current in ast.walk(node.args[0])
        if isinstance(current, ast.expr)
    }
    nonzero = {_expression_cache_key_uncached(current) for current in denominators}
    for guard in piece.guards:
        if owner is not None:
            owner.charge()
        if len(guard.sources) != 1:
            return None
        source = guard.sources[0]
        if not (
            guard == _LinearGuard("defined", (source,), "defined")
            and source in sources
            or guard == _LinearGuard("nonzero", (source,), "!=", 0)
            and source in nonzero
        ):
            return None
    if child.source != _expression_cache_key_uncached(node.args[0]):
        return None
    c, u, v = original
    if owner is not None:
        owner.charge(4)  # Four finite binary64 endpoint-to-rational conversions.
    xl, xh = map(Fraction, attempt.basis.x)
    yl, yh = map(Fraction, attempt.basis.y)
    ux, vy = operation(u, xl, "mul"), operation(v, yl, "mul")
    wx, wy = operation(xh, xl, "sub"), operation(yh, yl, "sub")
    if any(value is None for value in (ux, vy, wx, wy)):
        return None
    assert ux is not None and vy is not None and wx is not None and wy is not None
    base = operation(c, ux, "add")
    base = None if base is None else operation(base, vy, "add")
    dx, dy = operation(u, wx, "mul"), operation(v, wy, "mul")
    if base is None or dx is None or dy is None:
        return None
    lo, hi = (
        operation(base, min(zero, dx), "add"),
        operation(base, max(zero, dx), "add"),
    )
    lo = None if lo is None else operation(lo, min(zero, dy), "add")
    hi = None if hi is None else operation(hi, max(zero, dy), "add")
    if lo is None or hi is None:
        return None
    if owner is not None:
        owner.charge(4)  # Two integer boundaries, cell count and magnitude check.
    first, last = math.floor(lo), math.floor(hi)
    if last - first + 1 <= 8 or max(abs(first), abs(last)) > 2**53 - 1:
        return None
    return original, (base, dx, dy), (lo, hi)


def _linear_piece_wide_floor_valid(
    attempt: _LinearPieceAttempt,
    node: ast.Call,
    proof: _WideFloorProof,
    *,
    charged: bool = True,
) -> bool:
    if (
        proof.attempt is not attempt
        or proof.basis is not attempt.basis
        or proof.ops is not attempt.ops
        or proof.box != (attempt.basis.x, attempt.basis.y)
        or not _linear_piece_source_fits((node,), require_piece_feature=False)
        or len(node.args) != 1
        or node.args[0] is not proof.original
        or _expression_cache_key_uncached(node) != proof.source
        or _expression_cache_key_uncached(node.args[0]) != proof.child_source
        or attempt.wide_floor_calls.get(node) is not proof
    ):
        return False
    owner = _linear_piece_polynomial_owner(attempt) if charged else None
    recognized = _linear_piece_wide_floor_source(attempt, node, proof.child, owner)
    return recognized == (proof.original_phase, proof.phase, proof.extent) and (
        _expression_cache_key_uncached(node) == proof.source
    )


def _linear_piece_source_final(
    attempt: _LinearPieceAttempt, key: str, current: ast.AST | None
) -> bool:
    """Final bounded authentication after ALL cooperative family validation."""
    valid = (
        _linear_piece_active(attempt)
        and current is not None
        and _linear_piece_source_fits((current,), require_piece_feature=False)
        and _expression_cache_key_uncached(current) == key
    )
    if valid:
        valid = all(
            _linear_piece_wide_floor_valid(attempt, node, proof, charged=False)
            for node, proof in attempt.wide_floor_manifest
        )
    # Later quadratic/quotient validation may have cooperated after the floor
    # check. Bind every frozen family source again without charging/callbacks.
    if valid:
        valid = all(
            _linear_piece_source_fits((node,), require_piece_feature=False)
            and _expression_cache_key_uncached(node) == proof.source
            and any(child is proof.original for child in ast.walk(node.args[0]))
            for node, proof in attempt.quadratic_manifest or ()
        )
    if valid:
        for proof in attempt.quotient_manifest:
            original = attempt.source_nodes.get(proof.source)
            if not (
                attempt.quotient_proofs.get(proof.source) is proof
                and isinstance(original, ast.BinOp)
                and _linear_piece_source_fits((original,), require_piece_feature=False)
                and _expression_cache_key_uncached(original) == proof.source
                and _expression_cache_key_uncached(original.left)
                == proof.numerator_source
                and _expression_cache_key_uncached(original.right)
                == proof.denominator_source
            ):
                valid = False
                break
    if not valid:
        attempt.decline(
            "wide_floor_identity"
            if attempt.wide_floor_manifest
            else "quadratic_identity"
        )
    return valid


def _linear_piece_wide_floor(
    attempt: _LinearPieceAttempt, node: ast.Call, child: _LinearPieceCover
) -> _LinearPieceCover | None:
    preflight = _linear_piece_wide_floor_source(attempt, node, child)
    if preflight is None:
        return None
    source = _expression_cache_key_uncached(node)
    child_source = _expression_cache_key_uncached(node.args[0])
    original_node = node.args[0]
    if source != attempt.key(node):
        attempt.decline("wide_floor_identity")
        return None
    existing = attempt.wide_floor_calls.get(node)
    if existing is not None:
        if (
            not _linear_piece_wide_floor_valid(attempt, node, existing)
            or preflight != (existing.original_phase, existing.phase, existing.extent)
            or child.pieces[0].guards != existing.cover.pieces[0].guards
            or not _linear_piece_source_final(attempt, source, node)
        ):
            attempt.decline("wide_floor_identity")
            return None
        # Ordinary and retained arithmetic share this exact floor enclosure;
        # each parent memo mode keeps its own arithmetic payload. No republish.
        return existing.cover
    owner = _linear_piece_polynomial_owner(attempt)
    certified = _linear_piece_wide_floor_source(attempt, node, child, owner)
    if certified is None or certified != preflight or not attempt.charge():
        attempt.decline("wide_floor_identity")
        return None
    original, phase, extent = certified
    c, dx, dy = phase
    lower_c = _polynomial_fraction_op(c, Fraction(1), "sub", owner)
    lc, uc, a, b = tuple(
        _polynomial_fraction(value, owner) for value in (lower_c, c, dx, dy)
    )
    bounds = _linear_project(attempt.basis, (lc, a, b), (uc, a, b))
    owner.charge(36)  # Four vertices, two affine scores and their comparisons.
    if bounds is None or not _linear_ordered(bounds):
        attempt.decline("wide_floor_bounds")
        return None
    cover = _linear_piece_cover(
        attempt, [_linear_piece_make(attempt, bounds, child.pieces[0].guards, ())]
    )
    if cover is None:
        return None
    # No cooperative callback follows this final uncached authentication.
    if (
        node.args[0] is not original_node
        or not _linear_piece_source_fits((node,), require_piece_feature=False)
        or _expression_cache_key_uncached(node) != source
        or _linear_piece_wide_floor_source(attempt, node, child) != preflight
    ):
        attempt.decline("wide_floor_identity")
        return None
    cover = replace(cover, source=source)
    proof = _WideFloorProof(
        attempt,
        attempt.basis,
        (attempt.basis.x, attempt.basis.y),
        attempt.ops,
        source,
        original_node,
        child_source,
        original,
        phase,
        extent,
        child,
        cover,
    )
    attempt.wide_floor_calls[node] = proof
    attempt.wide_floor_manifest += ((node, proof),)
    return cover


def _linear_piece_floor(
    attempt: _LinearPieceAttempt, node: ast.Call, child: _LinearPieceCover
) -> _LinearPieceCover | None:
    if not _linear_piece_valid_cover(attempt, child):
        return None
    source = attempt.key(node.args[0])
    site = attempt.site("floor", (source,))
    if site is None:
        return None
    pieces: list[_LinearPiece] = []
    for piece in child.pieces:
        interval = _linear_piece_range(piece.bounds, attempt)
        if interval is None:
            attempt.decline("floor_range")
            return None
        first, last = math.floor(interval.lo), math.floor(interval.hi)
        if last - first + 1 > 8 or max(abs(first), abs(last)) > 2**53 - 1:
            if last - first + 1 > 8 and max(abs(first), abs(last)) <= 2**53 - 1:
                wide = _linear_piece_wide_floor(attempt, node, child)
                if wide is not None:
                    return wide
            attempt.decline("floor_cells")
            return None
        for k in range(first, last + 1):
            if not attempt.charge():
                return None
            bounds = _linear_constant(attempt.basis, Fraction(k), attempt.ops)
            if bounds is None:
                attempt.decline("numeric_bounds")
                return None
            guard = _LinearGuard("floor", (source,), "cell", k, site, k)
            result = _linear_piece_cut(piece, bounds, guard)
            if attempt.decline_reason is not None:
                return None
            if result is not None:
                pieces.append(result)
                if len(pieces) > 8:
                    attempt.decline("pieces")
                    return None
    return _linear_piece_cover(attempt, pieces)


def _linear_piece_abs(
    attempt: _LinearPieceAttempt, node: ast.Call, child: _LinearPieceCover
) -> _LinearPieceCover | None:
    if not _linear_piece_valid_cover(attempt, child):
        return None
    source = attempt.key(node.args[0])
    site = attempt.site("abs", (source,))
    if site is None:
        return None
    pieces: list[_LinearPiece] = []
    for piece in child.pieces:
        interval = _linear_piece_range(piece.bounds, attempt)
        if interval is None:
            attempt.decline("abs_range")
            return None
        for choice in (0, 1):
            if not attempt.charge():
                return None
            if (choice == 0 and interval.hi < 0.0) or (
                choice == 1 and interval.lo >= 0.0
            ):
                continue
            bounds = (
                piece.bounds
                if choice == 0
                else _linear_piece_scale(piece.bounds, Fraction(-1), attempt)
            )
            if bounds is None:
                attempt.decline("numeric_bounds")
                return None
            guard = _LinearGuard(
                "abs", (source,), ">=" if choice == 0 else "<", 0, site, choice
            )
            result = _linear_piece_cut(piece, bounds, guard)
            if attempt.decline_reason is not None:
                return None
            if result is not None:
                pieces.append(result)
                if len(pieces) > 8:
                    attempt.decline("pieces")
                    return None
    return _linear_piece_cover(attempt, pieces)


def _linear_piece_minmax(
    attempt: _LinearPieceAttempt,
    name: str,
    left_node: ast.AST,
    right_node: ast.AST,
    left: _LinearPieceCover,
    right: _LinearPieceCover,
    *,
    cooperative: bool = False,
) -> _LinearPieceCover | None:
    if not _linear_piece_pair_budget(attempt, left, right):
        return None
    left_key, right_key = attempt.key(left_node), attempt.key(right_node)
    sources = tuple(sorted((left_key, right_key)))
    site = attempt.site("order", sources)
    if site is None:
        return None
    pieces: list[_LinearPiece] = []
    for a in left.pieces:
        for b in right.pieces:
            if cooperative:
                attempt.ops.cooperate()
            attempt.pair_checks += 1
            if not attempt.charge():
                return None
            merged = _linear_piece_merge(a, b, attempt)
            if attempt.decline_reason is not None:
                return None
            if merged is None:
                continue
            guards, assignments = merged
            canonical_a, canonical_b = (
                (a.bounds, b.bounds) if left_key == sources[0] else (b.bounds, a.bounds)
            )
            base = _linear_piece_make(attempt, a.bounds, guards, assignments)
            for choice in (0,) if left_key == right_key else (0, 1):
                if cooperative:
                    attempt.ops.cooperate()
                if not attempt.charge():
                    return None
                choose_a = (choice == 0) == (name == "min")
                bounds = canonical_a if choose_a else canonical_b
                guard = _LinearGuard(
                    "order", sources, "<=" if choice == 0 else ">", None, site, choice
                )
                result = _linear_piece_cut(base, bounds, guard)
                if attempt.decline_reason is not None:
                    return None
                if result is not None:
                    pieces.append(result)
                    if len(pieces) > 8:
                        attempt.decline("pieces")
                        return None
    return _linear_piece_cover(attempt, pieces)


def _linear_piece_original_domain(
    attempt: _LinearPieceAttempt, node: ast.Call
) -> _CInterval | None:
    """Validate original source/box evidence, never a conditional-cell token."""
    assert isinstance(node.func, ast.Name)
    proof = attempt.section_domains.get(node)
    plan = attempt.section_calls.get(node)
    if (
        not isinstance(proof, _SectionDomain)
        or proof.attempt is not attempt
        or proof.basis is not attempt.basis
        or proof.source != attempt.key(node)
        or proof.name != node.func.id
        or proof.mode != ("endpoint" if node in attempt.endpoint_calls else "smooth")
        or plan is None
        or proof.phase != plan.phase
    ):
        attempt.decline("section_domain_identity")
        return None
    owner = _linear_piece_polynomial_owner(attempt)
    extent = _conditional_extent(
        proof.phase,
        _ConditionalCell(owner, attempt.basis, (), _constraint_square()),
        _linear_piece_geometry(attempt),
    )
    assert isinstance(node.func, ast.Name)
    domain = (
        _conditional_closed_domain if proof.mode == "endpoint" else _conditional_domain
    )
    if (extent.lo, extent.hi) != proof.extent or not domain(
        node.func.id, extent, owner
    ):
        attempt.decline("section_domain_identity")
        return None
    return extent


def _linear_piece_unary(
    attempt: _LinearPieceAttempt, node: ast.Call, child: _LinearPieceCover
) -> _LinearPieceCover | None:
    if not _linear_piece_valid_cover(attempt, child):
        return None
    assert isinstance(node.func, ast.Name)
    name = node.func.id
    if node in attempt.quadratic_calls:
        try:
            if not _linear_piece_quadratic_valid(attempt, node):
                return None
        except _PolynomialDecline:
            _linear_piece_active(attempt)
            return None
    if node in attempt.partial_domains:
        return _linear_piece_partial_unary(attempt, node, child)
    source = attempt.key(node.args[0])
    original_domain = None
    if node in attempt.section_calls and name not in _CONDITIONAL_LEGACY:
        try:
            original_domain = _linear_piece_original_domain(attempt, node)
        except _PolynomialDecline:
            _linear_piece_active(attempt)
            return None
        if original_domain is None:
            return None
    pieces: list[_LinearPiece] = []
    for piece in child.pieces:
        if not attempt.charge():
            return None
        guards = piece.guards
        if name in {"ln", "sqrt"}:
            interval = (
                original_domain
                if original_domain is not None
                else _linear_piece_range(piece.bounds, attempt)
            )
            if interval is None:
                attempt.decline("unary_range")
                return None
            if (name == "ln" and interval.hi <= 0.0) or (
                name == "sqrt" and interval.hi < 0.0
            ):
                continue
            if (name == "ln" and interval.lo <= 0.0) or (
                name == "sqrt" and interval.lo < 0.0
            ):
                attempt.decline("mixed_unary_domain")
                return None
            guard = _LinearGuard(name, (source,), ">" if name == "ln" else ">=", 0)
            guards = (*guards, guard) if guard not in guards else guards
        if len(guards) > 16:
            attempt.decline("guards")
            return None
        if attempt.retained:
            try:
                owner = _linear_piece_polynomial_owner(attempt)
                operand = _linear_piece_polynomial_bounds(piece.bounds, attempt)
                if node in attempt.section_calls and not _conditional_old_chart(
                    name, operand, owner
                ):
                    plan = attempt.section_calls[node]
                    for leaf in plan.leaves:
                        if not attempt.charge():
                            return None
                        assignments = dict(piece.assignments)
                        chosen_guards = list(guards)
                        compatible = True
                        for cut, choice in leaf.conditions:
                            owner.charge()
                            site = _linear_piece_planned_site(attempt, plan, cut)
                            if site in assignments and assignments[site] != choice:
                                compatible = False
                                break
                            assignments[site] = choice
                            guard = _LinearGuard(
                                "zero" if cut == 0 else "section",
                                (plan.source,),
                                ">=" if choice == 0 else "<",
                                cut,
                                site,
                                choice,
                            )
                            if guard not in chosen_guards:
                                chosen_guards.append(guard)
                        if not compatible:
                            continue
                        chosen = tuple(sorted(assignments.items()))
                        cell = _linear_piece_cell(attempt, chosen)
                        if cell is None:
                            # This plan certified the complete ORIGINAL square.
                            # Only this theorem permits an ordinary polynomial.
                            if leaf.conditions or piece.assignments:
                                attempt.decline("whole_section_identity")
                                return None
                            cell = _ConditionalCell(
                                owner, attempt.basis, (), _constraint_square()
                            )
                        if not cell.geometry.feasible:
                            continue
                        chart = (
                            _conditional_endpoint_chart
                            if node in attempt.endpoint_calls
                            else _conditional_chart
                        )
                        conditional = (
                            _conditional_quadratic_chart(
                                attempt.quadratic_calls[node].demand,
                                plan.phase,
                                cell,
                                _linear_piece_geometry(attempt),
                            )
                            if node in attempt.quadratic_calls
                            else chart(
                                name, plan.phase, cell, _linear_piece_geometry(attempt)
                            )
                        )
                        if conditional is None:
                            attempt.decline("section_chart")
                            return None
                        result = conditional if leaf.conditions else conditional.value
                        pieces.append(
                            _linear_piece_make(
                                attempt, result, tuple(chosen_guards), chosen
                            )
                        )
                    continue
                bounds = _polynomial_unary(name, operand, owner)
            except _PolynomialDecline:
                _linear_piece_active(attempt)
                return None
        else:
            assert isinstance(piece.bounds, _LinearBounds)
            bounds = {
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
            }[name](piece.bounds, attempt.ops)
        if bounds is None:
            attempt.decline("numeric_bounds")
            return None
        pieces.append(_linear_piece_make(attempt, bounds, guards, piece.assignments))
    return _linear_piece_cover(attempt, pieces)


def _linear_piece_power(
    attempt: _LinearPieceAttempt, exponent: int, child: _LinearPieceCover
) -> _LinearPieceCover | None:
    # A power maps the complete ORIGINAL domain, including exponent zero.
    if type(exponent) is not int or not 0 <= exponent <= 4:
        attempt.decline("unsupported_power")
        return None
    if not _linear_piece_valid_cover(attempt, child):
        return None
    pieces: list[_LinearPiece] = []
    for piece in child.pieces:
        attempt.ops.cooperate()
        if not attempt.charge():
            return None
        if attempt.retained:
            try:
                bounds = _polynomial_power(
                    _linear_piece_polynomial_bounds(piece.bounds, attempt),
                    exponent,
                    _linear_piece_polynomial_owner(attempt),
                )
            except _PolynomialDecline:
                _linear_piece_active(attempt)
                return None
        else:
            assert isinstance(piece.bounds, _LinearBounds)
            bounds = piece.bounds
            if exponent == 0:
                bounds = _linear_constant(attempt.basis, Fraction(1), attempt.ops)
            else:
                for _ in range(1, exponent):
                    attempt.ops.cooperate()
                    if not attempt.charge():
                        return None
                    bounds = _linear_product(bounds, piece.bounds, attempt.ops)
                    if bounds is None:
                        attempt.decline("numeric_bounds")
                        return None
            if bounds is None:
                attempt.decline("numeric_bounds")
                return None
        pieces.append(
            _linear_piece_make(attempt, bounds, piece.guards, piece.assignments)
        )
    return _linear_piece_cover(attempt, pieces)


def _linear_piece_polynomial_source(node: ast.AST) -> bool:
    # Called only after the complete bounded piece preflight and memo lookup.
    nodes = tuple(ast.walk(node))
    return any(isinstance(child, ast.Pow) for child in nodes) and not any(
        isinstance(child, ast.Call)
        and isinstance(child.func, ast.Name)
        and child.func.id in {"floor", "abs", "min", "max"}
        for child in nodes
    )


def _linear_piece_polynomial(
    attempt: _LinearPieceAttempt, node: ast.AST, key: str
) -> _LinearPieceCover | None:
    # The preflight-only dummy root counts toward the unchanged 128-node cap.
    if not _polynomial_source_fits(
        node, ast.Constant(0), require_polynomial_feature=False
    ):
        attempt.decline("polynomial_source")
        return None
    if attempt.polynomial_attempt is None:
        attempt.polynomial_attempt = _PolynomialAttempt(attempt.basis, attempt.ops)
    polynomial_attempt = attempt.polynomial_attempt
    if (
        polynomial_attempt.basis is not attempt.basis
        or polynomial_attempt.ops is not attempt.ops
        or polynomial_attempt.decline_reason is not None
    ):
        attempt.decline("polynomial_identity_or_decline")
        return None
    try:
        polynomial = _polynomial_build(
            node, polynomial_attempt, attempt.polynomial_memo
        )
        bounds = (
            polynomial
            if attempt.retained
            else _polynomial_to_linear(polynomial, polynomial_attempt)
        )
    except _PolynomialDecline:
        attempt.decline("polynomial_" + (polynomial_attempt.decline_reason or "bounds"))
        return None
    return _linear_piece_cover(
        attempt,
        [
            _linear_piece_make(
                attempt, bounds, (_LinearGuard("defined", (key,), "defined"),), ()
            )
        ],
    )


def _linear_piece_build_current(
    attempt: _LinearPieceAttempt, node: ast.AST
) -> _LinearPieceCover | None:
    if not _linear_piece_active(attempt) or not attempt.charge():
        return None
    key = attempt.key(node)
    if key in attempt.cover_memo:
        return _linear_piece_cached(attempt, key, node)
    result: _LinearPieceCover | None = None
    if key in attempt.quotient_proofs:
        result = _linear_piece_quotient(attempt, attempt.quotient_proofs[key])
    elif (
        node not in attempt.section_subtrees
        and node not in attempt.quotient_subtrees
        and _linear_piece_polynomial_source(node)
    ):
        result = _linear_piece_polynomial(attempt, node, key)
    elif isinstance(node, ast.Constant):
        constant = _bounded_numeric_constant(node)
        bounds = (
            None
            if constant is None
            else _linear_constant(attempt.basis, constant, attempt.ops)
        )
        if bounds is not None:
            result = _linear_piece_cover(
                attempt,
                [
                    _linear_piece_make(
                        attempt,
                        bounds,
                        (_LinearGuard("defined", (key,), "defined"),),
                        (),
                    )
                ],
            )
    elif isinstance(node, ast.Name) and node.id in {"x", "y"}:
        bounds = _linear_coordinate(attempt.basis, node.id, attempt.ops)
        if bounds is not None:
            result = _linear_piece_cover(
                attempt,
                [
                    _linear_piece_make(
                        attempt,
                        bounds,
                        (_LinearGuard("defined", (key,), "defined"),),
                        (),
                    )
                ],
            )
    elif isinstance(node, ast.UnaryOp):
        child = _linear_piece_build(attempt, node.operand)
        if child is not None:
            if not _linear_piece_valid_cover(attempt, child):
                return None
            pieces: list[_LinearPiece] = []
            for piece in child.pieces:
                bounds = (
                    piece.bounds
                    if isinstance(node.op, ast.UAdd)
                    else _linear_piece_scale(piece.bounds, Fraction(-1), attempt)
                )
                if bounds is None:
                    attempt.decline("numeric_bounds")
                    return None
                pieces.append(
                    _linear_piece_make(attempt, bounds, piece.guards, piece.assignments)
                )
            result = _linear_piece_cover(attempt, pieces)
    elif isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            if (
                not isinstance(node.right, ast.Constant)
                or type(node.right.value) is not int
                or not 0 <= node.right.value <= 4
            ):
                attempt.decline("unsupported_power")
                attempt.cover_memo[key] = None
                return None
            child = _linear_piece_build(attempt, node.left)
            if child is not None:
                if attempt.retained:
                    try:
                        owner = _linear_piece_polynomial_owner(attempt)
                        exponent = _polynomial_numeric_constant(node.right, owner)
                        if exponent != node.right.value:
                            attempt.decline("exponent_provenance")
                            return None
                    except _PolynomialDecline:
                        _linear_piece_active(attempt)
                        return None
                result = _linear_piece_power(attempt, node.right.value, child)
        else:
            left = _linear_piece_build(attempt, node.left)
            right = _linear_piece_build(attempt, node.right)
            if left is not None and right is not None:
                result = _linear_piece_binary(attempt, node, left, right)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in {"min", "max"} and len(node.args) > 2:
            children = [_linear_piece_build(attempt, arg) for arg in node.args]
            if all(
                child is not None and _linear_piece_valid_cover(attempt, child)
                for child in children
            ):
                current = children[0]
                assert current is not None
                current_node = node.args[0]
                for index, argument in enumerate(node.args[1:], 1):
                    other = children[index]
                    assert other is not None
                    prefix = None
                    prefix_key = None
                    if index < len(node.args) - 1:
                        if not attempt.charge():
                            current = None
                            break
                        prefix = ast.Call(
                            func=ast.Name(id=node.func.id, ctx=ast.Load()),
                            args=[current_node, argument],
                            keywords=[],
                        )
                        prefix_key = _expression_cache_key_uncached(prefix)
                        attempt.prefix_keys[prefix] = prefix_key
                        attempt.source_nodes.setdefault(prefix_key, prefix)
                        if prefix_key in attempt.cover_memo:
                            current = _linear_piece_cached(attempt, prefix_key, prefix)
                            if current is None:
                                break
                            current_node = prefix
                            continue
                    current = _linear_piece_minmax(
                        attempt,
                        node.func.id,
                        current_node,
                        argument,
                        current,
                        other,
                        cooperative=len(node.args) > 2,
                    )
                    if current is None:
                        break
                    if prefix is not None:
                        assert prefix_key is not None
                        if current.source != prefix_key:
                            current = replace(current, source=prefix_key)
                        attempt.cover_memo[prefix_key] = current
                        current_node = prefix
                result = current
        else:
            child = _linear_piece_build(attempt, node.args[0])
            if node.func.id in {"min", "max"}:
                other = _linear_piece_build(attempt, node.args[1])
                if child is not None and other is not None:
                    result = _linear_piece_minmax(
                        attempt, node.func.id, node.args[0], node.args[1], child, other
                    )
            elif child is not None:
                if node.func.id == "floor":
                    result = _linear_piece_floor(attempt, node, child)
                elif node.func.id == "abs":
                    result = _linear_piece_abs(attempt, node, child)
                else:
                    result = _linear_piece_unary(attempt, node, child)
    if result is None and attempt.decline_reason is None:
        attempt.decline("unsupported_bounds")
    if result is not None and result.source != key:
        result = replace(result, source=key)
    if (
        (
            attempt.quotient_manifest
            or attempt.quadratic_manifest
            or attempt.wide_floor_manifest
        )
        and result is not None
        and not _linear_piece_valid_cover(attempt, result)
    ):
        result = None
    if (
        (attempt.wide_floor_manifest or attempt.quadratic_manifest)
        and result is not None
        and not _linear_piece_source_final(attempt, key, node)
    ):
        result = None
    attempt.cover_memo[key] = result
    return result


def _linear_piece_build(
    attempt: _LinearPieceAttempt, node: ast.AST
) -> _LinearPieceCover | None:
    try:
        return _linear_piece_build_current(attempt, node)
    except _PolynomialDecline, _LinearConstraintLimit:
        _linear_piece_active(attempt)
        return None


@dataclass(frozen=True)
class _LinearPieceRelationRow:
    piece: _LinearPiece
    comparison: _CBoolInterval


def _linear_piece_relation_rows_current(
    attempt: _LinearPieceAttempt, relation: _Relation
) -> tuple[_LinearPieceRelationRow, ...] | None:
    left = _linear_piece_build(attempt, relation.left)
    right = _linear_piece_build(attempt, relation.right)
    if (
        left is None
        or right is None
        or not _linear_piece_pair_budget(attempt, left, right)
    ):
        return None
    rows: list[_LinearPieceRelationRow] = []
    for a in left.pieces:
        for b in right.pieces:
            attempt.pair_checks += 1
            if not attempt.charge():
                return None
            merged = _linear_piece_merge(a, b, attempt)
            if attempt.decline_reason is not None:
                return None
            if merged is None:
                continue
            guards, assignments = merged
            if attempt.retained:
                try:
                    owner = _linear_piece_polynomial_owner(attempt)
                    residual = _polynomial_combine(
                        _linear_piece_polynomial_bounds(a.bounds, attempt),
                        _linear_piece_polynomial_bounds(b.bounds, attempt),
                        "sub",
                        owner,
                    )
                    bounds = _polynomial_to_linear(residual, owner)
                except _PolynomialDecline:
                    _linear_piece_active(attempt)
                    return None
            else:
                assert isinstance(a.bounds, _LinearBounds)
                assert isinstance(b.bounds, _LinearBounds)
                bounds = _linear_sub(a.bounds, b.bounds, attempt.ops)
            if bounds is None:
                attempt.decline("residual_bounds")
                return None
            piece = _linear_piece_make(attempt, bounds, guards, assignments)
            interval = _linear_piece_range(piece.bounds, attempt)
            if interval is None:
                attempt.decline("residual_bounds")
                return None
            comparison = _compare_intervals(
                interval, attempt.ops.point(0.0), relation.operator, attempt.ops
            )
            rows.append(_LinearPieceRelationRow(piece, comparison))
            if len(rows) > 8:
                attempt.decline("relation_rows")
                return None
    return tuple(rows)


def _linear_piece_relation_rows(
    attempt: _LinearPieceAttempt, relation: _Relation
) -> tuple[_LinearPieceRelationRow, ...] | None:
    try:
        rows = _linear_piece_relation_rows_current(attempt, relation)
    except _PolynomialDecline, _LinearConstraintLimit:
        _linear_piece_active(attempt)
        return None
    if (
        not attempt.defer_retained
        and rows is not None
        and any(row.comparison.lo != row.comparison.hi for row in rows)
    ):
        if _linear_piece_enable_retained(attempt):
            return _linear_piece_relation_rows_current(attempt, relation)
    return rows


# A singleton alternative runs the same original/retained row builders
# without a join. These bounded, deterministic failures cannot benefit from
# a second fresh attempt on the identical relation and extent.
_SINGLETON_REPEAT_DECLINES = frozenset({
    "mixed_unary_domain", "numeric_bounds", "polynomial_operations",
    "polynomial_primitive_chart",
})


@dataclass(frozen=True)
class _LinearPieceNonabsence:
    """A box-local reason to skip the singleton absence retry, not a decision."""

    relation: _Relation
    roots: tuple[ast.AST, ast.AST]
    operator: str
    sources: tuple[str, str]
    extent: tuple[str, str, str, str]
    ops: _IntervalOps
    # No attempt means directed point probes certified mixed truth.
    attempt: _LinearPieceAttempt | None
    decline: str | None = None


def _linear_piece_reuse_nonabsence(
    receipt: list[_LinearPieceNonabsence],
    constraints: tuple[_Relation, ...],
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    if not receipt:
        return False
    evidence = receipt.pop()
    receipt.clear()
    ops.cooperate()
    if len(constraints) != 1 or ops._eval_set_scope is not None:
        return False
    relation = constraints[0]
    roots = (relation.left, relation.right)
    return (
        relation is evidence.relation
        and all(a is b for a, b in zip(roots, evidence.roots))
        and relation.operator == evidence.operator
        and ops is evidence.ops
        and (float(x.lo).hex(), float(x.hi).hex(), float(y.lo).hex(), float(y.hi).hex())
        == evidence.extent
        and (
            evidence.decline is None
            if evidence.attempt is None
            else _linear_piece_active(evidence.attempt)
            if evidence.decline is None
            else evidence.decline in _SINGLETON_REPEAT_DECLINES
            and not _linear_piece_active(evidence.attempt)
            and evidence.attempt.decline_reason == evidence.decline
        )
        and _linear_piece_source_fits(roots)
        and tuple(_expression_cache_key_uncached(root) for root in roots)
        == evidence.sources
    )


def _linear_piece_has_mixed_truth(
    relation: _Relation, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> bool:
    """Certify only that optional uniform Boolean refinement cannot succeed."""
    xlo, xhi, ylo, yhi = x.lo, x.hi, y.lo, y.hi
    left_node, right_node, operator = relation.left, relation.right, relation.operator
    if (
        ops._eval_set_scope is not None
        or not all(math.isfinite(v) for v in (xlo, xhi, ylo, yhi))
        or xlo > xhi
        or ylo > yhi
        or (xlo == xhi and ylo == yhi)
    ):
        return False
    ops.cooperate()
    # Same sign-safe centers and order as proofs.geometry's subpixel samples.
    # Keep the bounded geometry here rather than importing a higher proof layer.
    xm, ym = (
        (lo + hi) * 0.5 if lo < 0.0 < hi else lo + (hi - lo) * 0.5
        for lo, hi in ((xlo, xhi), (ylo, yhi))
    )
    samples = ((xlo, ylo), (xlo, yhi), (xhi, ylo), (xhi, yhi), (xm, ym))
    seen_points: set[tuple[float, float]] = set()
    seen_true = seen_false = False
    for px, py in samples:
        if (px, py) in seen_points:
            continue
        seen_points.add((px, py))
        ops.cooperate()
        if ops._eval_set_scope is not None:
            return False
        if not (
            math.isfinite(px)
            and math.isfinite(py)
            and xlo <= px <= xhi
            and ylo <= py <= yhi
        ):
            continue
        cache = _LocalEvalCache()
        sx, sy = ops.point(px), ops.point(py)
        left = _eval_expr(left_node, sx, sy, ops, cache=cache)
        if ops._eval_set_scope is not None:
            return False
        right = _eval_expr(right_node, sx, sy, ops, cache=cache)
        if ops._eval_set_scope is not None:
            return False
        if not all(
            _bool_is_true(value.defined)
            and math.isfinite(value.interval.lo)
            and math.isfinite(value.interval.hi)
            and value.interval.lo <= value.interval.hi
            for value in (left, right)
        ):
            continue
        value = _compare_intervals(left.interval, right.interval, operator, ops)
        seen_true |= _bool_is_true(value)
        seen_false |= _bool_is_false(value)
        if seen_true and seen_false:
            return True
    return False


def _is_bounded_trig_sign_product(relation: _Relation) -> bool:
    """Limit the extra point probes to strict sign tests of small trig products."""
    if relation.operator not in ("<", ">") or _constant_integer(relation.right) != 0:
        return False
    todo = [relation.left]
    factors = 0
    while todo:
        node = todo.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            if len(todo) + factors >= 7:
                return False
            todo.extend((node.left, node.right))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("sin", "cos")
            and len(node.args) == 1
            and not node.keywords
        ):
            factors += 1
        else:
            return False
    return 3 <= factors <= 8


def _is_mixed_truth_probe_candidate(relation: _Relation) -> bool:
    if _is_bounded_trig_sign_product(relation):
        return True
    # A min/max in a periodic angle can build guarded pieces for both
    # orderings before bounding the outer function. Try the same bounded
    # witness check before that work, not on unrelated min/max terms.
    return relation.operator in ("<", ">") and any(
        isinstance(phase, ast.Call)
        and isinstance(phase.func, ast.Name)
        and phase.func.id in ("min", "max")
        and len(phase.args) == 2
        and not phase.keywords
        for phase in relation.composite_periodic_phases
    )


def _linear_piece_refinement(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    global_domain: bool,
    comparison: _CBoolInterval,
    receipt: list[_LinearPieceNonabsence] | None = None,
) -> _CBoolInterval:
    if receipt is not None:
        receipt.clear()
    if comparison.lo == comparison.hi or ops._eval_set_scope is not None:
        return comparison
    roots = (relation.left, relation.right)
    sources = (
        (
            _expression_cache_key_uncached(roots[0]),
            _expression_cache_key_uncached(roots[1]),
        )
        if receipt is not None and _linear_piece_source_fits(roots)
        else None
    )
    operator = relation.operator
    extent = (
        (float(x.lo).hex(), float(x.hi).hex(), float(y.lo).hex(), float(y.hi).hex())
        if sources is not None
        else None
    )
    # Tupper SIGGRAPH 2001 §9 motivates directed point witnesses. Here they
    # only rule out a uniform claim in this same closed box: one certified
    # true point rules out absence and one false point rules out uniform truth.
    # The original pixel witness/absence machinery still owns all decisions.
    if (
        receipt is not None
        and sources is not None
        and extent is not None
        and _is_mixed_truth_probe_candidate(relation)
        and _linear_piece_has_mixed_truth(relation, x, y, ops)
    ):
        receipt.append(
            _LinearPieceNonabsence(relation, roots, operator, sources, extent, ops, None)
        )
        return comparison
    attempt = _linear_piece_attempt(roots, x, y, ops)
    if attempt is None:
        return comparison
    # Receipt owners need the real model for their subsequent alternative check.
    if receipt is None:
        mixed = _linear_piece_has_mixed_truth(relation, x, y, ops)
        if mixed or ops._eval_set_scope is not None:
            return comparison
    rows = _linear_piece_relation_rows(attempt, relation)
    if rows is None or attempt.decline_reason is not None:
        decline = attempt.decline_reason
        if (
            receipt is not None
            and sources is not None
            and extent is not None
            and decline in _SINGLETON_REPEAT_DECLINES
        ):
            receipt.append(
                _LinearPieceNonabsence(
                    relation, roots, operator, sources, extent, ops, attempt, decline
                )
            )
        return comparison
    if all(_bool_is_false(row.comparison) for row in rows):
        return _BOOL_FALSE
    if (
        receipt is not None
        and sources is not None
        and extent is not None
        and _linear_piece_active(attempt)
    ):
        receipt.append(
            _LinearPieceNonabsence(
                relation, roots, operator, sources, extent, ops, attempt
            )
        )
    if rows and global_domain and all(_bool_is_true(row.comparison) for row in rows):
        return _BOOL_TRUE
    return comparison


def _refine_linear_piece_scalar_relation(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    left: _EvalResult,
    right: _EvalResult,
    comparison: _CBoolInterval,
) -> _CBoolInterval:
    return _linear_piece_refinement(
        relation,
        x,
        y,
        ops,
        _bool_is_true(left.defined) and _bool_is_true(right.defined),
        comparison,
    )


def _refine_linear_piece_set_relation(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    left: _EvalSet,
    right: _EvalSet,
    comparison: _CBoolInterval,
    receipt: list[_LinearPieceNonabsence] | None = None,
) -> _CBoolInterval:
    return _linear_piece_refinement(
        relation,
        x,
        y,
        ops,
        _bool_is_true(left.defined) and _bool_is_true(right.defined),
        comparison,
        receipt,
    )


def _linear_piece_alternative_is_absent(
    constraints: tuple[_Relation, ...],
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    receipt: list[_LinearPieceNonabsence] | None = None,
) -> bool:
    if receipt is not None and _linear_piece_reuse_nonabsence(
        receipt, constraints, x, y, ops
    ):
        return False
    if not 1 <= len(constraints) <= 8 or ops._eval_set_scope is not None:
        return False
    roots = tuple(
        node for relation in constraints for node in (relation.left, relation.right)
    )
    attempt = _linear_piece_attempt(roots, x, y, ops)
    if attempt is None:
        return False
    attempt.defer_retained = True
    joined = _linear_piece_alternative_rows(attempt, constraints)
    if joined is not None and all(_bool_is_false(row.comparison) for row in joined):
        return True
    if (
        joined is not None
        and any(row.comparison.lo != row.comparison.hi for row in joined)
        and _linear_piece_enable_retained(attempt)
    ):
        joined = _linear_piece_alternative_rows(attempt, constraints)
    return (
        joined is not None
        and _linear_piece_active(attempt)
        and all(_bool_is_false(row.comparison) for row in joined)
    )


def _linear_piece_alternative_rows(
    attempt: _LinearPieceAttempt, constraints: tuple[_Relation, ...]
) -> tuple[_LinearPieceRelationRow, ...] | None:
    joined: tuple[_LinearPieceRelationRow, ...] | None = None
    for relation in constraints:
        rows = _linear_piece_relation_rows(attempt, relation)
        if rows is None or attempt.decline_reason is not None:
            return None
        if joined is None:
            joined = rows
            continue
        if len(joined) * len(rows) > 64:
            attempt.decline("alternative_pairs")
            return None
        next_rows: list[_LinearPieceRelationRow] = []
        for a in joined:
            for b in rows:
                attempt.pair_checks += 1
                if not attempt.charge():
                    return None
                merged = _linear_piece_merge(a.piece, b.piece, attempt)
                if attempt.decline_reason is not None:
                    return None
                if merged is None:
                    continue
                guards, assignments = merged
                piece = _linear_piece_make(attempt, a.piece.bounds, guards, assignments)
                next_rows.append(
                    _LinearPieceRelationRow(
                        piece, _bool_and(a.comparison, b.comparison)
                    )
                )
                if len(next_rows) > 8:
                    attempt.decline("alternative_rows")
                    return None
        joined = tuple(next_rows)
    return joined
