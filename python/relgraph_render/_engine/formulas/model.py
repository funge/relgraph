# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from relgraph_eval.scalars import (
    _exact_metadata_float as _exact_metadata_float,
)


import ast
import math
import re
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from functools import cached_property, lru_cache
from typing import Callable, Iterable, Iterator, cast

from relgraph_parser import raw
from relgraph_parser.raw import (
    _validate_expr as _validate_expr,
)

from .syntax import (
    normalize_formula as normalize_formula,
    _SUPPORTED_FUNCTIONS,
    _function_accepts_arity,
    _is_fallback_function,
)

from ..intervals.logic import (
    Ternary,
)


_ExactLinearForm = tuple[Fraction, Fraction, Fraction]

_ExactPolynomialTerm = tuple[int, int, Fraction]

_ExactPolynomialForm = tuple[_ExactPolynomialTerm, ...]

_EXACT_POLYNOMIAL_MAX_TOTAL_DEGREE = 16

_EXACT_POLYNOMIAL_MAX_TERMS = 128

_EXACT_DECIMAL_NUMERATOR_ATTR = "_graphing_exact_decimal_numerator"

_EXACT_DECIMAL_DENOMINATOR_ATTR = "_graphing_exact_decimal_denominator"

_EXACT_DECIMAL_SPELLING_ATTR = "_graphing_exact_decimal_spelling"

_EXACT_DECIMAL_MAX_DIGITS = 16384

_EXACT_NAMED_CONSTANT_INTERVALS = {
    "pi": (math.pi, math.nextafter(math.pi, math.inf)),
    "e": (math.e, math.nextafter(math.e, math.inf)),
}


@dataclass(frozen=True)
class _ExactRationalForm:
    numerator: _ExactPolynomialForm
    denominator: _ExactPolynomialForm
    domain_factors: tuple[_ExactPolynomialForm, ...] = ()


@dataclass(frozen=True)
class _ModPhaseRelation:
    phase: ast.expr
    modulus: tuple[Fraction, Fraction]
    threshold: tuple[Fraction, Fraction]
    operator: str

    @property
    def exact_constants(self) -> bool:
        return (
            self.modulus[0] == self.modulus[1]
            and self.threshold[0] == self.threshold[1]
        )


def _expression_cache_key_uncached(node: ast.AST) -> str:
    structural = ast.dump(node, include_attributes=False)
    decimals = tuple(
        (
            hex(getattr(candidate, _EXACT_DECIMAL_NUMERATOR_ATTR)),
            hex(getattr(candidate, _EXACT_DECIMAL_DENOMINATOR_ATTR)),
        )
        for candidate in ast.walk(node)
        if isinstance(candidate, ast.Constant)
        and hasattr(candidate, _EXACT_DECIMAL_NUMERATOR_ATTR)
    )
    return structural if not decimals else f"{structural}|decimal={decimals!r}"


@lru_cache(maxsize=8192)
def _expression_cache_key(node: ast.AST) -> str:
    return _expression_cache_key_uncached(node)


@dataclass(frozen=True)
class _PeriodicExtremumCandidate:
    name: str
    phase: ast.expr
    rest: ast.expr
    term_sign: int


@dataclass(frozen=True)
class _PeriodicAbsTerm:
    axis: str
    modulus: Fraction
    offset: Fraction
    coefficient: Fraction


@dataclass(frozen=True)
class _Relation:
    """A relation and its analysis of finalized, immutable expression trees.

    Parsing annotates and simplifies the trees before constructing a relation.
    Consumers must construct a new relation when changing an expression; the
    derived analysis belongs to that relation, not a process-wide cache.
    """

    left: ast.expr
    operator: str
    right: ast.expr
    division_residual: tuple[ast.expr, ast.expr, ast.expr] | None = None
    exact_linear_residual: _ExactLinearForm | None = None
    dense_rational_state: Ternary | None = None
    salient_x_samples: tuple[float, ...] = ()
    salient_y_samples: tuple[float, ...] = ()
    composite_periodic_phases: tuple[ast.AST, ...] = field(
        init=False, repr=False, compare=False
    )
    affine_periodic_calls: tuple[ast.Call, ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        phases: list[ast.AST] = []
        _collect_composite_periodic_phases(self.left, phases)
        _collect_composite_periodic_phases(self.right, phases)
        calls: list[ast.Call] = []
        if self.operator in {"<", "<=", ">", ">="}:
            _collect_affine_periodic_calls(self.left, calls)
            _collect_affine_periodic_calls(self.right, calls)
        if self.operator in {"<", "<=", ">", ">="}:
            _collect_exact_affine_periodic_calls((self.left, self.right), calls)
        object.__setattr__(self, "composite_periodic_phases", tuple(phases))
        object.__setattr__(self, "affine_periodic_calls", tuple(calls))

    @cached_property
    def gcd_arguments(self) -> tuple[ast.expr, ...]:
        """Keep syntax only. Every proof box still needs its own constancy checks."""
        return tuple(
            argument
            for root in (self.left, self.right)
            for node in ast.walk(root)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "gcd"
            for argument in node.args
        )

    @cached_property
    def repeats_angular_expression(self) -> bool:
        """Limit scalar box caching to repeated angles on this finalized tree."""
        seen: set[str] = set()
        for root in (self.left, self.right):
            for node in ast.walk(root):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "atan2"
                ):
                    key = _expression_cache_key_uncached(node)
                    if key in seen:
                        return True
                    seen.add(key)
        return False

    def is_x_power_x_relation(self) -> bool:
        if self.operator not in ("=", "=="):
            return False
        return (_is_name(self.left, "y") and _is_x_power_x(self.right)) or (
            _is_name(self.right, "y") and _is_x_power_x(self.left)
        )

    def negative_constant_base_exponential(self) -> float | Fraction | None:
        if self.operator not in ("=", "=="):
            return None
        if _is_name(self.left, "y"):
            return _negative_constant_base_exponential(self.right)
        if _is_name(self.right, "y"):
            return _negative_constant_base_exponential(self.left)
        return None

    def abs_identity_argument(self) -> ast.expr | None:
        if self.operator not in ("=", "=="):
            return None
        if _is_abs_of(self.left, self.right):
            return self.right
        if _is_abs_of(self.right, self.left):
            return self.left
        return None

    def division_equation(self) -> tuple[ast.expr, ast.expr, ast.expr] | None:
        if self.operator not in ("=", "=="):
            return None
        if isinstance(self.left, ast.BinOp) and isinstance(self.left.op, ast.Div):
            return self.left.left, self.left.right, self.right
        if isinstance(self.right, ast.BinOp) and isinstance(self.right.op, ast.Div):
            return self.right.left, self.right.right, self.left
        return None

    def has_outer_inverse_sinc_quotient(self) -> bool:
        # _eval_expr_set has a dependency-preserving enclosure for t/sin(t).
        # Clearing that particular outer denominator replaces it with the
        # wider product of independently enclosed terms.
        if self.operator not in ("=", "=="):
            return False
        return any(
            _outer_inverse_sinc_phase(side) is not None
            for side in (self.left, self.right)
        )

    def semantic_division_equation(self) -> tuple[ast.expr, ast.expr, ast.expr] | None:
        if self.division_residual is not None:
            return self.division_residual
        return self.division_equation()


@dataclass(frozen=True)
class _Formula:
    source: str
    alternatives: tuple[tuple[_Relation, ...], ...]
    composite_periodic_phases: tuple[ast.AST, ...]
    affine_periodic_calls: tuple[ast.Call, ...]
    dense_rational_state: Ternary | None
    shared_floor_sites: tuple[tuple[str, ast.Call], ...]

    @property
    def constraints(self) -> tuple[_Relation, ...]:
        return tuple(
            constraint
            for alternative in self.alternatives
            for constraint in alternative
        )

    def is_x_power_x_relation(self) -> bool:
        return (
            len(self.alternatives) == 1
            and len(self.alternatives[0]) == 1
            and self.alternatives[0][0].is_x_power_x_relation()
        )

    def negative_constant_base_exponential(self) -> float | Fraction | None:
        if len(self.alternatives) != 1 or len(self.alternatives[0]) != 1:
            return None
        return self.alternatives[0][0].negative_constant_base_exponential()

    def sign_change_relation_branch_index(self, relation: _Relation) -> int | None:
        for alternative_index, constraints in enumerate(self.alternatives):
            if any(constraint is relation for constraint in constraints):
                return alternative_index
        return None

    def defers_periodic_phase_sample_solution(self) -> bool:
        constraints = self.constraints
        return (
            bool(constraints)
            and all(relation.operator in ("=", "==") for relation in constraints)
            and any(
                relation.has_outer_inverse_sinc_quotient() for relation in constraints
            )
        )

    def supports_periodic_phase_sample_solution(self) -> bool:
        if not self.composite_periodic_phases and not self.affine_periodic_calls:
            return False

        # A point equality is definitely true only when both sides evaluate
        # to the same singleton.  At zero, t/sin(t) retains the original
        # undefined domain; at any defined floating-point argument its
        # outward-rounded sine quotient is non-singleton.  Therefore an
        # alternative containing that equality can never be a point witness.
        # If every alternative has such a constraint, none of this sampler's
        # point, affine, or single-relation extremum paths can prove the union.
        return not all(
            any(relation.has_outer_inverse_sinc_quotient() for relation in alternative)
            for alternative in self.alternatives
        )

    def supports_subpixel_sample_solution(self) -> bool:
        # Tupper 4.2.4: a contained full-formula true point proves presence.
        # Keep the existing area-formula policy; |E| = E is E >= 0, while
        # ordinary equalities and composite periodic phases use other proofs.
        return not self.composite_periodic_phases and not any(
            constraint.operator in ("=", "==")
            and constraint.abs_identity_argument() is None
            for constraint in self.constraints
        )

    def supports_early_subpixel_sample_solution(self) -> bool:
        # The Sphere proof-cost experiment found repeated failed affine covers
        # before these existing witnesses. Try the bounded sample first for
        # that family, retaining the prior absolute-value-identity policy.
        return self.supports_subpixel_sample_solution() and (
            bool(self.affine_periodic_calls)
            or any(
                constraint.abs_identity_argument() is not None
                for constraint in self.constraints
            )
        )


def _call_operand(node: ast.expr, name: str) -> ast.expr | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
        and len(node.args) == 1
        and not node.keywords
    ):
        return node.args[0]
    return None


def _bounded_trig_operand(node: ast.expr, outer: str) -> ast.expr | None:
    """Return the outer argument only if its inner trig guarantees [-1, 1]."""
    inner = _call_operand(node, outer)
    if inner is not None and any(_call_operand(inner, name) is not None for name in ("sin", "cos")):
        return inner
    return None


def _plain_trig_arithmetic(node: ast.expr) -> bool:
    """Admit a bounded tree of total operations, not a partial-function branch."""
    pending = [node]
    visited = 0
    while pending:
        item = pending.pop()
        visited += 1
        if visited > 96:
            return False
        if isinstance(item, ast.Name) and item.id in {"x", "y", "pi"}:
            continue
        if isinstance(item, ast.Constant) and type(item.value) in (int, float):
            try:
                if math.isfinite(item.value):
                    continue
            except OverflowError:
                pass
        if isinstance(item, ast.BinOp) and isinstance(item.op, (ast.Add, ast.Sub, ast.Mult)):
            pending.extend((item.left, item.right))
            continue
        if isinstance(item, ast.UnaryOp) and isinstance(item.op, (ast.UAdd, ast.USub)):
            pending.append(item.operand)
            continue
        argument = _call_operand(item, "sin") or _call_operand(item, "cos")
        if argument is None:
            return False
        pending.append(argument)
    return True


def _bounded_sin_cos_order(
    left: ast.expr, operator: str, right: ast.expr
) -> tuple[ast.expr, ast.expr] | None:
    # sin(u) > cos(v) iff u + |v| > pi/2 when u ∈ [-pi/2, pi/2]
    # and |v| ≤ pi. The inner sin/cos guarantee both ranges. Keep the
    # exact named pi, not a rounded point, in the transformed comparison.
    sine, cosine = (left, right) if operator == ">" else (right, left)
    u = _bounded_trig_operand(sine, "sin")
    v = _bounded_trig_operand(cosine, "cos")
    if u is None or v is None or not _plain_trig_arithmetic(u) or not _plain_trig_arithmetic(v):
        return None
    total = ast.BinOp(
        left=u, op=ast.Add(),
        right=ast.Call(func=ast.Name(id="abs", ctx=ast.Load()), args=[v], keywords=[]),
    )
    half_pi = ast.BinOp(
        left=ast.Name(id="pi", ctx=ast.Load()), op=ast.Div(), right=ast.Constant(value=2)
    )
    return (total, half_pi) if operator == ">" else (half_pi, total)


def parse_formula(source: str, *, optimize_for_rendering: bool = False) -> _Formula:
    """Keep the canonical tree by default; the progressive renderer opts in."""
    alternatives = []
    for raw_relations in raw._iter_raw_alternatives(source):
        raw_alternative = tuple(raw_relations)
        constraints = []
        for relation in raw_alternative:
            operator = relation.operator
            raw_left = _adopt_raw_expr(relation.left)
            raw_right = _adopt_raw_expr(relation.right)
            simplified_left = _simplify_expr_impl(raw_left, None, optimize_for_rendering)
            simplified_right = _simplify_expr_impl(raw_right, None, optimize_for_rendering)
            if optimize_for_rendering and operator in {"<", ">"}:
                inner_left = _bounded_trig_operand(simplified_left, "sin")
                inner_right = _bounded_trig_operand(simplified_right, "sin")
                if inner_left is not None and inner_right is not None:
                    simplified_left, simplified_right = inner_left, inner_right
                elif len(raw_alternative) == 1:
                    ordered = _bounded_sin_cos_order(simplified_left, operator, simplified_right)
                    if ordered is not None:
                        simplified_left, simplified_right = ordered
            constraints.append(
                _Relation(
                    left=simplified_left,
                    operator=operator,
                    right=simplified_right,
                    division_residual=_division_equation_from_raw_sides(
                        raw_left,
                        operator,
                        raw_right,
                    ),
                    exact_linear_residual=_exact_linear_residual(
                        simplified_left,
                        simplified_right,
                    ),
                    dense_rational_state=_dense_exact_rational_relation_state(
                        simplified_left,
                        operator,
                        simplified_right,
                    ),
                    salient_x_samples=_division_numerator_roots(
                        raw_left, raw_right, "x"
                    ),
                    salient_y_samples=_division_numerator_roots(
                        raw_left, raw_right, "y"
                    ),
                )
            )
        if not constraints:
            raise ValueError("formula alternative must contain at least one relation")
        alternatives.append(tuple(constraints))
    if not alternatives:
        raise ValueError("formula must contain at least one relation")
    alternative_tuple = tuple(alternatives)
    constraint_tuple = tuple(
        constraint for alternative in alternative_tuple for constraint in alternative
    )
    return _Formula(
        source=source,
        alternatives=alternative_tuple,
        composite_periodic_phases=tuple(
            phase
            for constraint in constraint_tuple
            for phase in constraint.composite_periodic_phases
        ),
        affine_periodic_calls=tuple(
            call
            for constraint in constraint_tuple
            for call in constraint.affine_periodic_calls
        ),
        dense_rational_state=_dense_exact_rational_formula_state(alternative_tuple),
        shared_floor_sites=_shared_floor_sites(constraint_tuple),
    )


def _adopt_raw_expr(node: ast.expr) -> ast.expr:
    for candidate in ast.walk(node):
        for old, new in (
            (_EXACT_DECIMAL_NUMERATOR_ATTR, raw._EXACT_DECIMAL_NUMERATOR_ATTR),
            (_EXACT_DECIMAL_DENOMINATOR_ATTR, raw._EXACT_DECIMAL_DENOMINATOR_ATTR),
            (_EXACT_DECIMAL_SPELLING_ATTR, raw._EXACT_DECIMAL_SPELLING_ATTR),
        ):
            if hasattr(candidate, new):
                setattr(candidate, old, getattr(candidate, new))
                delattr(candidate, new)
    return node


def _parse_expr(source: str) -> ast.expr:
    return _adopt_raw_expr(raw._parse_expr(source))


def _exact_decimal_fraction(node: ast.AST) -> Fraction | None:
    if not isinstance(node, ast.Constant):
        return None
    numerator = getattr(node, _EXACT_DECIMAL_NUMERATOR_ATTR, None)
    denominator = getattr(node, _EXACT_DECIMAL_DENOMINATOR_ATTR, None)
    if not isinstance(numerator, int) or not isinstance(denominator, int):
        return None
    if denominator <= 0:
        return None
    return Fraction(numerator, denominator)


def _exact_named_constant_binary64_interval(
    node: ast.AST,
) -> tuple[float, float] | None:
    if not isinstance(node, ast.Name):
        return None
    return _EXACT_NAMED_CONSTANT_INTERVALS.get(node.id)


def _exact_direct_signed_pi(node: ast.AST) -> int | None:
    """Return the sign of a direct exact ``pi`` argument, if recognized.

    The initial contract admits the named leaf itself or exactly one authored
    unary sign.  It intentionally rejects nested signs and all algebraic
    equivalents so numerical endpoint coincidence can never select the rule.
    """

    sign = 1
    candidate = node
    if isinstance(candidate, ast.UnaryOp):
        if isinstance(candidate.op, ast.USub):
            sign = -1
        elif not isinstance(candidate.op, ast.UAdd):
            return None
        candidate = candidate.operand
        if isinstance(candidate, ast.UnaryOp):
            return None
    if not isinstance(candidate, ast.Name) or candidate.id != "pi":
        return None
    return sign


def _simplify_expr(node: ast.expr) -> ast.expr:
    return _simplify_expr_impl(node, None)


def _simplify_expr_impl(
    node: ast.expr,
    rewrites: list[str] | None,
    optimize_for_rendering: bool = False,
) -> ast.expr:
    if isinstance(node, ast.BinOp):
        left = _simplify_expr_impl(node.left, rewrites, optimize_for_rendering)
        right = _simplify_expr_impl(node.right, rewrites, optimize_for_rendering)
        simplified = ast.BinOp(left=left, op=node.op, right=right)
        exact_rewrite = _exact_expression_rewrite(simplified)
        if exact_rewrite is not None:
            rule, replacement = exact_rewrite
            if rewrites is not None:
                rewrites.append(rule.name)
            return replacement
        return simplified
    if isinstance(node, ast.UnaryOp):
        return ast.UnaryOp(
            op=node.op,
            operand=_simplify_expr_impl(node.operand, rewrites, optimize_for_rendering),
        )
    if isinstance(node, ast.Call):
        simplified = ast.Call(
            func=node.func,
            args=[_simplify_expr_impl(argument, rewrites, optimize_for_rendering) for argument in node.args],
            keywords=[],
        )
        if optimize_for_rendering:
            wave = _bounded_triangle_wave_replacement(simplified)
            if wave is not None:
                return wave
        exact_rewrite = _exact_expression_rewrite(simplified)
        if exact_rewrite is None:
            return simplified
        rule, replacement = exact_rewrite
        if rewrites is not None:
            rewrites.append(rule.name)
        if not rule.resimplify:
            return replacement
        return _simplify_expr_impl(replacement, rewrites, optimize_for_rendering)
    return node


def _call_arguments(node: ast.AST, name: str, arity: int) -> list[ast.expr] | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
        and len(node.args) == arity
        and not node.keywords
    ):
        return node.args
    return None


def _quarter_wave_phase(node: ast.expr) -> ast.expr | None:
    if not (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Sub)
        and _constant_integer(node.right) == 1
    ):
        return None
    outer = _call_arguments(node.left, "abs", 1)
    if outer is None:
        return None
    center = outer[0]
    if not (
        isinstance(center, ast.BinOp)
        and isinstance(center.op, ast.Sub)
        and _constant_integer(center.right) == 2
    ):
        return None
    args = _call_arguments(center.left, "mod", 2)
    if args is not None and _constant_integer(args[1]) == 4 and _is_total_mod_wave_phase(args[0]):
        return args[0]
    return None


def _bounded_mod_wave_phases(u: ast.expr) -> tuple[ast.expr, ...] | None:
    # Each abs(mod(p,4)-2)-1 lies in [-1,1]. Admit at most three terms.
    pending = [u]
    phases = []
    while pending:
        term = pending.pop()
        if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Add):
            pending.extend((term.left, term.right))
            if len(phases) + len(pending) > 3:
                return None
        else:
            phase = _quarter_wave_phase(term)
            if phase is None:
                return None
            phases.append(phase)
    return tuple(phases)


def _bounded_triangle_wave_replacement(node: ast.Call) -> ast.expr | None:
    args = _call_arguments(node, "max", 2)
    if args is None:
        return None
    start = _call_arguments(args[0], "min", 2)
    if start is None:
        return None
    m, reflected = start
    rem = _call_arguments(m, "mod", 2)
    shifted = args[1]
    if not (
        rem is not None
        and _constant_integer(rem[1]) == 4
        and isinstance(reflected, ast.BinOp)
        and isinstance(reflected.op, ast.Sub)
        and _constant_integer(reflected.left) == 2
        and isinstance(shifted, ast.BinOp)
        and isinstance(shifted.op, ast.Sub)
        and _constant_integer(shifted.right) == 4
    ):
        return None
    u = rem[0]
    reflected_rem = _call_arguments(reflected.right, "mod", 2)
    shifted_rem = _call_arguments(shifted.left, "mod", 2)
    if not (
        reflected_rem is not None
        and shifted_rem is not None
        and _constant_integer(reflected_rem[1]) == 4
        and _constant_integer(shifted_rem[1]) == 4
        and _bounded_mod_wave_phases(u) is not None
        and _bounded_mod_wave_phases(reflected_rem[0]) is not None
        and _bounded_mod_wave_phases(shifted_rem[0]) is not None
        and _ast_equivalent(u, reflected_rem[0])
        and _ast_equivalent(u, shifted_rem[0])
    ):
        return None
    # For -3 <= u <= 3, reflect across the cuts at -1 and 1:
    # max(min(r,2-r),r-4), r=mod(u,4), equals the maximum of the
    # tents 1-|u-1| and 1-|u+3|. This does not assume phase alignment.
    def tent(op: ast.operator, offset: int) -> ast.BinOp:
        distance = ast.BinOp(left=u, op=op, right=ast.Constant(value=offset))
        magnitude = ast.Call(
            func=ast.Name(id="abs", ctx=ast.Load()), args=[distance], keywords=[]
        )
        return ast.BinOp(left=ast.Constant(value=1), op=ast.Sub(), right=magnitude)

    return ast.Call(
        func=ast.Name(id="max", ctx=ast.Load()),
        args=[tent(ast.Sub(), 1), tent(ast.Add(), 3)],
        keywords=[],
    )


def _is_total_mod_wave_phase(root: ast.expr) -> bool:
    """Recognize a small, total grammar over finite real coordinates."""
    pending = [root]
    visited = 0
    while pending:
        node = pending.pop()
        visited += 1
        if visited > 48:
            return False
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if type(node.value) is float and not math.isfinite(node.value):
                return False
        elif isinstance(node, ast.Name) and node.id in {"x", "y"}:
            continue
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            pending.append(node.operand)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            pending.extend((node.left, node.right))
        elif (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and isinstance(node.right, ast.Constant)
            and type(node.right.value) is int
            and node.right.value != 0
        ):
            pending.append(node.left)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "sqrt"
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.Constant)
            and type(node.args[0].value) is int
            and node.args[0].value > 0
        ):
            continue
        else:
            return False
    return True


def _absolute_value_negation_operand(node: ast.expr) -> ast.expr | None:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "abs"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.UnaryOp)
        and isinstance(node.args[0].op, ast.USub)
    ):
        return None
    return node.args[0].operand


def _floor_ceiling_negation_replacement(node: ast.expr) -> ast.expr | None:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"floor", "ceil"}
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.UnaryOp)
        and isinstance(node.args[0].op, ast.USub)
    ):
        return None
    dual = "ceil" if node.func.id == "floor" else "floor"
    return ast.UnaryOp(
        op=ast.USub(),
        operand=ast.Call(
            func=ast.Name(id=dual, ctx=ast.Load()),
            args=[node.args[0].operand],
            keywords=[],
        ),
    )


def _floor_ceiling_integer_translation(node: ast.expr) -> ast.expr | None:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"floor", "ceil"}
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.BinOp)
    ):
        return None

    argument = node.args[0]
    operand: ast.AST | None = None
    translated_literal: ast.AST | None = None
    translated_operator: ast.operator | None = None
    if isinstance(argument.op, ast.Add):
        right_integer = _signed_integer_literal(argument.right)
        left_integer = _signed_integer_literal(argument.left)
        if right_integer is not None:
            operand = argument.left
            translated_literal = argument.right
            translated_operator = ast.Add()
        elif left_integer is not None:
            operand = argument.right
            translated_literal = argument.left
            translated_operator = ast.Add()
    elif isinstance(argument.op, ast.Sub):
        right_integer = _signed_integer_literal(argument.right)
        if right_integer is not None:
            operand = argument.left
            translated_literal = argument.right
            translated_operator = ast.Sub()

    if operand is None or translated_literal is None or translated_operator is None:
        return None
    return ast.BinOp(
        left=ast.Call(
            func=ast.Name(id=node.func.id, ctx=ast.Load()),
            args=[operand],
            keywords=[],
        ),
        op=translated_operator,
        right=translated_literal,
    )


def _signed_integer_literal(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _signed_integer_literal(node.operand)
        if value is None:
            return None
        return -value if isinstance(node.op, ast.USub) else value
    return None


def _duplicate_order_function_operand(node: ast.expr) -> ast.expr | None:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"min", "max"}
        and len(node.args) == 2
        and not node.keywords
        and _ast_equivalent(node.args[0], node.args[1])
    ):
        return None
    return node.args[0]


def _order_magnitude_replacement(node: ast.expr) -> ast.expr | None:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"min", "max"}
        and len(node.args) == 2
        and not node.keywords
    ):
        return None

    operand = None
    argument_pairs = (
        (node.args[0], node.args[1]),
        (node.args[1], node.args[0]),
    )
    for negated, other in argument_pairs:
        if (
            isinstance(negated, ast.UnaryOp)
            and isinstance(negated.op, ast.USub)
            and _ast_equivalent(negated.operand, other)
        ):
            operand = other
            break
    if operand is None:
        return None

    magnitude = ast.Call(
        func=ast.Name(id="abs", ctx=ast.Load()),
        args=[operand],
        keywords=[],
    )
    if node.func.id == "max":
        return magnitude
    return ast.UnaryOp(op=ast.USub(), operand=magnitude)


def _order_sum_replacement(node: ast.expr) -> ast.expr | None:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Add):
        return None

    minimum = _two_argument_order_call(node.left, "min")
    maximum = _two_argument_order_call(node.right, "max")
    if minimum is None or maximum is None:
        minimum = _two_argument_order_call(node.right, "min")
        maximum = _two_argument_order_call(node.left, "max")
    if minimum is None or maximum is None:
        return None

    same_order = _ast_equivalent(minimum[0], maximum[0]) and _ast_equivalent(
        minimum[1], maximum[1]
    )
    reverse_order = _ast_equivalent(minimum[0], maximum[1]) and _ast_equivalent(
        minimum[1], maximum[0]
    )
    if not same_order and not reverse_order:
        return None
    return ast.BinOp(left=minimum[0], op=ast.Add(), right=minimum[1])


def _order_spread_replacement(node: ast.expr) -> ast.expr | None:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Sub):
        return None

    maximum = _two_argument_order_call(node.left, "max")
    minimum = _two_argument_order_call(node.right, "min")
    if minimum is None or maximum is None:
        return None

    same_order = _ast_equivalent(minimum[0], maximum[0]) and _ast_equivalent(
        minimum[1], maximum[1]
    )
    reverse_order = _ast_equivalent(minimum[0], maximum[1]) and _ast_equivalent(
        minimum[1], maximum[0]
    )
    if not same_order and not reverse_order:
        return None

    difference = ast.BinOp(
        left=maximum[0],
        op=ast.Sub(),
        right=maximum[1],
    )
    return ast.Call(
        func=ast.Name(id="abs", ctx=ast.Load()),
        args=[difference],
        keywords=[],
    )


def _two_argument_order_call(
    node: ast.expr,
    function: str,
) -> tuple[ast.expr, ast.expr] | None:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == function
        and len(node.args) == 2
        and not node.keywords
    ):
        return None
    return node.args[0], node.args[1]


def _commutative_order_identity_call(
    left: ast.expr,
    right: ast.expr,
) -> ast.Call | None:
    for function in ("min", "max"):
        left_arguments = _two_argument_order_call(left, function)
        right_arguments = _two_argument_order_call(right, function)
        if (
            left_arguments is not None
            and right_arguments is not None
            and _ast_equivalent(left_arguments[0], right_arguments[1])
            and _ast_equivalent(left_arguments[1], right_arguments[0])
        ):
            assert isinstance(left, ast.Call)
            return left
    return None


def _order_negation_duality_identity_call(
    left: ast.expr,
    right: ast.expr,
) -> ast.Call | None:
    for positive, negated in ((left, right), (right, left)):
        for function, dual in (("min", "max"), ("max", "min")):
            positive_arguments = _two_argument_order_call(positive, function)
            if not (
                positive_arguments is not None
                and isinstance(negated, ast.UnaryOp)
                and isinstance(negated.op, ast.USub)
            ):
                continue
            dual_arguments = _two_argument_order_call(negated.operand, dual)
            if dual_arguments is None:
                continue

            same_order = _is_negation_of(
                dual_arguments[0], positive_arguments[0]
            ) and _is_negation_of(dual_arguments[1], positive_arguments[1])
            reverse_order = _is_negation_of(
                dual_arguments[0], positive_arguments[1]
            ) and _is_negation_of(dual_arguments[1], positive_arguments[0])
            if same_order or reverse_order:
                assert isinstance(positive, ast.Call)
                return positive
    return None


def _is_negation_of(candidate: ast.AST, operand: ast.AST) -> bool:
    return (
        isinstance(candidate, ast.UnaryOp)
        and isinstance(candidate.op, ast.USub)
        and _ast_equivalent(candidate.operand, operand)
    )


def _order_definition_identity_call(
    left: ast.expr,
    right: ast.expr,
) -> ast.Call | None:
    for order, definition in ((left, right), (right, left)):
        for function in ("min", "max"):
            arguments = _two_argument_order_call(order, function)
            if arguments is None or not (
                isinstance(definition, ast.BinOp)
                and isinstance(definition.op, ast.Div)
                and _constant_integer(definition.right) == 2
                and isinstance(definition.left, ast.BinOp)
            ):
                continue

            numerator = definition.left
            expected_operator = ast.Sub if function == "min" else ast.Add
            if not isinstance(numerator.op, expected_operator):
                continue
            if not _matches_operand_pair(numerator.left, ast.Add, arguments):
                continue
            if not (
                isinstance(numerator.right, ast.Call)
                and isinstance(numerator.right.func, ast.Name)
                and numerator.right.func.id == "abs"
                and len(numerator.right.args) == 1
                and not numerator.right.keywords
                and _matches_operand_pair(
                    numerator.right.args[0],
                    ast.Sub,
                    arguments,
                )
            ):
                continue
            assert isinstance(order, ast.Call)
            return order
    return None


def _absolute_product_identity_call(
    left: ast.expr,
    right: ast.expr,
) -> ast.Call | None:
    for magnitude, product_of_magnitudes in ((left, right), (right, left)):
        magnitude_argument = _absolute_value_argument(magnitude)
        if not (
            magnitude_argument is not None
            and isinstance(magnitude_argument, ast.BinOp)
            and isinstance(magnitude_argument.op, ast.Mult)
            and isinstance(product_of_magnitudes, ast.BinOp)
            and isinstance(product_of_magnitudes.op, ast.Mult)
        ):
            continue
        left_magnitude_argument = _absolute_value_argument(product_of_magnitudes.left)
        right_magnitude_argument = _absolute_value_argument(product_of_magnitudes.right)
        if left_magnitude_argument is None or right_magnitude_argument is None:
            continue
        same_order = _ast_equivalent(
            magnitude_argument.left,
            left_magnitude_argument,
        ) and _ast_equivalent(
            magnitude_argument.right,
            right_magnitude_argument,
        )
        reverse_order = _ast_equivalent(
            magnitude_argument.left,
            right_magnitude_argument,
        ) and _ast_equivalent(
            magnitude_argument.right,
            left_magnitude_argument,
        )
        if same_order or reverse_order:
            assert isinstance(magnitude, ast.Call)
            return magnitude
    return None


def _matches_operand_pair(
    node: ast.AST,
    operator: type[ast.operator],
    operands: tuple[ast.AST, ast.AST],
) -> bool:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, operator):
        return False
    return (
        _ast_equivalent(node.left, operands[0])
        and _ast_equivalent(node.right, operands[1])
    ) or (
        _ast_equivalent(node.left, operands[1])
        and _ast_equivalent(node.right, operands[0])
    )


def _principal_square_root_operand(node: ast.expr) -> ast.expr | None:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sqrt"
        and len(node.args) == 1
        and not node.keywords
    ):
        return None
    radicand = node.args[0]
    if (
        isinstance(radicand, ast.BinOp)
        and isinstance(radicand.op, ast.Pow)
        and _constant_integer(radicand.right) == 2
    ):
        return radicand.left
    if (
        isinstance(radicand, ast.BinOp)
        and isinstance(radicand.op, ast.Mult)
        and _ast_equivalent(radicand.left, radicand.right)
    ):
        return radicand.left
    return None


@dataclass(frozen=True)
class _ExactExpressionRewrite:
    name: str
    node_type: type[ast.AST]
    replacement: Callable[[ast.expr], ast.expr | None]
    resimplify: bool = False


def _absolute_value_negation_replacement(node: ast.expr) -> ast.expr | None:
    operand = _absolute_value_negation_operand(node)
    if operand is None:
        return None
    return ast.Call(
        func=ast.Name(id="abs", ctx=ast.Load()),
        args=[operand],
        keywords=[],
    )


def _principal_square_root_replacement(node: ast.expr) -> ast.expr | None:
    operand = _principal_square_root_operand(node)
    if operand is None:
        return None
    return ast.Call(
        func=ast.Name(id="abs", ctx=ast.Load()),
        args=[operand],
        keywords=[],
    )


def _linear_rational_replacement(node: ast.expr) -> ast.expr | None:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Div):
        return None
    replacement = _simplify_linear_rational(node)
    return None if replacement is node else replacement


_EXACT_EXPRESSION_REWRITES = (
    _ExactExpressionRewrite("order_sum", ast.BinOp, _order_sum_replacement),
    _ExactExpressionRewrite("order_spread", ast.BinOp, _order_spread_replacement),
    _ExactExpressionRewrite(
        "exact_linear_rational",
        ast.BinOp,
        _linear_rational_replacement,
    ),
    _ExactExpressionRewrite(
        "floor_ceiling_negation",
        ast.Call,
        _floor_ceiling_negation_replacement,
    ),
    _ExactExpressionRewrite(
        "integer_translation",
        ast.Call,
        _floor_ceiling_integer_translation,
    ),
    _ExactExpressionRewrite(
        "absolute_value_negation",
        ast.Call,
        _absolute_value_negation_replacement,
        resimplify=True,
    ),
    _ExactExpressionRewrite(
        "duplicate_order_operand",
        ast.Call,
        _duplicate_order_function_operand,
    ),
    _ExactExpressionRewrite(
        "order_magnitude",
        ast.Call,
        _order_magnitude_replacement,
    ),
    _ExactExpressionRewrite(
        "principal_square_root",
        ast.Call,
        _principal_square_root_replacement,
    ),
)


def _exact_expression_rewrite(
    node: ast.expr,
) -> tuple[_ExactExpressionRewrite, ast.expr] | None:
    for rule in _EXACT_EXPRESSION_REWRITES:
        if not isinstance(node, rule.node_type):
            continue
        replacement = rule.replacement(node)
        if replacement is not None:
            return rule, replacement
    return None


@dataclass(frozen=True)
class _ExactRelationRewriteRule:
    name: str
    matcher: Callable[[ast.expr, str, ast.expr], ast.expr | None]
    defined_operators: frozenset[str]
    false_operators: frozenset[str]


@dataclass(frozen=True)
class _ExactRelationRewrite:
    rule: _ExactRelationRewriteRule
    domain_expression: ast.AST


def _commutative_order_relation_replacement(
    left: ast.expr,
    _operator: str,
    right: ast.expr,
) -> ast.expr | None:
    return _commutative_order_identity_call(left, right)


def _order_negation_duality_relation_replacement(
    left: ast.expr,
    _operator: str,
    right: ast.expr,
) -> ast.expr | None:
    return _order_negation_duality_identity_call(left, right)


def _order_definition_relation_replacement(
    left: ast.expr,
    _operator: str,
    right: ast.expr,
) -> ast.expr | None:
    return _order_definition_identity_call(left, right)


def _absolute_product_relation_replacement(
    left: ast.expr,
    _operator: str,
    right: ast.expr,
) -> ast.expr | None:
    return _absolute_product_identity_call(left, right)


def _inverse_square_root_relation_replacement(
    left: ast.expr,
    operator: str,
    right: ast.expr,
) -> ast.expr | None:
    return _square_root_square_identity_root(left, operator, right)


_IDENTITY_DEFINED_OPERATORS = frozenset({"=", "==", "<=", ">="})

_IDENTITY_FALSE_OPERATORS = frozenset({"!=", "<", ">"})

_EXACT_RELATION_REWRITE_RULES = (
    _ExactRelationRewriteRule(
        "order_commutativity",
        _commutative_order_relation_replacement,
        _IDENTITY_DEFINED_OPERATORS,
        _IDENTITY_FALSE_OPERATORS,
    ),
    _ExactRelationRewriteRule(
        "order_negation_duality",
        _order_negation_duality_relation_replacement,
        _IDENTITY_DEFINED_OPERATORS,
        _IDENTITY_FALSE_OPERATORS,
    ),
    _ExactRelationRewriteRule(
        "order_definition",
        _order_definition_relation_replacement,
        _IDENTITY_DEFINED_OPERATORS,
        _IDENTITY_FALSE_OPERATORS,
    ),
    _ExactRelationRewriteRule(
        "absolute_product",
        _absolute_product_relation_replacement,
        _IDENTITY_DEFINED_OPERATORS,
        _IDENTITY_FALSE_OPERATORS,
    ),
    _ExactRelationRewriteRule(
        "inverse_square_root_composition",
        _inverse_square_root_relation_replacement,
        frozenset({"=", "=="}),
        frozenset(),
    ),
)


def _exact_relation_rewrites(
    left: ast.expr,
    operator: str,
    right: ast.expr,
) -> Iterator[_ExactRelationRewrite]:
    for rule in _EXACT_RELATION_REWRITE_RULES:
        domain_expression = rule.matcher(left, operator, right)
        if domain_expression is not None:
            yield _ExactRelationRewrite(rule, domain_expression)


def _square_root_square_identity_root(
    left: ast.expr,
    operator: str,
    right: ast.expr,
) -> ast.Call | None:
    if operator not in ("=", "=="):
        return None
    for candidate, other in ((left, right), (right, left)):
        square_root = _squared_square_root(candidate)
        if square_root is not None and _ast_equivalent(square_root.args[0], other):
            return square_root
    return None


def _squared_square_root(node: ast.AST) -> ast.Call | None:
    if not (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Pow)
        and _constant_integer(node.right) == 2
        and isinstance(node.left, ast.Call)
        and isinstance(node.left.func, ast.Name)
        and node.left.func.id == "sqrt"
        and len(node.left.args) == 1
        and not node.left.keywords
    ):
        return None
    return node.left


def _floor_square_axis(node: ast.AST) -> str | None:
    if not (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Pow)
        and _constant_integer(node.right) == 2
        and isinstance(node.left, ast.Call)
        and isinstance(node.left.func, ast.Name)
        and node.left.func.id == "floor"
        and len(node.left.args) == 1
        and not node.left.keywords
        and isinstance(node.left.args[0], ast.Name)
        and node.left.args[0].id in {"x", "y"}
    ):
        return None
    return node.left.args[0].id


def _floor_coordinate_square_sum(node: ast.AST) -> bool:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Add):
        return False
    axes = {
        axis
        for axis in (_floor_square_axis(node.left), _floor_square_axis(node.right))
        if axis is not None
    }
    return axes == {"x", "y"}


def _floor_coordinate_square_relation_predicate(
    left: ast.expr,
    operator: str,
    right: ast.expr,
) -> tuple[str, int | None] | None:
    if operator not in ("=", "=="):
        return None
    for square_sum, candidate in ((left, right), (right, left)):
        if not _floor_coordinate_square_sum(square_sum):
            continue
        target = _constant_integer(candidate)
        if target is not None and target >= 0:
            return ("equals", target)
        if (
            isinstance(candidate, ast.BinOp)
            and isinstance(candidate.op, ast.Pow)
            and _constant_integer(candidate.right) == 2
            and isinstance(candidate.left, ast.Call)
            and isinstance(candidate.left.func, ast.Name)
            and candidate.left.func.id == "floor"
            and len(candidate.left.args) == 1
            and not candidate.left.keywords
            and isinstance(candidate.left.args[0], ast.Call)
            and isinstance(candidate.left.args[0].func, ast.Name)
            and candidate.left.args[0].func.id == "sqrt"
            and len(candidate.left.args[0].args) == 1
            and not candidate.left.args[0].keywords
            and _ast_equivalent(candidate.left.args[0].args[0], square_sum)
        ):
            return ("perfect_square", None)
    return None


def _division_equation_from_raw_sides(
    left: ast.expr,
    operator: str,
    right: ast.expr,
) -> tuple[ast.expr, ast.expr, ast.expr] | None:
    if operator not in ("=", "=="):
        return None
    if isinstance(left, ast.BinOp) and isinstance(left.op, ast.Div):
        return (
            _simplify_expr(left.left),
            _simplify_expr(left.right),
            _simplify_expr(right),
        )
    if isinstance(right, ast.BinOp) and isinstance(right.op, ast.Div):
        return (
            _simplify_expr(right.left),
            _simplify_expr(right.right),
            _simplify_expr(left),
        )
    return None


def _division_numerator_roots(
    left: ast.expr, right: ast.expr, axis: str
) -> tuple[float, ...]:
    roots: list[float] = []
    _collect_division_numerator_roots(left, axis, roots)
    _collect_division_numerator_roots(right, axis, roots)
    return _dedupe_sorted_floats(roots)


def _collect_division_numerator_roots(
    node: ast.AST,
    axis: str,
    roots: list[float],
) -> None:
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Div):
            coefficients = _polynomial_coefficients(node.left, axis)
            if coefficients is not None:
                roots.extend(_polynomial_real_roots(coefficients))
        _collect_division_numerator_roots(node.left, axis, roots)
        _collect_division_numerator_roots(node.right, axis, roots)
        return
    if isinstance(node, ast.UnaryOp):
        _collect_division_numerator_roots(node.operand, axis, roots)
        return
    if isinstance(node, ast.Call):
        for argument in node.args:
            _collect_division_numerator_roots(argument, axis, roots)


def _polynomial_real_roots(coefficients: tuple[float, ...]) -> tuple[float, ...]:
    coefficients = _trim_polynomial(coefficients)
    degree = len(coefficients) - 1
    if degree <= 0 or degree > 2:
        return ()
    if degree == 1:
        root = -coefficients[0] / coefficients[1]
        return (root,) if math.isfinite(root) else ()

    a = coefficients[2]
    b = coefficients[1]
    c = coefficients[0]
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return ()
    if discriminant == 0.0:
        root = -b / (2.0 * a)
        return (root,) if math.isfinite(root) else ()
    sqrt_discriminant = math.sqrt(discriminant)
    roots = (
        (-b - sqrt_discriminant) / (2.0 * a),
        (-b + sqrt_discriminant) / (2.0 * a),
    )
    return tuple(root for root in roots if math.isfinite(root))


def _dedupe_sorted_floats(values: Iterable[float]) -> tuple[float, ...]:
    selected = sorted(value for value in values if math.isfinite(value))
    deduped: list[float] = []
    for value in selected:
        if deduped and value == deduped[-1]:
            continue
        deduped.append(value)
    return tuple(deduped)


def _simplify_linear_rational(node: ast.BinOp) -> ast.expr:
    axis_polynomial = _single_axis_rational_polynomials(node)
    if axis_polynomial is None:
        return node
    axis, numerator, denominator = axis_polynomial

    quotient, remainder = _divide_by_linear_polynomial(numerator, denominator)
    if quotient is None:
        return node

    quotient_ast = _ast_from_polynomial(quotient, axis)
    remainder_constant = _rational_coefficient_ast(remainder)
    if quotient_ast is None or remainder_constant is None:
        return node
    if remainder == 0:
        return _add_domain_guard(quotient_ast, node.right)
    remainder_ast = ast.BinOp(
        left=remainder_constant,
        op=ast.Div(),
        right=node.right,
    )
    if not any(quotient):
        return remainder_ast
    return ast.BinOp(left=quotient_ast, op=ast.Add(), right=remainder_ast)


def _add_domain_guard(value: ast.expr, denominator: ast.expr) -> ast.expr:
    domain_guard = ast.BinOp(left=ast.Constant(0), op=ast.Div(), right=denominator)
    if isinstance(value, ast.Constant) and value.value == 0:
        return domain_guard
    return ast.BinOp(left=value, op=ast.Add(), right=domain_guard)


_RATIONAL_NORMALIZATION_MAX_NODES = 128

_RATIONAL_NORMALIZATION_MAX_BITS = 4096


def _normalization_coefficient_fits(value: Fraction) -> bool:
    return max(value.numerator.bit_length(), value.denominator.bit_length()) <= (
        _RATIONAL_NORMALIZATION_MAX_BITS
    )


def _normalization_polynomial(node: ast.AST, axis: str) -> tuple[Fraction, ...] | None:
    """Reuse exact polynomial arithmetic after checking each child's budget.

    Admit only total univariate polynomial operations.  Per-child checks bound
    the operands of each allocation; the shared polynomial engine also bounds
    degree/term count and constant powers.  No tolerance changes the value.
    """
    if isinstance(node, ast.Constant):
        if isinstance(node.value, int) and node.value.bit_length() > (
            _RATIONAL_NORMALIZATION_MAX_BITS
        ):
            return None
    elif isinstance(node, ast.Name):
        if node.id != axis:
            return None
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        if _normalization_polynomial(node.operand, axis) is None:
            return None
    elif isinstance(node, ast.BinOp) and isinstance(
        node.op,
        (ast.Add, ast.Sub, ast.Mult, ast.Pow),
    ):
        if isinstance(node.op, ast.Pow):
            exponent = _constant_integer(node.right)
            if exponent is None or not 0 <= exponent <= 8:
                return None
        if (
            _normalization_polynomial(node.left, axis) is None
            or _normalization_polynomial(node.right, axis) is None
        ):
            return None
    else:
        return None
    form = _exact_polynomial_form(node)
    if form is None or any(not _normalization_coefficient_fits(c) for _, _, c in form):
        return None
    coefficients = [Fraction(0)] * (_exact_polynomial_degree(form) + 1)
    for x_power, y_power, coefficient in form:
        coefficients[x_power if axis == "x" else y_power] = coefficient
    return tuple(coefficients)


def _single_axis_rational_polynomials(
    node: ast.BinOp,
) -> tuple[str, tuple[Fraction, ...], tuple[Fraction, ...]] | None:
    if sum(1 for _ in ast.walk(node)) > _RATIONAL_NORMALIZATION_MAX_NODES:
        return None
    for axis in ("x", "y"):
        numerator = _normalization_polynomial(node.left, axis)
        denominator = _normalization_polynomial(node.right, axis)
        if numerator is None or denominator is None or len(denominator) != 2:
            continue
        if denominator[1] == 0 or len(numerator) < 2:
            continue
        return axis, numerator, denominator
    return None


def _polynomial_coefficients(node: ast.AST, axis: str) -> tuple[float, ...] | None:
    if isinstance(node, ast.Constant):
        constant = _constant_float(node)
        return None if constant is None else (constant,)
    if _is_name(node, axis):
        return (0.0, 1.0)
    if isinstance(node, ast.Name):
        return None
    if isinstance(node, ast.UnaryOp):
        operand = _polynomial_coefficients(node.operand, axis)
        if operand is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return tuple(-coefficient for coefficient in operand)
    if isinstance(node, ast.BinOp):
        left = _polynomial_coefficients(node.left, axis)
        right = _polynomial_coefficients(node.right, axis)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return _trim_polynomial(_add_polynomials(left, right))
        if isinstance(node.op, ast.Sub):
            return _trim_polynomial(_subtract_polynomials(left, right))
        if isinstance(node.op, ast.Mult):
            return _trim_polynomial(_multiply_polynomials(left, right))
        if isinstance(node.op, ast.Pow):
            literal_base = _positive_integer_literal_base_value(node.left)
            if literal_base is not None and not _uses_bounded_literal_power(node):
                return None
            exponent = _constant_integer(node.right)
            if exponent is None or exponent < 0 or exponent > 8:
                return None
            result = (1.0,)
            for _ in range(exponent):
                result = _multiply_polynomials(result, left)
            return _trim_polynomial(result)
    return None


def _divide_by_linear_polynomial(
    numerator: tuple[Fraction, ...],
    denominator: tuple[Fraction, ...],
) -> tuple[tuple[Fraction, ...] | None, Fraction]:
    remainder = list(numerator)
    quotient = [Fraction(0)] * (len(numerator) - 1)
    constant, linear = denominator
    for degree in range(len(numerator) - 1, 0, -1):
        coefficient = remainder[degree] / linear
        if not _normalization_coefficient_fits(coefficient):
            return None, Fraction(0)
        quotient[degree - 1] = coefficient
        remainder[degree - 1] -= coefficient * constant
        if not _normalization_coefficient_fits(remainder[degree - 1]):
            return None, Fraction(0)
    return tuple(quotient), remainder[0]


def _ast_from_polynomial(
    coefficients: tuple[Fraction, ...],
    axis: str,
) -> ast.expr | None:
    terms: list[ast.expr] = []
    for power, coefficient in enumerate(coefficients):
        if coefficient == 0:
            continue
        coefficient_ast = _rational_coefficient_ast(coefficient)
        if coefficient_ast is None:
            return None
        if power == 0:
            term = coefficient_ast
        elif power == 1:
            term = ast.BinOp(
                left=coefficient_ast,
                op=ast.Mult(),
                right=ast.Name(id=axis, ctx=ast.Load()),
            )
        else:
            term = ast.BinOp(
                left=coefficient_ast,
                op=ast.Mult(),
                right=ast.BinOp(
                    left=ast.Name(id=axis, ctx=ast.Load()),
                    op=ast.Pow(),
                    right=ast.Constant(power),
                ),
            )
        terms.append(term)

    if not terms:
        return ast.Constant(0)
    result = terms[0]
    for term in terms[1:]:
        result = ast.BinOp(left=result, op=ast.Add(), right=term)
    return result


def _rational_integer_ast(value: int) -> ast.expr | None:
    # A finite integer may need more than binary64's 53 significant bits.
    # Split off an exactly representable integer and recurse on the exact
    # difference. Each remainder loses at least 52 bits, so a finite binary64
    # magnitude needs at most 20 leaves. Every literal leaf is exact; addition
    # still uses the ordinary outward-rounded interval evaluator.
    try:
        point = float(value)
    except OverflowError:
        return None
    if not math.isfinite(point):
        return None
    head = int(point)
    if head == value:
        return ast.Constant(head)
    tail = _rational_integer_ast(value - head)
    assert tail is not None  # The remainder is smaller than the finite head.
    return ast.BinOp(left=ast.Constant(head), op=ast.Add(), right=tail)


def _rational_coefficient_ast(value: Fraction) -> ast.expr | None:
    # Tupper 2.7.3 / paper 5: a rounded point cannot replace an exact quotient.
    # Emit an exact point or an exact quotient of finite integer expressions.
    # Decline when these bounded expressions cannot supply finite literal leaves.
    point = _exact_metadata_float(value)
    if point is not None:
        return ast.Constant(int(point) if point.is_integer() else point)
    numerator = _rational_integer_ast(value.numerator)
    denominator = _rational_integer_ast(value.denominator)
    if numerator is None or denominator is None:
        return None
    return ast.BinOp(left=numerator, op=ast.Div(), right=denominator)


def _add_polynomials(
    left: tuple[float, ...], right: tuple[float, ...]
) -> tuple[float, ...]:
    size = max(len(left), len(right))
    return tuple(
        (left[index] if index < len(left) else 0.0)
        + (right[index] if index < len(right) else 0.0)
        for index in range(size)
    )


def _subtract_polynomials(
    left: tuple[float, ...], right: tuple[float, ...]
) -> tuple[float, ...]:
    size = max(len(left), len(right))
    return tuple(
        (left[index] if index < len(left) else 0.0)
        - (right[index] if index < len(right) else 0.0)
        for index in range(size)
    )


def _multiply_polynomials(
    left: tuple[float, ...], right: tuple[float, ...]
) -> tuple[float, ...]:
    result = [0.0] * (len(left) + len(right) - 1)
    for left_index, left_coefficient in enumerate(left):
        for right_index, right_coefficient in enumerate(right):
            result[left_index + right_index] += left_coefficient * right_coefficient
    return tuple(result)


def _trim_polynomial(coefficients: tuple[float, ...]) -> tuple[float, ...]:
    trimmed = list(coefficients)
    while len(trimmed) > 1 and abs(trimmed[-1]) <= 1e-14:
        trimmed.pop()
    return tuple(
        0.0 if abs(coefficient) <= 1e-14 else coefficient for coefficient in trimmed
    )


def _inverse_sinc_phase(node: ast.BinOp) -> ast.expr | None:
    if not isinstance(node.op, ast.Div):
        return None
    denominator = node.right
    if not (
        isinstance(denominator, ast.Call)
        and isinstance(denominator.func, ast.Name)
        and denominator.func.id == "sin"
        and len(denominator.args) == 1
        and not denominator.keywords
        and _ast_equivalent(node.left, denominator.args[0])
    ):
        return None
    return node.left


def _outer_inverse_sinc_phase(node: ast.expr) -> ast.expr | None:
    while isinstance(node, ast.UnaryOp) and isinstance(
        node.op,
        (ast.UAdd, ast.USub),
    ):
        node = node.operand
    if not isinstance(node, ast.BinOp):
        return None
    return _inverse_sinc_phase(node)


def _exact_guard_constant(node: ast.AST) -> Fraction | None:
    """Total rational constants for max-guard planning, without float folding.

    Named constants, powers and function calls stay on the interval path.
    In particular an exact pi annotation must not become math.pi here.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, float) and not math.isfinite(node.value):
            return None
        exact = _exact_decimal_fraction(node)
        return exact if exact is not None else Fraction(node.value)
    if isinstance(node, ast.UnaryOp):
        value = _exact_guard_constant(node.operand)
        if value is not None:
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, ast.USub):
                return -value
    if isinstance(node, ast.BinOp):
        left = _exact_guard_constant(node.left)
        right = _exact_guard_constant(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div) and right != 0:
            return left / right
    return None


_EXACT_INTEGER_MAX_BITS = 4096

_EXACT_POWER_MAX_BITS = 16384


def _constant_integer(node: ast.AST) -> int | None:
    """Recognize an exact integer, or decline; never return a size sentinel."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return (
            node.value if node.value.bit_length() <= _EXACT_INTEGER_MAX_BITS else None
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _constant_integer(node.operand)
        return (
            None
            if value is None
            else (-value if isinstance(node.op, ast.USub) else value)
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        left = _constant_integer(node.left)
        right = _constant_integer(node.right)
        if left is None or right is None or right < 0:
            return None
        if abs(left) in (0, 1):
            return cast(int, left**right)
        if left.bit_length() * right > _EXACT_INTEGER_MAX_BITS:
            return None
        return cast(int, left**right)
    return None


_RATIONAL_EXPONENT_MAX_NODES = 128
_RATIONAL_EXPONENT_MAX_BITS = 4096


def _bounded_numeric_constant(node: ast.AST) -> Fraction | None:
    """Bounded total numeric syntax, with original authored decimal provenance.

    Limits bound optional recognition, not legacy analysis or operand evaluation.
    """
    pending = [node]
    count = 1
    while pending:
        current = pending.pop()
        for child in ast.iter_child_nodes(current):
            count += 1
            if count > _RATIONAL_EXPONENT_MAX_NODES:
                return None
            pending.append(child)

    def literal(candidate: ast.Constant) -> Fraction | None:
        value = candidate.value
        if type(value) not in (int, float):
            return None
        if isinstance(value, int):
            if value.bit_length() > _RATIONAL_EXPONENT_MAX_BITS:
                return None
        numerator = getattr(candidate, _EXACT_DECIMAL_NUMERATOR_ATTR, None)
        denominator = getattr(candidate, _EXACT_DECIMAL_DENOMINATOR_ATTR, None)
        if numerator is not None or denominator is not None:
            if (
                type(numerator) is not int
                or type(denominator) is not int
                or denominator <= 0
                or max(numerator.bit_length(), denominator.bit_length())
                > _RATIONAL_EXPONENT_MAX_BITS
            ):
                return None
            return Fraction(numerator, denominator)
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if not isinstance(value, (int, float)):
            return None
        result = Fraction(value)
        if (
            max(result.numerator.bit_length(), result.denominator.bit_length())
            > _RATIONAL_EXPONENT_MAX_BITS
        ):
            return None
        return result

    def exact(candidate: ast.AST) -> Fraction | None:
        if isinstance(candidate, ast.Constant):
            return literal(candidate)
        if isinstance(candidate, ast.UnaryOp) and isinstance(
            candidate.op, (ast.UAdd, ast.USub)
        ):
            value = exact(candidate.operand)
            return (
                None
                if value is None
                else (-value if isinstance(candidate.op, ast.USub) else value)
            )
        if not isinstance(candidate, ast.BinOp) or not isinstance(
            candidate.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            return None
        left = exact(candidate.left)
        right = exact(candidate.right)
        if left is None or right is None:
            return None
        ln, ld = left.numerator.bit_length(), left.denominator.bit_length()
        rn, rd = right.numerator.bit_length(), right.denominator.bit_length()
        if isinstance(candidate.op, ast.Pow):
            if (
                not isinstance(candidate.right, ast.Constant)
                or type(candidate.right.value) is not int
                or right.denominator != 1
                or right != candidate.right.value
                or not 0 <= right <= 8
            ):
                return None
            exponent = int(right)
            bound = max(ln, ld) * exponent
        elif isinstance(candidate.op, (ast.Add, ast.Sub)):
            bound = max(ln + rd, rn + ld) + 1
            bound = max(bound, ld + rd)
        elif isinstance(candidate.op, ast.Mult):
            bound = max(ln + rn, ld + rd)
        else:
            if right == 0:
                return None
            bound = max(ln + rd, ld + rn)
        if bound > _RATIONAL_EXPONENT_MAX_BITS:
            return None
        if isinstance(candidate.op, ast.Add):
            return left + right
        if isinstance(candidate.op, ast.Sub):
            return left - right
        if isinstance(candidate.op, ast.Mult):
            return left * right
        if isinstance(candidate.op, ast.Div):
            return left / right
        return left ** int(right)

    return exact(node)


def _positive_variable_base_power(node: ast.AST) -> bool:
    """Recognize C + U^even as positive wherever its original operands exist.

    This optional syntax certificate never promotes operand domains or changes
    the evaluated values. Resource limits apply only to recognition.
    """
    pending = [node]
    count = 1
    while pending:
        current = pending.pop()
        for child in ast.iter_child_nodes(current):
            count += 1
            if count > _RATIONAL_EXPONENT_MAX_NODES:
                return False
            pending.append(child)

    def size(candidate: ast.AST) -> tuple[int, int] | None:
        if isinstance(candidate, ast.Constant):
            exact = _bounded_numeric_constant(candidate)
            return (
                None
                if exact is None
                else (exact.numerator.bit_length(), exact.denominator.bit_length())
            )
        if isinstance(candidate, ast.Name):
            return (1, 1) if candidate.id in {"x", "y", "pi", "e"} else None
        if isinstance(candidate, ast.UnaryOp) and isinstance(
            candidate.op, (ast.UAdd, ast.USub)
        ):
            return size(candidate.operand)
        if not isinstance(candidate, ast.BinOp) or not isinstance(
            candidate.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            return None
        left, right = size(candidate.left), size(candidate.right)
        if left is None or right is None:
            return None
        ln, ld = left
        rn, rd = right
        if isinstance(candidate.op, ast.Pow):
            if (
                not isinstance(candidate.right, ast.Constant)
                or type(candidate.right.value) is not int
                or not 0 <= candidate.right.value <= 8
                or _bounded_numeric_constant(candidate.right) != candidate.right.value
            ):
                return None
            result = (
                max(1, ln * candidate.right.value),
                max(1, ld * candidate.right.value),
            )
        elif isinstance(candidate.op, (ast.Add, ast.Sub)):
            result = (max(ln + rd, rn + ld) + 1, ld + rd)
        elif isinstance(candidate.op, ast.Mult):
            result = (ln + rn, ld + rd)
        else:
            result = (ln + rd, ld + rn)
        return result if max(result) <= _RATIONAL_EXPONENT_MAX_BITS else None

    if (
        not isinstance(node, ast.BinOp)
        or not isinstance(node.op, ast.Pow)
        or not isinstance(node.left, ast.BinOp)
        or not isinstance(node.left.op, ast.Add)
        or size(node.left) is None
        or size(node.right) is None
    ):
        return False
    for constant, even in (
        (node.left.left, node.left.right),
        (node.left.right, node.left.left),
    ):
        if (
            isinstance(even, ast.BinOp)
            and isinstance(even.op, ast.Pow)
            and isinstance(even.right, ast.Constant)
            and type(even.right.value) is int
            and even.right.value in {2, 4, 6, 8}
            and _bounded_numeric_constant(even.right) == even.right.value
        ):
            exact = _bounded_numeric_constant(constant)
            if exact is not None and exact > 0:
                return True
    return False


def _zero_constant_base_power(node: ast.AST) -> bool:
    """Certify a total numeric zero base and bounded original exponent syntax.

    Evaluated operand domains remain authoritative; this optional recognizer
    bounds only syntax and exact constant work, not coordinate evaluation.
    """
    pending = [node]
    count = 1
    while pending:
        current = pending.pop()
        for child in ast.iter_child_nodes(current):
            count += 1
            if count > _RATIONAL_EXPONENT_MAX_NODES:
                return False
            pending.append(child)
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Pow):
        return False
    base = _bounded_numeric_constant(node.left)
    if base is None or base.numerator != 0:
        return False

    def size(candidate: ast.AST) -> tuple[int, int] | None:
        if isinstance(candidate, ast.Constant):
            exact = _bounded_numeric_constant(candidate)
            return (
                None
                if exact is None
                else (exact.numerator.bit_length(), exact.denominator.bit_length())
            )
        if isinstance(candidate, ast.Name):
            return (1, 1) if candidate.id in {"x", "y", "pi", "e"} else None
        if isinstance(candidate, ast.UnaryOp) and isinstance(
            candidate.op, (ast.UAdd, ast.USub)
        ):
            return size(candidate.operand)
        if not isinstance(candidate, ast.BinOp) or not isinstance(
            candidate.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            return None
        left, right = size(candidate.left), size(candidate.right)
        if left is None or right is None:
            return None
        ln, ld = left
        rn, rd = right
        if isinstance(candidate.op, ast.Pow):
            if (
                not isinstance(candidate.right, ast.Constant)
                or type(candidate.right.value) is not int
                or not 0 <= candidate.right.value <= 8
            ):
                return None
            exact = _bounded_numeric_constant(candidate.right)
            if (
                exact is None
                or exact.denominator != 1
                or exact.numerator != candidate.right.value
            ):
                return None
            result = (
                max(1, ln * candidate.right.value),
                max(1, ld * candidate.right.value),
            )
        elif isinstance(candidate.op, (ast.Add, ast.Sub)):
            result = (max(ln + rd, rn + ld) + 1, ld + rd)
        elif isinstance(candidate.op, ast.Mult):
            result = (ln + rn, ld + rd)
        else:
            result = (ln + rd, ld + rn)
        return result if max(result) <= _RATIONAL_EXPONENT_MAX_BITS else None

    return size(node.right) is not None


def _equal_operand_power(node: ast.AST) -> bool:
    """Bounded authored structural identity, without cancelling operand domains."""
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Pow):
        return False
    pending: list[ast.AST] = [node]
    count = 0
    while pending:
        candidate = pending.pop()
        count += 1
        if count > _RATIONAL_EXPONENT_MAX_NODES:
            return False
        if isinstance(candidate, ast.Constant):
            value = candidate.value
            if type(value) is int:
                bits = value.bit_length()
            elif type(value) is float and math.isfinite(value):
                numerator, denominator = value.as_integer_ratio()
                bits = max(numerator.bit_length(), denominator.bit_length())
            else:
                return False
            numerator = getattr(candidate, _EXACT_DECIMAL_NUMERATOR_ATTR, None)
            denominator = getattr(candidate, _EXACT_DECIMAL_DENOMINATOR_ATTR, None)
            if numerator is not None or denominator is not None:
                if (
                    type(numerator) is not int
                    or type(denominator) is not int
                    or denominator <= 0
                ):
                    return False
                bits = max(bits, numerator.bit_length(), denominator.bit_length())
            if bits > _RATIONAL_EXPONENT_MAX_BITS:
                return False
        elif isinstance(candidate, ast.Name):
            if candidate.id not in {"x", "y", "pi", "e"}:
                return False
        elif isinstance(candidate, ast.Call):
            # Bound the variadic argument scan and pending queue before either.
            if (
                count + len(pending) + len(candidate.args) + 2
                > _RATIONAL_EXPONENT_MAX_NODES
            ):
                return False
            if not (
                isinstance(candidate.func, ast.Name)
                and not candidate.keywords
                and not any(isinstance(arg, ast.Starred) for arg in candidate.args)
                and (
                    candidate.func.id in _SUPPORTED_FUNCTIONS
                    or _is_fallback_function(candidate.func.id)
                )
                and _function_accepts_arity(candidate.func.id, len(candidate.args))
            ):
                return False
            # Count the function name/context without treating it as a variable.
            count += 1 + len(tuple(ast.iter_child_nodes(candidate.func)))
            if count > _RATIONAL_EXPONENT_MAX_NODES:
                return False
            pending.extend(candidate.args)
            continue
        elif not isinstance(
            candidate,
            (
                ast.BinOp,
                ast.UnaryOp,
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
        children = tuple(ast.iter_child_nodes(candidate))
        if count + len(pending) + len(children) > _RATIONAL_EXPONENT_MAX_NODES:
            return False
        pending.extend(children)
    return _ast_equivalent(node.left, node.right)


def _constant_rational_exponent(node: ast.AST) -> Fraction | None:
    """Bounded exact reduced rational tag; other families retain fallback."""
    result = _bounded_numeric_constant(node)
    return (
        result
        if result is not None
        and 2 <= result.denominator <= 16
        and 0 < abs(result.numerator) <= 8
        else None
    )


def _bounded_exact_power(value: Fraction, exponent: int) -> Fraction | None:
    """Bound optional symbolic allocation without changing numerical meaning."""
    if exponent == 0 or value == 1:
        return Fraction(1)
    if value == 0:
        return None if exponent < 0 else Fraction(0)
    if value == -1:
        return Fraction(-1 if exponent % 2 else 1)
    bits = max(value.numerator.bit_length(), value.denominator.bit_length())
    if bits * abs(exponent) > _EXACT_POWER_MAX_BITS:
        return None
    return value**exponent


def _positive_integer_literal_base_value(node: ast.AST) -> int | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
        and 1 <= node.value <= 2**53
    ):
        return node.value
    return None


def _uses_bounded_literal_power(node: ast.BinOp) -> bool:
    return (
        isinstance(node.op, ast.Pow)
        and isinstance(node.right, ast.Constant)
        and isinstance(node.right.value, int)
        and not isinstance(node.right.value, bool)
        and 0 <= node.right.value <= 16
    )


def _constant_float(node: ast.AST) -> float | None:
    """An exact, representable rational constant for scalar proof consumers."""
    # Keep the numeric-only grammar: no named constants, calls or variables.
    if any(
        not isinstance(
            candidate,
            (
                ast.Constant,
                ast.UnaryOp,
                ast.BinOp,
                ast.UAdd,
                ast.USub,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.Pow,
            ),
        )
        for candidate in ast.walk(node)
    ):
        return None
    form = _exact_linear_form(node)
    return None if form is None else _exact_metadata_float(form[0])


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _expr_source(node: ast.AST) -> str:
    """Format diagnostic text without changing literal values or the live AST."""
    try:
        source = ast.unparse(node)
        if not any(
            isinstance(part, ast.Constant) and isinstance(part.value, float)
            for part in ast.walk(node)
        ):
            return source

        # Let the public unparser own expression precedence. Fresh names in a
        # reporting-only copy stand for exact numeric tokens, then expand once.
        # Check the entire text so neither existing names nor strings collide.
        prefix = "__graphing_literal_"
        while prefix in source:
            prefix = "_" + prefix
        literals: dict[str, str] = {}

        class LiteralSource(ast.NodeTransformer):
            def visit_Constant(self, node: ast.Constant) -> ast.AST:
                candidate = node
                spelling = getattr(candidate, _EXACT_DECIMAL_SPELLING_ATTR, None)
                if spelling is None:
                    if not isinstance(candidate.value, float) or not math.isfinite(
                        candidate.value
                    ):
                        return candidate
                    # Synthesized float leaves mean the exact binary64 value,
                    # not the shortest decimal that rounds back to that value.
                    spelling = (
                        repr(candidate.value)
                        if candidate.value == 0.0
                        else str(Decimal.from_float(candidate.value))
                    )
                name = f"{prefix}{len(literals)}"
                # A synthesized negative Constant needs grouping as a power
                # base; authored signs already have their own UnaryOp node.
                literals[name] = (
                    f"({spelling})" if spelling.startswith("-") else spelling
                )
                return ast.Name(id=name, ctx=ast.Load())

        rendered = ast.unparse(LiteralSource().visit(deepcopy(node)))
        return re.sub(rf"\b{prefix}\d+\b", lambda match: literals[match[0]], rendered)
    except Exception:
        return ast.dump(node, include_attributes=False)


def _mod_call_parts(node: ast.expr) -> tuple[ast.expr, ast.expr] | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "mod"
        and len(node.args) == 2
        and not node.keywords
    ):
        return node.args[0], node.args[1]
    return None


def _ast_equivalent(left: ast.AST, right: ast.AST) -> bool:
    return _expression_cache_key(left) == _expression_cache_key(right)


@lru_cache(maxsize=8192)
def _exact_linear_form(node: ast.AST) -> _ExactLinearForm | None:
    """Return an exact affine form only when every recognized operation is total."""
    zero = Fraction(0)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return Fraction(node.value), zero, zero
    if isinstance(node, ast.Constant) and isinstance(node.value, float):
        exact_decimal = _exact_decimal_fraction(node)
        if exact_decimal is not None:
            return exact_decimal, zero, zero
        if not math.isfinite(node.value):
            return None
        return Fraction(node.value), zero, zero
    if _is_name(node, "x"):
        return zero, Fraction(1), zero
    if _is_name(node, "y"):
        return zero, zero, Fraction(1)
    if isinstance(node, ast.UnaryOp):
        operand = _exact_linear_form(node.operand)
        if operand is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand[0], -operand[1], -operand[2]
        return None
    if not isinstance(node, ast.BinOp):
        return None

    left = _exact_linear_form(node.left)
    right = _exact_linear_form(node.right)
    if left is None or right is None:
        return None
    if isinstance(node.op, ast.Add):
        return left[0] + right[0], left[1] + right[1], left[2] + right[2]
    if isinstance(node.op, ast.Sub):
        return left[0] - right[0], left[1] - right[1], left[2] - right[2]
    if isinstance(node.op, ast.Mult):
        if right[1:] == (zero, zero):
            return left[0] * right[0], left[1] * right[0], left[2] * right[0]
        if left[1:] == (zero, zero):
            return right[0] * left[0], right[1] * left[0], right[2] * left[0]
        return None
    if isinstance(node.op, ast.Div):
        if right[1:] != (zero, zero) or right[0] == 0:
            return None
        return left[0] / right[0], left[1] / right[0], left[2] / right[0]
    if isinstance(node.op, ast.Pow):
        exponent = _constant_integer(node.right)
        if exponent == 0:
            return Fraction(1), zero, zero
        if exponent == 1:
            return left
        if left[1:] == (zero, zero) and exponent is not None:
            if exponent < 0 and left[0] == 0:
                return None
            value = _bounded_exact_power(left[0], exponent)
            return None if value is None else (value, zero, zero)
    return None


def _exact_linear_residual(left: ast.expr, right: ast.expr) -> _ExactLinearForm | None:
    left_form = _exact_linear_form(left)
    right_form = _exact_linear_form(right)
    if left_form is not None and right_form is not None:
        return (
            left_form[0] - right_form[0],
            left_form[1] - right_form[1],
            left_form[2] - right_form[2],
        )

    polynomial_residual = _exact_polynomial_residual(left, right)
    if polynomial_residual is None:
        return None
    coefficients = {
        (x_power, y_power): coefficient
        for x_power, y_power, coefficient in polynomial_residual
    }
    if any(x_power + y_power > 1 for x_power, y_power in coefficients):
        return None
    return (
        coefficients.get((0, 0), Fraction(0)),
        coefficients.get((1, 0), Fraction(0)),
        coefficients.get((0, 1), Fraction(0)),
    )


@lru_cache(maxsize=8192)
def _exact_polynomial_form(node: ast.AST) -> _ExactPolynomialForm | None:
    """Return a bounded exact polynomial form for total real operations."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return _constant_polynomial(Fraction(node.value))
    if isinstance(node, ast.Constant) and isinstance(node.value, float):
        exact_decimal = _exact_decimal_fraction(node)
        if exact_decimal is not None:
            return _constant_polynomial(exact_decimal)
        if not math.isfinite(node.value):
            return None
        return _constant_polynomial(Fraction(node.value))
    if _is_name(node, "x"):
        return ((1, 0, Fraction(1)),)
    if _is_name(node, "y"):
        return ((0, 1, Fraction(1)),)
    if isinstance(node, ast.UnaryOp):
        operand = _exact_polynomial_form(node.operand)
        if operand is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return tuple(
                (x_power, y_power, -coefficient)
                for x_power, y_power, coefficient in operand
            )
        return None
    if not isinstance(node, ast.BinOp):
        return None

    if isinstance(node.op, (ast.Add, ast.Sub)):
        left = _exact_polynomial_form(node.left)
        right = _exact_polynomial_form(node.right)
        if left is None or right is None:
            return None
        return _add_exact_polynomials(
            left,
            right,
            right_sign=-1 if isinstance(node.op, ast.Sub) else 1,
        )
    if isinstance(node.op, ast.Mult):
        left = _exact_polynomial_form(node.left)
        right = _exact_polynomial_form(node.right)
        if left is None or right is None:
            return None
        return _multiply_exact_polynomials(left, right)
    if isinstance(node.op, ast.Div):
        numerator = _exact_polynomial_form(node.left)
        denominator = _exact_polynomial_form(node.right)
        if numerator is None or denominator is None:
            return None
        denominator_value = _constant_polynomial_value(denominator)
        if denominator_value is None or denominator_value == 0:
            return None
        return tuple(
            (x_power, y_power, coefficient / denominator_value)
            for x_power, y_power, coefficient in numerator
        )
    if isinstance(node.op, ast.Pow):
        exponent = _constant_integer(node.right)
        if exponent is None:
            return None
        base_node = node.left
        abs_argument = _absolute_value_argument(base_node)
        if abs_argument is not None and exponent % 2 == 0:
            base_node = abs_argument
        base = _exact_polynomial_form(base_node)
        if base is None:
            return None
        if exponent < 0:
            base_value = _constant_polynomial_value(base)
            if base_value is None or base_value == 0:
                return None
            value = _bounded_exact_power(base_value, exponent)
            return None if value is None else _constant_polynomial(value)
        return _power_exact_polynomial(base, exponent)
    return None


def _constant_polynomial(value: Fraction) -> _ExactPolynomialForm:
    return () if value == 0 else ((0, 0, value),)


def _constant_polynomial_value(form: _ExactPolynomialForm) -> Fraction | None:
    if not form:
        return Fraction(0)
    if len(form) == 1 and form[0][:2] == (0, 0):
        return form[0][2]
    return None


def _exact_polynomial_degree(form: _ExactPolynomialForm) -> int:
    return max((x_power + y_power for x_power, y_power, _ in form), default=0)


def _power_exact_polynomial(
    base: _ExactPolynomialForm,
    exponent: int,
) -> _ExactPolynomialForm | None:
    if exponent < 0:
        raise ValueError("exact polynomial exponent must be nonnegative")
    if exponent == 0:
        return _constant_polynomial(Fraction(1))
    constant = _constant_polynomial_value(base)
    if constant is not None:
        value = _bounded_exact_power(constant, exponent)
        return None if value is None else _constant_polynomial(value)
    if _exact_polynomial_degree(base) * exponent > _EXACT_POLYNOMIAL_MAX_TOTAL_DEGREE:
        return None
    result = _constant_polynomial(Fraction(1))
    factor = base
    remaining = exponent
    while remaining:
        if remaining & 1:
            result = _multiply_exact_polynomials(result, factor)
            if result is None:
                return None
        remaining >>= 1
        if remaining:
            factor = _multiply_exact_polynomials(factor, factor)
            if factor is None:
                return None
    return result


def _canonical_exact_polynomial(
    coefficients: dict[tuple[int, int], Fraction],
) -> _ExactPolynomialForm | None:
    nonzero = {
        powers: coefficient
        for powers, coefficient in coefficients.items()
        if coefficient != 0
    }
    if len(nonzero) > _EXACT_POLYNOMIAL_MAX_TERMS:
        return None
    if any(
        x_power + y_power > _EXACT_POLYNOMIAL_MAX_TOTAL_DEGREE
        for x_power, y_power in nonzero
    ):
        return None
    return tuple(
        (x_power, y_power, nonzero[(x_power, y_power)])
        for x_power, y_power in sorted(nonzero)
    )


def _add_exact_polynomials(
    left: _ExactPolynomialForm,
    right: _ExactPolynomialForm,
    *,
    right_sign: int = 1,
) -> _ExactPolynomialForm | None:
    coefficients = {
        (x_power, y_power): coefficient for x_power, y_power, coefficient in left
    }
    for x_power, y_power, coefficient in right:
        powers = (x_power, y_power)
        coefficients[powers] = coefficients.get(powers, Fraction(0)) + (
            right_sign * coefficient
        )
    return _canonical_exact_polynomial(coefficients)


def _multiply_exact_polynomials(
    left: _ExactPolynomialForm,
    right: _ExactPolynomialForm,
) -> _ExactPolynomialForm | None:
    if not left or not right:
        return ()
    coefficients: dict[tuple[int, int], Fraction] = {}
    for left_x, left_y, left_coefficient in left:
        for right_x, right_y, right_coefficient in right:
            powers = (left_x + right_x, left_y + right_y)
            if sum(powers) > _EXACT_POLYNOMIAL_MAX_TOTAL_DEGREE:
                return None
            coefficients[powers] = coefficients.get(powers, Fraction(0)) + (
                left_coefficient * right_coefficient
            )
            if len(coefficients) > _EXACT_POLYNOMIAL_MAX_TERMS:
                return None
    return _canonical_exact_polynomial(coefficients)


def _exact_polynomial_residual(
    left: ast.expr,
    right: ast.expr,
) -> _ExactPolynomialForm | None:
    left_form = _exact_polynomial_form(left)
    right_form = _exact_polynomial_form(right)
    if left_form is None or right_form is None:
        return None
    return _add_exact_polynomials(left_form, right_form, right_sign=-1)


@lru_cache(maxsize=8192)
def _exact_rational_form(node: ast.AST) -> _ExactRationalForm | None:
    polynomial = _exact_polynomial_form(node)
    if polynomial is not None:
        return _ExactRationalForm(
            polynomial,
            _constant_polynomial(Fraction(1)),
        )
    if isinstance(node, ast.UnaryOp):
        operand = _exact_rational_form(node.operand)
        if operand is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return _ExactRationalForm(
                tuple(
                    (x_power, y_power, -coefficient)
                    for x_power, y_power, coefficient in operand.numerator
                ),
                operand.denominator,
                operand.domain_factors,
            )
        return None
    if not isinstance(node, ast.BinOp):
        return None

    if isinstance(node.op, (ast.Add, ast.Sub)):
        left = _exact_rational_form(node.left)
        right = _exact_rational_form(node.right)
        if left is None or right is None:
            return None
        left_numerator = _multiply_exact_polynomials(
            left.numerator,
            right.denominator,
        )
        right_numerator = _multiply_exact_polynomials(
            right.numerator,
            left.denominator,
        )
        denominator = _multiply_exact_polynomials(
            left.denominator,
            right.denominator,
        )
        if left_numerator is None or right_numerator is None or denominator is None:
            return None
        numerator = _add_exact_polynomials(
            left_numerator,
            right_numerator,
            right_sign=-1 if isinstance(node.op, ast.Sub) else 1,
        )
        if numerator is None:
            return None
        return _ExactRationalForm(
            numerator,
            denominator,
            _merge_exact_domain_factors(
                left.domain_factors,
                right.domain_factors,
            ),
        )
    if isinstance(node.op, ast.Mult):
        left = _exact_rational_form(node.left)
        right = _exact_rational_form(node.right)
        if left is None or right is None:
            return None
        numerator = _multiply_exact_polynomials(left.numerator, right.numerator)
        denominator = _multiply_exact_polynomials(
            left.denominator,
            right.denominator,
        )
        if numerator is None or denominator is None:
            return None
        return _ExactRationalForm(
            numerator,
            denominator,
            _merge_exact_domain_factors(
                left.domain_factors,
                right.domain_factors,
            ),
        )
    if isinstance(node.op, ast.Div):
        left = _exact_rational_form(node.left)
        right = _exact_rational_form(node.right)
        if left is None or right is None:
            return None
        numerator = _multiply_exact_polynomials(
            left.numerator,
            right.denominator,
        )
        denominator = _multiply_exact_polynomials(
            left.denominator,
            right.numerator,
        )
        if numerator is None or denominator is None:
            return None
        return _ExactRationalForm(
            numerator,
            denominator,
            _merge_exact_domain_factors(
                left.domain_factors,
                right.domain_factors,
                (right.numerator,),
            ),
        )
    if isinstance(node.op, ast.Pow):
        exponent = _constant_integer(node.right)
        if exponent is None:
            return None
        base_node = node.left
        abs_argument = _absolute_value_argument(base_node)
        if abs_argument is not None and exponent % 2 == 0:
            base_node = abs_argument
        base = _exact_rational_form(base_node)
        if base is None:
            return None
        if exponent < 0:
            numerator = _power_exact_polynomial(base.denominator, -exponent)
            denominator = _power_exact_polynomial(base.numerator, -exponent)
            domain_factors = _merge_exact_domain_factors(
                base.domain_factors,
                (base.numerator,),
            )
        else:
            numerator = _power_exact_polynomial(base.numerator, exponent)
            denominator = _power_exact_polynomial(base.denominator, exponent)
            domain_factors = base.domain_factors
        if numerator is None or denominator is None:
            return None
        return _ExactRationalForm(numerator, denominator, domain_factors)
    return None


def _merge_exact_domain_factors(
    *groups: tuple[_ExactPolynomialForm, ...],
) -> tuple[_ExactPolynomialForm, ...]:
    factors: list[_ExactPolynomialForm] = []
    seen: set[_ExactPolynomialForm] = set()
    for group in groups:
        for factor in group:
            if factor not in seen:
                seen.add(factor)
                factors.append(factor)
    return tuple(factors)


def _absolute_value_argument(node: ast.AST) -> ast.expr | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "abs"
        and len(node.args) == 1
        and not node.keywords
    ):
        return node.args[0]
    return None


def _dense_exact_rational_relation_state(
    left: ast.expr,
    operator: str,
    right: ast.expr,
) -> Ternary | None:
    left_form = _exact_rational_form(left)
    right_form = _exact_rational_form(right)
    if left_form is None or right_form is None:
        return None
    domain_factors = _merge_exact_domain_factors(
        left_form.domain_factors,
        right_form.domain_factors,
    )
    if any(not factor for factor in domain_factors):
        return Ternary.ABSENT

    cross_left = _multiply_exact_polynomials(
        left_form.numerator,
        right_form.denominator,
    )
    cross_right = _multiply_exact_polynomials(
        right_form.numerator,
        left_form.denominator,
    )
    if cross_left is None or cross_right is None:
        return None
    residual = _add_exact_polynomials(cross_left, cross_right, right_sign=-1)
    if residual is None:
        return None

    if not residual:
        if operator in {"=", "==", "<=", ">="}:
            return Ternary.PRESENT
        if operator in {"!=", "<", ">"}:
            return Ternary.ABSENT
        return None
    if operator == "!=":
        return Ternary.PRESENT
    if operator in {"=", "=="} and _constant_polynomial_value(residual) is not None:
        return Ternary.ABSENT
    return None


def _dense_exact_rational_formula_state(
    alternatives: tuple[tuple[_Relation, ...], ...],
) -> Ternary | None:
    formula_state = Ternary.ABSENT
    for alternative in alternatives:
        alternative_state = Ternary.PRESENT
        for constraint in alternative:
            constraint_state = constraint.dense_rational_state
            if constraint_state == Ternary.ABSENT:
                alternative_state = Ternary.ABSENT
                break
            if constraint_state is None:
                alternative_state = None
        if alternative_state == Ternary.PRESENT:
            return Ternary.PRESENT
        if alternative_state is None:
            formula_state = None
    return formula_state


def _collect_composite_periodic_phases(node: ast.AST, phases: list[ast.AST]) -> None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"sin", "cos"}
        and len(node.args) == 1
        and not _is_simple_phase(node.args[0])
    ):
        phases.append(node.args[0])
    for child in ast.iter_child_nodes(node):
        _collect_composite_periodic_phases(child, phases)


def _collect_affine_periodic_calls(node: ast.AST, calls: list[ast.Call]) -> None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"sin", "cos"}
        and len(node.args) == 1
        and _is_affine_periodic_phase(node.args[0])
    ):
        calls.append(node)
    for child in ast.iter_child_nodes(node):
        _collect_affine_periodic_calls(child, calls)


def _periodic_extremum_candidates(
    relation: _Relation,
) -> tuple[_PeriodicExtremumCandidate, ...]:
    terms = (
        *_signed_additive_terms(relation.left, 1),
        *_signed_additive_terms(relation.right, -1),
    )
    candidates: list[_PeriodicExtremumCandidate] = []

    for index, (sign, term) in enumerate(terms):
        call = _periodic_extremum_call(term)
        if call is None:
            continue

        rest_terms = terms[:index] + terms[index + 1 :]
        candidates.append(
            _PeriodicExtremumCandidate(
                cast(ast.Name, call.func).id,
                call.args[0],
                _sum_signed_terms(rest_terms),
                sign,
            )
        )

    return tuple(candidates)


def _signed_additive_terms(
    node: ast.expr, sign: int
) -> tuple[tuple[int, ast.expr], ...]:
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            return (
                *_signed_additive_terms(node.left, sign),
                *_signed_additive_terms(node.right, sign),
            )
        if isinstance(node.op, ast.Sub):
            return (
                *_signed_additive_terms(node.left, sign),
                *_signed_additive_terms(node.right, -sign),
            )

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.UAdd):
            return _signed_additive_terms(node.operand, sign)
        if isinstance(node.op, ast.USub):
            return _signed_additive_terms(node.operand, -sign)

    return ((sign, node),)


def _periodic_extremum_call(node: ast.AST) -> ast.Call | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"sin", "cos"}
        and len(node.args) == 1
        and not node.keywords
        and not _is_simple_phase(node.args[0])
    ):
        return node
    return None


def _sum_signed_terms(terms: tuple[tuple[int, ast.expr], ...]) -> ast.expr:
    if not terms:
        return ast.Constant(value=0.0)

    first_sign, first_node = terms[0]
    result = _signed_term_ast(first_sign, first_node)
    for sign, node in terms[1:]:
        result = ast.BinOp(
            left=result, op=ast.Add(), right=_signed_term_ast(sign, node)
        )
    return result


def _signed_term_ast(sign: int, node: ast.expr) -> ast.expr:
    if sign == 1:
        return node
    if sign == -1:
        return ast.UnaryOp(op=ast.USub(), operand=node)
    raise ValueError(f"unsupported term sign {sign!r}")


_EXACT_PERIODIC_PHASE_MAX_NODES = 128
_EXACT_PERIODIC_PHASE_MAX_BITS = 4096
_EXACT_PERIODIC_COLLECTOR_MAX_NODES = 256
_EXACT_PERIODIC_NEW_CALL_LIMIT = 8


def _bounded_exact_axis_affine(
    node: ast.AST,
) -> tuple[str, Fraction, Fraction] | None:
    """Optional total rational affine phase; never round a proof coefficient."""
    pending = [node]
    count = 1
    while pending:
        current = pending.pop()
        for child in ast.iter_child_nodes(current):
            count += 1
            if count > _EXACT_PERIODIC_PHASE_MAX_NODES:
                return None
            pending.append(child)

    zero = Fraction(0)

    def within(value: Fraction) -> bool:
        return (
            max(value.numerator.bit_length(), value.denominator.bit_length())
            <= _EXACT_PERIODIC_PHASE_MAX_BITS
        )

    def combine(left: Fraction, right: Fraction, *, product: bool) -> Fraction | None:
        ln, ld = left.numerator.bit_length(), left.denominator.bit_length()
        rn, rd = right.numerator.bit_length(), right.denominator.bit_length()
        estimate = max(ln + rn, ld + rd) if product else max(ln + rd, rn + ld) + 1
        if not product:
            estimate = max(estimate, ld + rd)
        if estimate > _EXACT_PERIODIC_PHASE_MAX_BITS:
            return None
        return left * right if product else left + right

    def affine(candidate: ast.AST) -> _ExactLinearForm | None:
        if isinstance(candidate, ast.Constant):
            value = _bounded_numeric_constant(candidate)
            return None if value is None or not within(value) else (value, zero, zero)
        if _is_name(candidate, "x"):
            return zero, Fraction(1), zero
        if _is_name(candidate, "y"):
            return zero, zero, Fraction(1)
        if isinstance(candidate, ast.UnaryOp) and isinstance(
            candidate.op, (ast.UAdd, ast.USub)
        ):
            value = affine(candidate.operand)
            if value is None:
                return None
            return (
                value
                if isinstance(candidate.op, ast.UAdd)
                else (-value[0], -value[1], -value[2])
            )
        if not isinstance(candidate, ast.BinOp):
            return None
        if isinstance(candidate.op, (ast.Add, ast.Sub)):
            left, right = affine(candidate.left), affine(candidate.right)
            if left is None or right is None:
                return None
            values: list[Fraction] = []
            for first, second in zip(left, right):
                value = combine(
                    first,
                    -second if isinstance(candidate.op, ast.Sub) else second,
                    product=False,
                )
                if value is None:
                    return None
                values.append(value)
            return values[0], values[1], values[2]
        if isinstance(candidate.op, (ast.Mult, ast.Div)):
            constant = _bounded_numeric_constant(candidate.right)
            argument = candidate.left
            if constant is None and isinstance(candidate.op, ast.Mult):
                constant = _bounded_numeric_constant(candidate.left)
                argument = candidate.right
            if constant is None or not within(constant):
                return None
            if isinstance(candidate.op, ast.Div):
                if constant == 0:
                    return None
                constant = Fraction(constant.denominator, constant.numerator)
            form = affine(argument)
            if form is None:
                return None
            products: list[Fraction] = []
            for coefficient in form:
                value = combine(coefficient, constant, product=True)
                if value is None:
                    return None
                products.append(value)
            return products[0], products[1], products[2]
        if isinstance(candidate.op, ast.Pow):
            value = _bounded_numeric_constant(candidate)
            return None if value is None or not within(value) else (value, zero, zero)
        return None

    form = affine(node)
    if form is None or (form[1] != 0 and form[2] != 0):
        return None
    axis = "x" if form[1] != 0 else "y" if form[2] != 0 else None
    if axis is None:
        return None
    scale, offset = (form[1] if axis == "x" else form[2]), form[0]
    if (
        _exact_metadata_float(scale) is not None
        and _exact_metadata_float(offset) is not None
    ):
        return None
    return axis, scale, offset


def _collect_exact_affine_periodic_calls(
    nodes: tuple[ast.AST, ...], calls: list[ast.Call]
) -> None:
    """Append bounded new candidates after the unchanged legacy collection."""
    if len(nodes) > _EXACT_PERIODIC_COLLECTOR_MAX_NODES:
        return
    pending = list(reversed(nodes))
    enqueued = len(pending)
    attempts = 0
    legacy_calls = {id(call) for call in calls}
    while pending:
        node = pending.pop()
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"sin", "cos"}
            and len(node.args) == 1
            and not node.keywords
            and id(node) not in legacy_calls
        ):
            if attempts >= _EXACT_PERIODIC_NEW_CALL_LIMIT:
                return
            attempts += 1
            if _bounded_exact_axis_affine(node.args[0]) is not None:
                calls.append(node)
        children: list[ast.AST] = []
        iterator = iter(ast.iter_child_nodes(node))
        while enqueued < _EXACT_PERIODIC_COLLECTOR_MAX_NODES:
            child = next(iterator, None)
            if child is None:
                break
            children.append(child)
            enqueued += 1
        else:
            return
        pending.extend(reversed(children))


def _is_affine_periodic_phase(node: ast.AST) -> bool:
    affine = _single_axis_affine(node)
    if affine is None:
        return False
    axis, scale, _ = affine
    return axis is not None and scale != 0.0 and math.isfinite(scale)


def _is_simple_phase(node: ast.AST) -> bool:
    return _single_axis_affine(node) is not None


def _single_axis_affine(node: ast.AST) -> tuple[str | None, float, float] | None:
    # This is a proof certificate for periodic boundaries, not a rounded
    # approximation. Fold exactly, then admit only representable coefficients.
    form = _exact_linear_form(node)
    if form is None or (form[1] != 0 and form[2] != 0):
        return None
    axis = "x" if form[1] != 0 else "y" if form[2] != 0 else None
    scale = _exact_metadata_float(form[1] if axis == "x" else form[2])
    offset = _exact_metadata_float(form[0])
    if scale is None or offset is None:
        return None
    return axis, scale, offset


def _reverse_comparison_operator(operator: str) -> str:
    return {
        "<": ">",
        "<=": ">=",
        ">": "<",
        ">=": "<=",
    }[operator]


def _is_x_power_x(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Pow)
        and _is_name(node.left, "x")
        and _is_name(node.right, "x")
    )


def _negative_constant_base_exponential(node: ast.AST) -> float | Fraction | None:
    if (
        not isinstance(node, ast.BinOp)
        or not isinstance(node.op, ast.Pow)
        or not _is_name(node.right, "x")
    ):
        return None
    # Preflight the optional numeric-only extension before legacy analysis.
    # Exact nonrepresentable identity is retained, never replaced by a float.
    exact = _bounded_numeric_constant(node.left)
    if exact is not None and exact < 0 and _exact_metadata_float(exact) is None:
        return exact
    # Preserve the established representable/total affine-cancellation route.
    form = _exact_linear_form(node.left)
    if form is None or form[1:] != (0, 0):
        return None
    base = _exact_metadata_float(form[0])
    if base is None or base >= 0.0:
        return None
    return base


def _is_abs_of(candidate: ast.AST, argument: ast.AST) -> bool:
    abs_argument = _absolute_value_argument(candidate)
    return abs_argument is not None and _ast_equivalent(abs_argument, argument)


def _product_ast(left: ast.expr, right: ast.expr) -> ast.BinOp:
    return ast.BinOp(left=left, op=ast.Mult(), right=right)


def _shared_floor_sites(
    constraints: tuple[_Relation, ...],
) -> tuple[tuple[str, ast.Call], ...]:
    """Discover repeated floor identities once, with storage owned by the formula."""
    first: dict[str, ast.Call] = {}
    repeated: dict[str, ast.Call] = {}
    for relation in constraints:
        for root in (relation.left, relation.right):
            for node in ast.walk(root):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "floor"
                ):
                    key = _expression_cache_key(node)
                    if key in first:
                        repeated[key] = first[key]
                        if len(repeated) > 2:
                            return ()
                    else:
                        first[key] = node
    return tuple(repeated.items())


import ast


def _simplify_expr_with_rewrites(node: ast.expr) -> tuple[ast.expr, tuple[str, ...]]:
    rewrites: list[str] = []
    simplified = _simplify_expr_impl(node, rewrites)
    return simplified, tuple(rewrites)


def _exact_relation_rewrite_rules(
    left: ast.expr,
    operator: str,
    right: ast.expr,
) -> tuple[str, ...]:
    return tuple(
        rewrite.rule.name for rewrite in _exact_relation_rewrites(left, operator, right)
    )
