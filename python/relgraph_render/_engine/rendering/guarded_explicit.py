# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Tupper 4.3 guarded explicit pieces; common witnesses, never mask intersection."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from fractions import Fraction
import math
from typing import Literal

from relgraph_render._engine.evaluation.context import _EvalSet, _IntervalOps
from relgraph_render._engine.evaluation.comparisons import _compare_intervals
from relgraph_render._engine.evaluation.functions.core import _eval_expr, _eval_expr_set
from relgraph_render._engine.formulas.model import (
    _ExactPolynomialForm,
    _Formula,
    _Relation,
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
    _constant_integer,
    _exact_linear_form,
    _exact_polynomial_form,
    _exact_polynomial_residual,
    _reverse_comparison_operator,
)
from relgraph_render._engine.intervals.core import (
    _bool_and,
    _bool_is_false,
    _bool_is_true,
    _fraction_interval,
    _fraction_lower_float,
    _fraction_upper_float,
    _pow_interval,
    _rational_root_interval,
)
from relgraph_render._engine.intervals.kernel import _CBoolInterval, _CInterval
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.intervals.registry import _ELEMENTARY_UNARY_FUNCTIONS
from relgraph_render._engine.proofs.geometry import _midpoint
from relgraph_render._engine.proofs.periodic_extrema import _attained_strip_extrema
from relgraph_render._engine.rendering.explicit_columns import (
    _explicit_column_expression,
)
from relgraph_render._engine.rendering.explicit_rows import _explicit_row_expression

_MAX_NODES = 128
_MAX_RELATIONS = 16
_MAX_BITS = 4096
_InputCover = tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class _PeriodicGuard:
    guard: _Relation
    scale: Fraction
    offset: Fraction
    function: str
    comparison: str
    # Phase = t^factor_degree * (scale * (t + shift)^degree + offset).
    degree: int = 1
    shift: Fraction = Fraction(0)
    factor_degree: int = 0

    @property
    def parity(self) -> int:
        return int(self.function == "cos")

    @property
    def equality(self) -> bool:
        return self.comparison in ("=", "==")


@dataclass(frozen=True)
class _GuardedExplicitPlan:
    input_axis: Literal["x", "y"]
    expression: ast.AST
    guards: tuple[_Relation, ...]
    reversed_anchor: bool = False
    input_limits: _InputCover | None = None
    periodic_guards: tuple[_PeriodicGuard, ...] = ()


@dataclass(frozen=True)
class _GuardedSlice:
    input: _CInterval
    output: _CInterval


@dataclass(frozen=True)
class _GuardedExplicit:
    ranges: tuple[_CInterval, ...]
    slices: tuple[_GuardedSlice, ...]
    connecting_input: _CInterval
    continuous_gap: _CInterval | None
    peak_bands: tuple[_GuardedSlice, ...]


def _guarded_explicit_resources(relations: tuple[_Relation, ...]) -> bool:
    """Bound optional explicit work before dependency analysis/conversion."""
    if not 1 <= len(relations) <= _MAX_RELATIONS:
        return False
    pending: list[ast.AST] = []
    count = 0
    for relation in relations:
        for node in (relation.left, relation.right):
            count += 1
            if count > _MAX_NODES:
                return False
            pending.append(node)
    while pending:
        for child in ast.iter_child_nodes(pending.pop()):
            count += 1
            if count > _MAX_NODES:
                return False
            pending.append(child)

    def size(node: ast.AST) -> int | None:
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) is int:
                bits = max(1, value.bit_length())
            elif type(value) is float and math.isfinite(value):
                n, d = value.as_integer_ratio()
                bits = max(1, n.bit_length(), d.bit_length())
            else:
                return None
            n = getattr(node, _EXACT_DECIMAL_NUMERATOR_ATTR, None)
            d = getattr(node, _EXACT_DECIMAL_DENOMINATOR_ATTR, None)
            if n is not None or d is not None:
                if type(n) is not int or type(d) is not int or d <= 0:
                    return None
                bits = max(bits, n.bit_length(), d.bit_length())
            return bits if bits <= _MAX_BITS else None
        if isinstance(node, ast.Name):
            return (
                1 if node.id in {"x", "y"} else 1075 if node.id in {"pi", "e"} else None
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return size(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            left, right = size(node.left), size(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.Pow):
                if (
                    not isinstance(node.right, ast.Constant)
                    or type(node.right.value) is not int
                    or not 0 <= node.right.value <= 8
                ):
                    return None
                n = getattr(node.right, _EXACT_DECIMAL_NUMERATOR_ATTR, node.right.value)
                d = getattr(node.right, _EXACT_DECIMAL_DENOMINATOR_ATTR, 1)
                if Fraction(n, d) != node.right.value:
                    return None
                bits = max(1, left * node.right.value)
            else:
                bits = left + right + 1
            return bits if bits <= _MAX_BITS else None
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
            and len(node.args) == 1
            and node.func.id
            in {
                "abs",
                "atan",
                "cbrt",
                "ceil",
                "cos",
                "floor",
                "log2",
                "sin",
                "sqrt",
                "tan",
                *_ELEMENTARY_UNARY_FUNCTIONS,
            }
        ):
            return 1075 if size(node.args[0]) is not None else None
        return None

    return not any(
        size(node) is None for rel in relations for node in (rel.left, rel.right)
    )


def _guarded_explicit_plan(
    formula: _Formula, ops: _IntervalOps, *, allow_reversed: bool = False
) -> _GuardedExplicitPlan | None:
    if len(formula.alternatives) != 1:
        return None
    relations = formula.alternatives[0]
    if not 2 <= len(relations) <= _MAX_RELATIONS:
        return None
    if not _guarded_explicit_resources(relations):
        return None
    plans = []
    reversed_plans = []
    for relation in relations:
        isolated = replace(formula, alternatives=((relation,),))
        expression = _explicit_column_expression(isolated, ops)
        axis: Literal["x", "y"] = "x"
        if expression is None:
            expression = _explicit_row_expression(isolated, ops)
            axis = "y"
        if expression is None:
            continue
        reversed_anchor = expression is relation.left
        if reversed_anchor and not allow_reversed:
            continue
        candidates = reversed_plans if reversed_anchor else plans
        candidates.append(
            _GuardedExplicitPlan(
                axis,
                expression,
                tuple(r for r in relations if r is not relation),
                reversed_anchor=reversed_anchor,
            )
        )
    # Preserve the established anchor even if a guard is also a reversed
    # equality. Never use a reversed choice to break a forward tie.
    candidates = plans or reversed_plans
    if len(candidates) != 1:
        return None
    plan = candidates[0]
    return replace(
        plan,
        input_limits=_guarded_input_limits(plan),
        periodic_guards=_periodic_guards(plan),
    )


def _quadratic_coefficients(
    polynomial: _ExactPolynomialForm | None, axis: Literal["x", "y"]
) -> tuple[Fraction, Fraction, Fraction] | None:
    if polynomial is None:
        return None
    coefficients = [Fraction(0)] * 3
    for xp, yp, coefficient in polynomial:
        degree, other = (xp, yp) if axis == "x" else (yp, xp)
        if other or degree > 2:
            return None
        coefficients[degree] = coefficient
    c, b, a = coefficients
    return a, b, c


def _zero_comparison(guard: _Relation) -> tuple[str, ast.expr | None]:
    """Reduce a comparison against exact zero through zero-preserving wrappers."""
    node, op = guard.left, guard.operator
    if _exact_linear_form(guard.right) != (0, 0, 0):
        if _exact_linear_form(node) != (0, 0, 0):
            return op, None
        node = guard.right
        if op in ("<=", ">="):
            op = _reverse_comparison_operator(op)

    # Tupper §§3.2.13–17. On their domains, odd powers and cbrt
    # preserve sign. A nonnegative outer function can force a zero
    # argument only for equality or an upper bound of zero.
    while True:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            if isinstance(node.op, ast.USub) and op in ("<=", ">="):
                op = _reverse_comparison_operator(op)
            node = node.operand
            continue
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            power = _constant_integer(node.right)
            if power is None or power <= 0:
                break
            nonnegative = power % 2 == 0
            node = node.left
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"abs", "sqrt", "cbrt"}
            and len(node.args) == 1
            and not node.keywords
        ):
            nonnegative = node.func.id != "cbrt"
            node = node.args[0]
        else:
            break
        if nonnegative:
            if op == ">=":
                return op, None
            op = "="
    return op, node


def _phase_coefficients(
    node: ast.expr, axis: Literal["x", "y"]
) -> dict[int, Fraction] | None:
    polynomial = _exact_polynomial_form(node)
    if not polynomial:
        return None
    coefficients = {}
    for xp, yp, coefficient in polynomial:
        degree, other = (xp, yp) if axis == "x" else (yp, xp)
        if other or degree > 8:
            return None
        coefficients[degree] = coefficient
    return coefficients


def _shifted_power_phase(
    coefficients: dict[int, Fraction] | None,
) -> tuple[int, Fraction, Fraction, Fraction] | None:
    """Recognize only a*(t+s)^n+d, including expanded and factored forms."""
    if not coefficients or max(coefficients) < 2:
        return None
    n = max(coefficients)
    scale = coefficients[n]
    shift = coefficients.get(n - 1, Fraction(0)) / (n * scale)
    if not _bounded_coefficients(scale, shift):
        return None
    # Each lower coefficient follows from the preceding binomial term.
    # The constant is free. All other terms, even absent ones, must match.
    term = scale
    for k in range(n, 0, -1):
        if coefficients.get(k, 0) != term:
            return None
        term = term * shift * k / (n - k + 1)
    offset = coefficients.get(0, Fraction(0)) - term
    return (n, scale, shift, offset) if _bounded_coefficients(offset) else None


def _factored_zero(
    guard: _Relation,
    function: str,
    comparison: str,
    coefficients: dict[int, Fraction] | None,
) -> _PeriodicGuard | None:
    """Retain t=0 alongside the roots of a linear or shifted-power cofactor."""
    if not coefficients or min(coefficients) == 0:
        return None
    k = min(coefficients)
    rest = {i - k: c for i, c in coefficients.items()}
    if max(rest) == 1:
        if not _bounded_coefficients(rest[1], rest[0]):
            return None
        return _PeriodicGuard(
            guard, rest[1], rest[0], function, comparison, factor_degree=k
        )
    phase = _shifted_power_phase(rest)
    if phase is None:
        return None
    n, scale, shift, offset = phase
    return _PeriodicGuard(guard, scale, offset, function, comparison, n, shift, k)


def _periodic_guards(plan: _GuardedExplicitPlan) -> tuple[_PeriodicGuard, ...]:
    signs = []
    power = factored = None
    for guard in plan.guards:
        if guard.exact_linear_residual is not None or guard.operator not in (
            "=",
            "==",
            "<=",
            ">=",
        ):
            continue
        op, node = _zero_comparison(guard)
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"sin", "cos", "tan"}
            and len(node.args) == 1
            and not node.keywords
        ):
            continue
        affine = _exact_linear_form(node.args[0])
        if affine is None:
            if op in ("=", "==") and power is None:
                coefficients = _phase_coefficients(node.args[0], plan.input_axis)
                phase = _shifted_power_phase(coefficients)
                if phase is not None:
                    n, scale, shift, offset = phase
                    power = _PeriodicGuard(
                        guard, scale, offset, node.func.id, op, n, shift
                    )
                elif factored is None and node.func.id in {"sin", "tan"}:
                    factored = _factored_zero(guard, node.func.id, op, coefficients)
            continue
        offset, cx, cy = affine
        scale, other = (cx, cy) if plan.input_axis == "x" else (cy, cx)
        if scale and not other:
            candidate = _PeriodicGuard(guard, scale, offset, node.func.id, op)
            # Preserve priority for a forced zero over a sign restriction.
            if candidate.equality:
                return (candidate,)
            signs.append(candidate)
    if power is not None:
        return (power,)
    if signs:
        return tuple(signs)
    return (factored,) if factored is not None else ()


def _guard_cover(guard: _Relation, axis: Literal["x", "y"]) -> _InputCover | None:
    op = guard.operator
    if op not in ("=", "==", "<=", ">="):
        return None
    if guard.exact_linear_residual is not None:
        c, cx, cy = guard.exact_linear_residual
        b, other = (cx, cy) if axis == "x" else (cy, cx)
        if other:
            return None
        a = Fraction(0)
    else:
        op, node = _zero_comparison(guard)
        if node is None:
            op = guard.operator
            polynomial = _exact_polynomial_residual(guard.left, guard.right)
        else:
            polynomial = _exact_polynomial_form(node)
        coefficients = _quadratic_coefficients(polynomial, axis)
        if coefficients is None:
            return None
        a, b, c = coefficients

    equality = op in ("=", "==")
    if not a:
        if not b:
            return None
        root = -c / b
        cut = _fraction_lower_float(root)
        if not math.isfinite(cut) or cut != root:
            return None
        if equality:
            return ((cut, cut),)
        if (op == ">=") == (b > 0):
            return ((cut, math.inf),)
        return ((-math.inf, cut),)

    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return None
    delta = Fraction(
        math.isqrt(discriminant.numerator), math.isqrt(discriminant.denominator)
    )
    if delta * delta != discriminant:
        return None
    # Both roots must be exact. Dropping even one can hide a defined point.
    center, radius = -b / (2 * a), delta / (2 * abs(a))
    left, right = center - radius, center + radius
    lo, hi = _fraction_lower_float(left), _fraction_lower_float(right)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo == left and hi == right):
        return None
    if equality:
        return ((lo, lo),) if lo == hi else ((lo, lo), (hi, hi))
    # a*(t-lo)*(t-hi) has the sign of a outside the roots.
    if (op == "<=") == (a > 0):
        return ((lo, hi),)
    return None if lo == hi else ((-math.inf, lo), (hi, math.inf))


def _guarded_input_limits(plan: _GuardedExplicitPlan) -> _InputCover | None:
    # Tupper §4.4.4: keep a necessary cover. Each two-piece constraint
    # removes a single gap and can increase the component count by at most one.
    limits = None
    for guard in plan.guards:
        cover = _guard_cover(guard, plan.input_axis)
        if cover is None:
            continue
        if limits is None:
            limits = cover
        else:
            limits = tuple(
                (max(a, c), min(b, d))
                for a, b in limits
                for c, d in cover
                if a <= d and c <= b
            )
    return limits


def _guarded_input_undefined(
    plan: _GuardedExplicitPlan, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> bool:
    # Tupper §§3.2.26–27: check every forced point on the outer cover.
    if not plan.input_limits:
        return False
    domain = x if plan.input_axis == "x" else y
    found = False
    for lo, hi in plan.input_limits:
        left, right = max(domain.lo, lo), min(domain.hi, hi)
        if left > right:
            continue
        if left != right:
            return False
        t = ops.point(left)
        gx, gy = (t, y) if plan.input_axis == "x" else (x, t)
        if not _bool_is_false(_eval_expr_set(plan.expression, gx, gy, ops).defined):
            return False
        found = True
    return found


def _defined_hull(result: _EvalSet, ops: _IntervalOps) -> _CInterval | None:
    if (
        _bool_is_true(result.defined)
        and result.branches
        and all(
            _bool_is_true(b.defined) and not ops.is_empty(b.interval)
            for b in result.branches
        )
    ):
        return ops.make(
            min(b.interval.lo for b in result.branches),
            max(b.interval.hi for b in result.branches),
        )
    return None


def _periodic_cover(
    periodic: _PeriodicGuard, domain: _CInterval, ops: _IntervalOps
) -> _CInterval | None:
    """Return an untrimmed equality bracket or a necessary sign interval."""
    # Tupper §3.2.15. Cover every possible index of n*pi/2 on this
    # outer box: even for sin and tan, odd for cos. Never scan periods.
    phase = ops.add(
        ops.mul(_fraction_interval(periodic.scale, ops), domain),
        _fraction_interval(periodic.offset, ops),
    )
    indices = ops.div(phase, ops.pi_multiple(1, 2))
    if not (-(2**52) <= indices.lo <= indices.hi <= 2**52):
        return None
    first = math.ceil(indices.lo)
    first += (first - periodic.parity) % 2
    if first > indices.hi:
        return ops.empty() if periodic.equality else None
    if first + 2 <= indices.hi:
        return None

    root = _undo_affine(ops.pi_multiple(first, 2), periodic.scale, periodic.offset, ops)
    if root is None:
        return None
    if root.hi < domain.lo or domain.hi < root.lo:
        return ops.empty() if periodic.equality else None

    if periodic.equality:
        return root

    # Tupper §§3.2.15, 4.4.4. Only one crossing is possible. On
    # either side the sign persists until the next zero or pole.
    if periodic.function == "tan":
        if not first - 1 < indices.lo <= indices.hi < first + 1:
            return None
        rising = True
    else:
        # Sine rises through 0 mod 4 and cosine through 3 mod 4.
        rising = (first + periodic.parity) % 4 == 0
    if periodic.scale < 0:
        rising = not rising
    if rising == (periodic.comparison == ">="):
        return ops.make(root.lo, domain.hi) if domain.lo < root.lo else None
    return ops.make(domain.lo, root.hi) if root.hi < domain.hi else None


def _periodic_power_roots(
    zero: _PeriodicGuard, domain: _CInterval, ops: _IntervalOps
) -> tuple[_CInterval, ...] | None:
    # Tupper §§3.2.13–15. Isolate one periodic target in the powered
    # coordinate. A clipped even root would not prove existence.
    shifted = ops.add(domain, _fraction_interval(zero.shift, ops))
    if not (math.isfinite(shifted.lo) and math.isfinite(shifted.hi)):
        return None
    if zero.degree == 2:
        magnitude = ops.abs(shifted)
        powered = ops.mul(magnitude, magnitude)
    else:
        powered = _pow_interval(shifted, zero.degree, ops)
    if not (math.isfinite(powered.lo) and math.isfinite(powered.hi)):
        return None
    if zero.factor_degree:
        # Tupper §§3.2.15, 3.2.25, 4.4.4. Only the zero index can solve
        # sin or tan inside (-pi,pi), even if a tangent pole intervenes.
        cofactor = ops.add(
            ops.mul(_fraction_interval(zero.scale, ops), powered),
            _fraction_interval(zero.offset, ops),
        )
        factor = _pow_interval(domain, zero.factor_degree, ops)
        if not all(
            math.isfinite(v) for v in (factor.lo, factor.hi, cofactor.lo, cofactor.hi)
        ):
            return None
        phase = ops.mul(factor, cofactor)
        limit = ops.pi_multiple(1, 1).lo
        if not -limit < phase.lo <= phase.hi < limit:
            return None
        origin = (ops.point(0.0),)
        value = -zero.offset / zero.scale
        if zero.degree % 2 == 0 and value < 0:
            return origin
        if not _bounded_coefficients(value):
            return None
        roots = _power_preimages(
            _fraction_interval(value, ops), zero.degree, Fraction(1), zero.shift, ops
        )
        return None if roots is None else origin + roots

    target = _periodic_cover(zero, powered, ops)
    if target is None:
        return None
    if ops.is_empty(target):
        return ()
    if zero.degree % 2 == 0 and target.lo < 0:
        return None
    return _power_preimages(target, zero.degree, Fraction(1), zero.shift, ops)


def _guarded_restriction_state(
    plan: _GuardedExplicitPlan,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    witness_x: _CInterval | None = None,
    witness_y: _CInterval | None = None,
) -> Ternary:
    if _guarded_input_undefined(plan, x, y, ops):
        return Ternary.ABSENT
    if not plan.periodic_guards:
        return Ternary.UNDECIDED
    domain, output = (x, y) if plan.input_axis == "x" else (y, x)
    zero = plan.periodic_guards[0]
    if zero.degree > 1 or zero.factor_degree:
        roots = _periodic_power_roots(zero, domain, ops)
        if roots is None:
            return Ternary.UNDECIDED
        state = Ternary.ABSENT
        for root in roots:
            if root.hi < domain.lo or domain.hi < root.lo:
                continue
            result = _guarded_cover_state(
                plan, root, output, ops, witness_x, witness_y
            )
            if result == Ternary.PRESENT:
                return result
            if result == Ternary.UNDECIDED:
                state = result
        return state

    # A single forced zero keeps its full bracket. Otherwise intersect
    # all necessary sign intervals, each derived on the same outer box.
    cover = None
    for periodic in plan.periodic_guards:
        part = _periodic_cover(periodic, domain, ops)
        if part is not None:
            cover = part if cover is None else ops.intersect(cover, part)
            if ops.is_empty(cover):
                return Ternary.ABSENT
    if cover is None:
        return Ternary.UNDECIDED
    return _guarded_cover_state(plan, cover, output, ops, witness_x, witness_y)


def _guarded_cover_state(
    plan: _GuardedExplicitPlan,
    cover: _CInterval,
    output: _CInterval,
    ops: _IntervalOps,
    witness_x: _CInterval | None,
    witness_y: _CInterval | None,
) -> Ternary:
    gx, gy = (cover, output) if plan.input_axis == "x" else (output, cover)
    result = _eval_expr_set(plan.expression, gx, gy, ops)
    if _bool_is_false(result.defined):
        return Ternary.ABSENT
    if result.branches and all(
        b.interval.hi < output.lo or output.hi < b.interval.lo for b in result.branches
    ):
        return Ternary.ABSENT

    # An outward overlap alone cannot witness a pixel. The full root
    # bracket must fit, with a common defined output for every branch.
    zero = plan.periodic_guards[0]
    if not zero.equality or witness_x is None or witness_y is None:
        return Ternary.UNDECIDED
    inward, target = (
        (witness_x, witness_y) if plan.input_axis == "x" else (witness_y, witness_x)
    )
    if not inward.lo <= cover.lo <= cover.hi <= inward.hi:
        return Ternary.UNDECIDED
    band = _defined_hull(result, ops)
    if band is None or not target.lo <= band.lo <= band.hi <= target.hi:
        return Ternary.UNDECIDED
    gx, gy = (cover, band) if plan.input_axis == "x" else (band, cover)
    # The selected guard holds at the exact target (all removed wrappers
    # are defined at zero and preserve it). Certify every other guard.
    if all(
        _bool_is_true(_guard_truth(g, gx, gy, ops))
        for g in plan.guards if g is not zero.guard
    ):
        return Ternary.PRESENT
    return Ternary.UNDECIDED


def _guarded_explicit_enclosures(
    plan: _GuardedExplicitPlan,
    outer_input: _CInterval,
    inward_input: _CInterval,
    ops: _IntervalOps,
) -> _GuardedExplicit:
    def evaluate(domain: _CInterval) -> _EvalSet:
        return (
            _eval_expr_set(plan.expression, domain, ops.point(0.0), ops)
            if plan.input_axis == "x"
            else _eval_expr_set(plan.expression, ops.point(0.0), domain, ops)
        )

    outer = evaluate(outer_input)
    ranges = tuple(b.interval for b in outer.branches if not ops.is_empty(b.interval))
    slices: list[_GuardedSlice] = []

    def retain(result: _EvalSet, domain: _CInterval) -> _CInterval | None:
        hull = None if ops.is_empty(domain) else _defined_hull(result, ops)
        if hull is not None:
            slices.append(_GuardedSlice(domain, hull))
        return hull

    gap = None
    peak_bands = []
    if not ops.is_empty(inward_input):
        retain(outer, inward_input)
        # The guards must hold throughout the attaining segment at this
        # value. Keep distinct segments even when they hit the same peak.
        peaks = []
        for domain, extrema in _attained_strip_extrema(
            plan.expression, plan.input_axis, inward_input, ranges, ops
        ):
            slices.extend(_GuardedSlice(domain, v) for v in extrema)
            peaks.extend(extrema)
            if len(extrema) == 2:
                peak_bands.append(_GuardedSlice(domain, ops.make(-1.0, 1.0)))
        points = []
        for point in dict.fromkeys(
            (inward_input.lo, _midpoint(inward_input), inward_input.hi)
        ):
            domain = ops.point(point)
            hull = retain(evaluate(domain), domain)
            if hull is not None:
                points.append(hull)
        connected = outer
        if not (outer.continuous and _bool_is_true(outer.defined)) and (
            outer_input.lo != inward_input.lo or outer_input.hi != inward_input.hi
        ):
            connected = evaluate(inward_input)
        if (
            connected.continuous
            and _bool_is_true(connected.defined)
            and len(points) >= 2
        ):
            lo, hi = min(p.hi for p in points), max(p.lo for p in points)
            if math.isfinite(lo) and math.isfinite(hi) and lo <= hi:
                gap = ops.make(lo, hi)
            if peaks and not peak_bands:
                # Whole-strip continuity also connects a single peak to
                # samples. Keep the narrower gap for output-dependent guards.
                low = min(lo, *(p.hi for p in peaks))
                high = max(hi, *(p.lo for p in peaks))
                if low <= high and (low < lo or high > hi):
                    peak_bands.append(_GuardedSlice(inward_input, ops.make(low, high)))
    return _GuardedExplicit(ranges, tuple(slices), inward_input, gap, tuple(peak_bands))


def _guard_truth(
    relation: _Relation, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _CBoolInterval:
    # The scalar cover is sufficient for uniform truth; optional specialized
    # relation/set searches are deliberately absent from this fixed envelope.
    left = _eval_expr(relation.left, x, y, ops)
    right = _eval_expr(relation.right, x, y, ops)
    return _bool_and(
        left.defined,
        right.defined,
        _compare_intervals(left.interval, right.interval, relation.operator, ops),
    )


def _bounded_coefficients(*values: Fraction) -> bool:
    return all(
        max(q.numerator.bit_length(), q.denominator.bit_length()) <= _MAX_BITS
        for q in values
    )


def _undo_affine(
    interval: _CInterval, scale: Fraction, offset: Fraction, ops: _IntervalOps
) -> _CInterval | None:
    """Outward preimage of scale*t + offset, including negative scales."""
    if not scale or not (math.isfinite(interval.lo) and math.isfinite(interval.hi)):
        return None
    if not _bounded_coefficients(scale, offset):
        return None
    endpoints = [(Fraction(t) - offset) / scale for t in (interval.lo, interval.hi)]
    return ops.make(
        _fraction_lower_float(min(endpoints)), _fraction_upper_float(max(endpoints))
    )


def _polynomial_preimage(
    plan: _GuardedExplicitPlan, output: _CInterval, ops: _IntervalOps
) -> tuple[_CInterval, ...] | None:
    coefficients = _quadratic_coefficients(
        _exact_polynomial_form(plan.expression), plan.input_axis
    )
    if coefficients is None:
        return None
    a, b, c = coefficients
    if not a:
        linear = _undo_affine(output, b, c, ops)
        return None if linear is None else (linear,)

    # a*t² + b*t + c = a*(t + shift)² + c - a*shift².
    shift = b / (2 * a)
    square = _undo_affine(output, a, c - a * shift * shift, ops)
    if square is None:
        return None
    return _power_preimages(square, 2, Fraction(1), shift, ops)


def _power_preimages(
    output: _CInterval, degree: int, scale: Fraction, offset: Fraction, ops: _IntervalOps
) -> tuple[_CInterval, ...] | None:
    """Cover every input with (scale*t + offset)^degree in output."""
    if degree % 2 == 0 and output.hi < 0:
        return ()
    if degree == 1:
        root = output
    elif degree == 2:
        root = ops.sqrt(output)
    elif degree == 3:
        root = ops.cbrt(output)
    else:
        root = _rational_root_interval(output, degree, ops)
    first = _undo_affine(root, scale, offset, ops)
    if first is None:
        return None
    if degree % 2 or root.hi == 0:
        return (first,)
    second = _undo_affine(ops.neg(root), scale, offset, ops)
    return None if second is None else (first, second)


def _call_preimage(
    name: str,
    scale: Fraction,
    offset: Fraction,
    domain: _CInterval,
    output: _CInterval,
    ops: _IntervalOps,
) -> tuple[_CInterval, ...] | None:
    if name in {"sin", "cos"}:
        # The principal inverse would lose other periods. Certify the full
        # phase is inside the central section (both sections for cosine).
        phase = ops.add(
            ops.mul(_fraction_interval(scale, ops), domain),
            _fraction_interval(offset, ops),
        )
        radius = ops.pi_multiple(1, 2 if name == "sin" else 1).lo
        if not -radius <= phase.lo <= phase.hi <= radius:
            return None
        angle = ops.elementary("asin" if name == "sin" else "acos", output)
        return (angle,) if name == "sin" else (angle, ops.neg(angle))
    if name == "exp":
        return (ops.elementary("ln", output),) if output.lo > 0 else None
    if name == "ln":
        return (ops.elementary("exp", output),)
    if name in {"log2", "log10"}:
        return (ops.pow_positive_integer_base(2 if name == "log2" else 10, output),)
    if name == "cbrt":
        return (ops.mul(ops.mul(output, output), output),)
    if name in {"sqrt", "abs"}:
        if output.hi < 0:
            return ()
        positive = ops.make(max(0.0, output.lo), output.hi)
        if name == "sqrt":
            return (ops.mul(positive, positive),)
        return positive, ops.neg(positive)
    return None


def _guarded_preimage(
    plan: _GuardedExplicitPlan,
    domain: _CInterval,
    output: _CInterval,
    ops: _IntervalOps,
) -> tuple[_CInterval, ...] | None:
    """Cover every defined input mapping into the outward output interval."""
    node = plan.expression
    if not (math.isfinite(output.lo) and math.isfinite(output.hi)):
        return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        form = _exact_linear_form(node.args[0])
        degree = None
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        degree = _constant_integer(node.right)
        if degree is None or degree < 3:
            return _polynomial_preimage(plan, output, ops)
        if degree > 8:
            return None
        form = _exact_linear_form(node.left)
    else:
        return _polynomial_preimage(plan, output, ops)
    if form is None:
        return None
    offset, a, b = form
    scale, other = (a, b) if plan.input_axis == "x" else (b, a)
    if other or not scale:
        return None
    if degree is not None:
        return _power_preimages(output, degree, scale, offset, ops)
    assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    bands = _call_preimage(node.func.id, scale, offset, domain, output, ops)
    if bands is None:
        return None
    cover = []
    for band in bands:
        part = _undo_affine(band, scale, offset, ops)
        if part is None:
            return None
        cover.append(part)
    return tuple(cover)


def _guarded_explicit_state(
    plan: _GuardedExplicitPlan,
    certificate: _GuardedExplicit,
    x: _CInterval,
    y: _CInterval,
    witness_x: _CInterval,
    witness_y: _CInterval,
    ops: _IntervalOps,
) -> Ternary:
    output, inward_output = (y, witness_y) if plan.input_axis == "x" else (x, witness_x)
    if all(v.hi < output.lo or v.lo > output.hi for v in certificate.ranges):
        return Ternary.ABSENT
    # Tupper 4.3: any common witness must lie in the outer output
    # projection. Keep the hull of ALL branches, including partial ones.
    if plan.guards:
        output = ops.make(
            max(output.lo, min(v.lo for v in certificate.ranges)),
            min(output.hi, max(v.hi for v in certificate.ranges)),
        )
        gx, gy = (x, output) if plan.input_axis == "x" else (output, y)
        if any(_bool_is_false(_guard_truth(g, gx, gy, ops)) for g in plan.guards):
            return Ternary.ABSENT
    if ops.is_empty(witness_x) or ops.is_empty(witness_y):
        return Ternary.UNDECIDED

    def all_guards(domain: _CInterval, band: _CInterval) -> bool:
        gx, gy = (domain, band) if plan.input_axis == "x" else (band, domain)
        return all(_bool_is_true(_guard_truth(g, gx, gy, ops)) for g in plan.guards)

    for pair in certificate.slices:
        if (
            inward_output.lo <= pair.output.lo
            and pair.output.hi <= inward_output.hi
            and all_guards(pair.input, pair.output)
        ):
            return Ternary.PRESENT
    gap = certificate.continuous_gap
    if gap is not None:
        lo, hi = max(gap.lo, inward_output.lo), min(gap.hi, inward_output.hi)
        if lo <= hi and all_guards(certificate.connecting_input, ops.make(lo, hi)):
            return Ternary.PRESENT
    for band in certificate.peak_bands:
        lo = max(band.output.lo, inward_output.lo)
        hi = min(band.output.hi, inward_output.hi)
        if lo <= hi and all_guards(band.input, ops.make(lo, hi)):
            return Ternary.PRESENT
    restricted = _guarded_restriction_state(plan, x, y, ops, witness_x, witness_y)
    if restricted != Ternary.UNDECIDED:
        return restricted
    # Tupper 4.4.4: discard only inputs excluded by the equation. Every
    # remaining branch must contradict a guard on the full outer box.
    if plan.guards:
        domain = x if plan.input_axis == "x" else y
        cover = _guarded_preimage(plan, domain, output, ops)
        if cover is not None:
            for part in cover:
                narrowed = ops.intersect(domain, part)
                if ops.is_empty(narrowed):
                    continue
                if narrowed.lo == domain.lo and narrowed.hi == domain.hi:
                    return Ternary.UNDECIDED
                gx, gy = (
                    (narrowed, output) if plan.input_axis == "x" else (output, narrowed)
                )
                if not any(
                    _bool_is_false(_guard_truth(g, gx, gy, ops)) for g in plan.guards
                ):
                    return Ternary.UNDECIDED
            return Ternary.ABSENT
    return Ternary.UNDECIDED
