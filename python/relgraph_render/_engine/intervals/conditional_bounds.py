# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Exact-affine primitive charts valid only on an explicit exact-affine section cell.

Tupper 3.3.4--6, 3.3.16--21 and 3.4: conditional collections preserve their
conditions through coefficient algebra. These payloads are not whole-box values.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from fractions import Fraction

from .core import _bool_is_true
from .kernel import _CInterval
from .linear_bounds import _LinearBasis, _LinearBounds
from .linear_constraints import (
    _LinearConstraintBudget,
    _LinearConstraintCell,
    _LinearHalfplane,
    _constraint_cmp,
    _constraint_sub,
    _constraint_value,
)
from .polynomial_bounds import (
    _PolynomialAttempt,
    _PolynomialBounds,
    _polynomial_coefficient_range,
    _polynomial_fail,
    _polynomial_fraction,
    _polynomial_fraction_op,
    _polynomial_hermite,
    _polynomial_inverse_tan_derivatives,
    _polynomial_hyperbolic_derivatives,
    _polynomial_native,
    _polynomial_point,
    _polynomial_product_coefficients,
    _polynomial_project,
    _polynomial_trig_derivatives,
    _polynomial_value,
    _polynomial_value_derivative,
)


type _ExactAffine = tuple[Fraction, Fraction, Fraction]


_CONDITIONAL_LEGACY = frozenset({"sin", "cos", "sinh", "cosh", "tanh"})
_CONDITIONAL_INVERSE = frozenset(
    {"atan", "asin", "acos", "asinh", "acosh", "atanh", "tan"}
)
_CONDITIONAL_NAMES = _CONDITIONAL_LEGACY | _CONDITIONAL_INVERSE | {"exp", "ln", "sqrt"}


def _conditional_domain(
    name: str, extent: _CInterval, attempt: _PolynomialAttempt
) -> bool:
    """Chart applicability only; actual arithmetic failures remain sticky.

    The established total five-family path incurs no extra native work. Native
    inverse clipping and valid subcells cannot certify a whole original domain.
    """
    if name in _CONDITIONAL_LEGACY:
        return True
    if name not in _CONDITIONAL_NAMES:
        return False
    if not math.isfinite(extent.lo) or not math.isfinite(extent.hi):
        _polynomial_fail(attempt, "nonfinite")
    if extent.lo > extent.hi:
        return False
    if name in {"ln", "sqrt"}:
        return extent.lo > 0
    if name in {"asin", "acos", "atanh"}:
        return -1 < extent.lo <= extent.hi < 1
    if name == "acosh":
        return extent.lo > 1
    if name == "tan":
        attempt.charge()
        return _bool_is_true(attempt.ops.tan_defined(extent))
    return True


_ENDPOINT_NAMES = frozenset({"sqrt", "asin", "acos", "acosh"})
type _EndpointCapability = tuple[int, bool] | str | None


def _conditional_closed_domain(
    name: str, extent: _CInterval, attempt: _PolynomialAttempt
) -> bool:
    """Finite continuous domain; separate from every strict smooth predicate."""
    if name not in _ENDPOINT_NAMES:
        return False
    if not math.isfinite(extent.lo) or not math.isfinite(extent.hi):
        _polynomial_fail(attempt, "nonfinite")
    if extent.lo > extent.hi:
        return False
    if name == "sqrt":
        return extent.lo >= 0
    if name == "acosh":
        return extent.lo >= 1
    return -1 <= extent.lo <= extent.hi <= 1


def _conditional_endpoint_contact(
    name: str, extent: _CInterval, attempt: _PolynomialAttempt
) -> tuple[Fraction, _CInterval] | None:
    midpoint = _polynomial_fraction_op(
        _polynomial_fraction_op(
            Fraction(extent.lo), Fraction(extent.hi), "add", attempt
        ),
        Fraction(2),
        "div",
        attempt,
    )
    contact = _polynomial_fraction(midpoint, attempt)
    if (
        not extent.lo <= contact.lo <= contact.hi <= extent.hi
        or not _conditional_domain(name, contact, attempt)
    ):
        return None
    return midpoint, contact


def _conditional_endpoint_capability(
    name: str, extent: _CInterval, attempt: _PolynomialAttempt
) -> _EndpointCapability:
    """Mixed curvature may split; unavailable contact must never cause a retry."""
    if not _conditional_closed_domain(name, extent, attempt):
        return None
    if extent.lo == extent.hi:
        return 0, True
    if name in {"asin", "acos"} and extent.lo < 0 < extent.hi:
        return "split"
    if _conditional_endpoint_contact(name, extent, attempt) is None:
        return "contact"
    convex = (
        (extent.lo >= 0 if name == "asin" else extent.hi <= 0)
        if name in {"asin", "acos"}
        else False
    )
    return 1, convex


def _conditional_endpoint_value(
    name: str, extent: _CInterval, attempt: _PolynomialAttempt
) -> _CInterval:
    if not _conditional_closed_domain(name, extent, attempt):
        _polynomial_fail(attempt, "endpoint_domain")
    attempt.charge()
    value = (
        attempt.ops.sqrt(extent)
        if name == "sqrt"
        else attempt.ops.elementary(name, extent)
    )
    if (
        not math.isfinite(value.lo)
        or not math.isfinite(value.hi)
        or value.lo > value.hi
    ):
        _polynomial_fail(attempt, "nonfinite")
    return value


def _conditional_endpoint_first(
    name: str, contact: _CInterval, attempt: _PolynomialAttempt
) -> tuple[_CInterval, _CInterval]:
    """Finite first derivative only; no unused Hermite third derivative."""
    if not _conditional_domain(name, contact, attempt):
        _polynomial_fail(attempt, "endpoint_contact")
    value = _conditional_endpoint_value(name, contact, attempt)
    if name == "sqrt":
        denominator = _polynomial_native(
            "mul", _polynomial_point(2.0, attempt), value, attempt
        )
    else:
        attempt.charge()
        absolute = attempt.ops.abs(contact)
        square = _polynomial_native("mul", absolute, absolute, attempt)
        one = _polynomial_point(1.0, attempt)
        q = _polynomial_native(
            "sub",
            square if name == "acosh" else one,
            one if name == "acosh" else square,
            attempt,
        )
        if q.lo <= 0:
            _polynomial_fail(attempt, "endpoint_derivative")
        denominator = _polynomial_value("sqrt", q, attempt)
    if denominator.lo <= 0:
        _polynomial_fail(attempt, "endpoint_derivative")
    first = _polynomial_native(
        "div",
        _polynomial_point(-1.0 if name == "acos" else 1.0, attempt),
        denominator,
        attempt,
    )
    return value, first


@dataclass(frozen=True, eq=False)
class _ConditionalCell:
    attempt: _PolynomialAttempt
    basis: _LinearBasis
    assignments: tuple[tuple[int, int], ...]
    geometry: _LinearConstraintCell


@dataclass(frozen=True)
class _ConditionalBounds:
    cell: _ConditionalCell
    value: _LinearBounds | _PolynomialBounds

    @property
    def basis(self) -> _LinearBasis:
        return self.cell.basis


def _conditional_extrema(
    coefficients: _ExactAffine,
    geometry: _LinearConstraintCell,
    budget: _LinearConstraintBudget,
) -> tuple[Fraction, Fraction]:
    if not geometry.feasible or not geometry.vertices:
        budget.decline("empty_conditional_cell")
    plane = _LinearHalfplane(coefficients)
    values = [_constraint_value(plane, point, budget) for point in geometry.vertices]
    lo = hi = values[0]
    for value in values[1:]:
        if _constraint_cmp(value, lo, budget) < 0:
            lo = value
        if _constraint_cmp(value, hi, budget) > 0:
            hi = value
    return lo, hi


def _conditional_extent(
    coefficients: _ExactAffine,
    cell: _ConditionalCell,
    budget: _LinearConstraintBudget,
) -> _CInterval:
    lo, hi = _conditional_extrema(coefficients, cell.geometry, budget)
    lower = _polynomial_fraction(lo, cell.attempt)
    upper = _polynomial_fraction(hi, cell.attempt)
    cell.attempt.charge()
    return cell.attempt.ops.make(lower.lo, upper.hi)


def _conditional_linear_ordered(
    value: _LinearBounds,
    cell: _ConditionalCell,
    budget: _LinearConstraintBudget,
) -> bool:
    if (
        value.basis is not cell.basis
        or len(value.lower) != 3
        or len(value.upper) != 3
        or any(
            type(c) is not float or not math.isfinite(c)
            for c in (*value.lower, *value.upper)
        )
    ):
        return False
    difference = tuple(
        _constraint_sub(Fraction(b), Fraction(a), budget)
        for a, b in zip(value.lower, value.upper)
    )
    if len(difference) != 3:
        return False
    lo, _ = _conditional_extrema(
        (difference[0], difference[1], difference[2]), cell.geometry, budget
    )
    return lo >= 0


def _conditional_linear_range(
    value: _LinearBounds,
    cell: _ConditionalCell,
    budget: _LinearConstraintBudget,
) -> _CInterval:
    lower = _conditional_extent(
        (Fraction(value.lower[0]), Fraction(value.lower[1]), Fraction(value.lower[2])),
        cell,
        budget,
    )
    upper = _conditional_extent(
        (Fraction(value.upper[0]), Fraction(value.upper[1]), Fraction(value.upper[2])),
        cell,
        budget,
    )
    if lower.lo > upper.hi:
        _polynomial_fail(cell.attempt, "conditional_range")
    cell.attempt.charge()
    return cell.attempt.ops.make(lower.lo, upper.hi)


def _conditional_single_sign(value: _CInterval) -> bool | None:
    if value.lo >= 0:
        return True
    if value.hi <= 0:
        return False
    return None


def _conditional_old_chart(
    name: str, value: _PolynomialBounds, attempt: _PolynomialAttempt
) -> bool:
    """Probe exactly the old constructor's BOTH formal-plane extent.

    A finite mixed sign is unavailable, not a sticky failure. Arithmetic,
    nonfinite values and resource failures still use the shared owner.
    """
    lower = _polynomial_coefficient_range(
        tuple(_polynomial_point(c, attempt) for c in value.lower), attempt
    )
    upper = _polynomial_coefficient_range(
        tuple(_polynomial_point(c, attempt) for c in value.upper), attempt
    )
    a, b = min(lower.lo, upper.lo), max(lower.hi, upper.hi)
    if name not in _CONDITIONAL_LEGACY:
        attempt.charge()
        if not _conditional_domain(name, attempt.ops.make(a, b), attempt):
            return False
        if name in {"exp", "ln", "sqrt"}:
            return True
    if a == b:
        return True
    attempt.charge()
    extent = attempt.ops.make(a, b)
    derivative, third = (
        _polynomial_inverse_tan_derivatives(name, extent, attempt)
        if name in _CONDITIONAL_INVERSE
        else _polynomial_trig_derivatives(name, extent, attempt)
        if name in {"sin", "cos"}
        else _polynomial_hyperbolic_derivatives(name, extent, attempt)
    )
    return (
        _conditional_single_sign(derivative) is not None
        and _conditional_single_sign(third) is not None
    )


def _conditional_curvature(
    name: str, extent: _CInterval, attempt: _PolynomialAttempt
) -> _CInterval:
    if name in _CONDITIONAL_INVERSE - {"tan"}:
        attempt.charge()
        absolute = attempt.ops.abs(extent)
        square = _polynomial_native("mul", absolute, absolute, attempt)
        one = _polynomial_point(1.0, attempt)
        q = _polynomial_native(
            "sub" if name in {"asin", "acos", "atanh", "acosh"} else "add",
            square if name == "acosh" else one,
            one if name == "acosh" else square,
            attempt,
        )
        denominator = _polynomial_native(
            "mul",
            q,
            q if name in {"atan", "atanh"} else _polynomial_value("sqrt", q, attempt),
            attempt,
        )
        if denominator.lo <= 0:
            _polynomial_fail(attempt, "primitive_chart")
        factor = {
            "atan": -2,
            "atanh": 2,
            "asin": 1,
            "acos": -1,
            "asinh": -1,
            "acosh": -1,
        }[name]
        numerator = _polynomial_native(
            "mul", _polynomial_point(float(factor), attempt), extent, attempt
        )
        return _polynomial_native("div", numerator, denominator, attempt)
    value = _polynomial_value(name, extent, attempt)
    if name == "exp":
        return value
    if name in {"ln", "sqrt"}:
        denominator = _polynomial_native(
            "mul", extent, extent if name == "ln" else value, attempt
        )
        return _polynomial_native(
            "div",
            _polynomial_point(-1.0 if name == "ln" else -0.25, attempt),
            denominator,
            attempt,
        )
    if name == "tan":
        attempt.charge()
        absolute = attempt.ops.abs(value)
        derivative = _polynomial_native(
            "add",
            _polynomial_point(1.0, attempt),
            _polynomial_native("mul", absolute, absolute, attempt),
            attempt,
        )
        return _polynomial_native(
            "mul",
            _polynomial_native("mul", _polynomial_point(2.0, attempt), value, attempt),
            derivative,
            attempt,
        )
    if name in {"sin", "cos"}:
        return _polynomial_native(
            "mul", _polynomial_point(-1.0, attempt), value, attempt
        )
    if name in {"sinh", "cosh"}:
        return value
    if name != "tanh":
        _polynomial_fail(attempt, "primitive_chart")
    square = _polynomial_native("mul", value, value, attempt)
    derivative = _polynomial_native(
        "sub", _polynomial_point(1.0, attempt), square, attempt
    )
    return _polynomial_native(
        "mul",
        _polynomial_native("mul", _polynomial_point(-2.0, attempt), value, attempt),
        derivative,
        attempt,
    )


def _conditional_compose(
    phase: _ExactAffine,
    chart: tuple[_CInterval, _CInterval, _CInterval],
    origin: Fraction,
    width: Fraction,
    attempt: _PolynomialAttempt,
) -> tuple[_CInterval, ...]:
    """Compose the exact phase, never a selected rounded input plane."""
    constant = _polynomial_fraction_op(phase[0], origin, "sub", attempt)
    normalized = tuple(
        _polynomial_fraction(_polynomial_fraction_op(c, width, "div", attempt), attempt)
        for c in (constant, phase[1], phase[2])
    )
    zero = _polynomial_point(0.0, attempt)
    plane = normalized + (zero,) * 12
    square = _polynomial_product_coefficients(plane, plane, attempt)
    # An affine phase squared has degree two. No terms beyond these 15 exist.
    result = []
    for i in range(15):
        term = _polynomial_native("mul", chart[2], square[i], attempt)
        term = _polynomial_native(
            "add", term, _polynomial_native("mul", chart[1], plane[i], attempt), attempt
        )
        result.append(
            _polynomial_native("add", term, chart[0] if i == 0 else zero, attempt)
        )
    return tuple(result)


def _conditional_capability(
    name: str, extent: _CInterval, attempt: _PolynomialAttempt
) -> tuple[int, bool] | None:
    """Finite mixed signs decline this candidate without poisoning the owner."""
    if not _conditional_domain(name, extent, attempt):
        return None
    if extent.lo == extent.hi:
        return 0, True
    if name in {"exp", "ln", "sqrt"}:
        # Their strictly positive third derivative follows from the smooth domain.
        return 2, True
    _, third = (
        _polynomial_inverse_tan_derivatives(name, extent, attempt)
        if name in _CONDITIONAL_INVERSE
        else _polynomial_trig_derivatives(name, extent, attempt)
        if name in {"sin", "cos"}
        else _polynomial_hyperbolic_derivatives(name, extent, attempt)
    )
    positive = _conditional_single_sign(third)
    if positive is not None:
        return 2, positive
    convex = _conditional_single_sign(_conditional_curvature(name, extent, attempt))
    return None if convex is None else (1, convex)


def _conditional_chart(
    name: str,
    phase: _ExactAffine,
    cell: _ConditionalCell,
    budget: _LinearConstraintBudget,
) -> _ConditionalBounds | None:
    attempt = cell.attempt
    extent = _conditional_extent(phase, cell, budget)
    if not _conditional_domain(name, extent, attempt):
        return None
    a, b = extent.lo, extent.hi
    zero = _polynomial_point(0.0, attempt)
    if a == b:
        value = _polynomial_value(name, extent, attempt)
        coefficients = (value,) + (zero,) * 14
        return _ConditionalBounds(
            cell, _polynomial_project(coefficients, coefficients, attempt)
        )
    capability = _conditional_capability(name, extent, attempt)
    if capability is None:
        return None
    degree, positive = capability
    af, bf = Fraction(a), Fraction(b)
    width = _polynomial_fraction_op(bf, af, "sub", attempt)
    if degree == 2:
        lower = _conditional_compose(
            phase,
            _polynomial_hermite(name, a, b, not positive, attempt),
            af,
            width,
            attempt,
        )
        upper = _conditional_compose(
            phase,
            _polynomial_hermite(name, a, b, positive, attempt),
            af,
            width,
            attempt,
        )
        return _ConditionalBounds(cell, _polynomial_project(lower, upper, attempt))
    convex = positive
    # The exact midpoint is enclosed consistently in value, derivative and shift.
    midpoint = _polynomial_fraction_op(
        _polynomial_fraction_op(af, bf, "add", attempt), Fraction(2), "div", attempt
    )
    contact = _polynomial_fraction(midpoint, attempt)
    value, derivative = _polynomial_value_derivative(name, contact, attempt)
    tangent = _conditional_compose(
        phase, (value, derivative, zero), midpoint, Fraction(1), attempt
    )
    left = _polynomial_value(name, _polynomial_point(a, attempt), attempt)
    right = _polynomial_value(name, _polynomial_point(b, attempt), attempt)
    slope = _polynomial_native(
        "div",
        _polynomial_native("sub", right, left, attempt),
        _polynomial_fraction(width, attempt),
        attempt,
    )
    chord = _conditional_compose(phase, (left, slope, zero), af, Fraction(1), attempt)
    lower, upper = (tangent, chord) if convex else (chord, tangent)
    return _ConditionalBounds(cell, _polynomial_project(lower, upper, attempt))


def _conditional_endpoint_chart(
    name: str,
    phase: _ExactAffine,
    cell: _ConditionalCell,
    budget: _LinearConstraintBudget,
) -> _ConditionalBounds | None:
    attempt = cell.attempt
    extent = _conditional_extent(phase, cell, budget)
    capability = _conditional_endpoint_capability(name, extent, attempt)
    if not isinstance(capability, tuple):
        return None
    zero = _polynomial_point(0.0, attempt)
    degree, convex = capability
    if degree == 0:
        value = _conditional_endpoint_value(name, extent, attempt)
        coefficients = (value,) + (zero,) * 14
        return _ConditionalBounds(
            cell, _polynomial_project(coefficients, coefficients, attempt)
        )
    contact = _conditional_endpoint_contact(name, extent, attempt)
    if contact is None:
        return None
    midpoint, enclosed = contact
    value, first = _conditional_endpoint_first(name, enclosed, attempt)
    tangent = _conditional_compose(
        phase, (value, first, zero), midpoint, Fraction(1), attempt
    )
    a, b = Fraction(extent.lo), Fraction(extent.hi)
    width = _polynomial_fraction_op(b, a, "sub", attempt)
    left = _conditional_endpoint_value(
        name, _polynomial_point(extent.lo, attempt), attempt
    )
    right = _conditional_endpoint_value(
        name, _polynomial_point(extent.hi, attempt), attempt
    )
    slope = _polynomial_native(
        "div",
        _polynomial_native("sub", right, left, attempt),
        _polynomial_fraction(width, attempt),
        attempt,
    )
    chord = _conditional_compose(phase, (left, slope, zero), a, Fraction(1), attempt)
    lower, upper = (tangent, chord) if convex else (chord, tangent)
    return _ConditionalBounds(cell, _polynomial_project(lower, upper, attempt))


type _QuadraticDemand = tuple[str, Fraction, Fraction]


def _conditional_quadratic_values(
    demand: _QuadraticDemand, t: _CInterval, attempt: _PolynomialAttempt
) -> tuple[_CInterval, _CInterval, _CInterval, _CInterval]:
    """Original h, h', h'', h''' with the complete quadratic chain rule."""
    name, a, c = demand
    if name not in {"sin", "cos"} or a == 0:
        _polynomial_fail(attempt, "quadratic_identity")
    ai, ci = _polynomial_fraction(a, attempt), _polynomial_fraction(c, attempt)
    attempt.charge()
    absolute = attempt.ops.abs(t)
    square = _polynomial_native("mul", absolute, absolute, attempt)
    q = _polynomial_native(
        "add", _polynomial_native("mul", ai, square, attempt), ci, attempt
    )
    sine = _polynomial_value("sin", q, attempt)
    cosine = _polynomial_value("cos", q, attempt)
    minus = _polynomial_point(-1.0, attempt)
    value, first, second, third = (
        (
            sine,
            cosine,
            _polynomial_native("mul", minus, sine, attempt),
            _polynomial_native("mul", minus, cosine, attempt),
        )
        if name == "sin"
        else (
            cosine,
            _polynomial_native("mul", minus, sine, attempt),
            _polynomial_native("mul", minus, cosine, attempt),
            sine,
        )
    )
    q2 = _polynomial_native("mul", _polynomial_point(2.0, attempt), ai, attempt)
    q1 = _polynomial_native("mul", q2, t, attempt)
    attempt.charge()
    absolute = attempt.ops.abs(q1)
    q1square = _polynomial_native("mul", absolute, absolute, attempt)
    h1 = _polynomial_native("mul", first, q1, attempt)
    h2 = _polynomial_native(
        "add",
        _polynomial_native("mul", second, q1square, attempt),
        _polynomial_native("mul", first, q2, attempt),
        attempt,
    )
    h3 = _polynomial_native(
        "add",
        _polynomial_native(
            "mul", third, _polynomial_native("mul", q1square, q1, attempt), attempt
        ),
        _polynomial_native(
            "mul",
            _polynomial_point(3.0, attempt),
            _polynomial_native(
                "mul", second, _polynomial_native("mul", q1, q2, attempt), attempt
            ),
            attempt,
        ),
        attempt,
    )
    return value, h1, h2, h3


def _conditional_quadratic_capability(
    demand: _QuadraticDemand, extent: _CInterval, attempt: _PolynomialAttempt
) -> tuple[int, bool] | None:
    _, _, second, third = _conditional_quadratic_values(demand, extent, attempt)
    if extent.lo == extent.hi:
        return 0, True
    positive = _conditional_single_sign(third)
    if positive is not None:
        return 2, positive
    convex = _conditional_single_sign(second)
    return None if convex is None else (1, convex)


def _conditional_quadratic_hermite(
    demand: _QuadraticDemand,
    a: Fraction,
    b: Fraction,
    right: bool,
    attempt: _PolynomialAttempt,
) -> tuple[_CInterval, _CInterval, _CInterval]:
    """Normalized Radau interpolant; right identifies its endpoint, not its side."""
    width = _polynomial_fraction_op(b, a, "sub", attempt)
    contact = Fraction(1, 3) if right else Fraction(2, 3)
    physical = _polynomial_fraction_op(
        a, _polynomial_fraction_op(width, contact, "mul", attempt), "add", attempt
    )
    value, first, _, _ = _conditional_quadratic_values(
        demand, _polynomial_fraction(physical, attempt), attempt
    )
    derivative = _polynomial_native(
        "mul", _polynomial_fraction(width, attempt), first, attempt
    )
    endpoint = _conditional_quadratic_values(
        demand, _polynomial_fraction(b if right else a, attempt), attempt
    )[0]
    distance = (
        _polynomial_fraction_op(Fraction(1), contact, "sub", attempt)
        if right
        else contact
    )
    denominator = _polynomial_fraction(
        _polynomial_fraction_op(distance, distance, "mul", attempt), attempt
    )
    numerator = _polynomial_native("sub", endpoint, value, attempt)
    numerator = _polynomial_native(
        "sub" if right else "add",
        numerator,
        _polynomial_native(
            "mul", _polynomial_fraction(distance, attempt), derivative, attempt
        ),
        attempt,
    )
    q2 = _polynomial_native("div", numerator, denominator, attempt)
    ci = _polynomial_fraction(contact, attempt)
    q1 = _polynomial_native(
        "sub",
        derivative,
        _polynomial_native(
            "mul",
            _polynomial_native("mul", _polynomial_point(2.0, attempt), ci, attempt),
            q2,
            attempt,
        ),
        attempt,
    )
    q0 = endpoint
    if right:
        q0 = _polynomial_native(
            "add",
            _polynomial_native(
                "sub",
                value,
                _polynomial_native("mul", ci, derivative, attempt),
                attempt,
            ),
            _polynomial_native(
                "mul", _polynomial_native("mul", ci, ci, attempt), q2, attempt
            ),
            attempt,
        )
    return q0, q1, q2


def _conditional_quadratic_chart(
    demand: _QuadraticDemand,
    phase: _ExactAffine,
    cell: _ConditionalCell,
    budget: _LinearConstraintBudget,
) -> _ConditionalBounds | None:
    attempt = cell.attempt
    extent = _conditional_extent(phase, cell, budget)
    capability = _conditional_quadratic_capability(demand, extent, attempt)
    if capability is None:
        return None
    degree, positive = capability
    zero = _polynomial_point(0.0, attempt)
    if degree == 0:
        value = _conditional_quadratic_values(demand, extent, attempt)[0]
        coefficients = (value,) + (zero,) * 14
        return _ConditionalBounds(
            cell, _polynomial_project(coefficients, coefficients, attempt)
        )
    a, b = Fraction(extent.lo), Fraction(extent.hi)
    width = _polynomial_fraction_op(b, a, "sub", attempt)
    if degree == 2:
        lower = _conditional_compose(
            phase,
            _conditional_quadratic_hermite(demand, a, b, not positive, attempt),
            a,
            width,
            attempt,
        )
        upper = _conditional_compose(
            phase,
            _conditional_quadratic_hermite(demand, a, b, positive, attempt),
            a,
            width,
            attempt,
        )
    else:
        midpoint = _polynomial_fraction_op(
            _polynomial_fraction_op(a, b, "add", attempt), Fraction(2), "div", attempt
        )
        value, first, _, _ = _conditional_quadratic_values(
            demand, _polynomial_fraction(midpoint, attempt), attempt
        )
        tangent = _conditional_compose(
            phase, (value, first, zero), midpoint, Fraction(1), attempt
        )
        left = _conditional_quadratic_values(
            demand, _polynomial_fraction(a, attempt), attempt
        )[0]
        right = _conditional_quadratic_values(
            demand, _polynomial_fraction(b, attempt), attempt
        )[0]
        slope = _polynomial_native(
            "div",
            _polynomial_native("sub", right, left, attempt),
            _polynomial_fraction(width, attempt),
            attempt,
        )
        chord = _conditional_compose(
            phase, (left, slope, zero), a, Fraction(1), attempt
        )
        lower, upper = (tangent, chord) if positive else (chord, tangent)
    return _ConditionalBounds(cell, _polynomial_project(lower, upper, attempt))
