# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Private whole-box affine envelopes on a shared two-coordinate basis.

Tupper 3.3.10/3.3.13/3.3.30: use both input planes and outward
coefficient intervals, rather than the printed nearest-contact L16 recipe.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

from .core import (
    _IntervalOps,
    _bool_is_true,
    _fraction_interval,
    _fraction_lower_float,
    _fraction_upper_float,
)
from .kernel import _CInterval


@dataclass(frozen=True, eq=False)
class _LinearBasis:
    x: tuple[float, float]
    y: tuple[float, float]


@dataclass(frozen=True)
class _LinearBounds:
    basis: _LinearBasis
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]


def _finite_interval(value: _CInterval) -> bool:
    return value.lo <= value.hi and math.isfinite(value.lo) and math.isfinite(value.hi)


def _linear_basis(x: _CInterval, y: _CInterval) -> _LinearBasis | None:
    if not _finite_interval(x) or not _finite_interval(y):
        return None
    return _LinearBasis((x.lo, x.hi), (y.lo, y.hi))


def _linear_project(
    basis: _LinearBasis,
    lower: tuple[_CInterval, _CInterval, _CInterval],
    upper: tuple[_CInterval, _CInterval, _CInterval],
) -> _LinearBounds | None:
    if not all(_finite_interval(value) for value in (*lower, *upper)):
        return None
    # 1, alpha and beta are nonnegative throughout the original box.
    return _LinearBounds(
        basis,
        (lower[0].lo, lower[1].lo, lower[2].lo),
        (upper[0].hi, upper[1].hi, upper[2].hi),
    )


def _linear_constant(
    basis: _LinearBasis, value: Fraction, ops: _IntervalOps
) -> _LinearBounds | None:
    interval = _fraction_interval(value, ops)
    zero = ops.point(0.0)
    return _linear_project(basis, (interval, zero, zero), (interval, zero, zero))


def _linear_coordinate(
    basis: _LinearBasis, axis: str, ops: _IntervalOps
) -> _LinearBounds | None:
    lo, hi = basis.x if axis == "x" else basis.y
    width = ops.sub(ops.point(hi), ops.point(lo))
    zero = ops.point(0.0)
    coefficients = (
        (ops.point(lo), width, zero) if axis == "x" else (ops.point(lo), zero, width)
    )
    return _linear_project(basis, coefficients, coefficients)


def _linear_add(
    left: _LinearBounds, right: _LinearBounds, ops: _IntervalOps
) -> _LinearBounds | None:
    if left.basis is not right.basis:
        return None
    lower = tuple(
        ops.add(ops.point(a), ops.point(b)) for a, b in zip(left.lower, right.lower)
    )
    upper = tuple(
        ops.add(ops.point(a), ops.point(b)) for a, b in zip(left.upper, right.upper)
    )
    return _linear_project(
        left.basis, (lower[0], lower[1], lower[2]), (upper[0], upper[1], upper[2])
    )


def _linear_sub(
    left: _LinearBounds, right: _LinearBounds, ops: _IntervalOps
) -> _LinearBounds | None:
    if left.basis is not right.basis:
        return None
    lower = tuple(
        ops.sub(ops.point(a), ops.point(b)) for a, b in zip(left.lower, right.upper)
    )
    upper = tuple(
        ops.sub(ops.point(a), ops.point(b)) for a, b in zip(left.upper, right.lower)
    )
    return _linear_project(
        left.basis, (lower[0], lower[1], lower[2]), (upper[0], upper[1], upper[2])
    )


def _linear_scale(
    value: _LinearBounds, scalar: Fraction, ops: _IntervalOps
) -> _LinearBounds | None:
    factor = _fraction_interval(scalar, ops)
    lower_source, upper_source = (
        (value.lower, value.upper) if scalar >= 0 else (value.upper, value.lower)
    )
    lower = tuple(
        ops.mul(factor, ops.point(coefficient)) for coefficient in lower_source
    )
    upper = tuple(
        ops.mul(factor, ops.point(coefficient)) for coefficient in upper_source
    )
    return _linear_project(
        value.basis, (lower[0], lower[1], lower[2]), (upper[0], upper[1], upper[2])
    )


def _linear_range(value: _LinearBounds, ops: _IntervalOps) -> _CInterval | None:
    lower = ops.add(
        ops.add(ops.point(value.lower[0]), ops.point(min(0.0, value.lower[1]))),
        ops.point(min(0.0, value.lower[2])),
    )
    upper = ops.add(
        ops.add(ops.point(value.upper[0]), ops.point(max(0.0, value.upper[1]))),
        ops.point(max(0.0, value.upper[2])),
    )
    result = ops.make(lower.lo, upper.hi)
    return result if _finite_interval(result) else None


# Tupper 3.3.1-3.3.6 and 3.3.10-3.3.13: primitive charts select
# whole-square tangent/chord sides. Integral selection is not pointwise dominance.
_LINEAR_RATIONAL_BITS = 4096


def _linear_rational_op(
    left: Fraction, right: Fraction, operation: str
) -> Fraction | None:
    an, ad = left.numerator.bit_length(), left.denominator.bit_length()
    bn, bd = right.numerator.bit_length(), right.denominator.bit_length()
    if operation == "add":
        estimate = max(max(an + bd, bn + ad) + 1, ad + bd)
    elif operation == "mul":
        estimate = max(an + bn, ad + bd)
    elif operation == "div" and right != 0:
        estimate = max(an + bd, ad + bn)
    else:
        return None
    if estimate > _LINEAR_RATIONAL_BITS:
        return None
    if operation == "add":
        return left + right
    if operation == "mul":
        return left * right
    return left / right


def _linear_weight_moments(
    p: Fraction, q: Fraction
) -> tuple[Fraction, Fraction] | None:
    if any(
        not isinstance(v, Fraction)
        or v < 0
        or max(v.numerator.bit_length(), v.denominator.bit_length()) > 64
        for v in (p, q)
    ):
        return None
    # All operands here have <=64 bits, hence these fixed operations remain
    # far below the guarded 4096-bit moment/score bound.
    z = 1 + (p + q) / 2
    return (Fraction(1, 2) + p / 3 + q / 4) / z, (Fraction(1, 2) + p / 4 + q / 3) / z


def _linear_score(
    plane: tuple[float, float, float], moments: tuple[Fraction, Fraction]
) -> Fraction | None:
    if not all(math.isfinite(v) for v in plane):
        return None
    score = Fraction(plane[0])
    for coefficient, moment in zip(plane[1:], moments):
        term = _linear_rational_op(Fraction(coefficient), moment, "mul")
        if term is None:
            return None
        total = _linear_rational_op(score, term, "add")
        if total is None:
            return None
        score = total
    return score


def _linear_select(
    planes: tuple[tuple[float, float, float], ...],
    moments: tuple[Fraction, Fraction],
    side: str,
) -> int | None:
    if not planes or len(planes) > 3 or side not in {"lower", "upper"}:
        return None
    scores = tuple(_linear_score(plane, moments) for plane in planes)
    if any(score is None for score in scores):
        return None
    selected = 0
    for index in range(1, len(scores)):
        current, best = scores[index], scores[selected]
        if current is None or best is None:
            return None
        if current > best if side == "lower" else current < best:
            selected = index
    return selected


def _linear_ordered(value: _LinearBounds) -> bool:
    if not all(math.isfinite(c) for c in (*value.lower, *value.upper)):
        return False
    for alpha, beta in ((0, 0), (1, 0), (0, 1), (1, 1)):
        moments = (Fraction(alpha), Fraction(beta))
        lower = _linear_score(value.lower, moments)
        upper = _linear_score(value.upper, moments)
        if lower is None or upper is None or lower > upper:
            return False
    return True


@dataclass(frozen=True)
class _LinearOrderReceipt:
    value: _LinearBounds
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    rational_bits: int


def _linear_ordered_in_attempt(
    value: _LinearBounds, receipts: dict[int, _LinearOrderReceipt]
) -> bool:
    receipt = receipts.get(id(value))
    if (
        receipt is not None
        and type(value) is _LinearBounds
        and receipt.value is value
        and value.lower is receipt.lower
        and value.upper is receipt.upper
        and receipt.rational_bits == _LINEAR_RATIONAL_BITS
    ):
        # Exact tuples of built-in floats are immutable: identity authenticates
        # all coefficient bits, including signed zeros, without rational work.
        return True
    lower, upper, rational_bits = value.lower, value.upper, _LINEAR_RATIONAL_BITS
    eligible = (
        type(value) is _LinearBounds
        and type(lower) is tuple
        and type(upper) is tuple
        and len(lower) == len(upper) == 3
        and all(type(c) is float and math.isfinite(c) for c in (*lower, *upper))
    )
    ordered = _linear_ordered(value)
    if (
        ordered
        and eligible
        and (receipt is not None or len(receipts) < 128)
        and value.lower is lower
        and value.upper is upper
        and rational_bits == _LINEAR_RATIONAL_BITS
    ):
        receipts[id(value)] = _LinearOrderReceipt(value, lower, upper, rational_bits)
    return ordered


_LINEAR_INVERSE_TAN = {"atan", "asin", "acos", "asinh", "acosh", "atanh", "tan"}


def _linear_inverse_tan_domain(
    name: str, extent: _CInterval, ops: _IntervalOps
) -> bool:
    # Native inverse functions clip their inputs; clipping is NOT a chart proof.
    if not _finite_interval(extent):
        return False
    if name in {"asin", "acos", "atanh"} and not -1 < extent.lo <= extent.hi < 1:
        return False
    if name == "acosh" and extent.lo <= 1:
        return False
    if name == "tan":
        ops.cooperate()
        return _bool_is_true(ops.tan_defined(extent))
    return True


def _linear_inverse_tan_derivatives(
    name: str, extent: _CInterval, ops: _IntervalOps
) -> tuple[_CInterval, _CInterval] | None:
    # Full primitive first/second derivatives; no guard clipping or pole guess.
    if not _linear_inverse_tan_domain(name, extent, ops):
        return None

    def step(operation: Callable[..., _CInterval], *args: object) -> _CInterval:
        ops.cooperate()
        return operation(*args)

    one = step(ops.point, 1)
    if name == "tan":
        h = step(ops.elementary, "tan", extent)
        if not _finite_interval(h):
            return None
        absolute = step(ops.abs, h)
        square = step(ops.mul, absolute, absolute)
        derivative = step(ops.add, one, square)
        curvature = step(ops.mul, step(ops.mul, step(ops.point, 2), h), derivative)
    else:
        absolute = step(ops.abs, extent)
        square = step(ops.mul, absolute, absolute)
        if name in {"asin", "acos", "atanh"}:
            q = step(ops.sub, one, square)
        elif name == "acosh":
            q = step(ops.sub, square, one)
        else:
            q = step(ops.add, one, square)
        if not _finite_interval(q) or q.lo <= 0:
            return None
        if name in {"atan", "atanh"}:
            derivative = step(ops.div, one, q)
            denominator = step(ops.mul, q, q)
            factor = -2 if name == "atan" else 2
        else:
            root = step(ops.sqrt, q)
            if not _finite_interval(root) or root.lo <= 0:
                return None
            derivative = step(ops.div, one, root)
            denominator = step(ops.mul, q, root)
            factor = 1 if name == "asin" else -1
            if name == "acos":
                derivative = step(ops.mul, step(ops.point, -1), derivative)
        if not _finite_interval(denominator) or denominator.lo <= 0:
            return None
        numerator = step(ops.mul, step(ops.point, factor), extent)
        curvature = step(ops.div, numerator, denominator)
    if not _finite_interval(derivative) or not _finite_interval(curvature):
        return None
    return derivative, curvature


def _linear_value(name: str, t: float, ops: _IntervalOps) -> _CInterval:
    if name in _LINEAR_INVERSE_TAN:
        ops.cooperate()
        point = ops.point(t)
        if not _linear_inverse_tan_domain(name, point, ops):
            ops.cooperate()
            return ops.empty()
        ops.cooperate()
        return ops.elementary(name, point)
    if name in {"sinh", "cosh", "tanh"}:
        ops.cooperate()
        point = ops.point(t)
        ops.cooperate()
        return ops.elementary(name, point)
    if name == "reciprocal":
        return ops.div(ops.point(1), ops.point(t))
    return (
        ops.sqrt(ops.point(t)) if name == "sqrt" else ops.elementary(name, ops.point(t))
    )


def _linear_value_derivative(
    name: str, t: float, ops: _IntervalOps
) -> tuple[_CInterval, _CInterval] | None:
    if not math.isfinite(t) or (name in {"ln", "sqrt"} and t <= 0):
        return None
    if name == "reciprocal" and t == 0:
        return None
    value = _linear_value(name, t, ops)
    if not _finite_interval(value):
        return None
    if name == "exp":
        derivative = value
    elif name == "ln":
        derivative = ops.div(ops.point(1), ops.point(t))
    elif name == "sin":
        derivative = ops.elementary("cos", ops.point(t))
    elif name == "cos":
        derivative = ops.mul(ops.point(-1), ops.elementary("sin", ops.point(t)))
    elif name in _LINEAR_INVERSE_TAN:
        ops.cooperate()
        derivatives = _linear_inverse_tan_derivatives(name, ops.point(t), ops)
        if derivatives is None:
            return None
        derivative = derivatives[0]
    elif name in {"sinh", "cosh", "tanh"}:
        ops.cooperate()
        derivatives = _linear_hyperbolic_derivatives(name, ops.point(t), ops)
        if derivatives is None:
            return None
        derivative = derivatives[0]
    elif name == "reciprocal":
        derivative = ops.mul(ops.point(-1), ops.mul(value, value))
    else:
        denominator = ops.mul(ops.point(2), value)
        if not _finite_interval(denominator) or denominator.lo <= 0:
            return None
        derivative = ops.div(ops.point(1), denominator)
    return (value, derivative) if _finite_interval(derivative) else None


def _linear_tangent_coefficients(
    plane: tuple[float, float, float], name: str, t: float, ops: _IntervalOps
) -> tuple[_CInterval, _CInterval, _CInterval] | None:
    evaluated = _linear_value_derivative(name, t, ops)
    if evaluated is None:
        return None
    value, derivative = evaluated
    coefficients = (
        ops.add(value, ops.mul(derivative, ops.sub(ops.point(plane[0]), ops.point(t)))),
        ops.mul(derivative, ops.point(plane[1])),
        ops.mul(derivative, ops.point(plane[2])),
    )
    return coefficients if all(_finite_interval(c) for c in coefficients) else None


def _linear_chord_coefficients(
    plane: tuple[float, float, float], name: str, extent: _CInterval, ops: _IntervalOps
) -> tuple[_CInterval, _CInterval, _CInterval] | None:
    a, b = extent.lo, extent.hi
    fa = _linear_value(name, a, ops)
    if not _finite_interval(fa):
        return None
    if a == b:
        zero = ops.point(0)
        return fa, zero, zero
    fb = _linear_value(name, b, ops)
    denominator = ops.sub(ops.point(b), ops.point(a))
    if (
        not _finite_interval(fb)
        or not _finite_interval(denominator)
        or denominator.lo <= 0
    ):
        return None
    slope = ops.div(ops.sub(fb, fa), denominator)
    coefficients = (
        ops.add(fa, ops.mul(slope, ops.sub(ops.point(plane[0]), ops.point(a)))),
        ops.mul(slope, ops.point(plane[1])),
        ops.mul(slope, ops.point(plane[2])),
    )
    return coefficients if all(_finite_interval(c) for c in coefficients) else None


def _linear_contact_candidates(
    plane: tuple[float, float, float],
    moments: tuple[Fraction, Fraction],
    extent: _CInterval,
) -> tuple[float, ...]:
    mean = _linear_score(plane, moments)
    if mean is None:
        return ()
    contacts = (
        _fraction_lower_float(mean),
        _fraction_upper_float(mean),
        extent.lo / 2 + extent.hi / 2,
    )
    result: list[float] = []
    for contact in contacts:
        if math.isfinite(contact) and contact not in result:
            result.append(contact)
    return tuple(result)


def _linear_trig_derivatives(
    name: str, extent: _CInterval, ops: _IntervalOps
) -> tuple[_CInterval, _CInterval] | None:
    # Whole primitive chart, including BOTH input planes. No phase enumeration.
    sine = ops.elementary("sin", extent)
    cosine = ops.elementary("cos", extent)
    if not _finite_interval(sine) or not _finite_interval(cosine):
        return None
    if name == "sin":
        derivative = cosine
        curvature = ops.mul(ops.point(-1), sine)
    else:
        derivative = ops.mul(ops.point(-1), sine)
        curvature = ops.mul(ops.point(-1), cosine)
    if not _finite_interval(derivative) or not _finite_interval(curvature):
        return None
    return derivative, curvature


def _linear_hyperbolic_derivatives(
    name: str, extent: _CInterval, ops: _IntervalOps
) -> tuple[_CInterval, _CInterval] | None:
    # Primitive first/second derivatives on BOTH full original-square planes.
    # Every added native call, including constants and cached calls, cooperates.
    def step(operation: Callable[..., _CInterval], *args: object) -> _CInterval:
        ops.cooperate()
        return operation(*args)

    if name == "sinh":
        derivative = step(ops.elementary, "cosh", extent)
        curvature = step(ops.elementary, "sinh", extent)
    elif name == "cosh":
        derivative = step(ops.elementary, "sinh", extent)
        curvature = step(ops.elementary, "cosh", extent)
    else:
        assert name == "tanh"
        h = step(ops.elementary, "tanh", extent)
        square = step(ops.mul, h, h)
        derivative = step(ops.sub, step(ops.point, 1), square)
        curvature = step(ops.mul, step(ops.mul, step(ops.point, -2), h), derivative)
    if not _finite_interval(derivative) or not _finite_interval(curvature):
        return None
    return derivative, curvature


def _linear_unary(
    value: _LinearBounds,
    name: str,
    ops: _IntervalOps,
    *,
    p: Fraction = Fraction(0),
    q: Fraction = Fraction(0),
) -> _LinearBounds | None:
    if name not in (
        {
            "exp",
            "ln",
            "sqrt",
            "sin",
            "cos",
            "sinh",
            "cosh",
            "tanh",
        }
        | _LINEAR_INVERSE_TAN
    ) or not _linear_ordered(value):
        return None
    if name in {"sinh", "cosh", "tanh"} | _LINEAR_INVERSE_TAN:
        ops.cooperate()
    moments = _linear_weight_moments(p, q)
    if moments is None:
        return None
    lower_range = _linear_range(
        _LinearBounds(value.basis, value.lower, value.lower), ops
    )
    upper_range = _linear_range(
        _LinearBounds(value.basis, value.upper, value.upper), ops
    )
    if lower_range is None or upper_range is None:
        return None
    if name == "ln" and min(lower_range.lo, upper_range.lo) <= 0:
        return None
    if name == "sqrt" and min(lower_range.lo, upper_range.lo) < 0:
        return None
    if name == "sqrt" and value.upper == (0.0, 0.0, 0.0):
        zero = ops.point(0)
        return _linear_project(value.basis, (zero, zero, zero), (zero, zero, zero))
    convex = name == "exp"
    lower_plane, upper_plane = value.lower, value.upper
    primitive_lower_range, primitive_upper_range = lower_range, upper_range
    chart_extent: _CInterval | None = None
    if name in {"sin", "cos", "sinh", "cosh", "tanh"} | _LINEAR_INVERSE_TAN:
        if name in {"sinh", "cosh", "tanh"} | _LINEAR_INVERSE_TAN:
            ops.cooperate()
        chart_extent = ops.make(
            min(lower_range.lo, upper_range.lo), max(lower_range.hi, upper_range.hi)
        )
        if name in _LINEAR_INVERSE_TAN and not _linear_inverse_tan_domain(
            name, chart_extent, ops
        ):
            return None
        if not _finite_interval(chart_extent):
            return None
        if chart_extent.lo == chart_extent.hi:
            endpoint = _linear_value(name, chart_extent.lo, ops)
            if not _finite_interval(endpoint):
                return None
            zero = ops.point(0)
            return _linear_project(
                value.basis, (endpoint, zero, zero), (endpoint, zero, zero)
            )
        derivatives = (
            _linear_inverse_tan_derivatives(name, chart_extent, ops)
            if name in _LINEAR_INVERSE_TAN
            else _linear_hyperbolic_derivatives(name, chart_extent, ops)
            if name in {"sinh", "cosh", "tanh"}
            else _linear_trig_derivatives(name, chart_extent, ops)
        )
        if derivatives is None:
            return None
        derivative, curvature = derivatives
        if derivative.lo >= 0:
            increasing = True
        elif derivative.hi <= 0:
            increasing = False
        else:
            return None
        if curvature.lo >= 0:
            convex = True
        elif curvature.hi <= 0:
            convex = False
        else:
            return None
        # Tupper 3.3.6: decreasing primitives exchange input bounds.
        if not increasing:
            lower_plane, upper_plane = upper_plane, lower_plane
            primitive_lower_range, primitive_upper_range = upper_range, lower_range
    side = "lower" if convex else "upper"
    tangent_plane = lower_plane if convex else upper_plane
    tangent_range = primitive_lower_range if convex else primitive_upper_range
    chord_plane = upper_plane if convex else lower_plane
    chord_range = primitive_upper_range if convex else primitive_lower_range
    if name in {"sinh", "cosh", "tanh"} | _LINEAR_INVERSE_TAN:
        ops.cooperate()
    chord = _linear_chord_coefficients(chord_plane, name, chord_range, ops)
    if chord is None:
        return None
    candidates: list[tuple[_CInterval, _CInterval, _CInterval]] = []
    planes: list[tuple[float, float, float]] = []
    for t in _linear_contact_candidates(tangent_plane, moments, tangent_range):
        if chart_extent is not None and not chart_extent.lo <= t <= chart_extent.hi:
            continue
        if name in {"sinh", "cosh", "tanh"} | _LINEAR_INVERSE_TAN:
            ops.cooperate()
        coefficients = _linear_tangent_coefficients(tangent_plane, name, t, ops)
        if coefficients is not None:
            candidates.append(coefficients)
            planes.append(
                (coefficients[0].lo, coefficients[1].lo, coefficients[2].lo)
                if convex
                else (coefficients[0].hi, coefficients[1].hi, coefficients[2].hi)
            )
    selected = _linear_select(tuple(planes), moments, side)
    if selected is None:
        return None
    tangent = candidates[selected]
    return _linear_project(
        value.basis, tangent if convex else chord, chord if convex else tangent
    )


def _linear_exp(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "exp", ops)


def _linear_ln(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "ln", ops)


def _linear_sqrt(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "sqrt", ops)


def _linear_sin(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "sin", ops)


def _linear_cos(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "cos", ops)


def _linear_sinh(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "sinh", ops)


def _linear_cosh(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "cosh", ops)


def _linear_tanh(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "tanh", ops)


def _linear_atan(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "atan", ops)


def _linear_asin(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "asin", ops)


def _linear_acos(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "acos", ops)


def _linear_asinh(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "asinh", ops)


def _linear_acosh(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "acosh", ops)


def _linear_atanh(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "atanh", ops)


def _linear_tan(value: _LinearBounds, ops: _IntervalOps) -> _LinearBounds | None:
    return _linear_unary(value, "tan", ops)


# Tupper 3.3.22-3.3.28, with corrected full two-coordinate expansion.
# The transient quadratic is demoted on the entire real square, not samples.
def _linear_product_coefficients(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
    ops: _IntervalOps,
) -> (
    tuple[_CInterval, _CInterval, _CInterval, _CInterval, _CInterval, _CInterval] | None
):
    a0, a1, a2 = (ops.point(v) for v in left)
    b0, b1, b2 = (ops.point(v) for v in right)
    result = (
        ops.mul(a0, b0),
        ops.add(ops.mul(a0, b1), ops.mul(a1, b0)),
        ops.add(ops.mul(a0, b2), ops.mul(a2, b0)),
        ops.mul(a1, b1),
        ops.add(ops.mul(a1, b2), ops.mul(a2, b1)),
        ops.mul(a2, b2),
    )
    return result if all(_finite_interval(c) for c in result) else None


def _linear_quadratic_candidates(
    coefficients: tuple[float, float, float, float, float, float],
    side: str,
    ops: _IntervalOps,
) -> (
    tuple[
        tuple[_CInterval, _CInterval, _CInterval],
        tuple[_CInterval, _CInterval, _CInterval],
    ]
    | None
):
    if side not in {"lower", "upper"} or not all(
        math.isfinite(c) for c in coefficients
    ):
        return None
    c0, ca, cb, caa, cab, cbb = coefficients
    constant, alpha, beta = ops.point(c0), ops.point(ca), ops.point(cb)
    # t-1/4 <= t*t <= t on [0,1]; negative coefficients reverse sides.
    for coefficient, axis in ((caa, "alpha"), (cbb, "beta")):
        if (coefficient >= 0) == (side == "lower"):
            constant = ops.add(
                constant, ops.mul(ops.point(coefficient), ops.point(-0.25))
            )
        if axis == "alpha":
            alpha = ops.add(alpha, ops.point(coefficient))
        else:
            beta = ops.add(beta, ops.point(coefficient))
    # Both alternatives bound alpha*beta everywhere on the square. Selection
    # may compare their integrals, but never merges them pointwise into one plane.
    forms = (
        ((0.0, 0.0, 0.0), (-1.0, 1.0, 1.0))
        if (cab >= 0) == (side == "lower")
        else ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    )
    factor = ops.point(cab)
    first = (
        ops.add(constant, ops.mul(factor, ops.point(forms[0][0]))),
        ops.add(alpha, ops.mul(factor, ops.point(forms[0][1]))),
        ops.add(beta, ops.mul(factor, ops.point(forms[0][2]))),
    )
    second = (
        ops.add(constant, ops.mul(factor, ops.point(forms[1][0]))),
        ops.add(alpha, ops.mul(factor, ops.point(forms[1][1]))),
        ops.add(beta, ops.mul(factor, ops.point(forms[1][2]))),
    )
    return (
        (first, second) if all(_finite_interval(c) for c in (*first, *second)) else None
    )


def _linear_demote_quadratic(
    coefficients: tuple[float, float, float, float, float, float],
    side: str,
    moments: tuple[Fraction, Fraction],
    ops: _IntervalOps,
) -> tuple[float, float, float] | None:
    candidates = _linear_quadratic_candidates(coefficients, side, ops)
    if candidates is None:
        return None
    planes = tuple(
        (c[0].lo, c[1].lo, c[2].lo) if side == "lower" else (c[0].hi, c[1].hi, c[2].hi)
        for c in candidates
    )
    selected = _linear_select(planes, moments, side)
    return None if selected is None else planes[selected]


def _linear_product(
    left: _LinearBounds,
    right: _LinearBounds,
    ops: _IntervalOps,
    *,
    p: Fraction = Fraction(0),
    q: Fraction = Fraction(0),
) -> _LinearBounds | None:
    if (
        left.basis is not right.basis
        or not _linear_ordered(left)
        or not _linear_ordered(right)
    ):
        return None
    moments = _linear_weight_moments(p, q)
    if moments is None:
        return None
    # Only successful complete corners live in this invocation. Keep all four
    # ordered alternatives, including distinct signed-zero endpoint triples.
    corners: dict[
        tuple[tuple[str, ...], tuple[str, ...]],
        tuple[tuple[float, float, float], tuple[float, float, float]],
    ] = {}
    lowers: list[tuple[float, float, float]] = []
    uppers: list[tuple[float, float, float]] = []
    for a, b in (
        (left.lower, right.lower),
        (left.lower, right.upper),
        (left.upper, right.lower),
        (left.upper, right.upper),
    ):
        # Custom numeric conversions retain the original uncached behavior.
        key = (
            (tuple(float(c).hex() for c in a), tuple(float(c).hex() for c in b))
            if all(type(c) in (float, int) for c in (*a, *b))
            else None
        )
        cached = None if key is None else corners.get(key)
        if cached is None:
            coefficients = _linear_product_coefficients(a, b, ops)
            if coefficients is None:
                return None
            lo = tuple(c.lo for c in coefficients)
            hi = tuple(c.hi for c in coefficients)
            lower = _linear_demote_quadratic(
                (lo[0], lo[1], lo[2], lo[3], lo[4], lo[5]), "lower", moments, ops
            )
            upper = _linear_demote_quadratic(
                (hi[0], hi[1], hi[2], hi[3], hi[4], hi[5]), "upper", moments, ops
            )
            if lower is None or upper is None:
                return None
            if key is not None:
                corners[key] = (lower, upper)
        else:
            lower, upper = cached
        lowers.append(lower)
        uppers.append(upper)
    # Cover ALL FOUR endpoint products. Selecting an endpoint by integral
    # would lose valid mixed-sign values. Nonnegative basis permits this cover.
    lower = (
        min(v[0] for v in lowers),
        min(v[1] for v in lowers),
        min(v[2] for v in lowers),
    )
    upper = (
        max(v[0] for v in uppers),
        max(v[1] for v in uppers),
        max(v[2] for v in uppers),
    )
    return _linear_project(
        left.basis,
        (ops.point(lower[0]), ops.point(lower[1]), ops.point(lower[2])),
        (ops.point(upper[0]), ops.point(upper[1]), ops.point(upper[2])),
    )


def _linear_reciprocal(
    value: _LinearBounds,
    ops: _IntervalOps,
    *,
    p: Fraction = Fraction(0),
    q: Fraction = Fraction(0),
) -> _LinearBounds | None:
    if not _linear_ordered(value):
        return None
    moments = _linear_weight_moments(p, q)
    extent = _linear_range(value, ops)
    if moments is None or extent is None or extent.lo <= 0 <= extent.hi:
        return None
    positive = extent.lo > 0
    lower_range = _linear_range(
        _LinearBounds(value.basis, value.lower, value.lower), ops
    )
    upper_range = _linear_range(
        _LinearBounds(value.basis, value.upper, value.upper), ops
    )
    if lower_range is None or upper_range is None:
        return None
    # Reciprocal DECREASES: positive convex lower tangent uses U;
    # negative concave upper tangent uses L. Original zero holes are untouched.
    tangent_plane = value.upper if positive else value.lower
    tangent_range = upper_range if positive else lower_range
    chord_plane = value.lower if positive else value.upper
    chord_range = lower_range if positive else upper_range
    chord = _linear_chord_coefficients(chord_plane, "reciprocal", chord_range, ops)
    if chord is None:
        return None
    candidates: list[tuple[_CInterval, _CInterval, _CInterval]] = []
    planes: list[tuple[float, float, float]] = []
    for t in _linear_contact_candidates(tangent_plane, moments, tangent_range):
        if (positive and t <= 0) or (not positive and t >= 0):
            continue
        coefficients = _linear_tangent_coefficients(tangent_plane, "reciprocal", t, ops)
        if coefficients is not None:
            candidates.append(coefficients)
            planes.append(
                (coefficients[0].lo, coefficients[1].lo, coefficients[2].lo)
                if positive
                else (coefficients[0].hi, coefficients[1].hi, coefficients[2].hi)
            )
    selected = _linear_select(tuple(planes), moments, "lower" if positive else "upper")
    if selected is None:
        return None
    tangent = candidates[selected]
    return _linear_project(
        value.basis, tangent if positive else chord, chord if positive else tangent
    )


def _linear_quotient(
    left: _LinearBounds,
    right: _LinearBounds,
    ops: _IntervalOps,
    *,
    p: Fraction = Fraction(0),
    q: Fraction = Fraction(0),
) -> _LinearBounds | None:
    if (
        left.basis is not right.basis
        or not _linear_ordered(left)
        or not _linear_ordered(right)
    ):
        return None
    reciprocal = _linear_reciprocal(right, ops, p=p, q=q)
    return (
        None if reciprocal is None else _linear_product(left, reciprocal, ops, p=p, q=q)
    )
