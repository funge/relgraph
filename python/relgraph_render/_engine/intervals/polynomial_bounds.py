# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded paired polynomial enclosures on one original two-coordinate box.

Tupper 3.4.1--3.4.5: quadratic Hermite primitive charts, composition and
certified degree reduction. The interpolation remainder uses derivative three.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

from .core import (
    _bool_is_true,
    _fraction_interval,
    _fraction_lower_float,
    _fraction_upper_float,
    _IntervalOps,
)
from .kernel import _CInterval
from .linear_bounds import (
    _finite_interval,
    _linear_project,
    _LinearBasis,
    _LinearBounds,
)

_POLYNOMIAL_TERMS = tuple((i, d - i) for d in range(5) for i in range(d, -1, -1))
_POLYNOMIAL_RAW_TERMS = tuple((i, d - i) for d in range(9) for i in range(d, -1, -1))
_POLYNOMIAL_BINOMIALS = tuple(
    tuple(math.comb(n, k) for k in range(n + 1)) for n in range(9)
)


class _PolynomialDecline(Exception):
    """Whole optional attempt is unavailable; original evaluation survives."""


@dataclass
class _PolynomialChargeTrace:
    """Bounded own-charge recording; nested cooperative work cannot publish."""

    amounts: bytearray | None
    valid: bool = True
    in_cooperate: bool = False

    def cooperate(self, ops: _IntervalOps, count: int) -> None:
        prior = self.in_cooperate
        if prior:
            self.valid = False
        if self.valid and self.amounts is not None:
            if 0 < count <= 255 and len(self.amounts) < 65536:
                self.amounts.append(count)
            else:
                self.valid = False
        self.in_cooperate = True
        try:
            ops.cooperate()
        except BaseException:
            self.valid = False
            raise
        finally:
            self.in_cooperate = prior


@dataclass(eq=False)
class _PolynomialAttempt:
    basis: _LinearBasis
    ops: _IntervalOps
    operations: int = 0
    decline_reason: str | None = None
    _charge_trace: _PolynomialChargeTrace | None = field(default=None, repr=False)

    def charge(self, count: int = 1) -> None:
        trace = self._charge_trace
        if trace is None:
            self.ops.cooperate()
        else:
            trace.cooperate(self.ops, count)
        if count < 0 or self.operations + count > 65536:
            self.decline_reason = "operations"
            raise _PolynomialDecline
        self.operations += count


@dataclass(frozen=True)
class _PolynomialBounds:
    attempt: _PolynomialAttempt
    basis: _LinearBasis
    lower: tuple[float, ...]
    upper: tuple[float, ...]


def _polynomial_fail(attempt: _PolynomialAttempt, reason: str) -> None:
    attempt.decline_reason = reason
    raise _PolynomialDecline


def _polynomial_check_fraction(value: Fraction, attempt: _PolynomialAttempt) -> None:
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > 4096:
        _polynomial_fail(attempt, "fraction_bits")


def _polynomial_fraction_op(
    left: Fraction, right: Fraction, operation: str, attempt: _PolynomialAttempt
) -> Fraction:
    _polynomial_check_fraction(left, attempt)
    _polynomial_check_fraction(right, attempt)
    an, ad = left.numerator.bit_length(), left.denominator.bit_length()
    bn, bd = right.numerator.bit_length(), right.denominator.bit_length()
    if operation in {"add", "sub"}:
        estimate = max(max(an + bd, bn + ad) + 1, ad + bd)
    elif operation == "mul":
        estimate = max(an + bn, ad + bd)
    elif operation == "div" and right != 0:
        estimate = max(an + bd, ad + bn)
    else:
        _polynomial_fail(attempt, "fraction_operation")
        raise AssertionError
    if estimate > 4096:
        _polynomial_fail(attempt, "fraction_bits")
    attempt.charge()
    if operation == "add":
        result = left + right
    elif operation == "sub":
        result = left - right
    elif operation == "mul":
        result = left * right
    else:
        result = left / right
    _polynomial_check_fraction(result, attempt)
    return result


def _polynomial_float_fraction(value: float, attempt: _PolynomialAttempt) -> Fraction:
    if not math.isfinite(value):
        _polynomial_fail(attempt, "nonfinite")
    # Finite binary64 ratios have at most 1075 bits before normalization.
    attempt.charge()
    return Fraction(value)


def _polynomial_fraction(value: Fraction, attempt: _PolynomialAttempt) -> _CInterval:
    _polynomial_check_fraction(value, attempt)
    # Charge conversion, both directed comparisons, and interval construction.
    if max(value.numerator.bit_length(), value.denominator.bit_length()) + 1075 > 4096:
        _polynomial_fail(attempt, "conversion_bits")
    attempt.charge(4)
    result = _fraction_interval(value, attempt.ops)
    if not _finite_interval(result):
        _polynomial_fail(attempt, "nonfinite")
    return result


def _polynomial_point(value: float, attempt: _PolynomialAttempt) -> _CInterval:
    attempt.charge()
    result = attempt.ops.point(value)
    if not _finite_interval(result):
        _polynomial_fail(attempt, "nonfinite")
    return result


def _polynomial_native(
    operation: str, left: _CInterval, right: _CInterval, attempt: _PolynomialAttempt
) -> _CInterval:
    if not _finite_interval(left) or not _finite_interval(right):
        _polynomial_fail(attempt, "nonfinite")
    if operation == "div" and right.lo <= 0 <= right.hi:
        _polynomial_fail(attempt, "zero_division")
    attempt.charge()
    ops = attempt.ops
    if operation == "add":
        result = ops.add(left, right)
    elif operation == "sub":
        result = ops.sub(left, right)
    elif operation == "mul":
        result = ops.mul(left, right)
    elif operation == "div":
        result = ops.div(left, right)
    else:
        raise KeyError(operation)
    if not _finite_interval(result):
        _polynomial_fail(attempt, "nonfinite")
    return result


def _polynomial_valid(value: _PolynomialBounds, attempt: _PolynomialAttempt) -> bool:
    return (
        isinstance(value, _PolynomialBounds)
        and value.attempt is attempt
        and value.basis is attempt.basis
        and type(value.lower) is tuple
        and type(value.upper) is tuple
        and len(value.lower) == len(value.upper) == 15
        and all(
            type(c) is float and math.isfinite(c) for c in (*value.lower, *value.upper)
        )
    )


def _polynomial_require(value: _PolynomialBounds, attempt: _PolynomialAttempt) -> None:
    if not _polynomial_valid(value, attempt):
        _polynomial_fail(attempt, "identity_or_shape")


def _polynomial_project(
    lower: tuple[_CInterval, ...],
    upper: tuple[_CInterval, ...],
    attempt: _PolynomialAttempt,
) -> _PolynomialBounds:
    if (
        len(lower) != 15
        or len(upper) != 15
        or not all(_finite_interval(c) for c in (*lower, *upper))
    ):
        _polynomial_fail(attempt, "coefficient_shape")
    return _PolynomialBounds(
        attempt, attempt.basis, tuple(c.lo for c in lower), tuple(c.hi for c in upper)
    )


def _polynomial_to_linear(
    value: _PolynomialBounds, attempt: _PolynomialAttempt
) -> _LinearBounds:
    """Tupper 4.4.2: reduce both signed polynomial tails before projection."""
    if attempt.decline_reason is not None:
        raise _PolynomialDecline
    _polynomial_require(value, attempt)
    lower_coefficients = tuple(_polynomial_point(c, attempt) for c in value.lower)
    upper_coefficients = tuple(_polynomial_point(c, attempt) for c in value.upper)
    lower = _polynomial_reduce(lower_coefficients, 1, attempt)
    upper = _polynomial_reduce(upper_coefficients, 1, attempt)
    result = _linear_project(
        attempt.basis,
        (lower[0], lower[1], lower[2]),
        (upper[0], upper[1], upper[2]),
    )
    if result is None:
        _polynomial_fail(attempt, "coefficient_shape")
        raise AssertionError
    return result


def _polynomial_from_linear(
    value: _LinearBounds, attempt: _PolynomialAttempt
) -> _PolynomialBounds:
    """Exact degree-one embedding on the existing original-box basis."""
    if attempt.decline_reason is not None:
        raise _PolynomialDecline
    if (
        value.basis is not attempt.basis
        or type(value.lower) is not tuple
        or type(value.upper) is not tuple
        or len(value.lower) != 3
        or len(value.upper) != 3
        or not all(
            type(c) is float and math.isfinite(c) for c in (*value.lower, *value.upper)
        )
    ):
        _polynomial_fail(attempt, "linear_identity_or_shape")
    attempt.charge(6)
    return _PolynomialBounds(
        attempt, attempt.basis, value.lower + (0.0,) * 12, value.upper + (0.0,) * 12
    )


def _polynomial_constant(
    value: Fraction, attempt: _PolynomialAttempt
) -> _PolynomialBounds:
    interval = _polynomial_fraction(value, attempt)
    zero = _polynomial_point(0.0, attempt)
    coefficients = (interval,) + (zero,) * 14
    return _polynomial_project(coefficients, coefficients, attempt)


def _polynomial_coordinate(axis: str, attempt: _PolynomialAttempt) -> _PolynomialBounds:
    if axis not in {"x", "y"}:
        _polynomial_fail(attempt, "coordinate")
    lo, hi = attempt.basis.x if axis == "x" else attempt.basis.y
    width = _polynomial_native(
        "sub", _polynomial_point(hi, attempt), _polynomial_point(lo, attempt), attempt
    )
    zero = _polynomial_point(0.0, attempt)
    coefficients = [_polynomial_point(lo, attempt)] + [zero] * 14
    coefficients[1 if axis == "x" else 2] = width
    return _polynomial_project(tuple(coefficients), tuple(coefficients), attempt)


def _polynomial_combine(
    left: _PolynomialBounds,
    right: _PolynomialBounds,
    operation: str,
    attempt: _PolynomialAttempt,
) -> _PolynomialBounds:
    _polynomial_require(left, attempt)
    _polynomial_require(right, attempt)
    if operation not in {"add", "sub"}:
        _polynomial_fail(attempt, "operation")
    lower_right, upper_right = (
        (right.lower, right.upper) if operation == "add" else (right.upper, right.lower)
    )
    lower = tuple(
        _polynomial_native(
            operation,
            _polynomial_point(a, attempt),
            _polynomial_point(b, attempt),
            attempt,
        )
        for a, b in zip(left.lower, lower_right)
    )
    upper = tuple(
        _polynomial_native(
            operation,
            _polynomial_point(a, attempt),
            _polynomial_point(b, attempt),
            attempt,
        )
        for a, b in zip(left.upper, upper_right)
    )
    return _polynomial_project(lower, upper, attempt)


def _polynomial_scale(
    value: _PolynomialBounds, scalar: Fraction, attempt: _PolynomialAttempt
) -> _PolynomialBounds:
    _polynomial_require(value, attempt)
    factor = _polynomial_fraction(scalar, attempt)
    # Comparing a Fraction to integer zero allocates no cross-product.
    attempt.charge()
    lower_source, upper_source = (
        (value.lower, value.upper) if scalar >= 0 else (value.upper, value.lower)
    )
    lower = tuple(
        _polynomial_native("mul", factor, _polynomial_point(c, attempt), attempt)
        for c in lower_source
    )
    upper = tuple(
        _polynomial_native("mul", factor, _polynomial_point(c, attempt), attempt)
        for c in upper_source
    )
    return _polynomial_project(lower, upper, attempt)


def _polynomial_raw(
    coefficients: tuple[_CInterval, ...], attempt: _PolynomialAttempt
) -> tuple[_CInterval, ...]:
    if len(coefficients) not in {15, 45} or not all(
        _finite_interval(c) for c in coefficients
    ):
        _polynomial_fail(attempt, "raw_shape")
    if len(coefficients) == 45:
        return coefficients
    zero = _polynomial_point(0.0, attempt)
    return coefficients + (zero,) * 30


@lru_cache(maxsize=2048)
def _polynomial_bernstein_factor_bounds(
    n: int, k: int, i: int, m: int, l: int, j: int
) -> tuple[float, float]:
    """Tupper 3.1.2: immutable directed endpoints for fixed basis constants.

    The caller's fixed degree-eight loops establish 0 <= i <= k <= n <= 8
    and 0 <= j <= l <= m <= 8. No evaluated or native value is retained.
    """
    factor = Fraction(
        _POLYNOMIAL_BINOMIALS[k][i], _POLYNOMIAL_BINOMIALS[n][i]
    ) * Fraction(_POLYNOMIAL_BINOMIALS[l][j], _POLYNOMIAL_BINOMIALS[m][j])
    return _fraction_lower_float(factor), _fraction_upper_float(factor)


def _polynomial_bernstein(
    coefficients: tuple[_CInterval, ...], attempt: _PolynomialAttempt
) -> tuple[_CInterval, ...]:
    raw = _polynomial_raw(coefficients, attempt)
    nonzero = [
        (powers, c)
        for powers, c in zip(_POLYNOMIAL_RAW_TERMS, raw)
        if c.lo != 0 or c.hi != 0
    ]
    n = max((powers[0] for powers, _ in nonzero), default=0)
    m = max((powers[1] for powers, _ in nonzero), default=0)
    if (n + 1) * (m + 1) > 81:
        _polynomial_fail(attempt, "bernstein_controls")
    controls = []
    zero = _polynomial_point(0.0, attempt)
    for k in range(n + 1):
        for l in range(m + 1):
            total = zero
            for (i, j), coefficient in nonzero:
                if i > k or j > l:
                    continue
                # Fixed positive ratios have numerator/denominator <=4900, so
                # their original 4096-bit checks always pass. Retain EVERY
                # ratio, product and conversion checkpoint, including on hits.
                attempt.charge(2)
                attempt.charge()
                attempt.charge(4)
                lo, hi = _polynomial_bernstein_factor_bounds(n, k, i, m, l, j)
                factor = attempt.ops.make(lo, hi)
                if not _finite_interval(factor):
                    _polynomial_fail(attempt, "nonfinite")
                term = _polynomial_native("mul", coefficient, factor, attempt)
                total = _polynomial_native("add", total, term, attempt)
            controls.append(total)
    return tuple(controls)


def _polynomial_coefficient_range(
    coefficients: tuple[_CInterval, ...], attempt: _PolynomialAttempt
) -> _CInterval:
    controls = _polynomial_bernstein(coefficients, attempt)
    attempt.charge()
    result = attempt.ops.make(min(c.lo for c in controls), max(c.hi for c in controls))
    if not _finite_interval(result):
        _polynomial_fail(attempt, "nonfinite")
    return result


def _polynomial_range(
    value: _PolynomialBounds, attempt: _PolynomialAttempt
) -> _CInterval:
    _polynomial_require(value, attempt)
    lower = _polynomial_coefficient_range(
        tuple(_polynomial_point(c, attempt) for c in value.lower), attempt
    )
    upper = _polynomial_coefficient_range(
        tuple(_polynomial_point(c, attempt) for c in value.upper), attempt
    )
    attempt.charge()
    result = attempt.ops.make(lower.lo, upper.hi)
    if not _finite_interval(result):
        _polynomial_fail(attempt, "range")
    return result


def _polynomial_reduce(
    coefficients: tuple[_CInterval, ...], degree: int, attempt: _PolynomialAttempt
) -> tuple[_CInterval, ...]:
    if degree not in {0, 1, 2, 4}:
        _polynomial_fail(attempt, "retained_degree")
    raw = _polynomial_raw(coefficients, attempt)
    zero = _polynomial_point(0.0, attempt)
    tail = tuple(
        c if sum(powers) > degree else zero
        for powers, c in zip(_POLYNOMIAL_RAW_TERMS, raw)
    )
    tail_range = _polynomial_coefficient_range(tail, attempt)
    retained = tuple(
        c if sum(powers) <= degree else zero
        for powers, c in zip(_POLYNOMIAL_TERMS, raw)
    )
    constant = _polynomial_native("add", retained[0], tail_range, attempt)
    return (constant,) + retained[1:]


def _polynomial_product_coefficients(
    left: tuple[_CInterval, ...],
    right: tuple[_CInterval, ...],
    attempt: _PolynomialAttempt,
) -> tuple[_CInterval, ...]:
    if (
        len(left) != 15
        or len(right) != 15
        or not all(_finite_interval(c) for c in (*left, *right))
    ):
        _polynomial_fail(attempt, "product_shape")
    zero = _polynomial_point(0.0, attempt)
    coefficients = [zero] * 45
    for (i, j), a in zip(_POLYNOMIAL_TERMS, left):
        if a.lo == a.hi == 0:
            continue
        for (k, l), b in zip(_POLYNOMIAL_TERMS, right):
            if b.lo == b.hi == 0:
                continue
            index = _POLYNOMIAL_RAW_TERMS.index((i + k, j + l))
            product = _polynomial_native("mul", a, b, attempt)
            coefficients[index] = _polynomial_native(
                "add", coefficients[index], product, attempt
            )
    return tuple(coefficients)


def _polynomial_product(
    left: _PolynomialBounds, right: _PolynomialBounds, attempt: _PolynomialAttempt
) -> _PolynomialBounds:
    _polynomial_require(left, attempt)
    _polynomial_require(right, attempt)
    products = []
    raw_products: dict[
        tuple[tuple[str, ...], tuple[str, ...]], tuple[_CInterval, ...]
    ] = {}
    for a in (left.lower, left.upper):
        for b in (right.lower, right.upper):
            key = tuple(float(c).hex() for c in a), tuple(float(c).hex() for c in b)
            raw = raw_products.get(key)
            if raw is None:
                raw = _polynomial_product_coefficients(
                    tuple(_polynomial_point(c, attempt) for c in a),
                    tuple(_polynomial_point(c, attempt) for c in b),
                    attempt,
                )
                raw_products[key] = raw
            else:
                # Point inputs, raw zero, then multiply/add for each support pair.
                # Replay each callback/budget opportunity; keep all reductions real.
                na = sum(c != 0.0 for c in a)
                nb = sum(c != 0.0 for c in b)
                for _ in range(31 + 2 * na * nb):
                    attempt.charge()
            products.append(_polynomial_reduce(raw, 4, attempt))
    lower = tuple(min(p[i].lo for p in products) for i in range(15))
    upper = tuple(max(p[i].hi for p in products) for i in range(15))
    return _PolynomialBounds(attempt, attempt.basis, lower, upper)


def _polynomial_power(
    value: _PolynomialBounds, exponent: int, attempt: _PolynomialAttempt
) -> _PolynomialBounds:
    _polynomial_require(value, attempt)
    if type(exponent) is not int or not 0 <= exponent <= 4:
        _polynomial_fail(attempt, "power")
    result = _polynomial_constant(Fraction(1), attempt)
    for _ in range(exponent):
        result = _polynomial_product(result, value, attempt)
    return result


_POLYNOMIAL_INVERSE_TAN = {"atan", "asin", "acos", "asinh", "acosh", "atanh", "tan"}


def _polynomial_inverse_tan_domain(
    name: str, extent: _CInterval, attempt: _PolynomialAttempt
) -> None:
    if (
        not _finite_interval(extent)
        or (name in {"asin", "acos", "atanh"} and not -1 < extent.lo <= extent.hi < 1)
        or (name == "acosh" and extent.lo <= 1)
    ):
        _polynomial_fail(attempt, "primitive_chart")
    if name == "tan":
        attempt.charge()
        if not _bool_is_true(attempt.ops.tan_defined(extent)):
            _polynomial_fail(attempt, "primitive_chart")


def _polynomial_inverse_tan_derivatives(
    name: str, extent: _CInterval, attempt: _PolynomialAttempt
) -> tuple[_CInterval, _CInterval]:
    # Only primitive first/third signs decide the Hermite remainder sides.
    _polynomial_inverse_tan_domain(name, extent, attempt)

    def native(operation: str, left: _CInterval, right: _CInterval) -> _CInterval:
        return _polynomial_native(operation, left, right, attempt)

    def point(value: float) -> _CInterval:
        return _polynomial_point(value, attempt)

    one = point(1.0)
    if name == "tan":
        h = _polynomial_value("tan", extent, attempt)
        attempt.charge()
        absolute = attempt.ops.abs(h)
        square = native("mul", absolute, absolute)
        derivative = native("add", one, square)
        factor = native("add", one, native("mul", point(3.0), square))
        third = native("mul", native("mul", point(2.0), derivative), factor)
    else:
        attempt.charge()
        absolute = attempt.ops.abs(extent)
        square = native("mul", absolute, absolute)
        if name in {"asin", "acos", "atanh"}:
            q = native("sub", one, square)
        elif name == "acosh":
            q = native("sub", square, one)
        else:
            q = native("add", one, square)
        if q.lo <= 0:
            _polynomial_fail(attempt, "primitive_chart")
        q2 = native("mul", q, q)
        if name in {"atan", "atanh"}:
            derivative = native("div", one, q)
            denominator = native("mul", q2, q)
            scaled_square = native("mul", point(3.0), square)
            factor = (
                native("sub", scaled_square, one)
                if name == "atan"
                else native("add", one, scaled_square)
            )
            numerator = native("mul", point(2.0), factor)
        else:
            root = _polynomial_value("sqrt", q, attempt)
            derivative = native("div", one, root)
            denominator = native("mul", q2, root)
            scaled_square = native("mul", point(2.0), square)
            numerator = (
                native("sub", scaled_square, one)
                if name == "asinh"
                else native("add", one, scaled_square)
            )
            if name == "acos":
                derivative = native("mul", point(-1.0), derivative)
                numerator = native("mul", point(-1.0), numerator)
        if denominator.lo <= 0:
            _polynomial_fail(attempt, "primitive_chart")
        third = native("div", numerator, denominator)
    return derivative, third


def _polynomial_value(
    name: str, interval: _CInterval, attempt: _PolynomialAttempt
) -> _CInterval:
    if (
        not _finite_interval(interval)
        or name
        not in (
            {"exp", "ln", "sqrt", "sin", "cos", "sinh", "cosh", "tanh", "reciprocal"}
            | _POLYNOMIAL_INVERSE_TAN
        )
        or (name in {"ln", "sqrt"} and interval.lo <= 0)
        or (name == "reciprocal" and interval.lo <= 0 <= interval.hi)
    ):
        _polynomial_fail(attempt, "primitive_chart")
    if name in _POLYNOMIAL_INVERSE_TAN:
        _polynomial_inverse_tan_domain(name, interval, attempt)
    if name == "reciprocal":
        return _polynomial_native(
            "div", _polynomial_point(1.0, attempt), interval, attempt
        )
    attempt.charge()
    result = (
        attempt.ops.sqrt(interval)
        if name == "sqrt"
        else attempt.ops.elementary(name, interval)
    )
    if not _finite_interval(result):
        _polynomial_fail(attempt, "nonfinite")
    return result


def _polynomial_value_derivative(
    name: str, contact: _CInterval, attempt: _PolynomialAttempt
) -> tuple[_CInterval, _CInterval]:
    value = _polynomial_value(name, contact, attempt)
    if name == "exp":
        derivative = value
    elif name == "ln":
        derivative = _polynomial_native(
            "div", _polynomial_point(1.0, attempt), contact, attempt
        )
    elif name == "reciprocal":
        derivative = _polynomial_native(
            "mul",
            _polynomial_point(-1.0, attempt),
            _polynomial_native("mul", value, value, attempt),
            attempt,
        )
    elif name in _POLYNOMIAL_INVERSE_TAN:
        derivative = _polynomial_inverse_tan_derivatives(name, contact, attempt)[0]
    elif name in {"sinh", "cosh", "tanh"}:
        derivative = _polynomial_hyperbolic_derivatives(name, contact, attempt)[0]
    elif name == "sin":
        derivative = _polynomial_value("cos", contact, attempt)
    elif name == "cos":
        derivative = _polynomial_native(
            "mul",
            _polynomial_point(-1.0, attempt),
            _polynomial_value("sin", contact, attempt),
            attempt,
        )
    else:
        denominator = _polynomial_native(
            "mul", _polynomial_point(2.0, attempt), value, attempt
        )
        derivative = _polynomial_native(
            "div", _polynomial_point(1.0, attempt), denominator, attempt
        )
    return value, derivative


def _polynomial_hermite(
    name: str, a: float, b: float, upper: bool, attempt: _PolynomialAttempt
) -> tuple[_CInterval, _CInterval, _CInterval]:
    af = _polynomial_float_fraction(a, attempt)
    bf = _polynomial_float_fraction(b, attempt)
    width = _polynomial_fraction_op(bf, af, "sub", attempt)
    attempt.charge()
    if width <= 0:
        _polynomial_fail(attempt, "hermite_width")
    c = Fraction(1, 3) if upper else Fraction(2, 3)
    physical_contact = _polynomial_fraction_op(
        af, _polynomial_fraction_op(width, c, "mul", attempt), "add", attempt
    )
    contact = _polynomial_fraction(physical_contact, attempt)
    fc, derivative = _polynomial_value_derivative(name, contact, attempt)
    dc = _polynomial_native(
        "mul", _polynomial_fraction(width, attempt), derivative, attempt
    )
    endpoint = _polynomial_value(
        name, _polynomial_point(b if upper else a, attempt), attempt
    )
    ci = _polynomial_fraction(c, attempt)
    distance = _polynomial_fraction_op(Fraction(1), c, "sub", attempt) if upper else c
    denominator = _polynomial_fraction(
        _polynomial_fraction_op(distance, distance, "mul", attempt), attempt
    )
    scaled_derivative = _polynomial_native(
        "mul", _polynomial_fraction(distance, attempt), dc, attempt
    )
    numerator = _polynomial_native("sub", endpoint, fc, attempt)
    numerator = _polynomial_native(
        "sub" if upper else "add", numerator, scaled_derivative, attempt
    )
    q2 = _polynomial_native("div", numerator, denominator, attempt)
    q1 = _polynomial_native(
        "sub",
        dc,
        _polynomial_native(
            "mul",
            _polynomial_native("mul", _polynomial_point(2.0, attempt), ci, attempt),
            q2,
            attempt,
        ),
        attempt,
    )
    q0 = endpoint
    if upper:
        q0 = _polynomial_native(
            "add",
            _polynomial_native(
                "sub", fc, _polynomial_native("mul", ci, dc, attempt), attempt
            ),
            _polynomial_native(
                "mul", _polynomial_native("mul", ci, ci, attempt), q2, attempt
            ),
            attempt,
        )
    return q0, q1, q2


def _polynomial_compose_quadratic(
    plane: tuple[float, ...],
    chart: tuple[_CInterval, _CInterval, _CInterval],
    a: float,
    b: float,
    attempt: _PolynomialAttempt,
) -> tuple[_CInterval, ...]:
    if len(plane) != 15:
        _polynomial_fail(attempt, "composition_shape")
    af = _polynomial_float_fraction(a, attempt)
    width = _polynomial_fraction_op(
        _polynomial_float_fraction(b, attempt), af, "sub", attempt
    )
    wi = _polynomial_fraction(width, attempt)
    normalized = tuple(
        _polynomial_native(
            "div",
            _polynomial_native(
                "sub",
                _polynomial_point(c, attempt),
                _polynomial_fraction(af, attempt),
                attempt,
            )
            if i == 0
            else _polynomial_point(c, attempt),
            wi,
            attempt,
        )
        for i, c in enumerate(plane)
    )
    squared = _polynomial_product_coefficients(normalized, normalized, attempt)
    zero = _polynomial_point(0.0, attempt)
    raw = []
    for i in range(45):
        term = _polynomial_native("mul", chart[2], squared[i], attempt)
        if i < 15:
            term = _polynomial_native(
                "add",
                term,
                _polynomial_native("mul", chart[1], normalized[i], attempt),
                attempt,
            )
        term = _polynomial_native("add", term, chart[0] if i == 0 else zero, attempt)
        raw.append(term)
    return _polynomial_reduce(tuple(raw), 4, attempt)


def _polynomial_trig_derivatives(
    name: str, extent: _CInterval, attempt: _PolynomialAttempt
) -> tuple[_CInterval, _CInterval]:
    # For both primitives g'''=-g'. The native enclosure covers the full
    # hull of BOTH polynomial ranges, not the derivative of the composition.
    positive = _polynomial_value("cos" if name == "sin" else "sin", extent, attempt)
    negative = _polynomial_native(
        "mul", _polynomial_point(-1.0, attempt), positive, attempt
    )
    return (positive, negative) if name == "sin" else (negative, positive)


def _polynomial_hyperbolic_derivatives(
    name: str, extent: _CInterval, attempt: _PolynomialAttempt
) -> tuple[_CInterval, _CInterval]:
    # Only first/third primitive signs are required by the Hermite remainder.
    if name in {"sinh", "cosh"}:
        derivative = _polynomial_value(
            "cosh" if name == "sinh" else "sinh", extent, attempt
        )
        return derivative, derivative
    assert name == "tanh"
    h = _polynomial_value("tanh", extent, attempt)
    square = _polynomial_native("mul", h, h, attempt)
    q = _polynomial_native("sub", _polynomial_point(1.0, attempt), square, attempt)
    factor = _polynomial_native(
        "sub",
        _polynomial_point(1.0, attempt),
        _polynomial_native("mul", _polynomial_point(3.0, attempt), square, attempt),
        attempt,
    )
    third = _polynomial_native(
        "mul",
        _polynomial_native("mul", _polynomial_point(-2.0, attempt), q, attempt),
        factor,
        attempt,
    )
    return q, third


def _polynomial_unary(
    name: str, value: _PolynomialBounds, attempt: _PolynomialAttempt
) -> _PolynomialBounds:
    _polynomial_require(value, attempt)
    lower_extent = _polynomial_coefficient_range(
        tuple(_polynomial_point(c, attempt) for c in value.lower), attempt
    )
    upper_extent = _polynomial_coefficient_range(
        tuple(_polynomial_point(c, attempt) for c in value.upper), attempt
    )
    a, b = min(lower_extent.lo, upper_extent.lo), max(lower_extent.hi, upper_extent.hi)
    if (
        name
        not in (
            {"exp", "ln", "sqrt", "sin", "cos", "sinh", "cosh", "tanh", "reciprocal"}
            | _POLYNOMIAL_INVERSE_TAN
        )
        or (name in {"ln", "sqrt"} and a <= 0)
        or (name == "reciprocal" and a <= 0 <= b)
    ):
        _polynomial_fail(attempt, "primitive_chart")
    if name in _POLYNOMIAL_INVERSE_TAN:
        attempt.charge()
        _polynomial_inverse_tan_domain(name, attempt.ops.make(a, b), attempt)
    if a == b:
        endpoint = _polynomial_value(name, _polynomial_point(a, attempt), attempt)
        zero = _polynomial_point(0.0, attempt)
        coefficients = (endpoint,) + (zero,) * 14
        return _polynomial_project(coefficients, coefficients, attempt)
    # Reciprocal has g'<0 and derivative3<0 on either complete sign component.
    # Input selection and spatial Hermite side selection are independent.
    increasing = name != "reciprocal"
    positive_third = name != "reciprocal"
    if name in {"sin", "cos", "sinh", "cosh", "tanh"} | _POLYNOMIAL_INVERSE_TAN:
        attempt.charge()
        extent = attempt.ops.make(a, b)
        derivative, third = (
            _polynomial_inverse_tan_derivatives(name, extent, attempt)
            if name in _POLYNOMIAL_INVERSE_TAN
            else _polynomial_hyperbolic_derivatives(name, extent, attempt)
            if name in {"sinh", "cosh", "tanh"}
            else _polynomial_trig_derivatives(name, extent, attempt)
        )
        if derivative.lo >= 0:
            increasing = True
        elif derivative.hi <= 0:
            increasing = False
        else:
            _polynomial_fail(attempt, "primitive_chart")
        if third.lo >= 0:
            positive_third = True
        elif third.hi <= 0:
            positive_third = False
        else:
            _polynomial_fail(attempt, "primitive_chart")
    # Qleft remainder z*(z-2/3)^2; Qright remainder (z-1)*(z-1/3)^2.
    # Negative primitive derivative3 reverses their one-sided roles.
    lower_chart = _polynomial_hermite(name, a, b, not positive_third, attempt)
    upper_chart = _polynomial_hermite(name, a, b, positive_third, attempt)
    lower_input, upper_input = (
        (value.lower, value.upper) if increasing else (value.upper, value.lower)
    )
    lower = _polynomial_compose_quadratic(lower_input, lower_chart, a, b, attempt)
    upper = _polynomial_compose_quadratic(upper_input, upper_chart, a, b, attempt)
    return _polynomial_project(lower, upper, attempt)
