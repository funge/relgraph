# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from typing import Callable

import math
from fractions import Fraction

from . import geometry as _geometry
from ..formulas.model import _bounded_exact_power
from ..intervals.core import (
    _IntervalOps,
    _intervals_disjoint,
    _positive_constant_base_pow_interval,
    _positive_base_pow_interval,
    _fraction_interval,
    _x_power_x_magnitude_point,
    _positive_x_power_x_range,
    _negative_x_power_x_magnitude_range,
)
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary


def _classify_x_power_x_box(
    x: _CInterval,
    y: _CInterval,
    witness_x: _CInterval,
    witness_y: _CInterval,
    ops: _IntervalOps,
    allow_existence_proof: bool,
) -> Ternary:
    """Conservatively classify the real relation ``y = x^x``.

    General exponentiation is partial, so interval evaluation must retain
    its domain (Tupper, Generalized Interval Arithmetic, section 3.3.27).
    This implementation admits a negative base for rational exponents with
    odd reduced denominators. Both numerator-parity classes are dense;
    even denominators and irrational exponents are undefined. Thus x > 0
    is a continuous branch, while x < 0 has positive and negative closure
    branches whose integer endpoints have one parity-selected value.
    The engine convention 0^0 = 1 contributes the separate solution (0, 1).
    """

    # Absence must exclude solutions from the whole outer cover. Only
    # positive witnesses may use the smaller contained rectangle.
    proof_x, proof_y = x, y
    allow_existence_proof = (
        allow_existence_proof
        and not ops.is_empty(witness_x)
        and not ops.is_empty(witness_y)
    )
    # P section 3: defined zero operands give 0^0 = 1. The outer cover
    # retains this solution even if the contained witness cannot reach it.
    zero_possible = ops.contains(proof_x, 0.0) and ops.contains(proof_y, 1.0)
    if (
        allow_existence_proof
        and ops.contains(witness_x, 0.0)
        and ops.contains(witness_y, 1.0)
    ):
        return Ternary.PRESENT
    positive_possible = _positive_x_power_x_branch_may_have_solution(
        proof_x,
        proof_y,
        ops,
    )
    negative_positive_possible = _negative_x_power_x_branch_may_have_solution(
        proof_x,
        proof_y,
        1,
        ops,
    )
    negative_negative_possible = _negative_x_power_x_branch_may_have_solution(
        proof_x,
        proof_y,
        -1,
        ops,
    )
    if not (
        zero_possible
        or positive_possible
        or negative_positive_possible
        or negative_negative_possible
    ):
        return Ternary.ABSENT
    if allow_existence_proof and _x_power_x_integer_witness(
        witness_x,
        witness_y,
        ops,
    ):
        return Ternary.PRESENT
    if allow_existence_proof and _positive_x_power_x_witness(
        witness_x,
        witness_y,
        ops,
    ):
        return Ternary.PRESENT
    if allow_existence_proof and _negative_x_power_x_dense_rational_witness(
        witness_x,
        witness_y,
        ops,
    ):
        return Ternary.PRESENT
    return Ternary.UNDECIDED


def _positive_x_power_x_branch_may_have_solution(
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    if ops.is_empty(x) or ops.is_empty(y) or x.hi <= 0.0:
        return False

    lo = max(0.0, x.lo)
    hi = x.hi
    if lo == hi == 0.0:
        return False

    minimum_site = 1.0 / math.e
    endpoints = [lo]
    if lo < minimum_site < hi:
        endpoints.append(minimum_site)
    endpoints.append(hi)
    for section_lo, section_hi in zip(endpoints, endpoints[1:]):
        value_range = _positive_x_power_x_range(section_lo, section_hi, ops)
        if value_range is None or _intervals_disjoint(y, value_range, ops):
            continue
        if (
            section_lo == 0.0
            and section_hi < 1.0
            and math.isfinite(y.lo)
            and Fraction.from_float(y.lo) == 1
        ):
            # On the open branch ``0 < x < 1``, x^x is strictly below 1.
            # The separate exact zero-point proof handles (0, 1).
            continue
        return True
    return False


def _negative_x_power_x_branch_may_have_solution(
    x: _CInterval,
    y: _CInterval,
    sign: int,
    ops: _IntervalOps,
) -> bool:
    if ops.is_empty(x) or ops.is_empty(y) or x.lo >= 0.0:
        return False

    lo = x.lo
    hi = min(0.0, x.hi)
    if lo == hi:
        if not math.isfinite(lo) or not lo.is_integer() or lo == 0.0:
            return False
        exponent = int(lo)
        if (exponent % 2 == 0) != (sign > 0):
            return False
        value = _bounded_exact_power(Fraction(exponent), exponent)
        if value is not None:
            return _fraction_in_interval(value, y)
        # Exact point proof is optional. Allocation limits must not turn an
        # uncomputed value into an absence proof.
        magnitude = _x_power_x_magnitude_point(-lo, -1, ops)
        branch = magnitude if sign > 0 else ops.neg(magnitude)
        return not _intervals_disjoint(y, branch, ops)

    maximum_site = -1.0 / math.e
    endpoints = [lo]
    if lo < maximum_site < hi:
        endpoints.append(maximum_site)
    endpoints.append(hi)
    for section_lo, section_hi in zip(endpoints, endpoints[1:]):
        a_lo = 0.0 if section_hi == 0.0 else -section_hi
        a_hi = -section_lo
        magnitude = _negative_x_power_x_magnitude_range(a_lo, a_hi, ops)
        if magnitude is None:
            continue
        branch = magnitude if sign > 0 else ops.make(-magnitude.hi, -magnitude.lo)
        if _intervals_disjoint(y, branch, ops):
            continue

        # A rounded split site is only a search hint. Endpoint exclusion
        # requires a certified ordering relative to the true turn at -1/e.
        turning = ops.elementary("exp", ops.point(-1.0))
        if section_hi <= -turning.hi:
            magnitude_increasing = True
        elif section_lo >= -turning.lo:
            magnitude_increasing = False
        else:
            return True
        branch_increasing = magnitude_increasing == (sign > 0)
        endpoint_checks = (
            (section_lo if branch_increasing else section_hi, y.hi),
            (section_hi if branch_increasing else section_lo, y.lo),
        )
        closure_only = False
        for exponent, y_boundary in endpoint_checks:
            invalid_value = _x_power_x_invalid_branch_endpoint_value(exponent, sign)
            if (
                invalid_value is not None
                and math.isfinite(y_boundary)
                and Fraction.from_float(y_boundary) == invalid_value
            ):
                closure_only = True
                break
        if closure_only:
            continue
        return True
    return False


def _x_power_x_invalid_branch_endpoint_value(
    exponent: float,
    sign: int,
) -> Fraction | None:
    if not math.isfinite(exponent):
        return None
    if exponent == 0.0:
        # Neither open negative arm includes zero; the classifier handles
        # its actual value +1 separately, never the negative closure -1.
        return Fraction(sign)
    if not exponent.is_integer():
        return None
    integer_exponent = int(exponent)
    if abs(integer_exponent) > 4096:
        return None
    actual = Fraction(integer_exponent) ** integer_exponent
    if (actual > 0) == (sign > 0):
        return None
    magnitude = abs(actual)
    return magnitude if sign > 0 else -magnitude


def _fraction_in_interval(value: Fraction, interval: _CInterval) -> bool:
    lower_ok = interval.lo == -math.inf or Fraction.from_float(interval.lo) <= value
    upper_ok = interval.hi == math.inf or value <= Fraction.from_float(interval.hi)
    return lower_ok and upper_ok


def _x_power_x_integer_witness(
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    if ops.is_empty(x) or ops.is_empty(y):
        return False
    if not all(math.isfinite(endpoint) for endpoint in (x.lo, x.hi)):
        return False

    first = math.ceil(x.lo)
    last = math.floor(x.hi)
    if first > last or last - first > 32:
        return False
    for exponent in range(first, last + 1):
        if exponent == 0 or abs(exponent) > 4096:
            continue
        value = Fraction(exponent) ** exponent
        if _fraction_in_interval(value, y):
            return True
    return False


def _positive_x_power_x_witness(
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    if ops.is_empty(x) or ops.is_empty(y) or x.hi <= 0.0:
        return False
    lo = max(x.lo, math.nextafter(0.0, math.inf))
    hi = x.hi
    if lo > hi:
        return False

    candidates = [lo, hi, _geometry._midpoint(ops.make(lo, hi))]
    minimum_site = 1.0 / math.e
    if lo <= minimum_site <= hi:
        candidates.append(minimum_site)
    if lo <= 1.0 <= hi:
        candidates.append(1.0)
    candidates.extend(
        _x_power_x_target_candidates(
            lo,
            hi,
            y,
            _x_power_x_positive_value,
            minimum_site,
        )
    )
    for exponent in candidates:
        if not math.isfinite(exponent) or not lo <= exponent <= hi:
            continue
        value = _x_power_x_magnitude_point(exponent, 1, ops)
        if y.lo <= value.lo and value.hi <= y.hi:
            return True
    return False


def _negative_x_power_x_dense_rational_witness(
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    if (
        ops.is_empty(x)
        or ops.is_empty(y)
        or not all(math.isfinite(endpoint) for endpoint in (x.lo, x.hi))
        or x.lo >= min(0.0, x.hi)
        or y.lo >= y.hi
    ):
        return False

    lo = x.lo
    hi = min(0.0, x.hi)
    maximum_site = -1.0 / math.e
    for sign in (1, -1):
        magnitude_y = (
            ops.make(max(0.0, y.lo), y.hi)
            if sign > 0
            else ops.make(max(0.0, -y.hi), -y.lo)
        )
        if ops.is_empty(magnitude_y) or magnitude_y.lo >= magnitude_y.hi:
            continue
        candidates = [_geometry._midpoint(ops.make(lo, hi))]
        if lo < maximum_site < hi:
            candidates.append(maximum_site)
        candidates.extend(
            _x_power_x_target_candidates(
                lo,
                hi,
                magnitude_y,
                lambda exponent: _x_power_x_negative_magnitude(-exponent),
                maximum_site,
            )
        )
        for exponent in candidates:
            if not math.isfinite(exponent) or not lo < exponent < hi or exponent >= 0.0:
                continue
            magnitude = _x_power_x_magnitude_point(-exponent, -1, ops)
            if sign > 0 and y.lo < magnitude.lo and magnitude.hi < y.hi:
                return True
            if sign < 0 and y.lo < -magnitude.hi and -magnitude.lo < y.hi:
                return True
    return False


def _x_power_x_target_candidates(
    lo: float,
    hi: float,
    target_range: _CInterval,
    value_at: Callable[[float], float],
    turning_site: float,
) -> list[float]:
    if (
        lo >= hi
        or target_range.lo >= target_range.hi
        or not all(
            math.isfinite(value) for value in (lo, hi, target_range.lo, target_range.hi)
        )
    ):
        return []

    endpoints = [lo]
    if lo < turning_site < hi:
        endpoints.append(turning_site)
    endpoints.append(hi)
    candidates: list[float] = []
    for section_lo, section_hi in zip(endpoints, endpoints[1:]):
        lo_value = value_at(section_lo)
        hi_value = value_at(section_hi)
        increasing = lo_value <= hi_value
        value_lo = min(lo_value, hi_value)
        value_hi = max(lo_value, hi_value)
        overlap_lo = max(target_range.lo, value_lo)
        overlap_hi = min(target_range.hi, value_hi)
        if overlap_lo >= overlap_hi:
            continue
        targets = (
            overlap_lo + (overlap_hi - overlap_lo) * 0.25,
            overlap_lo + (overlap_hi - overlap_lo) * 0.5,
            overlap_lo + (overlap_hi - overlap_lo) * 0.75,
        )
        for target in targets:
            left = section_lo
            right = section_hi
            for _ in range(64):
                midpoint = left + (right - left) * 0.5
                midpoint_value = value_at(midpoint)
                if (midpoint_value < target) == increasing:
                    left = midpoint
                else:
                    right = midpoint
            candidates.append(left + (right - left) * 0.5)
    return candidates


def _negative_base_magnitude_interval(
    magnitude_base: float | Fraction,
    exponent: _CInterval,
    ops: _IntervalOps,
) -> _CInterval:
    """Enclose an exact positive magnitude; preserve the prior float route."""
    if isinstance(magnitude_base, Fraction):
        return _positive_base_pow_interval(
            _fraction_interval(magnitude_base, ops), exponent, ops
        )
    return _positive_constant_base_pow_interval(magnitude_base, exponent, ops)


def _classify_negative_constant_base_exponential_box(
    base: float | Fraction,
    x: _CInterval,
    y: _CInterval,
    witness_x: _CInterval,
    witness_y: _CInterval,
    ops: _IntervalOps,
    allow_existence_proof: bool,
) -> Ternary:
    """Conservatively classify ``y = base^x`` for a negative constant base.

    Under this engine's reduced-rational exponent convention, odd reduced
    denominators are admitted and even denominators and irrational exponents
    are undefined. The even- and odd-numerator classes are both dense, so a
    certified arm value strictly inside a positive-area box is an existence
    proof. Boundary-only contacts remain undecided. Domain tracking remains
    necessary, as for other partial operations (Tupper, section 3.3.27).
    """

    # Absence must exclude solutions from the whole outer cover. Only
    # positive witnesses may use the smaller contained rectangle.
    proof_x, proof_y = x, y
    allow_existence_proof = (
        allow_existence_proof
        and not ops.is_empty(witness_x)
        and not ops.is_empty(witness_y)
    )
    positive_possible = _negative_base_branch_may_have_solution(
        base, proof_x, proof_y, 1, ops
    )
    negative_possible = _negative_base_branch_may_have_solution(
        base, proof_x, proof_y, -1, ops
    )
    if not positive_possible and not negative_possible:
        return Ternary.ABSENT
    if allow_existence_proof and _negative_base_integer_exponent_witness(
        base, witness_x, witness_y, ops
    ):
        return Ternary.PRESENT
    if allow_existence_proof and _negative_base_dense_rational_witness(
        base, witness_x, witness_y, ops
    ):
        return Ternary.PRESENT
    return Ternary.UNDECIDED


def _negative_base_branch_may_have_solution(
    base: float | Fraction,
    x: _CInterval,
    y: _CInterval,
    sign: int,
    ops: _IntervalOps,
) -> bool:
    magnitude_base = -base
    magnitude = _negative_base_magnitude_interval(magnitude_base, x, ops)
    branch = magnitude if sign > 0 else ops.make(-magnitude.hi, -magnitude.lo)
    if _intervals_disjoint(y, branch, ops):
        return False
    if magnitude_base == 1.0 or x.lo >= x.hi:
        return True

    branch_increasing = (magnitude_base > 1.0) == (sign > 0)
    endpoint_checks = (
        (x.lo if branch_increasing else x.hi, y.hi),
        (x.hi if branch_increasing else x.lo, y.lo),
    )
    for exponent, y_boundary in endpoint_checks:
        endpoint_value = _negative_base_integer_branch_value(
            magnitude_base, exponent, sign
        )
        if endpoint_value is None or not math.isfinite(y_boundary):
            continue
        if Fraction.from_float(y_boundary) != endpoint_value:
            continue
        # If the y box meets a monotone branch only at an endpoint whose
        # integer parity selects the opposite sign, the closure contact is not
        # a solution of the negative-base exponentiation relation.
        return False
    return True


def _negative_base_integer_branch_value(
    magnitude_base: float | Fraction,
    exponent: float,
    sign: int,
) -> Fraction | None:
    if not math.isfinite(exponent) or not exponent.is_integer():
        return None
    integer_exponent = int(exponent)
    if abs(integer_exponent) > 4096:
        return None
    exponent_sign = 1 if integer_exponent % 2 == 0 else -1
    if exponent_sign == sign:
        return None
    if isinstance(magnitude_base, Fraction):
        magnitude = _bounded_exact_power(magnitude_base, integer_exponent)
        if magnitude is None:
            return None
    else:
        magnitude = Fraction.from_float(magnitude_base) ** integer_exponent
    return magnitude if sign > 0 else -magnitude


def _negative_base_integer_exponent_witness(
    base: float | Fraction,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    if ops.is_empty(x) or ops.is_empty(y):
        return False
    if not all(math.isfinite(endpoint) for endpoint in (x.lo, x.hi)):
        return False

    first = math.ceil(x.lo)
    last = math.floor(x.hi)
    # Pixel and subpixel boxes normally contain at most one integer. Keep a
    # bounded exact-witness search for unusually wide direct probes rather than
    # turning this classifier into an unbounded enumeration.
    if first > last or last - first > 32:
        return False

    exact_base = base if isinstance(base, Fraction) else Fraction.from_float(base)
    y_lo = None if y.lo == -math.inf else Fraction.from_float(y.lo)
    y_hi = None if y.hi == math.inf else Fraction.from_float(y.hi)
    for exponent in range(first, last + 1):
        if abs(exponent) > 4096:
            continue
        value = (
            _bounded_exact_power(exact_base, exponent)
            if isinstance(base, Fraction)
            else exact_base**exponent
        )
        if value is None:
            continue
        if (y_lo is None or y_lo <= value) and (y_hi is None or value <= y_hi):
            return True
    return False


def _negative_base_dense_rational_witness(
    base: float | Fraction,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    if (
        ops.is_empty(x)
        or ops.is_empty(y)
        or not all(math.isfinite(endpoint) for endpoint in (x.lo, x.hi))
        or x.lo >= x.hi
        or y.lo >= y.hi
    ):
        return False

    magnitude_base = -base
    if magnitude_base == 1.0:
        return y.lo < -1.0 < y.hi or y.lo < 1.0 < y.hi

    magnitude_range = _negative_base_magnitude_interval(magnitude_base, x, ops)
    x_midpoint = _geometry._midpoint(x)
    candidates = [x_midpoint]

    try:
        hint_base = float(magnitude_base)
    except OverflowError:
        hint_base = math.inf
    # Approximate inversion is a search hint only. Near one/underflow/overflow
    # can make it unusable, while directed magnitude remains authoritative.
    usable_hint = math.isfinite(hint_base) and hint_base > 0.0 and hint_base != 1.0
    for magnitude_y in (
        ops.make(max(0.0, y.lo), y.hi),
        ops.make(max(0.0, -y.hi), -y.lo),
    ):
        overlap_lo = max(magnitude_range.lo, magnitude_y.lo)
        overlap_hi = min(magnitude_range.hi, magnitude_y.hi)
        if usable_hint and 0.0 < overlap_lo < overlap_hi < math.inf:
            target = overlap_lo + (overlap_hi - overlap_lo) * 0.5
            candidates.append(math.log(target) / math.log(hint_base))

    for exponent in candidates:
        if not math.isfinite(exponent) or not x.lo < exponent < x.hi:
            continue
        magnitude = _negative_base_magnitude_interval(
            magnitude_base,
            ops.point(exponent),
            ops,
        )
        if y.lo < magnitude.lo and magnitude.hi < y.hi:
            return True
        if y.lo < -magnitude.hi and -magnitude.lo < y.hi:
            return True
    return False


def _x_power_x_ranges(x: _CInterval, ops: _IntervalOps) -> list[_CInterval]:
    if ops.is_empty(x):
        return []

    ranges: list[_CInterval] = []
    if x.hi >= 0.0:
        positive = _positive_x_power_x_range(max(0.0, x.lo), x.hi, ops)
        if positive is not None:
            ranges.append(positive)

    if x.lo < 0.0:
        a_lo = 0.0 if x.hi >= 0.0 else -x.hi
        a_hi = -x.lo
        magnitude = _negative_x_power_x_magnitude_range(a_lo, a_hi, ops)
        if magnitude is not None:
            ranges.append(magnitude)
            ranges.append(ops.make(-magnitude.hi, -magnitude.lo))
    return ranges


def _x_power_x_positive_value(value: float) -> float:
    if value == 0.0:
        return 1.0
    exponent = value * math.log(value)
    if exponent > math.log(float.fromhex("0x1.fffffffffffffp1023")):
        return math.inf
    return math.exp(exponent)


def _x_power_x_negative_magnitude(value: float) -> float:
    if value == 0.0:
        return 1.0
    exponent = -value * math.log(value)
    if exponent > math.log(float.fromhex("0x1.fffffffffffffp1023")):
        return math.inf
    if exponent < math.log(float.fromhex("0x1p-1074")):
        return 0.0
    return math.exp(exponent)
