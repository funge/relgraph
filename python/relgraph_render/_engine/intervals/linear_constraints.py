# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded exact halfplane closures, including strict point/segment cells."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd
from typing import Callable


class _LinearConstraintLimit(Exception):
    """A known optional resource decline; never an empty geometric proof."""


@dataclass
class _LinearConstraintBudget:
    operations: int = 0
    clip_steps: int = 0
    joins: int = 0
    common_points: int = 0
    inner_scans: int = 0
    endpoints: int = 0
    reason: str | None = None
    control: Callable[[], None] | None = None

    def decline(self, reason: str) -> None:
        if self.reason is None:
            self.reason = reason
        raise _LinearConstraintLimit(reason)

    def charge(self, kind: str, count: int = 1) -> None:
        if self.control is not None:
            self.control()
        limits = {
            "operations": 65536,
            "clip_steps": 8192,
            "joins": 4096,
            "common_points": 320,
            "inner_scans": 512,
            "endpoints": 2048,
        }
        value = getattr(self, kind) + count
        if count < 0 or value > limits[kind]:
            self.decline(kind)
        setattr(self, kind, value)

    def bits(self, *counts: int) -> None:
        if max(counts, default=0) > 4096:
            self.decline("exact_bits")


def _constraint_check(value: Fraction, budget: _LinearConstraintBudget) -> Fraction:
    budget.bits(abs(value.numerator).bit_length(), value.denominator.bit_length())
    return value


def _constraint_add(
    a: Fraction, b: Fraction, budget: _LinearConstraintBudget
) -> Fraction:
    budget.charge("operations")
    _constraint_check(a, budget)
    _constraint_check(b, budget)
    shared = gcd(a.denominator, b.denominator)
    left_factor, right_factor = b.denominator // shared, a.denominator // shared
    budget.bits(
        max(
            abs(a.numerator).bit_length() + left_factor.bit_length(),
            abs(b.numerator).bit_length() + right_factor.bit_length(),
        )
        + 1,
        a.denominator.bit_length() + left_factor.bit_length(),
    )
    return _constraint_check(
        Fraction(
            a.numerator * left_factor + b.numerator * right_factor,
            a.denominator * left_factor,
        ),
        budget,
    )


def _constraint_sub(
    a: Fraction, b: Fraction, budget: _LinearConstraintBudget
) -> Fraction:
    _constraint_check(b, budget)
    return _constraint_add(a, Fraction(-b.numerator, b.denominator), budget)


def _constraint_mul(
    a: Fraction, b: Fraction, budget: _LinearConstraintBudget
) -> Fraction:
    budget.charge("operations")
    _constraint_check(a, budget)
    _constraint_check(b, budget)
    first, second = (
        gcd(abs(a.numerator), b.denominator),
        gcd(abs(b.numerator), a.denominator),
    )
    an, bd, bn, ad = (
        a.numerator // first,
        b.denominator // first,
        b.numerator // second,
        a.denominator // second,
    )
    budget.bits(
        abs(an).bit_length() + abs(bn).bit_length(), ad.bit_length() + bd.bit_length()
    )
    return _constraint_check(Fraction(an * bn, ad * bd), budget)


def _constraint_div(
    a: Fraction, b: Fraction, budget: _LinearConstraintBudget
) -> Fraction:
    _constraint_check(b, budget)
    if not b.numerator:
        budget.decline("zero_divisor")
    return _constraint_mul(a, Fraction(b.denominator, b.numerator), budget)


def _constraint_cmp(a: Fraction, b: Fraction, budget: _LinearConstraintBudget) -> int:
    budget.charge("operations")
    _constraint_check(a, budget)
    _constraint_check(b, budget)
    budget.bits(
        abs(a.numerator).bit_length() + b.denominator.bit_length(),
        abs(b.numerator).bit_length() + a.denominator.bit_length(),
    )
    left, right = a.numerator * b.denominator, b.numerator * a.denominator
    return (left > right) - (left < right)


_ConstraintPoint = tuple[Fraction, Fraction]


@dataclass(frozen=True)
class _LinearHalfplane:
    coefficients: tuple[Fraction, Fraction, Fraction]
    strict: bool = False


@dataclass(frozen=True)
class _LinearConstraintCell:
    # Retain the CLOSED vertices even when the strict system is infeasible.
    vertices: tuple[_ConstraintPoint, ...]
    halfplanes: tuple[_LinearHalfplane, ...]
    feasible: bool


def _constraint_value(
    plane: _LinearHalfplane, point: _ConstraintPoint, budget: _LinearConstraintBudget
) -> Fraction:
    c, x, y = plane.coefficients
    return _constraint_add(
        _constraint_add(c, _constraint_mul(x, point[0], budget), budget),
        _constraint_mul(y, point[1], budget),
        budget,
    )


def _constraint_same_point(a: _ConstraintPoint, b: _ConstraintPoint) -> bool:
    return all(
        x.numerator == y.numerator and x.denominator == y.denominator
        for x, y in zip(a, b)
    )


def _constraint_closed_clip(
    vertices: tuple[_ConstraintPoint, ...],
    plane: _LinearHalfplane,
    budget: _LinearConstraintBudget,
) -> tuple[_ConstraintPoint, ...]:
    if not vertices:
        return ()
    result: list[_ConstraintPoint] = []
    previous = vertices[-1]
    previous_value = _constraint_value(plane, previous, budget)
    for current in vertices:
        budget.charge("clip_steps")
        current_value = _constraint_value(plane, current, budget)
        if (previous_value.numerator < 0) != (current_value.numerator < 0):
            if not previous_value.numerator:
                intersection = previous
            elif not current_value.numerator:
                intersection = current
            else:
                denominator = _constraint_sub(previous_value, current_value, budget)
                t = _constraint_div(previous_value, denominator, budget)
                intersection = (
                    _constraint_add(
                        previous[0],
                        _constraint_mul(
                            t, _constraint_sub(current[0], previous[0], budget), budget
                        ),
                        budget,
                    ),
                    _constraint_add(
                        previous[1],
                        _constraint_mul(
                            t, _constraint_sub(current[1], previous[1], budget), budget
                        ),
                        budget,
                    ),
                )
            if not result or not _constraint_same_point(result[-1], intersection):
                if len(result) == 40:
                    budget.decline("vertices")
                result.append(intersection)
        if current_value.numerator >= 0 and (
            not result or not _constraint_same_point(result[-1], current)
        ):
            if len(result) == 40:
                budget.decline("vertices")
            result.append(current)
        previous, previous_value = current, current_value
    if len(result) > 1 and _constraint_same_point(result[0], result[-1]):
        result.pop()
    return tuple(result)


def _constraint_strict_feasible(
    vertices: tuple[_ConstraintPoint, ...],
    halfplanes: tuple[_LinearHalfplane, ...],
    budget: _LinearConstraintBudget,
) -> bool:
    if not vertices:
        return False
    # The average of one positive vertex for each strict plane satisfies them
    # all: every other selected vertex has nonnegative value in that plane.
    return all(
        not plane.strict
        or any(
            _constraint_value(plane, point, budget).numerator > 0 for point in vertices
        )
        for plane in halfplanes
    )


def _constraint_square() -> _LinearConstraintCell:
    zero, one = Fraction(0), Fraction(1)
    planes = (
        _LinearHalfplane((zero, one, zero)),
        _LinearHalfplane((one, -one, zero)),
        _LinearHalfplane((zero, zero, one)),
        _LinearHalfplane((one, zero, -one)),
    )
    return _LinearConstraintCell(
        ((zero, zero), (one, zero), (one, one), (zero, one)), planes, True
    )


def _constraint_clip(
    cell: _LinearConstraintCell,
    planes: tuple[_LinearHalfplane, ...],
    budget: _LinearConstraintBudget,
    *,
    maximum: int = 36,
) -> _LinearConstraintCell | None:
    try:
        if budget.reason is not None:
            budget.decline(budget.reason)
        if maximum > 36 or len(cell.halfplanes) + len(planes) > maximum:
            budget.decline("halfplanes")
        halfplanes = cell.halfplanes + planes
        for plane in planes:
            for coefficient in plane.coefficients:
                _constraint_check(coefficient, budget)
        vertices = cell.vertices
        for plane in planes:
            vertices = _constraint_closed_clip(vertices, plane, budget)
        feasible = _constraint_strict_feasible(vertices, halfplanes, budget)
        return _LinearConstraintCell(vertices, halfplanes, feasible)
    except _LinearConstraintLimit:
        return None
