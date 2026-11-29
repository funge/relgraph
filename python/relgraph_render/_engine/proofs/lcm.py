# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Contained exact rational LCM numerator-section witnesses, never absence."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

_MAX_OUTPUTS = 4096
_MAX_DENOMINATORS = 4096
_MAX_CANDIDATES = 65536
_MAX_WORK = 131072
_MAX_BITS = 4096


@dataclass(frozen=True)
class _LCMCertificate:
    numerator: int
    denominator: int
    sign: int
    x: Fraction
    y: Fraction
    bounds: tuple[Fraction, Fraction, Fraction, Fraction]


@dataclass
class _LCMSearchCounts:
    outputs: int = 0
    denominators: int = 0
    gcd_checks: int = 0
    candidates: int = 0
    work: int = 0
    stop_reason: str = "no_witness"


@dataclass(frozen=True)
class _LCMSearchResult:
    certificate: _LCMCertificate | None
    counts: _LCMSearchCounts


def _lcm_section_witness(
    bounds: tuple[Fraction, Fraction, Fraction, Fraction],
) -> _LCMSearchResult:
    counts = _LCMSearchCounts()

    def stop(reason: str) -> _LCMSearchResult:
        counts.stop_reason = reason
        return _LCMSearchResult(None, counts)

    def charge() -> bool:
        if counts.work >= _MAX_WORK:
            counts.stop_reason = "work_budget"
            return False
        counts.work += 1
        return True

    x_lo, x_hi, y_lo, y_hi = bounds
    if any(
        max(v.numerator.bit_length(), v.denominator.bit_length()) > _MAX_BITS
        for v in bounds
    ):
        return stop("bits")
    if x_lo >= x_hi or y_lo >= y_hi:
        return stop("geometry")
    lower = max(0, math.ceil(y_lo))
    upper = math.floor(y_hi)
    for output in range(lower, min(upper + 1, lower + _MAX_OUTPUTS)):
        if not charge():
            return _LCMSearchResult(None, counts)
        counts.outputs += 1
        if output == 0:
            if counts.candidates >= _MAX_CANDIDATES:
                return stop("candidates")
            if not charge():
                return _LCMSearchResult(None, counts)
            counts.candidates += 1
            if x_lo <= 0 <= x_hi:
                counts.stop_reason = "witness"
                return _LCMSearchResult(
                    _LCMCertificate(0, 1, 1, Fraction(0), Fraction(0), bounds), counts
                )
            continue
        for denominator in range(1, _MAX_DENOMINATORS + 1):
            if not charge():
                return _LCMSearchResult(None, counts)
            counts.denominators += 1
            if not charge():
                return _LCMSearchResult(None, counts)
            counts.gcd_checks += 1
            if math.gcd(output, denominator) != 1:
                continue
            for sign in (1, -1):
                if counts.candidates >= _MAX_CANDIDATES:
                    return stop("candidates")
                if not charge():
                    return _LCMSearchResult(None, counts)
                counts.candidates += 1
                candidate = Fraction(sign * output, denominator)
                if x_lo <= candidate <= x_hi:
                    counts.stop_reason = "witness"
                    return _LCMSearchResult(
                        _LCMCertificate(
                            output,
                            denominator,
                            sign,
                            candidate,
                            Fraction(output),
                            bounds,
                        ),
                        counts,
                    )
    return stop(
        "outputs"
        if upper >= lower + _MAX_OUTPUTS
        else "denominators"
        if counts.denominators
        else "no_witness"
    )
