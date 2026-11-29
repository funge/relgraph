# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import math
from fractions import Fraction

from ..formulas.model import _ModPhaseRelation


def _mod_relation_band(
    relation: _ModPhaseRelation,
) -> tuple[Fraction, Fraction, bool, bool] | None:
    """Exact residue band within [0,m), including endpoint membership."""
    modulus, threshold = relation.modulus[0], relation.threshold[0]
    zero = Fraction(0)
    if relation.operator in {"<", "<="}:
        if threshold < 0 or (threshold == 0 and relation.operator == "<"):
            return None
        if threshold >= modulus:
            return zero, modulus, True, False
        return zero, threshold, True, relation.operator == "<="
    if relation.operator in {">", ">="}:
        # m is never a remainder, including for a closed comparison.
        if threshold >= modulus:
            return None
        if threshold < 0:
            return zero, modulus, True, False
        return threshold, modulus, relation.operator == ">=", False
    raise AssertionError("unsupported modulo comparison")


def _mod_band_intersects(
    lo: Fraction,
    hi: Fraction,
    relation: _ModPhaseRelation,
    *,
    closed: bool,
) -> bool:
    """Does the closed/open real phase interval meet a satisfying band?

    Tupper 2.7.3/4.2.6 and native-mod-contract.md: retain exact endpoints and
    distinguish wrap points from excluded modulus endpoints. The first band
    whose upper endpoint reaches lo can intersect, or touch only an excluded
    endpoint. In the latter case only its successor needs checking: if that
    starts beyond hi, every subsequent band does too. Thus even an enormous
    quotient or interval spanning many periods takes at most two candidates.
    No float quotient, rounded band construction or index enumeration is used.
    """
    if lo > hi or (lo == hi and not closed):
        return False
    band = _mod_relation_band(relation)
    if band is None:
        return False
    offset_lo, offset_hi, lower_closed, upper_closed = band
    modulus = relation.modulus[0]
    first = math.ceil((lo - offset_hi) / modulus)
    for quotient in (first, first + 1):
        band_lo = quotient * modulus + offset_lo
        band_hi = quotient * modulus + offset_hi
        left, right = max(lo, band_lo), min(hi, band_hi)
        if left < right:
            return True
        if left == right:
            in_input = (lo <= left <= hi) if closed else (lo < left < hi)
            in_band = (band_lo < left or lower_closed) and (
                left < band_hi or upper_closed
            )
            if in_input and in_band:
                return True
    return False


def _mod_satisfying_band_between(
    lo: float,
    hi: float,
    relation: _ModPhaseRelation,
) -> bool:
    if not math.isfinite(lo) or not math.isfinite(hi) or not lo < hi:
        return False
    if not relation.exact_constants:
        return _mod_uncertain_band_intersects(
            Fraction(lo),
            Fraction(hi),
            relation,
            guaranteed=True,
        )
    # Continuity guarantees every value strictly between the separated sample
    # enclosures. It does not guarantee either enclosure endpoint is attained.
    return _mod_band_intersects(Fraction(lo), Fraction(hi), relation, closed=False)


_MOD_SATISFYING_BAND_SEARCH_LIMIT = 256


def _mod_uncertain_band_intersects(
    lo: Fraction,
    hi: Fraction,
    relation: _ModPhaseRelation,
    *,
    guaranteed: bool,
) -> bool:
    """Bounded strict bands for 0 < T < M certified over constant intervals.

    The C++ modulo-band contract supplies the admission/interval principle;
    rational endpoint arithmetic avoids index overflow and any float demotion.
    For absence use an outer enclosure of every candidate band. For existence
    every possible band must reach above lo and start below hi; each is known
    nonempty, so continuity supplies a point in the open phase interval.
    """
    m_lo, m_hi = relation.modulus
    t_lo, t_hi = relation.threshold
    assert relation.operator == "<" and 0 < t_lo <= t_hi < m_lo <= m_hi
    first = math.floor(min(lo / m_lo, lo / m_hi)) - 1
    last = math.floor(max(hi / m_lo, hi / m_hi)) + 1
    if last - first + 1 > _MOD_SATISFYING_BAND_SEARCH_LIMIT:
        return not guaranteed
    for quotient in range(first, last + 1):
        lower_lo, lower_hi = sorted((quotient * m_lo, quotient * m_hi))
        if guaranteed:
            if lo < lower_lo + t_lo and lower_hi < hi:
                return True
        elif lo <= lower_hi + t_hi and lower_lo <= hi:
            return True
    return False
