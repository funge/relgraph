# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from relgraph_eval.numeric import (
    _real_gcd_fraction as _real_gcd_fraction,
    _real_lcm_fraction as _real_lcm_fraction,
    _finite_fractions as _finite_fractions,
    _fraction_interval as _fraction_interval,
    _IntervalSection as _IntervalSection,
    _IntervalBoundary as _IntervalBoundary,
    _IntervalCover as _IntervalCover,
    _RemainderIntervalSection as _RemainderIntervalSection,
    _interval_cover_split_at_boundaries as _interval_cover_split_at_boundaries,
    _periodic_interval_cover_uncached as _periodic_interval_cover_uncached,
    _periodic_pi_boundaries as _periodic_pi_boundaries,
    _factorial_interval as _factorial_interval,
    _factorial_domain as _factorial_domain,
    _factorial_interval_hull as _factorial_interval_hull,
    _integer_function_cover as _integer_function_cover,
    _mod_interval_section as _mod_interval_section,
    _fmod_interval_section as _fmod_interval_section,
    _remainder_interval_sections as _remainder_interval_sections,
    _atan2_interval_domain as _atan2_interval_domain,
    _atan2_crosses_branch_cut as _atan2_crosses_branch_cut,
    _power_interval_sections as _power_interval_sections,
    _tan_interval_sections as _tan_interval_sections,
    _div_interval_sections as _div_interval_sections,
    _nonzero_domain_sections as _nonzero_domain_sections,
    _pow_interval as _pow_interval,
    _positive_base_pow_interval as _positive_base_pow_interval,
    _rational_root_interval as _rational_root_interval,
    _positive_constant_base_pow_interval as _positive_constant_base_pow_interval,
    _pow_point_interval as _pow_point_interval,
    _interval_is_point as _interval_is_point,
    _interval_abs_upper as _interval_abs_upper,
    _intervals_disjoint as _intervals_disjoint,
    _x_power_x_magnitude_point as _x_power_x_magnitude_point,
    _x_power_x_magnitude_range as _x_power_x_magnitude_range,
    _positive_x_power_x_range as _positive_x_power_x_range,
    _negative_x_power_x_magnitude_range as _negative_x_power_x_magnitude_range,
)


from relgraph_eval.scalars import (
    _fraction_lower_float as _fraction_lower_float,
    _fraction_upper_float as _fraction_upper_float,
    _interval_cache_key as _interval_cache_key,
)


from relgraph_eval.definedness import (
    bool_and as _bool_and,
    bool_or as _bool_or,
    bool_is_true as _bool_is_true,
    bool_is_false as _bool_is_false,
    interval_nonzero as _interval_nonzero,
    BOOL_FALSE as _BOOL_FALSE,
    BOOL_TRUE as _BOOL_TRUE,
    BOOL_MAYBE as _BOOL_MAYBE,
    sqrt_domain as _sqrt_domain,
    log2_domain as _log2_domain,
)

import math
import os
from typing import Callable, cast

from relgraph_render._engine.intervals.kernel import (
    _CBoolInterval,
    _CInterval,
    _load_library,
)


# Live compatibility imports used by evaluation and facade callers.
__all__ = [
    "_bool_and",
    "_bool_or",
    "_sqrt_domain",
    "_log2_domain",
    "_bool_is_true",
    "_bool_is_false",
    "_interval_nonzero",
    "_BOOL_FALSE",
    "_BOOL_TRUE",
    "_BOOL_MAYBE",
]


class _IntervalOps:
    def __init__(self, library_path: str | os.PathLike[str] | None = None) -> None:
        self.lib = _load_library(library_path)
        self._cooperative_control: Callable[[], None] | None = None
        self._cooperative_wait_seconds = 0.0

    def cooperate(self) -> None:
        """Optional owner checkpoint; numeric code does not own UI or threads."""
        if self._cooperative_control is not None:
            self._cooperative_control()

    def make(self, lo: float, hi: float) -> _CInterval:
        return self.lib.gi_interval_make(float(lo), float(hi))

    def point(self, value: float) -> _CInterval:
        return self.lib.gi_interval_point(float(value))

    def empty(self) -> _CInterval:
        return self.lib.gi_interval_empty()

    def is_empty(self, value: _CInterval) -> bool:
        return bool(self.lib.gi_interval_is_empty(value))

    def contains(self, value: _CInterval, point: float) -> bool:
        return bool(self.lib.gi_interval_contains(value, float(point)))

    def add(self, x: _CInterval, y: _CInterval) -> _CInterval:
        return self.lib.gi_interval_add(x, y)

    def sub(self, x: _CInterval, y: _CInterval) -> _CInterval:
        return self.lib.gi_interval_sub(x, y)

    def mul(self, x: _CInterval, y: _CInterval) -> _CInterval:
        return self.lib.gi_interval_mul(x, y)

    def div(self, x: _CInterval, y: _CInterval) -> _CInterval:
        return self.lib.gi_interval_div(x, y)

    def hull(self, x: _CInterval, y: _CInterval) -> _CInterval:
        return self.lib.gi_interval_hull(x, y)

    def intersect(self, x: _CInterval, y: _CInterval) -> _CInterval:
        return self.lib.gi_interval_intersect(x, y)

    def sqrt(self, x: _CInterval) -> _CInterval:
        return self.lib.gi_interval_sqrt(x)

    def pow_positive_integer_base(
        self,
        base: int,
        exponent: _CInterval,
    ) -> _CInterval:
        return self.lib.gi_trans_pow_positive_integer_base(base, exponent)

    def cbrt(self, x: _CInterval) -> _CInterval:
        return self.lib.gi_trans_cbrt(x)

    def ceil(self, x: _CInterval) -> _CInterval:
        return self.lib.gi_interval_ceil(x)

    def floor(self, x: _CInterval) -> _CInterval:
        return self.lib.gi_interval_floor(x)

    def factorial(self, x: _CInterval) -> _CInterval:
        return self.lib.gi_interval_factorial(x)

    def gcd(self, *values: _CInterval) -> _CInterval:
        if any(self.is_empty(value) for value in values):
            return self.empty()
        if all(
            _interval_is_point(value, self) and math.isfinite(value.lo)
            for value in values
        ):
            return _fraction_interval(
                _real_gcd_fraction(tuple(value.lo for value in values)),
                self,
            )
        # Use the greatest common real-valued divisor convention described
        # by Tupper (Generalized Interval Arithmetic, example renderings).
        # A positive common divisor cannot exceed any
        # argument which is known to be nonzero: that argument is a positive
        # integer multiple of the divisor.  Preserve the zero-argument case,
        # where gcd(0, b) can equal |b|, by using the old broad bound only when
        # every argument interval still contains zero.
        nonzero_upper_bounds = [
            _interval_abs_upper(value)
            for value in values
            if value.hi < 0.0 or value.lo > 0.0
        ]
        upper = (
            min(nonzero_upper_bounds)
            if nonzero_upper_bounds
            else max(_interval_abs_upper(value) for value in values)
        )
        # A fixed nonzero unit permits exact divisor-section exclusion. Keep
        # the all-point path above, and retain the old enclosure for every
        # unsupported case. The native helper only tightens a sound upper.
        if len(values) == 2:
            for index, unit in enumerate(values):
                if unit.lo == unit.hi and math.isfinite(unit.lo) and unit.lo != 0:
                    upper = self.lib.gi_common_factor_gcd_unit_upper(
                        values[1 - index], unit.lo, upper
                    )
                    break
        return self.make(0.0, upper)

    def lcm(self, *values: _CInterval) -> _CInterval:
        if any(self.is_empty(value) for value in values):
            return self.empty()
        if all(
            _interval_is_point(value, self) and math.isfinite(value.lo)
            for value in values
        ):
            return _fraction_interval(
                _real_lcm_fraction(tuple(value.lo for value in values)),
                self,
            )
        if any(_interval_is_point(value, self) and value.lo == 0.0 for value in values):
            return self.point(0.0)
        return self.make(0.0, math.inf)

    def neg(self, x: _CInterval) -> _CInterval:
        return self.lib.gi_interval_neg(x)

    def abs(self, x: _CInterval) -> _CInterval:
        return self.lib.gi_interval_abs(x)

    def max(self, x: _CInterval, y: _CInterval) -> _CInterval:
        return self.lib.gi_interval_max(x, y)

    def min(self, x: _CInterval, y: _CInterval) -> _CInterval:
        return self.lib.gi_interval_min(x, y)

    def elementary(self, name: str, x: _CInterval) -> _CInterval:
        return cast(
            Callable[[_CInterval], _CInterval], getattr(self.lib, f"gi_trans_{name}")
        )(x)

    def atan(self, x: _CInterval) -> _CInterval:
        return self.lib.gi_trans_atan(x)

    def atan2(self, y: _CInterval, x: _CInterval) -> _CInterval:
        return self.lib.gi_trans_atan2(y, x)

    def log2(self, x: _CInterval) -> _CInterval:
        return self.lib.gi_trans_log2(x)

    def cos(self, x: _CInterval) -> _CInterval:
        return self.lib.gi_trans_cos(x)

    def pi_multiple(self, numerator: int, denominator: int) -> _CInterval:
        return self.lib.gi_trans_pi_multiple(numerator, denominator)

    def mod(self, x: _CInterval, y: _CInterval) -> _CInterval:
        return _mod_interval_section(x, y, self).output.interval

    def fmod(self, x: _CInterval, y: _CInterval) -> _CInterval:
        return _fmod_interval_section(x, y, self).output.interval

    def sin(self, x: _CInterval) -> _CInterval:
        return self.lib.gi_trans_sin(x)

    def tan(self, x: _CInterval) -> _CInterval:
        return self.lib.gi_trans_tan(x)

    def tan_defined(self, x: _CInterval) -> _CBoolInterval:
        return self.lib.gi_trans_tan_defined(x)

    def gt(self, x: _CInterval, y: _CInterval) -> _CBoolInterval:
        return self.lib.gi_interval_gt(x, y)

    def ge(self, x: _CInterval, y: _CInterval) -> _CBoolInterval:
        return self.lib.gi_interval_ge(x, y)

    def lt(self, x: _CInterval, y: _CInterval) -> _CBoolInterval:
        return self.lib.gi_interval_lt(x, y)

    def le(self, x: _CInterval, y: _CInterval) -> _CBoolInterval:
        return self.lib.gi_interval_le(x, y)

    def eq(self, x: _CInterval, y: _CInterval) -> _CBoolInterval:
        return self.lib.gi_interval_eq(x, y)
