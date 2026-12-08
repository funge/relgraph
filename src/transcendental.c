/* Copyright (c) 2026 John Funge
 * SPDX-License-Identifier: AGPL-3.0-only
 */

#define MPFR_USE_EXTENSION 1

#include "graphing/transcendental.h"
#include "core_math_trig.h"

#if GI_USE_CORE_MATH_TRIG
#include <fenv.h>
#pragma STDC FENV_ACCESS ON
#endif

#include <math.h>
#include <mpfr.h>
#include <stdbool.h>
#include <stdint.h>

enum {
    GI_MPFR_PRECISION = 256,
    GI_MPFR_LIMBS = (GI_MPFR_PRECISION - 1) / GMP_NUMB_BITS + 1,
    GI_QUADRANT_COS_MAX = 1u << 0,
    GI_QUADRANT_SIN_MAX = 1u << 1,
    GI_QUADRANT_COS_MIN = 1u << 2,
    GI_QUADRANT_SIN_MIN = 1u << 3,
    GI_QUADRANT_TAN_POLE = GI_QUADRANT_SIN_MAX | GI_QUADRANT_SIN_MIN
};

static const double GI_TRIG_CERTIFIED_ABS_MAX = 0x1p40;
static const double GI_TRIG_FAST_QUADRANT_MAX = 0x1p20;
static const uint64_t GI_MAX_EXACT_INTEGER_BASE = UINT64_C(9007199254740992);

typedef struct {
    bool initialized;
    double neg_pi_lo;
    double pos_pi_hi;
    mp_limb_t zero_limbs[GI_MPFR_LIMBS];
    mp_limb_t pi_lo_limbs[GI_MPFR_LIMBS];
    mp_limb_t pi_hi_limbs[GI_MPFR_LIMBS];
    mp_limb_t two_pi_lo_limbs[GI_MPFR_LIMBS];
    mp_limb_t two_pi_hi_limbs[GI_MPFR_LIMBS];
    mp_limb_t half_pi_lo_limbs[GI_MPFR_LIMBS];
    mp_limb_t half_pi_hi_limbs[GI_MPFR_LIMBS];
    mp_limb_t neg_half_pi_lo_limbs[GI_MPFR_LIMBS];
    mp_limb_t neg_half_pi_hi_limbs[GI_MPFR_LIMBS];
    mpfr_t zero;
    mpfr_t pi_lo;
    mpfr_t pi_hi;
    mpfr_t two_pi_lo;
    mpfr_t two_pi_hi;
    mpfr_t half_pi_lo;
    mpfr_t half_pi_hi;
    mpfr_t neg_half_pi_lo;
    mpfr_t neg_half_pi_hi;
} gi_pi_constants;

static _Thread_local gi_pi_constants gi_tls_pi;

static const gi_pi_constants *gi_get_pi_constants(void)
{
    if (gi_tls_pi.initialized) {
        return &gi_tls_pi;
    }

    mpfr_custom_init(gi_tls_pi.zero_limbs, GI_MPFR_PRECISION);
    mpfr_custom_init(gi_tls_pi.pi_lo_limbs, GI_MPFR_PRECISION);
    mpfr_custom_init(gi_tls_pi.pi_hi_limbs, GI_MPFR_PRECISION);
    mpfr_custom_init(gi_tls_pi.two_pi_lo_limbs, GI_MPFR_PRECISION);
    mpfr_custom_init(gi_tls_pi.two_pi_hi_limbs, GI_MPFR_PRECISION);
    mpfr_custom_init(gi_tls_pi.half_pi_lo_limbs, GI_MPFR_PRECISION);
    mpfr_custom_init(gi_tls_pi.half_pi_hi_limbs, GI_MPFR_PRECISION);
    mpfr_custom_init(gi_tls_pi.neg_half_pi_lo_limbs, GI_MPFR_PRECISION);
    mpfr_custom_init(gi_tls_pi.neg_half_pi_hi_limbs, GI_MPFR_PRECISION);

    mpfr_custom_init_set(
        gi_tls_pi.zero, MPFR_NAN_KIND, 0, GI_MPFR_PRECISION, gi_tls_pi.zero_limbs);
    mpfr_custom_init_set(
        gi_tls_pi.pi_lo, MPFR_NAN_KIND, 0, GI_MPFR_PRECISION, gi_tls_pi.pi_lo_limbs);
    mpfr_custom_init_set(
        gi_tls_pi.pi_hi, MPFR_NAN_KIND, 0, GI_MPFR_PRECISION, gi_tls_pi.pi_hi_limbs);
    mpfr_custom_init_set(
        gi_tls_pi.two_pi_lo,
        MPFR_NAN_KIND,
        0,
        GI_MPFR_PRECISION,
        gi_tls_pi.two_pi_lo_limbs);
    mpfr_custom_init_set(
        gi_tls_pi.two_pi_hi,
        MPFR_NAN_KIND,
        0,
        GI_MPFR_PRECISION,
        gi_tls_pi.two_pi_hi_limbs);
    mpfr_custom_init_set(
        gi_tls_pi.half_pi_lo,
        MPFR_NAN_KIND,
        0,
        GI_MPFR_PRECISION,
        gi_tls_pi.half_pi_lo_limbs);
    mpfr_custom_init_set(
        gi_tls_pi.half_pi_hi,
        MPFR_NAN_KIND,
        0,
        GI_MPFR_PRECISION,
        gi_tls_pi.half_pi_hi_limbs);
    mpfr_custom_init_set(
        gi_tls_pi.neg_half_pi_lo,
        MPFR_NAN_KIND,
        0,
        GI_MPFR_PRECISION,
        gi_tls_pi.neg_half_pi_lo_limbs);
    mpfr_custom_init_set(
        gi_tls_pi.neg_half_pi_hi,
        MPFR_NAN_KIND,
        0,
        GI_MPFR_PRECISION,
        gi_tls_pi.neg_half_pi_hi_limbs);

    mpfr_set_ui(gi_tls_pi.zero, 0, MPFR_RNDN);
    mpfr_const_pi(gi_tls_pi.pi_lo, MPFR_RNDD);
    mpfr_const_pi(gi_tls_pi.pi_hi, MPFR_RNDU);
    mpfr_mul_ui(gi_tls_pi.two_pi_lo, gi_tls_pi.pi_lo, 2, MPFR_RNDD);
    mpfr_mul_ui(gi_tls_pi.two_pi_hi, gi_tls_pi.pi_hi, 2, MPFR_RNDU);
    mpfr_div_ui(gi_tls_pi.half_pi_lo, gi_tls_pi.pi_lo, 2, MPFR_RNDD);
    mpfr_div_ui(gi_tls_pi.half_pi_hi, gi_tls_pi.pi_hi, 2, MPFR_RNDU);
    mpfr_neg(gi_tls_pi.neg_half_pi_lo, gi_tls_pi.half_pi_hi, MPFR_RNDD);
    mpfr_neg(gi_tls_pi.neg_half_pi_hi, gi_tls_pi.half_pi_lo, MPFR_RNDU);

    gi_tls_pi.pos_pi_hi = mpfr_get_d(gi_tls_pi.pi_hi, MPFR_RNDU);
    gi_tls_pi.neg_pi_lo = -gi_tls_pi.pos_pi_hi;
    gi_tls_pi.initialized = true;
    return &gi_tls_pi;
}

static gi_interval gi_trans_full_unit_range(void)
{
    return gi_interval_make(-1.0, 1.0);
}

static double gi_double_min_signed(double a, double b)
{
    if (a < b) {
        return a;
    }
    if (b < a) {
        return b;
    }
    if (a == 0.0) {
        return (signbit(a) || signbit(b)) ? -0.0 : 0.0;
    }
    return a;
}

static double gi_double_max_signed(double a, double b)
{
    if (a > b) {
        return a;
    }
    if (b > a) {
        return b;
    }
    if (a == 0.0) {
        return (signbit(a) && signbit(b)) ? -0.0 : 0.0;
    }
    return a;
}

/* Evaluate a unary MPFR operation at one finite binary64 point and return
 * outward binary64 bounds. For regular nonzero 256-bit results, MPFR's ternary
 * status lets mpfr_nextabove form the upward 256-bit neighbor without a second
 * transcendental evaluation. */
static gi_interval gi_mpfr_unary_point_bounds(
    double x,
    int (*operation)(mpfr_ptr, mpfr_srcptr, mpfr_rnd_t),
    bool normalize_zero)
{
    double lo;
    double hi;
    MPFR_DECL_INIT(argument, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(result, GI_MPFR_PRECISION);

    mpfr_set_d(argument, x, MPFR_RNDN);
    const int inexact = operation(result, argument, MPFR_RNDD);
    lo = mpfr_get_d(result, MPFR_RNDD);
    if (inexact < 0 && mpfr_regular_p(result)) {
        mpfr_nextabove(result);
    } else if (inexact != 0) {
        operation(result, argument, MPFR_RNDU);
    }
    hi = mpfr_get_d(result, MPFR_RNDU);
    if (normalize_zero) {
        if (lo == 0.0) {
            lo = 0.0;
        }
        if (hi == 0.0) {
            hi = 0.0;
        }
    }
    return gi_interval_make(lo, hi);
}

static bool gi_trans_requires_fallback_range(gi_interval x)
{
    if (!isfinite(x.lo) || !isfinite(x.hi)) {
        return true;
    }
    return fabs(x.lo) > GI_TRIG_CERTIFIED_ABS_MAX || fabs(x.hi) > GI_TRIG_CERTIFIED_ABS_MAX;
}

/* Fast binary64 pre-filter for multiples of pi/2 in [x.lo, x.hi] when
 * |x| <= 2^20. Under every IEEE-754 rounding mode, |x * INV_HALF_PI - (2/pi)*x|
 * is strictly below 2^-30, so +/- 2^-28 strictly brackets (2/pi)*x. Whenever
 * either endpoint lies near an integer multiple of pi/2 or the width lies near
 * 2*pi, return false so the caller falls back to 256-bit MPFR. */
static bool gi_fast_quadrant_scan(
    gi_interval x,
    unsigned int *quadrant_mask,
    bool *full_period)
{
    static const double INV_HALF_PI = 0x1.45f306dc9c883p-1;
    static const double EPS = 0x1p-28;

    if (fabs(x.lo) > GI_TRIG_FAST_QUADRANT_MAX
        || fabs(x.hi) > GI_TRIG_FAST_QUADRANT_MAX) {
        return false;
    }

    const double raw_width = x.hi - x.lo;
    if (raw_width >= 6.28318532) {
        *full_period = true;
        *quadrant_mask = 0xFu;
        return true;
    }
    if (raw_width > 6.28318529) {
        return false;
    }

    int64_t k_lo;
    if (x.lo == 0.0) {
        k_lo = 0;
    } else if (x.lo > 0.0 && x.lo < 1.57) {
        k_lo = 1;
    } else if (x.lo < 0.0 && x.lo > -1.57) {
        k_lo = 0;
    } else {
        const double scaled_lo = x.lo * INV_HALF_PI;
        const double c0 = ceil(scaled_lo - EPS);
        const double c1 = ceil(scaled_lo + EPS);
        if (c0 != c1) {
            return false;
        }
        k_lo = (int64_t)c0;
    }

    int64_t k_hi;
    if (x.hi == 0.0) {
        k_hi = 0;
    } else if (x.hi > 0.0 && x.hi < 1.57) {
        k_hi = 0;
    } else if (x.hi < 0.0 && x.hi > -1.57) {
        k_hi = -1;
    } else {
        const double scaled_hi = x.hi * INV_HALF_PI;
        const double f0 = floor(scaled_hi - EPS);
        const double f1 = floor(scaled_hi + EPS);
        if (f0 != f1) {
            return false;
        }
        k_hi = (int64_t)f0;
    }

    unsigned int mask = 0u;
    for (int64_t k = k_lo; k <= k_hi; ++k) {
        mask |= 1u << (unsigned int)((uint64_t)k & 3u);
    }
    *full_period = false;
    *quadrant_mask = mask;
    return true;
}

static void gi_mpfr_min_into(mpfr_t target, const mpfr_t candidate)
{
    if (mpfr_less_p(candidate, target)) {
        mpfr_set(target, candidate, MPFR_RNDD);
    }
}

static void gi_mpfr_max_into(mpfr_t target, const mpfr_t candidate)
{
    if (mpfr_greater_p(candidate, target)) {
        mpfr_set(target, candidate, MPFR_RNDU);
    }
}

/* Requires 0 < period_lo <= period_hi. */
static bool gi_interval_maybe_contains_phase_bounds(
    gi_interval x,
    const mpfr_t phase_lo,
    const mpfr_t phase_hi,
    const mpfr_t period_lo,
    const mpfr_t period_hi)
{
    MPFR_DECL_INIT(arg_lo, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(arg_hi, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(numerator_lo, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(numerator_hi, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(q_lo, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(q_hi, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(ceil_q_lo, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(floor_q_hi, GI_MPFR_PRECISION);

    mpfr_set_d(arg_lo, x.lo, MPFR_RNDN);
    mpfr_set_d(arg_hi, x.hi, MPFR_RNDN);

    mpfr_sub(numerator_lo, arg_lo, phase_hi, MPFR_RNDD);
    mpfr_sub(numerator_hi, arg_hi, phase_lo, MPFR_RNDU);

    mpfr_div(
        q_lo,
        numerator_lo,
        mpfr_sgn(numerator_lo) >= 0 ? period_hi : period_lo,
        MPFR_RNDD);
    mpfr_div(
        q_hi,
        numerator_hi,
        mpfr_sgn(numerator_hi) >= 0 ? period_lo : period_hi,
        MPFR_RNDU);

    mpfr_ceil(ceil_q_lo, q_lo);
    mpfr_floor(floor_q_hi, q_hi);
    return mpfr_cmp(ceil_q_lo, floor_q_hi) <= 0;
}

static bool gi_interval_maybe_contains_sine_phase(
    gi_interval x,
    int phase_sign,
    const gi_pi_constants *pi)
{
    if (phase_sign > 0) {
        return gi_interval_maybe_contains_phase_bounds(
            x, pi->half_pi_lo, pi->half_pi_hi, pi->two_pi_lo, pi->two_pi_hi);
    }
    return gi_interval_maybe_contains_phase_bounds(
        x, pi->neg_half_pi_lo, pi->neg_half_pi_hi, pi->two_pi_lo, pi->two_pi_hi);
}

static bool gi_interval_maybe_contains_cosine_phase(
    gi_interval x,
    int phase_sign,
    const gi_pi_constants *pi)
{
    if (phase_sign > 0) {
        return gi_interval_maybe_contains_phase_bounds(
            x, pi->zero, pi->zero, pi->two_pi_lo, pi->two_pi_hi);
    }
    return gi_interval_maybe_contains_phase_bounds(
        x, pi->pi_lo, pi->pi_hi, pi->two_pi_lo, pi->two_pi_hi);
}

static bool gi_interval_maybe_contains_tangent_pole(gi_interval x)
{
    unsigned int quadrant_mask = 0u;
    bool full_period = false;
    if (gi_fast_quadrant_scan(x, &quadrant_mask, &full_period)) {
        return full_period || (quadrant_mask & GI_QUADRANT_TAN_POLE) != 0u;
    }

    const gi_pi_constants *pi = gi_get_pi_constants();
    return gi_interval_maybe_contains_phase_bounds(
        x, pi->half_pi_lo, pi->half_pi_hi, pi->pi_lo, pi->pi_hi);
}

gi_interval gi_trans_pi_multiple(intmax_t numerator, intmax_t denominator)
{
    if (denominator <= 0) {
        return gi_interval_empty();
    }
    if (numerator == 0) {
        return gi_interval_point(0.0);
    }

    const gi_pi_constants *pi = gi_get_pi_constants();
    MPFR_DECL_INIT(factor, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(divisor, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(value_lo, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(value_hi, GI_MPFR_PRECISION);

    mpfr_set_sj(factor, numerator, MPFR_RNDN);
    mpfr_set_sj(divisor, denominator, MPFR_RNDN);

    if (numerator < 0) {
        mpfr_mul(value_lo, pi->pi_hi, factor, MPFR_RNDD);
        mpfr_mul(value_hi, pi->pi_lo, factor, MPFR_RNDU);
    } else {
        mpfr_mul(value_lo, pi->pi_lo, factor, MPFR_RNDD);
        mpfr_mul(value_hi, pi->pi_hi, factor, MPFR_RNDU);
    }
    mpfr_div(value_lo, value_lo, divisor, MPFR_RNDD);
    mpfr_div(value_hi, value_hi, divisor, MPFR_RNDU);

    const double lo = mpfr_get_d(value_lo, MPFR_RNDD);
    const double hi = mpfr_get_d(value_hi, MPFR_RNDU);
    return gi_interval_make(lo, hi);
}

gi_interval gi_trans_pow_positive_integer_base(
    uint64_t base,
    gi_interval exponent)
{
    if (gi_interval_is_empty(exponent)) {
        return gi_interval_empty();
    }
    if (base == 0 || base > GI_MAX_EXACT_INTEGER_BASE) {
        return gi_interval_whole();
    }
    if (base == 1) {
        return gi_interval_point(1.0);
    }
    if (!isfinite(exponent.lo) || !isfinite(exponent.hi)) {
        return gi_interval_make(0.0, INFINITY);
    }

    MPFR_DECL_INIT(base_value, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(exponent_val, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(result, GI_MPFR_PRECISION);

    /* Every admitted base is exactly representable as binary64. */
    mpfr_set_d(base_value, (double)base, MPFR_RNDN);
    mpfr_set_d(exponent_val, exponent.lo, MPFR_RNDN);
    const int inexact = mpfr_pow(result, base_value, exponent_val, MPFR_RNDD);
    const double lo = mpfr_get_d(result, MPFR_RNDD);

    double hi;
    if (exponent.lo == exponent.hi) {
        if (inexact < 0 && mpfr_regular_p(result)) {
            mpfr_nextabove(result);
        } else if (inexact != 0) {
            mpfr_pow(result, base_value, exponent_val, MPFR_RNDU);
        }
        hi = mpfr_get_d(result, MPFR_RNDU);
    } else {
        mpfr_set_d(exponent_val, exponent.hi, MPFR_RNDN);
        mpfr_pow(result, base_value, exponent_val, MPFR_RNDU);
        hi = mpfr_get_d(result, MPFR_RNDU);
    }
    return gi_interval_make(lo, hi);
}

/* Tupper §§3.2.10–3.2.14: outward endpoint bounds on monotone sections.
 * Callers intersect the value domain; evaluator metadata retains partial domains.
 */
static gi_interval gi_trans_monotone(
    gi_interval x,
    int (*operation)(mpfr_ptr, mpfr_srcptr, mpfr_rnd_t),
    bool decreasing,
    bool normalize_zero)
{
    if (gi_interval_is_empty(x)) {
        return gi_interval_empty();
    }
    if (x.lo == x.hi && signbit(x.lo) == signbit(x.hi)) {
        return gi_mpfr_unary_point_bounds(x.lo, operation, normalize_zero);
    }

    MPFR_DECL_INIT(input, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(output, GI_MPFR_PRECISION);

    mpfr_set_d(input, decreasing ? x.hi : x.lo, MPFR_RNDN);
    operation(output, input, MPFR_RNDD);
    double lo = mpfr_get_d(output, MPFR_RNDD);

    mpfr_set_d(input, decreasing ? x.lo : x.hi, MPFR_RNDN);
    operation(output, input, MPFR_RNDU);
    double hi = mpfr_get_d(output, MPFR_RNDU);

    if (normalize_zero) {
        if (lo == 0.0) {
            lo = 0.0;
        }
        if (hi == 0.0) {
            hi = 0.0;
        }
    }
    return gi_interval_make(lo, hi);
}

gi_interval gi_trans_cbrt(gi_interval x)
{
    return gi_trans_monotone(x, mpfr_cbrt, false, false);
}

gi_interval gi_trans_exp(gi_interval x)
{
    return gi_trans_monotone(x, mpfr_exp, false, true);
}

gi_interval gi_trans_ln(gi_interval x)
{
    if (gi_interval_is_empty(x) || x.hi <= 0.0) {
        return gi_interval_empty();
    }
    x.lo = fmax(x.lo, 0.0);
    return gi_trans_monotone(x, mpfr_log, false, true);
}

gi_interval gi_trans_log10(gi_interval x)
{
    if (gi_interval_is_empty(x) || x.hi <= 0.0) {
        return gi_interval_empty();
    }
    x.lo = fmax(x.lo, 0.0);
    return gi_trans_monotone(x, mpfr_log10, false, true);
}

gi_interval gi_trans_sinh(gi_interval x)
{
    return gi_trans_monotone(x, mpfr_sinh, false, true);
}

gi_interval gi_trans_cosh(gi_interval x)
{
    x = gi_interval_abs(x);
    return gi_trans_monotone(x, mpfr_cosh, false, true);
}

gi_interval gi_trans_tanh(gi_interval x)
{
    return gi_trans_monotone(x, mpfr_tanh, false, true);
}

gi_interval gi_trans_asin(gi_interval x)
{
    x = gi_interval_intersect(x, gi_interval_make(-1.0, 1.0));
    return gi_trans_monotone(x, mpfr_asin, false, true);
}

gi_interval gi_trans_acos(gi_interval x)
{
    x = gi_interval_intersect(x, gi_interval_make(-1.0, 1.0));
    return gi_trans_monotone(x, mpfr_acos, true, true);
}

gi_interval gi_trans_asinh(gi_interval x)
{
    return gi_trans_monotone(x, mpfr_asinh, false, true);
}

gi_interval gi_trans_acosh(gi_interval x)
{
    x = gi_interval_intersect(x, gi_interval_make(1.0, INFINITY));
    return gi_trans_monotone(x, mpfr_acosh, false, true);
}

gi_interval gi_trans_atanh(gi_interval x)
{
    if (gi_interval_is_empty(x) || x.hi <= -1.0 || x.lo >= 1.0) {
        return gi_interval_empty();
    }
    x = gi_interval_intersect(x, gi_interval_make(-1.0, 1.0));
    return gi_trans_monotone(x, mpfr_atanh, false, true);
}

gi_interval gi_trans_atan(gi_interval x)
{
    return gi_trans_monotone(x, mpfr_atan, false, true);
}

gi_interval gi_trans_log2(gi_interval x)
{
    if (gi_interval_is_empty(x) || x.hi <= 0.0) {
        return gi_interval_empty();
    }
    x.lo = fmax(x.lo, 0.0);
    return gi_trans_monotone(x, mpfr_log2, false, true);
}

static void gi_atan2_include_point(
    double y,
    double x,
    mpfr_t range_lo,
    mpfr_t range_hi,
    const gi_pi_constants *pi,
    bool *has_value)
{
    if (x == 0.0 && y == 0.0) {
        return;
    }

    MPFR_DECL_INIT(x_value, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(y_value, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(point_lo, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(point_hi, GI_MPFR_PRECISION);

    if (x < 0.0 && y == 0.0) {
        mpfr_set(point_lo, pi->pi_lo, MPFR_RNDD);
        mpfr_set(point_hi, pi->pi_hi, MPFR_RNDU);
    } else {
        mpfr_set_d(x_value, x, MPFR_RNDN);
        mpfr_set_d(y_value, y, MPFR_RNDN);
        const int inexact = mpfr_atan2(point_lo, y_value, x_value, MPFR_RNDD);
        /* MPFR's ternary result distinguishes an exact value from a lower
         * rounded neighbour. At the same precision its successor is exactly
         * the upward-rounded bound; exact results must not be widened. */
        mpfr_set(point_hi, point_lo, MPFR_RNDN);
        if (inexact < 0) {
            mpfr_nextabove(point_hi);
        }
    }

    if (!*has_value) {
        mpfr_set(range_lo, point_lo, MPFR_RNDD);
        mpfr_set(range_hi, point_hi, MPFR_RNDU);
        *has_value = true;
    } else {
        gi_mpfr_min_into(range_lo, point_lo);
        gi_mpfr_max_into(range_hi, point_hi);
    }
}

gi_interval gi_trans_atan2(gi_interval y, gi_interval x)
{
    if (gi_interval_is_empty(x) || gi_interval_is_empty(y)) {
        return gi_interval_empty();
    }
    if (x.lo == 0.0 && x.hi == 0.0 && y.lo == 0.0 && y.hi == 0.0) {
        return gi_interval_empty();
    }

    const gi_pi_constants *pi = gi_get_pi_constants();
    if (x.lo < 0.0 && y.lo < 0.0 && y.hi >= 0.0) {
        return gi_interval_make(pi->neg_pi_lo, pi->pos_pi_hi);
    }

    bool has_value = false;
    MPFR_DECL_INIT(range_lo, GI_MPFR_PRECISION);
    MPFR_DECL_INIT(range_hi, GI_MPFR_PRECISION);

    gi_atan2_include_point(y.lo, x.lo, range_lo, range_hi, pi, &has_value);
    /* A singleton rectangle has one corner. The origin and branch-cut
     * checks above, and the helper's +pi negative-axis convention, still apply. */
    if (x.lo != x.hi || y.lo != y.hi) {
        gi_atan2_include_point(y.hi, x.lo, range_lo, range_hi, pi, &has_value);
        gi_atan2_include_point(y.lo, x.hi, range_lo, range_hi, pi, &has_value);
        gi_atan2_include_point(y.hi, x.hi, range_lo, range_hi, pi, &has_value);
        if (x.lo <= 0.0 && 0.0 <= x.hi) {
            gi_atan2_include_point(y.lo, 0.0, range_lo, range_hi, pi, &has_value);
            gi_atan2_include_point(y.hi, 0.0, range_lo, range_hi, pi, &has_value);
        }
        if (y.lo <= 0.0 && 0.0 <= y.hi) {
            gi_atan2_include_point(0.0, x.lo, range_lo, range_hi, pi, &has_value);
            gi_atan2_include_point(0.0, x.hi, range_lo, range_hi, pi, &has_value);
        }
    }

    if (!has_value) {
        return gi_interval_empty();
    }
    double lo = mpfr_get_d(range_lo, MPFR_RNDD);
    double hi = mpfr_get_d(range_hi, MPFR_RNDU);
    if (lo == 0.0) {
        lo = 0.0;
    }
    if (hi == 0.0) {
        hi = 0.0;
    }
    return gi_interval_make(lo, hi);
}

#if GI_USE_CORE_MATH_TRIG
/* Only substitute finite ordinary endpoint calls. The interval proof and
 * extrema/pole checks belong to the caller, not the point implementation. */
static bool gi_core_math_trig_endpoints(
    gi_interval x, bool sine, gi_interval *left, gi_interval *right)
{
    if (fabs(x.lo) < 0x1p-100 || fabs(x.hi) < 0x1p-100 ||
        fabs(x.lo) > 0x1p20 || fabs(x.hi) > 0x1p20) {
        return false;
    }
    fenv_t saved;
    if (feholdexcept(&saved) != 0) {
        return false;
    }
    double (*const point)(double) = sine ? gi_cr_sin : gi_cr_cos;
    double al, bl, ah, bh;
    const bool single = x.lo == x.hi;
    bool success = false;
    if (fesetround(FE_DOWNWARD) == 0) {
        al = point(x.lo);
        bl = single ? al : point(x.hi);
        if (fesetround(FE_UPWARD) == 0) {
            ah = point(x.lo);
            bh = single ? ah : point(x.hi);
            success = true;
        }
    }
    if (fesetenv(&saved) != 0 || !success) {
        return false;
    }
    *left = gi_interval_make(al, ah);
    *right = gi_interval_make(bl, bh);
    return true;
}
#endif

static gi_interval gi_trans_sin_or_cos(gi_interval x, bool sine)
{
    int (*const op)(mpfr_ptr, mpfr_srcptr, mpfr_rnd_t) = sine ? mpfr_sin : mpfr_cos;

    if (gi_interval_is_empty(x)) {
        return gi_interval_empty();
    }
    /* Every finite singleton is imported exactly by the directed point path.
     * For nonsingletons the outward width check may saturate safely.
     * Reaching phase checks implies width < 2*pi: binary64 spacing bounds the
     * endpoints even across the 2^55 binade (whose predecessor gap is 4). */
    if (!isfinite(x.lo) || !isfinite(x.hi)) {
        return gi_trans_full_unit_range();
    }
    if (x.lo == x.hi) {
#if GI_USE_CORE_MATH_TRIG
        gi_interval left, right;
        if (gi_core_math_trig_endpoints(x, sine, &left, &right)) {
            return left;
        }
#endif
        return gi_mpfr_unary_point_bounds(x.lo, op, false);
    }

    bool contains_max;
    bool contains_min;
    unsigned int quadrant_mask = 0u;
    bool full_period = false;

    if (gi_fast_quadrant_scan(x, &quadrant_mask, &full_period)) {
        if (full_period) {
            return gi_trans_full_unit_range();
        }
        if (sine) {
            contains_max = (quadrant_mask & GI_QUADRANT_SIN_MAX) != 0u;
            contains_min = (quadrant_mask & GI_QUADRANT_SIN_MIN) != 0u;
        } else {
            contains_max = (quadrant_mask & GI_QUADRANT_COS_MAX) != 0u;
            contains_min = (quadrant_mask & GI_QUADRANT_COS_MIN) != 0u;
        }
    } else {
        const gi_pi_constants *pi = gi_get_pi_constants();
        MPFR_DECL_INIT(arg_lo, GI_MPFR_PRECISION);
        MPFR_DECL_INIT(arg_hi, GI_MPFR_PRECISION);
        MPFR_DECL_INIT(width, GI_MPFR_PRECISION);

        mpfr_set_d(arg_lo, x.lo, MPFR_RNDN);
        mpfr_set_d(arg_hi, x.hi, MPFR_RNDN);
        mpfr_sub(width, arg_hi, arg_lo, MPFR_RNDU);
        if (mpfr_cmp(width, pi->two_pi_lo) >= 0) {
            return gi_trans_full_unit_range();
        }
        if (sine) {
            contains_max = gi_interval_maybe_contains_sine_phase(x, 1, pi);
            contains_min = gi_interval_maybe_contains_sine_phase(x, -1, pi);
        } else {
            contains_max = gi_interval_maybe_contains_cosine_phase(x, 1, pi);
            contains_min = gi_interval_maybe_contains_cosine_phase(x, -1, pi);
        }
    }

    if (contains_min && contains_max) {
        return gi_trans_full_unit_range();
    }

    gi_interval end_lo, end_hi;
#if GI_USE_CORE_MATH_TRIG
    if (!gi_core_math_trig_endpoints(x, sine, &end_lo, &end_hi))
#endif
    {
        end_lo = gi_mpfr_unary_point_bounds(x.lo, op, false);
        end_hi = gi_mpfr_unary_point_bounds(x.hi, op, false);
    }

    const double lo = contains_min ? -1.0 : gi_double_min_signed(end_lo.lo, end_hi.lo);
    const double hi = contains_max ? 1.0 : gi_double_max_signed(end_lo.hi, end_hi.hi);
    return gi_interval_make(lo, hi);
}

gi_interval gi_trans_sin(gi_interval x)
{
    return gi_trans_sin_or_cos(x, true);
}

gi_interval gi_trans_cos(gi_interval x)
{
    return gi_trans_sin_or_cos(x, false);
}

gi_interval gi_trans_tan(gi_interval x)
{
    if (gi_interval_is_empty(x)) {
        return gi_interval_empty();
    }
    if (gi_trans_requires_fallback_range(x) || gi_interval_maybe_contains_tangent_pole(x)) {
        return gi_interval_whole();
    }
    return gi_trans_monotone(x, mpfr_tan, false, false);
}

gi_bool_interval gi_trans_tan_defined(gi_interval x)
{
    if (gi_interval_is_empty(x)) {
        return gi_bool_make(false, false);
    }
    if (gi_trans_requires_fallback_range(x) || gi_interval_maybe_contains_tangent_pole(x)) {
        return gi_bool_make(false, true);
    }
    return gi_bool_make(true, true);
}
