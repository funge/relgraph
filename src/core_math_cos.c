/* Copyright (c) 2026 John Funge
 * SPDX-License-Identifier: AGPL-3.0-only
 */
#include "core_math_trig.h"

#if GI_USE_CORE_MATH_TRIG
#define cr_cos gi_cr_cos
/* The pinned source intentionally uses Clang's _BitInt in C11. */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wbit-int-extension"
#include "third_party/core-math/cos.c"
#pragma clang diagnostic pop
#else
typedef int gi_core_math_cos_disabled;
#endif
