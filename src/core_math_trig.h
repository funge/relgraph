/* Copyright (c) 2026 John Funge
 * SPDX-License-Identifier: AGPL-3.0-only
 */
#ifndef RELGRAPH_CORE_MATH_H
#define RELGRAPH_CORE_MATH_H

/* Keep this target list narrow until each consumer configuration is checked. */
#if defined(__APPLE__) && defined(__aarch64__)
#include <TargetConditionals.h>
#endif
#if defined(__APPLE__) && defined(__aarch64__) && defined(TARGET_OS_OSX) && TARGET_OS_OSX
#define GI_USE_CORE_MATH_TRIG 1
__attribute__((visibility("hidden"))) double gi_cr_sin(double);
__attribute__((visibility("hidden"))) double gi_cr_cos(double);
#else
#define GI_USE_CORE_MATH_TRIG 0
#endif

#endif
