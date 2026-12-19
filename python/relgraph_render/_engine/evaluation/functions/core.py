# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast
import sys
from relgraph_eval import dispatch as _shared_dispatch
from typing import cast as cast

from ...formulas.exact_constants import (
    _exact_rational_pi_value as _exact_rational_pi_value,
    _half_integer_pi_value as _half_integer_pi_value,
    _preflight as _exact_phase_preflight,
)
from fractions import Fraction as _CertificateFraction
from math import isfinite as _certificate_isfinite


from .sinc import _inverse_sinc_eval_set as _inverse_sinc_eval_set
from .discrete import _integer_function_eval_set as _integer_function_eval_set
from ..polar_projection import _evaluate_polar_projection
from ..linear_rational import _linear_rational_plan as _linear_rational_plan
from ..literals import _constant_literal_interval as _constant_literal_interval

from relgraph_render._engine.evaluation.context import (
    _CACHE_MISSING as _CACHE_MISSING,
    _EvalResult as _EvalResult,
    _EvalSet as _EvalSet,
    _IntervalOps as _IntervalOps,
    _POINT_EVAL_CACHE_MAX_ENTRIES as _POINT_EVAL_CACHE_MAX_ENTRIES,
    _SOURCE_PREPARATION_MAX_ENTRIES as _SOURCE_PREPARATION_MAX_ENTRIES,
)

from relgraph_render._engine.formulas.model import (
    _ast_equivalent as _ast_equivalent,
    _constant_integer as _constant_integer,
    _constant_rational_exponent as _constant_rational_exponent,
    _positive_variable_base_power as _positive_variable_base_power,
    _zero_constant_base_power as _zero_constant_base_power,
    _equal_operand_power as _equal_operand_power,
    _exact_direct_signed_pi as _exact_direct_signed_pi,
    _exact_named_constant_binary64_interval as _exact_named_constant_binary64_interval,
    _expr_source as _expr_source,
    _expression_cache_key as _expression_cache_key,
    _inverse_sinc_phase as _inverse_sinc_phase,
    _positive_integer_literal_base_value as _positive_integer_literal_base_value,
    _uses_bounded_literal_power as _uses_bounded_literal_power,
)


from relgraph_render._engine.intervals.core import (
    _bool_is_true as _bool_is_true,
    _interval_cache_key as _interval_cache_key,
)

from relgraph_render._engine.intervals.kernel import _CInterval as _CInterval


def _periodic_source_preflight(node: ast.AST, ops: _IntervalOps) -> int | None:
    # Only finalized relation-owned AST identities admit source preparation.
    # Raw/custom helper owners retain the original validation and first errors.
    eligible = (
        type(ops) is _IntervalOps
        and ops._source_preparation_nodes.get(id(node)) is node
    )
    if not eligible:
        return _exact_phase_preflight((node,), "pi", derived=True)
    ops.cooperate()
    cached = ops._trig_source_preflight
    if node in cached:
        return cached[node]
    result = _exact_phase_preflight((node,), "pi", derived=True)
    # Reentry may have reconfigured the source owner. Never insert a result
    # under a registry that no longer owns exactly this immutable input.
    if ops._source_preparation_nodes.get(id(node)) is node:
        cached = ops._trig_source_preflight
        if len(cached) >= _SOURCE_PREPARATION_MAX_ENTRIES:
            cached.clear()
        cached[node] = result
    return result


def _exact_periodic_value(
    node: ast.AST,
    name: str,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    cache: dict[str, _EvalResult] | None = None,
) -> float | None:
    # A fresh cache belongs to exactly this rectangle/context. Never infer a
    # rational from a chosen range-set branch or from pi's rounded endpoints.
    existing = _half_integer_pi_value(node, name)
    if existing is not None:
        return existing
    local_cache: dict[str, _EvalResult] = {} if cache is None else cache

    def singleton(candidate: ast.AST) -> _CertificateFraction | None:
        if ops._eval_set_scope is None:
            known = ops.cached_eval_set(
                candidate, ops.expression_dependency(candidate), x, y
            )
            if known is not None and _bool_is_true(known.defined) and known.branches:
                first = known.branches[0].interval.lo
                if _certificate_isfinite(first) and all(
                    _bool_is_true(b.defined) and b.interval.lo == first == b.interval.hi
                    for b in known.branches
                ):
                    return _CertificateFraction.from_float(first)
                # A failed optional certificate need not repeat the already
                # evaluated whole-box set through a second numerical path.
                return None
            if known is not None:
                return None
        result = _eval_expr(candidate, x, y, ops, cache=local_cache)
        interval = result.interval
        if (
            _bool_is_true(result.defined)
            and interval.lo == interval.hi
            and _certificate_isfinite(interval.lo)
        ):
            return _CertificateFraction.from_float(interval.lo)
        return None

    return _exact_rational_pi_value(
        node,
        name,
        singleton,
        derived_preflight=lambda phase: _periodic_source_preflight(phase, ops),
    )


_LOCAL_EVAL_CACHE_MAX_ENTRIES = 2048


class _LocalEvalCache(dict[str, _EvalResult]):
    """Disposable scalar results for one box or point, without owner-cache reuse."""

    def __setitem__(self, key: str, value: _EvalResult) -> None:
        if len(self) >= _LOCAL_EVAL_CACHE_MAX_ENTRIES and key not in self:
            self.clear()
        super().__setitem__(key, value)


def _eval_expr(
    node: ast.AST,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    cache: dict[str, _EvalResult] | None = None,
) -> _EvalResult:
    ops.cooperate()
    cache_key: str | None = None
    if cache is not None:
        # Point witnesses may contain equivalent subtrees represented by
        # different AST objects, so use the structural key rather than identity.
        cache_key = _expression_cache_key(node)
        cached = cache.get(cache_key, _CACHE_MISSING)
        if cached is not _CACHE_MISSING:
            return cast(_EvalResult, cached)
    shared_key = None
    if (
        cache is not None
        and not isinstance(cache, _LocalEvalCache)
        and not isinstance(node, (ast.Name, ast.Constant))
    ):
        # Across witnesses, reuse only coordinate-independent results or the
        # exact interval of the sole dependency. Node identity preserves all
        # authored annotations; the full result keeps domain/continuity flags.
        dependency = ops.expression_dependency(node)
        if dependency == "constant":
            shared_key = (node,)
        elif dependency == "x":
            shared_key = (node, *_interval_cache_key(x))
        elif dependency == "y":
            shared_key = (node, *_interval_cache_key(y))
        if shared_key is not None:
            shared = ops._point_eval_cache.get(shared_key, _CACHE_MISSING)
            if shared is not _CACHE_MISSING:
                ops._record_cache_hit("eval_point")
                cache[cast(str, cache_key)] = cast(_EvalResult, shared)
                return cast(_EvalResult, shared)
            ops._record_cache_miss("eval_point")
    if ops._profile_activity_stage is not None:
        ops.record_profile_expression(node)
    value = _eval_expr_uncached(node, x, y, ops, cache=cache)
    if shared_key is not None:
        if len(ops._point_eval_cache) >= _POINT_EVAL_CACHE_MAX_ENTRIES:
            ops._point_eval_cache.clear()
        ops._point_eval_cache[shared_key] = value
    if cache_key is not None:
        cast(dict[str, _EvalResult], cache)[cache_key] = value
    return value


def _eval_expr_uncached(
    node: ast.AST,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    cache: dict[str, _EvalResult] | None,
) -> _EvalResult:
    return _shared_dispatch._eval_expr_uncached(
        node,
        x,
        y,
        ops,
        cache=cache,
        host=cast(_shared_dispatch.DispatchHost, sys.modules[__name__]),
    )


def _eval_expr_set(
    node: ast.AST, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _EvalSet:
    ops.cooperate()
    dependency = ops.expression_dependency(node)
    cached = ops.cached_eval_set(node, dependency, x, y)
    if cached is not None:
        return cached
    value = None
    if (
        type(ops) is _IntervalOps
        and ops._polar_projections
        and ops._eval_set_scope is None
    ):
        plan = ops._polar_projections.get(node)
        if plan is not None:
            value = _evaluate_polar_projection(
                plan, x, y, ops, lambda phase: _eval_expr_set(phase, x, y, ops)
            )
    if value is None:
        value = _eval_expr_set_uncached(node, x, y, ops)
    ops.store_eval_set(node, dependency, x, y, value)
    return value


def _eval_expr_set_uncached(
    node: ast.AST,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _EvalSet:
    return _shared_dispatch._eval_expr_set_uncached(
        node,
        x,
        y,
        ops,
        host=cast(_shared_dispatch.DispatchHost, sys.modules[__name__]),
    )
