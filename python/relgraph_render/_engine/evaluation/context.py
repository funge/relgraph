# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from relgraph_eval.operations import (
    _ResultFactory as _ResultFactory,
    _SetFactory as _SetFactory,
)


from relgraph_eval.values import (
    _ChartDomain as _ChartDomain,
    _AffineCoordinate as _AffineCoordinate,
    _IntervalAffine as _IntervalAffine,
    _ReciprocalAffineCoordinate as _ReciprocalAffineCoordinate,
    _QuadraticCoordinate as _QuadraticCoordinate,
    _EvalResult as _EvalResult,
    _EvalSet as _EvalSet,
)


import ast
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Generator

from .branches import _BRANCH_SITE_MAX_ENTRIES
from .polar_projection import _PolarProjection, _polar_projection

from relgraph_render._engine.formulas.model import (
    _Formula,
    _bounded_numeric_constant,
    _expression_cache_key,
)

from relgraph_render._engine.intervals.core import (
    _IntervalCover,
    _interval_cache_key,
    _periodic_interval_cover_uncached,
)

from relgraph_render._engine.intervals.kernel import (
    _CInterval,
)

from relgraph_render._engine.intervals.core import _IntervalOps as _NumericIntervalOps
from relgraph_render._engine.intervals.polynomial_bounds import _PolynomialChargeTrace


_INTERVAL_OPS_CACHE_MAX_ENTRIES = 65536

_POINT_EVAL_CACHE_MAX_ENTRIES = 8192

_RELATION_ABSENCE_CACHE_MAX_ENTRIES = 1024

_SOURCE_PREPARATION_MAX_ENTRIES = 256
_SOURCE_PREPARATION_MAX_NODES = 4096

_CACHE_MISSING = object()


@dataclass(frozen=True)
class _PolynomialUnaryEntry:
    """Degree-four normalized-square coefficients, never an attempt or proof."""

    function: str
    input_bits: bytes
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    charges: bytes


@dataclass
class _PolynomialUnaryCache:
    native_owner: object
    entries: dict[ast.AST, _PolynomialUnaryEntry] = field(default_factory=dict)


@dataclass(frozen=True)
class _QuotientSourceStep:
    operation: str
    scalar: Fraction | None = None


@dataclass(frozen=True)
class _QuotientSourceCandidate:
    node: ast.BinOp
    numerator: ast.AST
    denominator: ast.AST
    simple: tuple[_QuotientSourceStep, ...] | None
    nonzero_scalar: bool


@dataclass(frozen=True)
class _QuotientSourcePreparation:
    roots: tuple[ast.AST, ...]
    candidates: tuple[_QuotientSourceCandidate, ...]
    conditional: bool
    legacy_feature: bool


def _proof_numeric_constant(
    node: ast.AST, cache: dict[ast.AST, Fraction | None] | None = None
) -> Fraction | None:
    """Recognize finalized source only; never retain a box or domain certificate."""
    if cache is None:
        return _bounded_numeric_constant(node)
    if node not in cache:
        value = _bounded_numeric_constant(node)
        if len(cache) >= _INTERVAL_OPS_CACHE_MAX_ENTRIES:
            cache.clear()
        cache[node] = value
    return cache[node]


def _semantic_quotient_key(node: ast.AST, x: _CInterval, y: _CInterval) -> str | None:
    """One immutable floor(a/p) meaning; only the abs guard is box-dependent.

    Called only outside binding scopes. Do not cache the selected key on an AST:
    the same source can need its abs numerator again on a later input box.
    """
    if (
        not isinstance(node, ast.Call)
        or not isinstance(node.func, ast.Name)
        or node.keywords
    ):
        return None
    if node.func.id == "mod" and len(node.args) == 2:
        numerator, period_node = node.args
    elif (
        node.func.id == "floor"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.BinOp)
        and isinstance(node.args[0].op, ast.Div)
    ):
        numerator, period_node = node.args[0].left, node.args[0].right
    else:
        return None

    sign = 1
    if isinstance(period_node, ast.UnaryOp) and isinstance(
        period_node.op, (ast.UAdd, ast.USub)
    ):
        sign = -1 if isinstance(period_node.op, ast.USub) else 1
        period_node = period_node.operand
    if (
        not isinstance(period_node, ast.Constant)
        or type(period_node.value) is not int
        or hasattr(period_node, "_graphing_exact_decimal_numerator")
        or hasattr(period_node, "_graphing_exact_decimal_denominator")
    ):
        # Retained decimal metadata takes precedence over value even on raw
        # integer-valued Constant nodes. It is outside this literal-only rule.
        return None
    period = sign * period_node.value
    # This deliberately bounded exact-integer rule does not recognize decimals,
    # computed periods or rounded equality of large source literals.
    if not 1 <= abs(period) <= 2**53 or (node.func.id == "floor" and period < 0):
        return None

    if (
        isinstance(numerator, ast.Call)
        and isinstance(numerator.func, ast.Name)
        and numerator.func.id == "abs"
        and len(numerator.args) == 1
        and not numerator.keywords
        and isinstance(numerator.args[0], ast.Name)
        and numerator.args[0].id in {"x", "y"}
    ):
        coordinate = numerator.args[0]
        interval = x if coordinate.id == "x" else y
        if (
            math.isfinite(interval.lo)
            and math.isfinite(interval.hi)
            and 0 <= interval.lo <= interval.hi
        ):
            numerator = coordinate
    # Distinct namespace; preserve exact decimal provenance in the numerator.
    return f"semantic-quotient:{abs(period)}:{_expression_cache_key(numerator)}"


class _IntervalOps(_NumericIntervalOps):
    def __init__(
        self,
        library_path: str | os.PathLike[str] | None = None,
        *,
        track_operator_stats: bool = False,
        track_section_search_stats: bool = False,
        track_chart_loss_stats: bool = False,
        track_phase_profile: bool = False,
        track_phase_activity: bool = False,
        record_periodic_sample_points: bool = False,
    ) -> None:
        super().__init__(library_path)
        self._operator_section_counters: dict[str, _OperatorSectionCounter] | None = (
            {} if track_operator_stats else None
        )
        self._section_search_counters: dict[str, _SectionSearchCounter] | None = (
            {} if track_section_search_stats else None
        )
        self._chart_loss_counters: (
            dict[tuple[str, str, str], _ChartLossCounter] | None
        ) = {} if track_chart_loss_stats else None
        self._phase_profile_counters: dict[str, _PhaseProfileCounter] | None = (
            {} if track_phase_profile else None
        )
        self._classification_probe: _ClassificationProbe | None = None
        self._track_phase_activity = track_phase_activity
        self._profile_activity_stage: str | None = None
        self._periodic_sample_points: list[tuple[float, float]] | None = (
            [] if record_periodic_sample_points else None
        )
        self._cache_counters = {
            "cos": _CacheCounter(),
            "eval_constant": _CacheCounter(),
            "eval_point": _CacheCounter(),
            "eval_x": _CacheCounter(),
            "eval_y": _CacheCounter(),
            "periodic_cover": _CacheCounter(),
            "pi_multiple": _CacheCounter(),
            "relation_absence": _CacheCounter(),
            "sin": _CacheCounter(),
        }
        self._cos_cache: dict[tuple[str, str], _CInterval] = {}
        self._eval_set_caches: dict[str, dict[tuple[object, ...], _EvalSet]] = {
            "eval_constant": {},
            "eval_x": {},
            "eval_y": {},
        }
        # Relations own finalized immutable ASTs. These bounded caches retain
        # source preparation only; all numerical certificates remain box-local.
        self._source_preparation_nodes: dict[int, ast.AST] = {}
        self._literal_intervals: dict[
            tuple[type, int | str, int | None, int | None],
            tuple[float, float, float | None],
        ] = {}
        self._rational_source_declines: set[ast.AST] = set()
        self._trig_source_preflight: dict[ast.AST, int | None] = {}
        self._polar_projections: dict[ast.AST, _PolarProjection] = {}
        self._piece_source_admission: dict[
            tuple[tuple[ast.AST, ...], bool], tuple[bool, bool]
        ] = {}
        self._quotient_source_preparation: dict[
            tuple[ast.AST, ...], _QuotientSourcePreparation
        ] = {}
        self._proof_numeric_constants: dict[ast.AST, Fraction | None] = {}
        self._proof_source_fits: dict[tuple[str, ast.AST, ast.AST], bool] = {}
        self._expression_dependency_cache: dict[ast.AST, str] = {}
        self._repeated_eval_nodes: dict[ast.AST, ast.AST] = {}
        self._repeated_eval_sets: dict[
            ast.AST, tuple[tuple[str, str, str, str], _EvalSet]
        ] = {}
        self._polynomial_unary_cache: _PolynomialUnaryCache | None = None
        # Separate from the resettable table: callbacks cannot start another
        # recorder after reconfiguring source during an in-flight constructor.
        self._polynomial_unary_inflight: _PolynomialChargeTrace | None = None
        self._point_eval_cache: dict[tuple[object, ...], _EvalResult] = {}
        self._relation_absence_cache: dict[tuple[object, ...], bool] = {}
        # A failed broad monotonic trial is a cost decision, not a cached proof.
        # Later deep searches still use the bound on their own complete covers.
        self._monotonic_broad_attempted: set[tuple[ast.AST, ast.AST]] = set()
        # Cost-only admission ledger; never a cached box or truth certificate.
        self._mean_value_broad_attempted: set[tuple[ast.AST, ast.AST]] = set()
        self._eval_set_scope: _EvalSetScope | None = None
        self._branch_sites: dict[str, object] = {}
        self._factorial_cache: dict[tuple[str, str], _CInterval] = {}
        self._periodic_cover_cache: dict[tuple[object, ...], _IntervalCover] = {}
        self._pi_multiple_cache: dict[tuple[int, int], _CInterval] = {}
        self._sin_cache: dict[tuple[str, str], _CInterval] = {}
        self._sinc_root_cache: dict[int, tuple[float, float]] = {}

    def _record_cache_hit(self, name: str) -> None:
        self._cache_counters[name].hits += 1
        if self._classification_probe is not None:
            self._classification_probe.cache_counters.setdefault(
                name, _CacheCounter()
            ).hits += 1
            if self._profile_activity_stage is not None:
                key = (self._profile_activity_stage, name)
                self._classification_probe.phase_cache_counters.setdefault(
                    key,
                    _CacheCounter(),
                ).hits += 1

    def _record_cache_miss(self, name: str) -> None:
        self._cache_counters[name].misses += 1
        if self._classification_probe is not None:
            self._classification_probe.cache_counters.setdefault(
                name, _CacheCounter()
            ).misses += 1
            if self._profile_activity_stage is not None:
                key = (self._profile_activity_stage, name)
                self._classification_probe.phase_cache_counters.setdefault(
                    key,
                    _CacheCounter(),
                ).misses += 1

    def _store_cached_value[_Key, _Value](
        self, cache: dict[_Key, _Value], key: _Key, value: _Value
    ) -> None:
        if len(cache) >= _INTERVAL_OPS_CACHE_MAX_ENTRIES:
            cache.clear()
        cache[key] = value

    def record_phase_profile(self, name: str, elapsed_seconds: float) -> None:
        if self._classification_probe is not None:
            counter = self._classification_probe.phase_counters.setdefault(
                name,
                _PhaseProfileCounter(),
            )
            counter.calls += 1
            counter.elapsed_seconds += elapsed_seconds
        if self._phase_profile_counters is None:
            return
        counter = self._phase_profile_counters.setdefault(name, _PhaseProfileCounter())
        counter.calls += 1
        counter.elapsed_seconds += elapsed_seconds

    def phase_profile_enabled(self) -> bool:
        return (
            self._classification_probe is not None
            or self._phase_profile_counters is not None
        )

    def record_periodic_sample_point(self, x_value: float, y_value: float) -> None:
        if self._periodic_sample_points is not None:
            self._periodic_sample_points.append((x_value, y_value))

    def periodic_sample_points(self) -> tuple[tuple[float, float], ...]:
        if self._periodic_sample_points is None:
            return ()
        return tuple(self._periodic_sample_points)

    @contextmanager
    def profile_activity(self, stage: str) -> Generator[None, None, None]:
        if not self._track_phase_activity or self._classification_probe is None:
            yield
            return
        previous_stage = self._profile_activity_stage
        self._profile_activity_stage = stage
        try:
            yield
        finally:
            self._profile_activity_stage = previous_stage

    def record_profile_expression(self, node: ast.AST) -> None:
        if self._classification_probe is None or self._profile_activity_stage is None:
            return
        key = (self._profile_activity_stage, _profile_expression_name(node))
        self._classification_probe.phase_expression_counters[key] = (
            self._classification_probe.phase_expression_counters.get(key, 0) + 1
        )

    def phase_profile_stats(self) -> tuple[PhaseProfileStats, ...]:
        if self._phase_profile_counters is None:
            return ()
        return tuple(
            PhaseProfileStats(
                name=name,
                calls=counter.calls,
                elapsed_seconds=counter.elapsed_seconds,
            )
            for name, counter in sorted(self._phase_profile_counters.items())
        )

    def expression_dependency(self, node: ast.AST) -> str:
        dependency = self._expression_dependency_cache.get(node)
        if dependency is None:
            dependency = _expression_dependency_uncached(node, self)
            self._expression_dependency_cache[node] = dependency
        return dependency

    def record_operator_sections(
        self,
        name: str,
        section_count: int,
        *,
        noncontinuous_sections: int = 0,
        missing_chart_sections: int = 0,
    ) -> None:
        if self._classification_probe is not None:
            _update_operator_section_counter(
                self._classification_probe.operator_counters.setdefault(
                    name,
                    _OperatorSectionCounter(),
                ),
                section_count,
                noncontinuous_sections=noncontinuous_sections,
                missing_chart_sections=missing_chart_sections,
            )
        if self._operator_section_counters is not None:
            _update_operator_section_counter(
                self._operator_section_counters.setdefault(
                    name,
                    _OperatorSectionCounter(),
                ),
                section_count,
                noncontinuous_sections=noncontinuous_sections,
                missing_chart_sections=missing_chart_sections,
            )

    def operator_stats(self) -> tuple[OperatorStats, ...]:
        if self._operator_section_counters is None:
            return ()
        return tuple(
            OperatorStats(
                name=name,
                evaluations=counter.evaluations,
                output_sections=counter.output_sections,
                split_evaluations=counter.split_evaluations,
                noncontinuous_sections=counter.noncontinuous_sections,
                missing_chart_sections=counter.missing_chart_sections,
                max_sections=counter.max_sections,
            )
            for name, counter in sorted(self._operator_section_counters.items())
        )

    def record_chart_loss(
        self,
        name: str,
        expression: str,
        reason: str,
        *,
        sections: int = 1,
    ) -> None:
        if self._chart_loss_counters is None:
            return
        counter = self._chart_loss_counters.setdefault(
            (name, expression, reason),
            _ChartLossCounter(),
        )
        counter.sections += sections

    @property
    def chart_loss_enabled(self) -> bool:
        return self._chart_loss_counters is not None

    def chart_loss_stats(self) -> tuple[ChartLossStats, ...]:
        if self._chart_loss_counters is None:
            return ()
        return tuple(
            ChartLossStats(
                name=name,
                expression=expression,
                reason=reason,
                sections=counter.sections,
            )
            for (name, expression, reason), counter in sorted(
                self._chart_loss_counters.items(),
                key=lambda item: (-item[1].sections, item[0]),
            )
        )

    def record_section_search(
        self,
        name: str | None,
        *,
        proven_absent: bool,
        processed_boxes: int,
        split_boxes: int,
        stop_reason: str,
    ) -> None:
        if name is None:
            return
        if self._classification_probe is not None:
            _update_section_search_counter(
                self._classification_probe.section_search_counters.setdefault(
                    name,
                    _SectionSearchCounter(),
                ),
                proven_absent=proven_absent,
                processed_boxes=processed_boxes,
                split_boxes=split_boxes,
                stop_reason=stop_reason,
            )
        if self._section_search_counters is not None:
            _update_section_search_counter(
                self._section_search_counters.setdefault(name, _SectionSearchCounter()),
                proven_absent=proven_absent,
                processed_boxes=processed_boxes,
                split_boxes=split_boxes,
                stop_reason=stop_reason,
            )

    def begin_classification_probe(self) -> _ClassificationProbe:
        if self._classification_probe is not None:
            raise RuntimeError("classification probes cannot be nested")
        probe = _ClassificationProbe()
        self._classification_probe = probe
        return probe

    def end_classification_probe(self, probe: _ClassificationProbe) -> None:
        if self._classification_probe is not probe:
            raise RuntimeError("classification probe is not active")
        self._classification_probe = None

    def section_search_stats(self) -> tuple[SectionSearchStats, ...]:
        if self._section_search_counters is None:
            return ()
        return tuple(
            SectionSearchStats(
                name=name,
                attempts=counter.attempts,
                proven_absent=counter.proven_absent,
                inconclusive=counter.inconclusive,
                processed_boxes=counter.processed_boxes,
                split_boxes=counter.split_boxes,
                box_budget_exhaustions=counter.box_budget_exhaustions,
                depth_limit_exhaustions=counter.depth_limit_exhaustions,
                unsplittable_exhaustions=counter.unsplittable_exhaustions,
                max_processed_boxes=counter.max_processed_boxes,
            )
            for name, counter in sorted(self._section_search_counters.items())
        )

    def cache_stats(self) -> tuple[CacheStats, ...]:
        sizes = {
            "cos": len(self._cos_cache),
            "eval_constant": len(self._eval_set_caches["eval_constant"]),
            "eval_point": len(self._point_eval_cache),
            "eval_x": len(self._eval_set_caches["eval_x"]),
            "eval_y": len(self._eval_set_caches["eval_y"]),
            "eval_repeated": len(self._repeated_eval_sets),
            "factorial": len(self._factorial_cache),
            "periodic_cover": len(self._periodic_cover_cache),
            "pi_multiple": len(self._pi_multiple_cache),
            "relation_absence": len(self._relation_absence_cache),
            "sin": len(self._sin_cache),
        }
        return tuple(
            CacheStats(
                name=name,
                hits=counter.hits,
                misses=counter.misses,
                size=sizes[name],
            )
            for name, counter in sorted(self._cache_counters.items())
        )

    def configure_repeated_evaluation(self, formula: _Formula) -> None:
        """Tupper §4.5: retain one exact-input value per repeated xy expression.

        Discover structural/decimal identity once on the renderer's fixed AST.
        Unrepeated expressions and existing constant/x/y caches need no slots.
        Conditional bindings always take precedence and use their isolated cache.
        """
        # These ASTs are finalized by formula construction. Arbitrary raw AST
        # helper calls are deliberately ineligible for identity-based admission.
        self._polynomial_unary_cache = None
        self._branch_sites.clear()
        self._mean_value_broad_attempted.clear()
        self._literal_intervals.clear()
        self._rational_source_declines.clear()
        self._trig_source_preflight.clear()
        self._polar_projections.clear()
        self._piece_source_admission.clear()
        self._quotient_source_preparation.clear()
        self._source_preparation_nodes.clear()
        oversized = False
        groups: dict[str, list[ast.AST]] = {}
        for relation in formula.constraints:
            for root in (relation.left, relation.right):
                for node in ast.walk(root):
                    if not oversized:
                        self._source_preparation_nodes[id(node)] = node
                        if (
                            len(self._source_preparation_nodes)
                            > _SOURCE_PREPARATION_MAX_NODES
                        ):
                            self._source_preparation_nodes.clear()
                            self._polar_projections.clear()
                            oversized = True
                        elif isinstance(node, ast.Call):
                            plan = _polar_projection(node)
                            if plan is not None:
                                self._polar_projections[node] = plan
                    if (
                        isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Call))
                        and self.expression_dependency(node) == "xy"
                    ):
                        groups.setdefault(_expression_cache_key(node), []).append(node)
        self._repeated_eval_nodes = {
            node: nodes[0]
            for nodes in groups.values()
            if len(nodes) > 1
            for node in nodes
        }
        self._repeated_eval_sets.clear()
        if self._repeated_eval_nodes:
            self._cache_counters["eval_repeated"] = _CacheCounter()

    def branch_site(
        self,
        node: ast.AST,
        *,
        x: _CInterval | None = None,
        y: _CInterval | None = None,
    ) -> object | None:
        """Stable semantic/structural identity; cached tokens are never reused."""
        sites = (
            self._branch_sites
            if self._eval_set_scope is None
            else self._eval_set_scope.branch_sites
        )
        key = _expression_cache_key(node)
        if len(key) > 16384:
            return None
        # Bindings can override coordinates, abs, division or period subtrees.
        # A separate scope namespace alone cannot justify semantic identities.
        if self._eval_set_scope is None and x is not None and y is not None:
            semantic_key = _semantic_quotient_key(node, x, y)
            if semantic_key is not None:
                key = semantic_key
        if len(key) > 16384:
            return None
        site = sites.get(key)
        if site is None and len(sites) < _BRANCH_SITE_MAX_ENTRIES:
            site = object()
            sites[key] = site
        return site

    def cached_eval_set(
        self,
        node: ast.AST,
        dependency: str,
        x: _CInterval,
        y: _CInterval,
    ) -> _EvalSet | None:
        if self._eval_set_scope is not None:
            bound = self._eval_set_scope.bindings.get(_expression_cache_key(node))
            if bound is not None:
                return bound
            return self._eval_set_scope.cache.get(
                (
                    _expression_cache_key(node),
                    *_interval_cache_key(x),
                    *_interval_cache_key(y),
                )
            )
        if dependency == "xy":
            representative = self._repeated_eval_nodes.get(node)
            if representative is None:
                return None
            key = (*_interval_cache_key(x), *_interval_cache_key(y))
            cached = self._repeated_eval_sets.get(representative)
            if cached is not None and cached[0] == key:
                self._record_cache_hit("eval_repeated")
                return cached[1]
            self._record_cache_miss("eval_repeated")
            return None
        cache_name = _eval_set_cache_name(dependency)
        if cache_name is None:
            return None
        key = _eval_set_cache_key(node, dependency, x, y)
        cache = self._eval_set_caches[cache_name]
        cached = cache.get(key, _CACHE_MISSING)
        if cached is _CACHE_MISSING:
            self._record_cache_miss(cache_name)
            return None
        self._record_cache_hit(cache_name)
        assert isinstance(cached, _EvalSet)
        return _reanchor_eval_set(cached, dependency, x, y)

    def store_eval_set(
        self,
        node: ast.AST,
        dependency: str,
        x: _CInterval,
        y: _CInterval,
        value: _EvalSet,
    ) -> None:
        if self._eval_set_scope is not None:
            self._eval_set_scope.cache[
                (
                    _expression_cache_key(node),
                    *_interval_cache_key(x),
                    *_interval_cache_key(y),
                )
            ] = value
            return
        if dependency == "xy":
            representative = self._repeated_eval_nodes.get(node)
            if representative is not None:
                key = (*_interval_cache_key(x), *_interval_cache_key(y))
                self._repeated_eval_sets[representative] = (key, value)
            return
        cache_name = _eval_set_cache_name(dependency)
        if cache_name is None:
            return
        key = _eval_set_cache_key(node, dependency, x, y)
        self._store_cached_value(self._eval_set_caches[cache_name], key, value)

    @contextmanager
    def bind_eval_sets(
        self, bindings: dict[str, _EvalSet]
    ) -> Generator[None, None, None]:
        """Isolate one conditional evaluation from every ordinary expression cache."""
        previous = self._eval_set_scope
        self._eval_set_scope = _EvalSetScope(bindings)
        try:
            yield
        finally:
            self._eval_set_scope = previous

    def factorial(self, x: _CInterval) -> _CInterval:
        key = _interval_cache_key(x)
        self._cache_counters.setdefault("factorial", _CacheCounter())
        cached = self._factorial_cache.get(key, _CACHE_MISSING)
        if cached is not _CACHE_MISSING:
            self._record_cache_hit("factorial")
            assert isinstance(cached, _CInterval)
            return cached
        self._record_cache_miss("factorial")
        value = super().factorial(x)
        self._store_cached_value(self._factorial_cache, key, value)
        return value

    def cos(self, x: _CInterval) -> _CInterval:
        key = _interval_cache_key(x)
        cached = self._cos_cache.get(key, _CACHE_MISSING)
        if cached is not _CACHE_MISSING:
            self._record_cache_hit("cos")
            assert isinstance(cached, _CInterval)
            return cached
        self._record_cache_miss("cos")
        value = super().cos(x)
        self._store_cached_value(self._cos_cache, key, value)
        return value

    def pi_multiple(self, numerator: int, denominator: int) -> _CInterval:
        key = (int(numerator), int(denominator))
        cached = self._pi_multiple_cache.get(key, _CACHE_MISSING)
        if cached is not _CACHE_MISSING:
            self._record_cache_hit("pi_multiple")
            assert isinstance(cached, _CInterval)
            return cached
        self._record_cache_miss("pi_multiple")
        value = super().pi_multiple(*key)
        self._store_cached_value(self._pi_multiple_cache, key, value)
        return value

    def periodic_interval_cover(
        self,
        value: _CInterval,
        *,
        phase_numerator: int,
        period_numerator: int,
        denominator: int,
        boundary_continuous: bool,
        max_sections: int,
        fallback_continuous: bool,
    ) -> _IntervalCover:
        key = (
            *_interval_cache_key(value),
            int(phase_numerator),
            int(period_numerator),
            int(denominator),
            bool(boundary_continuous),
            int(max_sections),
            bool(fallback_continuous),
        )
        cached = self._periodic_cover_cache.get(key, _CACHE_MISSING)
        if cached is not _CACHE_MISSING:
            self._record_cache_hit("periodic_cover")
            assert isinstance(cached, _IntervalCover)
            return cached
        self._record_cache_miss("periodic_cover")
        cover = _periodic_interval_cover_uncached(
            value,
            self,
            phase_numerator=phase_numerator,
            period_numerator=period_numerator,
            denominator=denominator,
            boundary_continuous=boundary_continuous,
            max_sections=max_sections,
            fallback_continuous=fallback_continuous,
        )
        self._store_cached_value(self._periodic_cover_cache, key, cover)
        return cover

    def sin(self, x: _CInterval) -> _CInterval:
        key = _interval_cache_key(x)
        cached = self._sin_cache.get(key, _CACHE_MISSING)
        if cached is not _CACHE_MISSING:
            self._record_cache_hit("sin")
            assert isinstance(cached, _CInterval)
            return cached
        self._record_cache_miss("sin")
        value = super().sin(x)
        self._store_cached_value(self._sin_cache, key, value)
        return value


@dataclass
class _OperatorSectionCounter:
    evaluations: int = 0
    output_sections: int = 0
    split_evaluations: int = 0
    noncontinuous_sections: int = 0
    missing_chart_sections: int = 0
    max_sections: int = 0


@dataclass
class _ChartLossCounter:
    sections: int = 0


@dataclass
class _SectionSearchCounter:
    attempts: int = 0
    proven_absent: int = 0
    inconclusive: int = 0
    processed_boxes: int = 0
    split_boxes: int = 0
    box_budget_exhaustions: int = 0
    depth_limit_exhaustions: int = 0
    unsplittable_exhaustions: int = 0
    max_processed_boxes: int = 0


@dataclass
class _CacheCounter:
    hits: int = 0
    misses: int = 0


@dataclass
class _PhaseProfileCounter:
    calls: int = 0
    elapsed_seconds: float = 0.0


@dataclass
class _ClassificationProbe:
    phase_counters: dict[str, _PhaseProfileCounter] = field(default_factory=dict)
    operator_counters: dict[str, _OperatorSectionCounter] = field(default_factory=dict)
    section_search_counters: dict[str, _SectionSearchCounter] = field(
        default_factory=dict
    )
    cache_counters: dict[str, _CacheCounter] = field(default_factory=dict)
    phase_expression_counters: dict[tuple[str, str], int] = field(default_factory=dict)
    phase_cache_counters: dict[tuple[str, str], _CacheCounter] = field(
        default_factory=dict
    )

    def phase_profile_stats(self) -> tuple[PhaseProfileStats, ...]:
        return tuple(
            PhaseProfileStats(name, counter.calls, counter.elapsed_seconds)
            for name, counter in sorted(self.phase_counters.items())
        )

    def operator_stats(self) -> tuple[OperatorStats, ...]:
        return tuple(
            OperatorStats(
                name=name,
                evaluations=counter.evaluations,
                output_sections=counter.output_sections,
                split_evaluations=counter.split_evaluations,
                noncontinuous_sections=counter.noncontinuous_sections,
                missing_chart_sections=counter.missing_chart_sections,
                max_sections=counter.max_sections,
            )
            for name, counter in sorted(self.operator_counters.items())
        )

    def section_search_stats(self) -> tuple[SectionSearchStats, ...]:
        return tuple(
            SectionSearchStats(
                name=name,
                attempts=counter.attempts,
                proven_absent=counter.proven_absent,
                inconclusive=counter.inconclusive,
                processed_boxes=counter.processed_boxes,
                split_boxes=counter.split_boxes,
                box_budget_exhaustions=counter.box_budget_exhaustions,
                depth_limit_exhaustions=counter.depth_limit_exhaustions,
                unsplittable_exhaustions=counter.unsplittable_exhaustions,
                max_processed_boxes=counter.max_processed_boxes,
            )
            for name, counter in sorted(self.section_search_counters.items())
        )

    def cache_activity_stats(self) -> tuple[CacheActivityStats, ...]:
        return tuple(
            CacheActivityStats(name, counter.hits, counter.misses)
            for name, counter in sorted(self.cache_counters.items())
        )

    def phase_expression_stats(self) -> tuple[PhaseExpressionStats, ...]:
        return tuple(
            PhaseExpressionStats(phase, name, evaluations)
            for (phase, name), evaluations in sorted(
                self.phase_expression_counters.items()
            )
        )

    def phase_cache_activity_stats(self) -> tuple[PhaseCacheActivityStats, ...]:
        return tuple(
            PhaseCacheActivityStats(phase, name, counter.hits, counter.misses)
            for (phase, name), counter in sorted(self.phase_cache_counters.items())
        )


def _update_operator_section_counter(
    counter: _OperatorSectionCounter,
    section_count: int,
    *,
    noncontinuous_sections: int,
    missing_chart_sections: int,
) -> None:
    counter.evaluations += 1
    counter.output_sections += section_count
    counter.split_evaluations += int(section_count > 1)
    counter.noncontinuous_sections += noncontinuous_sections
    counter.missing_chart_sections += missing_chart_sections
    counter.max_sections = max(counter.max_sections, section_count)


def _update_section_search_counter(
    counter: _SectionSearchCounter,
    *,
    proven_absent: bool,
    processed_boxes: int,
    split_boxes: int,
    stop_reason: str,
) -> None:
    counter.attempts += 1
    counter.processed_boxes += processed_boxes
    counter.split_boxes += split_boxes
    counter.max_processed_boxes = max(counter.max_processed_boxes, processed_boxes)
    if proven_absent:
        counter.proven_absent += 1
        return

    counter.inconclusive += 1
    if stop_reason == "box_budget":
        counter.box_budget_exhaustions += 1
    elif stop_reason == "depth_limit":
        counter.depth_limit_exhaustions += 1
    elif stop_reason == "unsplittable":
        counter.unsplittable_exhaustions += 1


@dataclass(frozen=True)
class OperatorStats:
    name: str
    evaluations: int
    output_sections: int
    split_evaluations: int
    noncontinuous_sections: int
    missing_chart_sections: int
    max_sections: int


@dataclass(frozen=True)
class ChartLossStats:
    name: str
    expression: str
    reason: str
    sections: int


@dataclass(frozen=True)
class CacheStats:
    name: str
    hits: int
    misses: int
    size: int


@dataclass(frozen=True)
class CacheActivityStats:
    name: str
    hits: int
    misses: int


@dataclass(frozen=True)
class PhaseCacheActivityStats:
    phase: str
    name: str
    hits: int
    misses: int


@dataclass(frozen=True)
class PhaseExpressionStats:
    phase: str
    name: str
    evaluations: int


@dataclass(frozen=True)
class SectionSearchStats:
    name: str
    attempts: int
    proven_absent: int
    inconclusive: int
    processed_boxes: int
    split_boxes: int
    box_budget_exhaustions: int
    depth_limit_exhaustions: int
    unsplittable_exhaustions: int
    max_processed_boxes: int


@dataclass(frozen=True)
class PhaseProfileStats:
    name: str
    calls: int
    elapsed_seconds: float


@dataclass
class _EvalSetScope:
    bindings: dict[str, _EvalSet]
    branch_sites: dict[str, object] = field(default_factory=dict)
    cache: dict[tuple[object, ...], _EvalSet] = field(default_factory=dict)


def _expression_dependency_uncached(node: ast.AST, ops: _IntervalOps) -> str:
    if isinstance(node, ast.Constant):
        return "constant"
    if isinstance(node, ast.Name):
        if node.id in {"pi", "e"}:
            return "constant"
        if node.id in {"x", "y"}:
            return node.id
        return "xy"
    if isinstance(node, ast.UnaryOp):
        return ops.expression_dependency(node.operand)
    if isinstance(node, ast.BinOp):
        return _combine_dependencies(
            ops.expression_dependency(node.left),
            ops.expression_dependency(node.right),
        )
    if isinstance(node, ast.Call):
        dependency = "constant"
        for argument in node.args:
            dependency = _combine_dependencies(
                dependency, ops.expression_dependency(argument)
            )
            if dependency == "xy":
                break
        return dependency
    return "xy"


def _combine_dependencies(left: str, right: str) -> str:
    if left == right:
        return left
    if left == "constant":
        return right
    if right == "constant":
        return left
    return "xy"


def _eval_set_cache_name(dependency: str) -> str | None:
    if dependency == "constant":
        return "eval_constant"
    if dependency == "x":
        return "eval_x"
    if dependency == "y":
        return "eval_y"
    return None


def _eval_set_cache_key(
    node: ast.AST,
    dependency: str,
    x: _CInterval,
    y: _CInterval,
) -> tuple[object, ...]:
    if dependency == "constant":
        return (_expression_cache_key(node),)
    if dependency == "x":
        return (_expression_cache_key(node), *_interval_cache_key(x))
    if dependency == "y":
        return (_expression_cache_key(node), *_interval_cache_key(y))
    return (node, *_interval_cache_key(x), *_interval_cache_key(y))


def _reanchor_eval_set(
    value: _EvalSet,
    dependency: str,
    x: _CInterval,
    y: _CInterval,
) -> _EvalSet:
    if dependency == "xy":
        return value
    return _EvalSet(
        tuple(
            _EvalResult(
                branch.interval,
                branch.defined,
                branch.continuous,
                _reanchor_chart(branch.chart, dependency, x, y),
                branch.coordinate,
                branch.affine,
                branch.constant,
                branch.reciprocal_affine,
                branch.quadratic,
                branch.interval_affine,
                branch.branch_map,
            )
            for branch in value.branches
        ),
        value.defined,
        value.continuous,
    )


def _reanchor_chart(
    chart: _ChartDomain | None,
    dependency: str,
    x: _CInterval,
    y: _CInterval,
) -> _ChartDomain | None:
    if chart is None:
        return None
    if dependency == "constant":
        return _ChartDomain(x, y)
    if dependency == "x":
        return _ChartDomain(chart.x, y)
    if dependency == "y":
        return _ChartDomain(x, chart.y)
    return chart


def _profile_expression_name(node: ast.AST) -> str:
    if isinstance(node, ast.BinOp):
        return type(node.op).__name__.lower()
    if isinstance(node, ast.UnaryOp):
        return type(node.op).__name__.lower()
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node, ast.Name):
        return f"name:{node.id}"
    if isinstance(node, ast.Constant):
        return "constant"
    return type(node).__name__.lower()


def _formula_dependency(formula: _Formula, ops: _IntervalOps) -> str:
    dependency = "constant"
    for constraint in formula.constraints:
        dependency = _combine_dependencies(
            dependency,
            ops.expression_dependency(constraint.left),
        )
        dependency = _combine_dependencies(
            dependency,
            ops.expression_dependency(constraint.right),
        )
        if dependency == "xy":
            return dependency
    return dependency
