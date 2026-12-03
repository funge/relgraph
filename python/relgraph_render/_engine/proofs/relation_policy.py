# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast
from typing import cast

import math

from fractions import (
    Fraction,
)

from functools import (
    lru_cache,
)

from time import (
    perf_counter,
)

from ..evaluation.context import (
    _ChartDomain,
    _EvalResult,
    _EvalSet,
    _IntervalOps,
    _RELATION_ABSENCE_CACHE_MAX_ENTRIES,
)

from ..evaluation.comparisons import (
    _compare_eval_sets,
    _compare_intervals,
    _refine_constant_set_relation,
    _refine_constant_scalar_relation,
)

from ..evaluation.linear_pieces import (
    _LinearPieceNonabsence,
    _refine_linear_piece_scalar_relation,
    _refine_linear_piece_set_relation,
)

from ..evaluation.linear_bounds import (
    _refine_linear_set_relation,
    _refine_linear_scalar_relation,
)

from ..evaluation.polynomial_bounds import (
    _refine_polynomial_set_relation,
    _refine_polynomial_scalar_relation,
)

from .modulo import (
    _relation_mod_phase_relation,
    _mod_phase_relation_is_absent,
    _mod_phase_relation_directly_is_absent,
)

from .context import (
    _SectionSamples,
)

from .absence import (
    _section_absence_search,
    _section_absence_search_with_continuation,
)

from .monotonic import (
    _monotonic_relation_plan,
    _monotonic_upper_bound,
    _monotonic_cover_is_absent,
    _two_sided_mean_value_relation,
)

from .discrete import (
    _floor_coordinate_square_relation_state,
)

from .gcd import (
    _gcd_x_one_relation_state,
    _gcd_xy_greater_than_constant_relation,
)

from .parabolic_waves import (
    _parabolic_waves_relation_is_absent,
)

from .sinc import (
    _sinc_quotient_relation_is_absent,
)

from .exact_linear import (
    _compare_exact_linear_relation,
)

from ..evaluation.functions.core import (
    _eval_expr,
    _eval_expr_set,
)

from ..formulas.model import (
    _Relation,
    _ast_equivalent,
    _exact_relation_rewrites,
    _expression_cache_key,
    _floor_coordinate_square_relation_predicate,
    _product_ast,
)

from ..intervals.core import (
    _BOOL_FALSE,
    _BOOL_MAYBE,
    _BOOL_TRUE,
    _bool_and,
    _bool_is_false,
    _bool_is_true,
    _interval_cache_key,
    _interval_nonzero,
)

from ..intervals.kernel import (
    _CBoolInterval,
    _CInterval,
)

from ..intervals.logic import (
    Ternary,
)

from .guard_bounds import (
    _max_comparison_relation,
)

from .geometry import (
    _chart_sample_points,
)

from .sign_change import _relation_has_strict_sign_change

_COMPOSITE_PERIODIC_SECTION_ABSENCE_MAX_DEPTH = 7


def _relation_gcd_xy_positive_threshold(self: _Relation) -> Fraction | None:
    # Preserve eligibility-before-recognition: parsing a relation does not
    # require evaluating its threshold, especially for unused alternatives.
    if "gcd_xy_positive_threshold" not in self.__dict__:
        self.__dict__["gcd_xy_positive_threshold"] = (
            _gcd_xy_greater_than_constant_relation(self)
        )
    return cast(Fraction | None, self.__dict__["gcd_xy_positive_threshold"])


def _preview_relation_relation(
    relation: _Relation, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _CBoolInterval:
    """Existing cheap comparisons only; no rich helper miss is recorded."""
    ops.cooperate()
    if _ast_equivalent(relation.left, relation.right):
        if relation.operator in {"=", "==", "<=", ">="}:
            return _eval_expr_set(relation.left, x, y, ops).defined
        return _BOOL_FALSE
    for rewrite in _exact_relation_rewrites(
        relation.left, relation.operator, relation.right
    ):
        if relation.operator in rewrite.rule.defined_operators:
            return _eval_expr_set(rewrite.domain_expression, x, y, ops).defined
        if relation.operator in rewrite.rule.false_operators:
            return _BOOL_FALSE
    affine = _compare_exact_linear_relation(
        relation.exact_linear_residual, relation.operator, x, y, ops
    )
    if affine is not None:
        return affine
    absolute = relation.abs_identity_argument()
    if absolute is not None:
        value = _eval_expr_set(absolute, x, y, ops)
        zero = _EvalSet(
            (_EvalResult(ops.point(0.0), _BOOL_TRUE, True),), _BOOL_TRUE, True
        )
        return _compare_eval_sets(value, zero, ">=", ops)
    division = (
        None
        if relation.has_outer_inverse_sinc_quotient()
        else relation.division_equation()
    )
    if division is not None:
        numerator, denominator, other = division
        left = _eval_expr_set(numerator, x, y, ops)
        right = _eval_expr_set(_product_ast(other, denominator), x, y, ops)
        divisor = _eval_expr(denominator, x, y, ops)
        domain = _bool_and(divisor.defined, _interval_nonzero(divisor.interval, ops))
        return _bool_and(_compare_eval_sets(left, right, "=", ops), domain)
    # Ordinary min/max value evaluation already preserves every authored
    # operand's definedness. Do not call the periodic guard-search helper.
    left = _eval_expr_set(relation.left, x, y, ops)
    right = _eval_expr_set(relation.right, x, y, ops)
    comparison = _compare_eval_sets(left, right, relation.operator, ops)
    return _refine_constant_set_relation(relation, left, right, comparison)


def _relation_relation(
    self: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    allow_periodic_absence: bool = True,
    allow_deep_periodic_absence: bool = True,
    allow_mod_phase_section_absence: bool = True,
    section_samples: _SectionSamples | None = None,
    preview: bool = False,
    piece_receipt: list[_LinearPieceNonabsence] | None = None,
    defer_optional_pieces: bool = False,
) -> _CBoolInterval:
    if preview:
        return _preview_relation_relation(self, x, y, ops)
    floor_square_state = _relation_floor_coordinate_square_state(self, x, y, ops)
    if floor_square_state is not None:
        return floor_square_state

    if _ast_equivalent(self.left, self.right):
        if self.operator in {"=", "==", "<=", ">="}:
            # Equal real expressions satisfy equality and its closed
            # endpoints everywhere the shared operand is defined. Evaluate
            # it once so poles and other domain holes are retained rather
            # than simplified away.
            return _eval_expr_set(self.left, x, y, ops).defined
        if self.operator in {"!=", "<", ">"}:
            return _BOOL_FALSE

    for rewrite in _exact_relation_rewrites(
        self.left,
        self.operator,
        self.right,
    ):
        if self.operator in rewrite.rule.defined_operators:
            # Exact relation identities retain one representative
            # expression whose definedness is the identity's domain.
            return _eval_expr_set(rewrite.domain_expression, x, y, ops).defined
        if self.operator in rewrite.rule.false_operators:
            return _BOOL_FALSE

    exact_linear_comparison = _compare_exact_linear_relation(
        self.exact_linear_residual,
        self.operator,
        x,
        y,
        ops,
    )
    if exact_linear_comparison is not None:
        return exact_linear_comparison

    if _gcd_x_one_relation_state(self, x, y, ops) == Ternary.ABSENT:
        return _BOOL_FALSE

    if _parabolic_waves_relation_is_absent(self, x, y, ops):
        return _BOOL_FALSE

    if _sinc_quotient_relation_is_absent(self, x, y, ops):
        return _BOOL_FALSE

    division_equation = (
        None if self.has_outer_inverse_sinc_quotient() else self.division_equation()
    )
    if division_equation is not None:
        numerator, denominator, other = division_equation
        cross_left = _eval_expr_set(numerator, x, y, ops)
        cross_right = _eval_expr_set(_product_ast(other, denominator), x, y, ops)
        denominator_value = _eval_expr(denominator, x, y, ops)
        domain = _bool_and(
            denominator_value.defined,
            _interval_nonzero(denominator_value.interval, ops),
        )
        return _bool_and(_compare_eval_sets(cross_left, cross_right, "=", ops), domain)

    max_comparison = _max_comparison_relation(self, x, y, ops)
    if max_comparison is not None:
        return max_comparison

    abs_argument = self.abs_identity_argument()
    if abs_argument is not None:
        value = _eval_expr_set(abs_argument, x, y, ops)
        zero = _EvalSet(
            (_EvalResult(ops.point(0.0), _BOOL_TRUE, True),), _BOOL_TRUE, True
        )
        return _compare_eval_sets(value, zero, ">=", ops)

    left = _eval_expr_set(self.left, x, y, ops)
    right = _eval_expr_set(self.right, x, y, ops)
    comparison = _compare_eval_sets(left, right, self.operator, ops)
    comparison = _refine_constant_set_relation(self, left, right, comparison)
    if (
        not _bool_is_false(comparison)
        and not _bool_is_true(comparison)
        and _relation_has_strict_sign_change(self, x, y, ops, left, right)
    ):
        return _BOOL_MAYBE
    comparison = _refine_linear_set_relation(self, x, y, ops, left, right, comparison)
    if not defer_optional_pieces:
        comparison = _refine_linear_piece_set_relation(
            self, x, y, ops, left, right, comparison, piece_receipt
        )
    comparison = _refine_polynomial_set_relation(
        self, x, y, ops, left, right, comparison
    )
    if _bool_is_false(comparison) or _bool_is_true(comparison):
        return comparison

    monotonic_plan = _monotonic_relation_plan(self.left, self.operator, self.right)
    if monotonic_plan is not None and not allow_periodic_absence:
        key = (self.left, self.right)
        if key not in ops._monotonic_broad_attempted:
            ops._monotonic_broad_attempted.add(key)
            if (
                _monotonic_upper_bound(monotonic_plan, x, y, ops, allow_mean_value=True)
                <= 0.0
            ):
                return _BOOL_FALSE

    if not allow_periodic_absence and self.operator in {"=", "==", "<=", ">="}:
        mean_value = _two_sided_mean_value_relation(
            self.left, self.right, self.operator, x, y, ops, left, right
        )
        if mean_value is not None:
            return mean_value

    if allow_periodic_absence and _shared_mod_floor_is_absent(self, x, y, ops):
        return _BOOL_FALSE

    mod_phase_relation = _relation_mod_phase_relation(self, ops)
    if mod_phase_relation is not None:
        mod_phase_absent = (
            _mod_phase_relation_is_absent
            if allow_mod_phase_section_absence
            else _mod_phase_relation_directly_is_absent
        )
        if mod_phase_absent(mod_phase_relation, x, y, ops):
            return _BOOL_FALSE
    if allow_periodic_absence and _periodic_relation_section_is_absent(
        self,
        x,
        y,
        ops,
        allow_deep_search=allow_deep_periodic_absence,
        section_samples=section_samples,
    ):
        return _BOOL_FALSE
    return comparison


def _relation_floor_coordinate_square_state(
    self: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _CBoolInterval | None:
    predicate = _floor_coordinate_square_relation_predicate(
        self.left,
        self.operator,
        self.right,
    )
    if predicate is None:
        return None
    return _floor_coordinate_square_relation_state(x, y, predicate)


def _integer_scaled_expression(node: ast.AST) -> tuple[int, ast.AST | None]:
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value > 0:
        return node.value, None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for coefficient, operand in ((node.left, node.right), (node.right, node.left)):
            if (
                isinstance(coefficient, ast.Constant)
                and type(coefficient.value) is int
                and coefficient.value > 0
            ):
                scale, base = _integer_scaled_expression(operand)
                return coefficient.value * scale, base
    return 1, node


@lru_cache(maxsize=8192)
def _shared_mod_floor_pair(
    left: ast.AST,
    right: ast.AST,
) -> tuple[ast.Call, ast.Call] | None:
    nodes = tuple(ast.walk(left)) + tuple(ast.walk(right))
    mods = [
        node
        for node in nodes
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "mod"
        and len(node.args) == 2
    ]
    floors = [
        node
        for node in nodes
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "floor"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.BinOp)
        and isinstance(node.args[0].op, ast.Div)
    ]
    for mod in mods:
        am, a = _integer_scaled_expression(mod.args[0])
        bm, b = _integer_scaled_expression(mod.args[1])
        for floor in floors:
            quotient = cast(ast.BinOp, floor.args[0])
            aq, c = _integer_scaled_expression(quotient.left)
            bq, d = _integer_scaled_expression(quotient.right)
            same_a = a is c or (
                a is not None and c is not None and _ast_equivalent(a, c)
            )
            same_b = b is d or (
                b is not None and d is not None and _ast_equivalent(b, d)
            )
            if same_a and same_b and am * bq == bm * aq:
                # The two ratios agree exactly, not merely as rounded doubles.
                return mod, floor
    return None


def _shared_mod_floor_is_absent(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    pair = _shared_mod_floor_pair(relation.left, relation.right)
    if pair is None:
        return False
    mod, floor = pair
    operands = tuple(_eval_expr_set(node, x, y, ops) for node in mod.args)
    if any(
        not value.branches or not _bool_is_true(value.defined) for value in operands
    ):
        return False
    a, m = (
        ops.make(
            min(branch.interval.lo for branch in value.branches),
            max(branch.interval.hi for branch in value.branches),
        )
        for value in operands
    )
    if m.lo <= 0 or not all(math.isfinite(v) for v in (a.lo, a.hi, m.lo, m.hi)):
        return False
    quotients = tuple(
        math.floor(Fraction(av) / Fraction(mv))
        for av in (a.lo, a.hi)
        for mv in (m.lo, m.hi)
    )
    first, last = min(quotients), max(quotients)
    # One quotient already has a sharp ordinary remainder test. Keep this
    # optional case proof bounded, including exactly representable integer values.
    if not 1 <= last - first <= 3 or max(abs(first), abs(last)) > 2**53:
        return False

    # For m>0, mod(a,m)=a-n*m with n=floor(a/m). Tupper
    # 3.2.6/4.2.5: cover every possible n and prove the whole relation false
    # in each case. Closed output enclosures include wrap limits; no open
    # input endpoint is dropped and no continuous input chart is inferred.
    processed = 0
    proven = False
    started = perf_counter()
    try:
        for quotient in range(first, last + 1):
            processed += 1
            integer = ops.point(quotient)
            remainder = ops.intersect(
                ops.sub(a, ops.mul(integer, m)), ops.make(0, m.hi)
            )
            if ops.is_empty(remainder):
                continue
            bindings = {
                _expression_cache_key(node): _EvalSet(
                    (_EvalResult(value, _BOOL_TRUE, False),),
                    _BOOL_TRUE,
                    False,
                )
                for node, value in ((mod, remainder), (floor, integer))
            }
            with ops.bind_eval_sets(bindings):
                left = _eval_expr_set(relation.left, x, y, ops)
                right = _eval_expr_set(relation.right, x, y, ops)
                if not _bool_is_false(
                    _compare_eval_sets(left, right, relation.operator, ops)
                ):
                    return False
        proven = True
        return True
    finally:
        ops.record_section_search(
            "shared_mod_floor",
            proven_absent=proven,
            processed_boxes=processed,
            split_boxes=0,
            stop_reason="proven" if proven else "inconclusive",
        )
        ops.record_phase_profile("shared_mod_floor", perf_counter() - started)


def _periodic_relation_section_is_absent(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    allow_deep_search: bool = True,
    section_samples: _SectionSamples | None = None,
) -> bool:
    if relation.operator not in {"<", "<=", ">", ">="}:
        return False
    if not relation.composite_periodic_phases:
        return False
    monotonic_plan = _monotonic_relation_plan(
        relation.left, relation.operator, relation.right
    )
    if (
        allow_deep_search
        and monotonic_plan is not None
        and not _relation_chart_sample_satisfies(relation, x, y, ops)
        and _monotonic_cover_is_absent(monotonic_plan, x, y, ops)
    ):
        return True
    proves_absent = lambda box_x, box_y: _relation_interval_is_false(
        relation,
        box_x,
        box_y,
        ops,
    )
    coarse_proven, continuation = _section_absence_search_with_continuation(
        proves_absent,
        x,
        y,
        ops,
        stats_name="periodic_relation_coarse",
        retain_depth_frontier=True,
    )
    if coarse_proven:
        return True
    if _relation_chart_sample_satisfies(relation, x, y, ops):
        return False
    if not allow_deep_search:
        return False
    deep_proven, _ = _section_absence_search_with_continuation(
        lambda box_x, box_y: _cached_relation_interval_is_false(
            relation,
            box_x,
            box_y,
            ops,
        ),
        x,
        y,
        ops,
        max_depth=_COMPOSITE_PERIODIC_SECTION_ABSENCE_MAX_DEPTH,
        stats_name="periodic_relation_deep",
        continuation=continuation,
        section_samples=section_samples,
    )
    return deep_proven


def _affine_periodic_relation_section_is_absent(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    return _section_absence_search(
        lambda box_x, box_y: _relation_interval_is_false(relation, box_x, box_y, ops),
        x,
        y,
        ops,
        max_depth=4,
        stats_name="affine_periodic",
    )


def _relation_chart_sample_satisfies(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    return any(
        _relation_sample_satisfies(
            relation,
            ops,
            ops.point(x_value),
            ops.point(y_value),
        )
        for x_value, y_value in _chart_sample_points(_ChartDomain(x, y))
    )


def _relation_interval_is_false(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    left = _eval_expr_set(relation.left, x, y, ops)
    right = _eval_expr_set(relation.right, x, y, ops)
    # Tupper 3.2.6/4.2.5: each box of the complete spatial cover may use
    # its own complete shared-quotient case cover. A failed root case test
    # does not rule out that same bounded proof on a smaller box.
    return _bool_is_false(_compare_eval_sets(left, right, relation.operator, ops)) or (
        _shared_mod_floor_is_absent(relation, x, y, ops)
    )


def _cached_relation_interval_is_false(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    # Outer inclusion and inner witness searches often revisit identical boxes.
    # Reuse only the same relation and bit-exact endpoints (including signed
    # zero), within this ops instance's fixed arithmetic environment. Tupper
    # 4.2.5 still requires every box of the cover to test false; an inconclusive
    # cached result remains inconclusive and still consumes the search budget.
    key = (
        relation.left,
        relation.operator,
        relation.right,
        *_interval_cache_key(x),
        *_interval_cache_key(y),
    )
    cached = ops._relation_absence_cache.get(key)
    if cached is not None:
        ops._record_cache_hit("relation_absence")
        return cached
    ops._record_cache_miss("relation_absence")
    absent = _relation_interval_is_false(relation, x, y, ops)
    if len(ops._relation_absence_cache) >= _RELATION_ABSENCE_CACHE_MAX_ENTRIES:
        ops._relation_absence_cache.clear()
    ops._relation_absence_cache[key] = absent
    return absent


def _relation_sample_satisfies(
    relation: _Relation,
    ops: _IntervalOps,
    x: _CInterval,
    y: _CInterval,
    *,
    eval_cache: dict[str, _EvalResult] | None = None,
    profile_prefix: str | None = None,
) -> bool:
    if eval_cache is None:
        eval_cache = {}
    abs_argument = relation.abs_identity_argument()
    if abs_argument is not None:
        if profile_prefix is None:
            value = _eval_expr(abs_argument, x, y, ops, cache=eval_cache)
        else:
            stage = f"{profile_prefix}_abs_argument_evaluation"
            stage_start = perf_counter()
            try:
                with ops.profile_activity(stage):
                    value = _eval_expr(abs_argument, x, y, ops, cache=eval_cache)
            finally:
                ops.record_phase_profile(stage, perf_counter() - stage_start)
        if not _bool_is_true(value.defined):
            return False
        if profile_prefix is None:
            comparison = _compare_intervals(value.interval, ops.point(0.0), ">=", ops)
        else:
            stage = f"{profile_prefix}_comparison"
            stage_start = perf_counter()
            try:
                with ops.profile_activity(stage):
                    comparison = _compare_intervals(
                        value.interval,
                        ops.point(0.0),
                        ">=",
                        ops,
                    )
            finally:
                ops.record_phase_profile(stage, perf_counter() - stage_start)
        return _bool_is_true(comparison)

    if profile_prefix is None:
        left = _eval_expr(relation.left, x, y, ops, cache=eval_cache)
        right = _eval_expr(relation.right, x, y, ops, cache=eval_cache)
    else:
        left_stage = f"{profile_prefix}_left_evaluation"
        stage_start = perf_counter()
        try:
            with ops.profile_activity(left_stage):
                left = _eval_expr(relation.left, x, y, ops, cache=eval_cache)
        finally:
            ops.record_phase_profile(left_stage, perf_counter() - stage_start)

        right_stage = f"{profile_prefix}_right_evaluation"
        stage_start = perf_counter()
        try:
            with ops.profile_activity(right_stage):
                right = _eval_expr(relation.right, x, y, ops, cache=eval_cache)
        finally:
            ops.record_phase_profile(right_stage, perf_counter() - stage_start)
    defined = _bool_and(left.defined, right.defined)
    if not _bool_is_true(defined):
        return False
    if profile_prefix is None:
        comparison = _compare_intervals(
            left.interval,
            right.interval,
            relation.operator,
            ops,
        )
        comparison = _refine_constant_scalar_relation(relation, left, right, comparison)
        comparison = _refine_linear_scalar_relation(
            relation, x, y, ops, left, right, comparison
        )
        comparison = _refine_linear_piece_scalar_relation(
            relation, x, y, ops, left, right, comparison
        )
        comparison = _refine_polynomial_scalar_relation(
            relation, x, y, ops, left, right, comparison
        )
    else:
        comparison_stage = f"{profile_prefix}_comparison"
        stage_start = perf_counter()
        try:
            with ops.profile_activity(comparison_stage):
                comparison = _compare_intervals(
                    left.interval,
                    right.interval,
                    relation.operator,
                    ops,
                )
                comparison = _refine_constant_scalar_relation(
                    relation, left, right, comparison
                )
                comparison = _refine_linear_scalar_relation(
                    relation, x, y, ops, left, right, comparison
                )
                comparison = _refine_linear_piece_scalar_relation(
                    relation, x, y, ops, left, right, comparison
                )
                comparison = _refine_polynomial_scalar_relation(
                    relation, x, y, ops, left, right, comparison
                )
        finally:
            ops.record_phase_profile(
                comparison_stage,
                perf_counter() - stage_start,
            )
    return _bool_is_true(comparison)
