# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from ..formulas.model import _Relation

import ast
import math
from dataclasses import replace
from fractions import Fraction
from ..evaluation.context import _EvalSet, _IntervalOps
from ..evaluation.comparisons import _compare_intervals
from .periodic_samples import (
    _MOD_PHASE_SECTION_AXIS_LIMIT,
    _affine_periodic_axis_boundaries,
    _phase_sample_intervals,
)
from .absence import _section_absence_search
from .modulo_bands import (
    _mod_band_intersects,
    _mod_satisfying_band_between,
    _mod_uncertain_band_intersects,
)
from ..evaluation.functions.core import _eval_expr_set
from ..formulas.model import (
    _EXACT_POWER_MAX_BITS,
    _ModPhaseRelation,
    _collect_affine_periodic_calls,
    _collect_exact_affine_periodic_calls,
    _single_axis_affine,
    _EXACT_PERIODIC_NEW_CALL_LIMIT,
    _exact_linear_form,
    _is_name,
    _mod_call_parts,
    _reverse_comparison_operator,
)
from ..intervals.core import (
    _IntervalBoundary,
    _IntervalCover,
    _bool_is_true,
    _fraction_lower_float,
    _fraction_upper_float,
    _interval_cover_split_at_boundaries,
)
from ..intervals.kernel import _CInterval


_MOD_PHASE_SECTION_ABSENCE_MAX_DEPTH = 4


def _relation_mod_phase_relation(
    self: _Relation, ops: _IntervalOps
) -> _ModPhaseRelation | None:
    if self.operator not in {"<", "<=", ">", ">="}:
        return None

    left_mod = _mod_call_parts(self.left)
    if left_mod is not None:
        phase, modulus_node = left_mod
        threshold = _mod_proof_constant(self.right, ops)
        modulus = _mod_proof_constant(modulus_node, ops)
        operator = self.operator
    else:
        right_mod = _mod_call_parts(self.right)
        if right_mod is None:
            return None
        phase, modulus_node = right_mod
        threshold = _mod_proof_constant(self.left, ops)
        modulus = _mod_proof_constant(modulus_node, ops)
        operator = _reverse_comparison_operator(self.operator)

    if threshold is None or modulus is None:
        return None
    if modulus[0] <= 0 <= modulus[1]:
        return None
    if modulus[1] < 0:
        modulus = (-modulus[1], -modulus[0])
    relation = _ModPhaseRelation(phase, modulus, threshold, operator)
    # Interval constants use the narrower C++ research contract: a total
    # strict band with 0 < threshold < modulus proved from enclosures.
    if not relation.exact_constants and not (
        operator == "<" and 0 < threshold[0] and threshold[1] < modulus[0]
    ):
        return None
    return relation


def _mod_phase_relation_has_solution(
    relation: _ModPhaseRelation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    phase = _eval_expr_set(relation.phase, x, y, ops)
    if _mod_phase_eval_has_solution(relation, phase, ops):
        return True
    if not _phase_needs_section_retry(phase):
        return False
    return _mod_phase_section_has_solution(relation, x, y, ops)


def _mod_phase_relation_is_absent(
    relation: _ModPhaseRelation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    if _mod_phase_relation_locally_is_absent(relation, x, y, ops):
        return True
    if _mod_phase_relation_has_solution(relation, x, y, ops):
        return False
    return _mod_phase_outer_section_is_absent(relation, x, y, ops)


def _mod_phase_relation_directly_is_absent(
    relation: _ModPhaseRelation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    return _mod_phase_eval_is_absent(
        relation,
        _eval_expr_set(relation.phase, x, y, ops),
        ops,
    )


def _mod_phase_relation_locally_is_absent(
    relation: _ModPhaseRelation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    phase = _eval_expr_set(relation.phase, x, y, ops)
    if _mod_phase_eval_is_absent(relation, phase, ops):
        return True
    return _mod_phase_section_is_absent(relation, x, y, ops)


def _mod_phase_outer_section_is_absent(
    relation: _ModPhaseRelation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    if _phase_touches_xy_atan2_branch_cut(relation.phase, x, y):
        return False
    return _section_absence_search(
        lambda box_x, box_y: _mod_phase_relation_locally_is_absent(
            relation,
            box_x,
            box_y,
            ops,
        ),
        x,
        y,
        ops,
        max_depth=_MOD_PHASE_SECTION_ABSENCE_MAX_DEPTH,
        stats_name="mod_phase_outer",
    )


def _mod_phase_eval_has_solution(
    relation: _ModPhaseRelation,
    phase: _EvalSet,
    ops: _IntervalOps,
) -> bool:
    for branch in phase.branches:
        if branch.chart is None or not _bool_is_true(branch.defined):
            continue

        samples = _phase_sample_intervals(relation.phase, branch.chart, ops)
        if any(
            _phase_sample_satisfies_mod_relation(sample, relation, ops)
            for sample in samples
        ):
            return True
        if not branch.continuous:
            continue
        if _phase_samples_cross_mod_satisfying_band(samples, relation):
            return True

    return False


def _mod_phase_eval_is_absent(
    relation: _ModPhaseRelation,
    phase: _EvalSet,
    ops: _IntervalOps,
) -> bool:
    if not phase.branches:
        return False
    for branch in phase.branches:
        if not _bool_is_true(branch.defined):
            return False
        if _mod_phase_interval_may_satisfy(branch.interval, relation, ops):
            return False
    return True


def _phase_needs_section_retry(phase: _EvalSet) -> bool:
    return bool(phase.branches) and all(
        branch.chart is None for branch in phase.branches
    )


def _contains_xy_atan2_call(node: ast.AST) -> bool:
    return any(
        isinstance(child, ast.Call)
        and isinstance(child.func, ast.Name)
        and child.func.id == "atan2"
        and len(child.args) == 2
        and _is_name(child.args[0], "y")
        and _is_name(child.args[1], "x")
        for child in ast.walk(node)
    )


def _mod_phase_section_has_solution(
    relation: _ModPhaseRelation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    x_cover, y_cover = _mod_phase_section_covers(relation.phase, x, y, ops)
    if _cover_is_unsplit(x_cover, x) and _cover_is_unsplit(y_cover, y):
        return False

    for x_section in x_cover.sections:
        for y_section in y_cover.sections:
            if (
                x_section.interval.lo == x.lo
                and x_section.interval.hi == x.hi
                and y_section.interval.lo == y.lo
                and y_section.interval.hi == y.hi
            ):
                continue
            phase = _eval_expr_set(
                relation.phase,
                x_section.interval,
                y_section.interval,
                ops,
            )
            if _mod_phase_eval_has_solution(relation, phase, ops):
                return True
    return False


def _mod_phase_section_is_absent(
    relation: _ModPhaseRelation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    x_cover, y_cover = _mod_phase_section_covers(relation.phase, x, y, ops)
    if _cover_is_unsplit(x_cover, x) and _cover_is_unsplit(y_cover, y):
        return _mod_phase_subdivision_is_absent(relation, x, y, ops)

    for x_section in x_cover.sections:
        for y_section in y_cover.sections:
            phase = _eval_expr_set(
                relation.phase,
                x_section.interval,
                y_section.interval,
                ops,
            )
            if _mod_phase_eval_is_absent(relation, phase, ops):
                continue
            if not _mod_phase_subdivision_is_absent(
                relation,
                x_section.interval,
                y_section.interval,
                ops,
            ):
                return False
    return True


def _mod_phase_subdivision_is_absent(
    relation: _ModPhaseRelation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    return _section_absence_search(
        lambda box_x, box_y: _mod_phase_eval_is_absent(
            relation,
            _eval_expr_set(relation.phase, box_x, box_y, ops),
            ops,
        ),
        x,
        y,
        ops,
        max_depth=_MOD_PHASE_SECTION_ABSENCE_MAX_DEPTH,
        stats_name="mod_phase_subdivision",
    )


def _phase_touches_xy_atan2_branch_cut(
    phase: ast.AST,
    x: _CInterval,
    y: _CInterval,
) -> bool:
    return _contains_xy_atan2_call(phase) and x.lo < 0.0 and y.lo <= 0.0 <= y.hi


def _mod_phase_section_covers(
    phase: ast.AST,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> tuple[_IntervalCover, _IntervalCover]:
    x_boundaries: list[_IntervalBoundary] = []
    y_boundaries: list[_IntervalBoundary] = []

    calls: list[ast.Call] = []
    _collect_affine_periodic_calls(phase, calls)
    _collect_exact_affine_periodic_calls((phase,), calls)
    new_calls = 0
    for call in calls:
        if _single_axis_affine(call.args[0]) is None:
            if new_calls >= _EXACT_PERIODIC_NEW_CALL_LIMIT:
                continue
            new_calls += 1
        boundaries = _affine_periodic_axis_boundaries(call, x, y, ops)
        if boundaries is None:
            continue
        axis, axis_boundaries = boundaries
        if axis == "x":
            x_boundaries.extend(axis_boundaries)
        else:
            y_boundaries.extend(axis_boundaries)

    if _contains_xy_atan2_call(phase) and x.lo < 0.0 and y.lo <= 0.0 <= y.hi:
        y_boundaries.append(_IntervalBoundary(ops.point(0.0), False))

    return (
        _interval_cover_split_at_boundaries(
            x,
            tuple(x_boundaries),
            ops,
            max_sections=_MOD_PHASE_SECTION_AXIS_LIMIT,
            fallback_continuous=False,
        ),
        _interval_cover_split_at_boundaries(
            y,
            tuple(y_boundaries),
            ops,
            max_sections=_MOD_PHASE_SECTION_AXIS_LIMIT,
            fallback_continuous=False,
        ),
    )


def _cover_is_unsplit(cover: _IntervalCover, interval: _CInterval) -> bool:
    return (
        len(cover.sections) == 1
        and cover.sections[0].interval.lo == interval.lo
        and cover.sections[0].interval.hi == interval.hi
    )


def _phase_sample_satisfies_mod_relation(
    phase_value: _CInterval,
    relation: _ModPhaseRelation,
    ops: _IntervalOps,
) -> bool:
    if ops.is_empty(phase_value) or not all(
        math.isfinite(endpoint) for endpoint in (phase_value.lo, phase_value.hi)
    ):
        return False
    if not relation.exact_constants:
        modulus = ops.make(
            _fraction_lower_float(relation.modulus[0]),
            _fraction_upper_float(relation.modulus[1]),
        )
        threshold = ops.make(
            _fraction_lower_float(relation.threshold[0]),
            _fraction_upper_float(relation.threshold[1]),
        )
        return _bool_is_true(
            _compare_intervals(
                ops.mod(phase_value, modulus),
                threshold,
                relation.operator,
                ops,
            )
        )
    # A sample interval encloses an actual value, but is not itself a witness.
    # Certify every enclosed value by excluding the complementary residue band.
    complement = replace(
        relation,
        operator={
            "<": ">=",
            "<=": ">",
            ">": "<=",
            ">=": "<",
        }[relation.operator],
    )
    return not _mod_band_intersects(
        Fraction(phase_value.lo),
        Fraction(phase_value.hi),
        complement,
        closed=True,
    )


def _phase_samples_cross_mod_satisfying_band(
    samples: tuple[_CInterval, ...],
    relation: _ModPhaseRelation,
) -> bool:
    for index, first in enumerate(samples):
        for second in samples[index + 1 :]:
            if first.hi < second.lo:
                if _mod_satisfying_band_between(first.hi, second.lo, relation):
                    return True
            elif second.hi < first.lo:
                if _mod_satisfying_band_between(second.hi, first.lo, relation):
                    return True
    return False


def _mod_proof_constant(
    node: ast.AST,
    ops: _IntervalOps,
) -> tuple[Fraction, Fraction] | None:
    """A total constant's exact value or certified finite enclosure.

    Tupper 2.7.3: never replace a constant by a rounded point. Exact affine
    folding preserves totality and is bounded by the existing power policy.
    Otherwise inspect the original constant through the interval evaluator.
    """
    form = _exact_linear_form(node)
    if form is not None and form[1:] == (0, 0):
        value = form[0]
        if (
            max(abs(value.numerator).bit_length(), value.denominator.bit_length())
            > _EXACT_POWER_MAX_BITS
        ):
            return None
        return value, value
    if ops.expression_dependency(node) != "constant":
        return None
    result = _eval_expr_set(node, ops.point(0.0), ops.point(0.0), ops)
    if (
        not _bool_is_true(result.defined)
        or not result.continuous
        or len(result.branches) != 1
    ):
        return None
    branch = result.branches[0]
    if (
        not _bool_is_true(branch.defined)
        or not branch.continuous
        or ops.is_empty(branch.interval)
        or not all(math.isfinite(v) for v in (branch.interval.lo, branch.interval.hi))
    ):
        return None
    return Fraction(branch.interval.lo), Fraction(branch.interval.hi)


def _mod_phase_interval_may_satisfy(
    value: _CInterval,
    relation: _ModPhaseRelation,
    ops: _IntervalOps,
) -> bool:
    if ops.is_empty(value):
        return False
    if not math.isfinite(value.lo) or not math.isfinite(value.hi):
        return True
    if not relation.exact_constants:
        return _mod_uncertain_band_intersects(
            Fraction(value.lo),
            Fraction(value.hi),
            relation,
            guaranteed=False,
        )
    return _mod_band_intersects(
        Fraction(value.lo),
        Fraction(value.hi),
        relation,
        closed=True,
    )
