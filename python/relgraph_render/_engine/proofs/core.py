# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from .relation_policy import (
    _relation_relation,
)

from .guard_bounds import (
    _periodic_guard_section_boxes,
    _positive_scaled_max_guard,
)

import ast
import math
from functools import lru_cache
from itertools import product
from time import perf_counter

from ..evaluation.context import (
    _ChartDomain,
    _EvalResult,
    _EvalSet,
    _IntervalOps,
)


from ..evaluation.comparisons import (
    _compare_eval_sets,
    _refine_constant_set_relation,
)
from .decimal_digits import (
    _decimal_digit_relation,
    _decimal_digit_scale_guard_relation,
    _decimal_digit_relation_on_boxes,
    _decimal_digit_relation_parts,
    _decimal_digit_relation_is_false_on_boxes,
)
from .context import (
    _SectionSamples,
)
from .exact_linear import (
    _exact_axis_linear_partition,
    _nonbinary_axis_linear_partition,
)
from ..evaluation.functions.core import (
    _eval_expr_set,
)

from ..formulas.model import (
    _Formula,
    _Relation,
)

from ..formulas.syntax import (
    _EXACT_BINARY64_INTEGER_LIMIT,
)

from ..intervals.core import (
    _BOOL_FALSE,
    _BOOL_MAYBE,
    _BOOL_TRUE,
    _bool_and,
    _bool_is_false,
    _bool_is_true,
    _bool_or,
)

from ..evaluation.linear_pieces import (
    _LinearPieceNonabsence,
    _linear_piece_alternative_is_absent,
)

from ..intervals.kernel import (
    _CBoolInterval,
    _CInterval,
)


_ExclusionBox = tuple[float, float, float, float]
_MAX_EXCLUSIONS_PER_BRANCH = 8


class _AlternativeExclusions:
    """Tupper §4.6: a whole-branch exclusion survives box restriction."""

    def __init__(self, formula: _Formula, ops: _IntervalOps) -> None:
        self.formula = formula
        self.ops = ops
        # Preview visits coarse boxes first. Retain a bounded prefix per
        # original branch, independent of raster size and refinement depth.
        self._boxes: list[list[_ExclusionBox]] = [[] for _ in formula.alternatives]

    def excludes(self, index: int, box: _ExclusionBox) -> bool:
        x0, x1, y0, y1 = box
        for left, right, bottom, top in self._boxes[index]:
            if left <= x0 and x1 <= right and bottom <= y0 and y1 <= top:
                return True
        return False

    def remember(self, index: int, box: _ExclusionBox) -> None:
        boxes = self._boxes[index]
        if len(boxes) < _MAX_EXCLUSIONS_PER_BRANCH:
            boxes.append(box)


def _formula_relation(
    self: _Formula,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    allow_periodic_absence: bool = True,
    allow_deep_periodic_absence: bool = True,
    allow_mod_phase_section_absence: bool = True,
    section_samples: _SectionSamples | None = None,
    preview: bool = False,
    defer_optional_pieces: bool = False,
    defer_shared_floor_cases: bool = False,
    live_phase_alternatives: int | None = None,
    exclusions: _AlternativeExclusions | None = None,
) -> _CBoolInterval:
    result = _BOOL_FALSE
    alternatives = self.alternatives
    if (
        live_phase_alternatives is not None
        and 0 < live_phase_alternatives < (1 << len(alternatives)) - 1
        and not preview
        and not self.shared_floor_sites
    ):
        alternatives = tuple(
            alternative
            for i, alternative in enumerate(alternatives)
            if live_phase_alternatives & (1 << i)
        )
    # A contained witness query may be narrower than its pixel. Always
    # key the proof by the actual evaluated bounds, never the pixel owner.
    box = None
    if (
        exclusions is not None
        and exclusions.formula is self
        and exclusions.ops is ops
        and live_phase_alternatives is None
        and not self.shared_floor_sites
        and -math.inf < x.lo <= x.hi < math.inf
        and -math.inf < y.lo <= y.hi < math.inf
    ):
        box = (x.lo, x.hi, y.lo, y.hi)
    for index, alternative in enumerate(alternatives):
        if (
            exclusions is not None
            and box is not None
            and exclusions.excludes(index, box)
        ):
            continue
        branch = _alternative_relation(
            alternative,
            x,
            y,
            ops,
            allow_periodic_absence=allow_periodic_absence,
            allow_deep_periodic_absence=allow_deep_periodic_absence,
            allow_mod_phase_section_absence=allow_mod_phase_section_absence,
            section_samples=section_samples,
            preview=preview,
            defer_optional_pieces=defer_optional_pieces,
        )
        if (
            exclusions is not None
            and box is not None
            and preview
            and _bool_is_false(branch)
        ):
            exclusions.remember(index, box)
        result = _bool_or(result, branch)
        if _bool_is_true(result):
            return _BOOL_TRUE
    if (
        not preview
        and not _bool_is_false(result)
        and self.shared_floor_sites
        # Preserve cross-constraint rejection and the cheaper one-site pass.
        # Only the interactive superpixel caller requests this deferral.
        and not (
            defer_shared_floor_cases
            and len(self.shared_floor_sites) > 1
            and len(self.alternatives) == 1
            and len(self.alternatives[0]) == 1
        )
        and _shared_floor_formula_is_absent(self, x, y, ops)
    ):
        return _BOOL_FALSE
    return result


def _alternative_relation(
    constraints: tuple[_Relation, ...],
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    allow_periodic_absence: bool = True,
    allow_deep_periodic_absence: bool = True,
    allow_mod_phase_section_absence: bool = True,
    allow_exact_axis_partition: bool = True,
    section_samples: _SectionSamples | None = None,
    preview: bool = False,
    defer_optional_pieces: bool = False,
) -> _CBoolInterval:
    if preview:
        result = _BOOL_TRUE
        for constraint in _constraint_evaluation_order(constraints):
            result = _bool_and(
                result, _relation_relation(constraint, x, y, ops, preview=True)
            )
            if _bool_is_false(result):
                return _BOOL_FALSE
        return result
    if allow_exact_axis_partition:
        for constraint in constraints:
            partition = _exact_axis_linear_partition(
                constraint.exact_linear_residual,
                x,
                y,
                ops,
            )
            if partition is None:
                continue
            subresults = tuple(
                _alternative_relation(
                    constraints,
                    sub_x,
                    sub_y,
                    ops,
                    allow_periodic_absence=allow_periodic_absence,
                    allow_deep_periodic_absence=allow_deep_periodic_absence,
                    allow_mod_phase_section_absence=allow_mod_phase_section_absence,
                    allow_exact_axis_partition=False,
                    section_samples=section_samples,
                    defer_optional_pieces=defer_optional_pieces,
                )
                for sub_x, sub_y in partition
            )
            if all(_bool_is_false(result) for result in subresults):
                return _BOOL_FALSE
            if all(_bool_is_true(result) for result in subresults):
                return _BOOL_TRUE
            return _BOOL_MAYBE

    # Preserve the complete legacy first-match pass above. The optional new
    # cover is additive: an inconclusive cover cannot suppress an old proof.
    if allow_exact_axis_partition and _bounded_axis_partition_constraints(constraints):
        for constraint in constraints[:8]:
            partition = _nonbinary_axis_linear_partition(
                constraint.exact_linear_residual, x, y, ops
            )
            if partition is None:
                continue
            subresults = tuple(
                _alternative_relation(
                    constraints,
                    sub_x,
                    sub_y,
                    ops,
                    allow_periodic_absence=allow_periodic_absence,
                    allow_deep_periodic_absence=allow_deep_periodic_absence,
                    allow_mod_phase_section_absence=allow_mod_phase_section_absence,
                    allow_exact_axis_partition=False,
                    section_samples=section_samples,
                    defer_optional_pieces=defer_optional_pieces,
                )
                for sub_x, sub_y in partition
            )
            if all(_bool_is_false(value) for value in subresults):
                return _BOOL_FALSE
            if all(_bool_is_true(value) for value in subresults):
                return _BOOL_TRUE
            break

    piece_receipt: list[_LinearPieceNonabsence] | None = (
        [] if len(constraints) == 1 else None
    )
    result = _BOOL_TRUE
    checked_correlated_absence = False
    digit_relation = _decimal_digit_relation(constraints, x, y, ops)
    for constraint in _constraint_evaluation_order(constraints):
        has_decimal_guard_cover = (
            digit_relation is not None
            and _positive_scaled_max_guard(constraint) is not None
        )
        decimal_scale_guard_value = (
            None
            if digit_relation is None
            else _decimal_digit_scale_guard_relation(
                constraint,
                digit_relation,
                x,
                y,
                ops,
            )
        )
        if decimal_scale_guard_value is not None:
            constraint_value = decimal_scale_guard_value
        elif constraint is digit_relation:
            constraint_value = _decimal_digit_relation_on_boxes(
                constraint,
                (_ChartDomain(x, y),),
                ops,
            )
        else:
            constraint_value = _relation_relation(
                constraint,
                x,
                y,
                ops,
                allow_periodic_absence=allow_periodic_absence,
                allow_deep_periodic_absence=allow_deep_periodic_absence,
                section_samples=section_samples,
                # Decimal guard/digit branches immediately retry the guard on
                # their exact finite periodic cover below.  Running the generic
                # exhaustive mod-phase search first can consume thousands of
                # sub-boxes only to reach the same conservative MAYBE result.
                allow_mod_phase_section_absence=(
                    allow_mod_phase_section_absence and not has_decimal_guard_cover
                ),
                piece_receipt=piece_receipt,
                defer_optional_pieces=defer_optional_pieces,
            )
        result = _bool_and(
            result,
            constraint_value,
        )
        if _bool_is_false(result):
            return _BOOL_FALSE
        if not checked_correlated_absence:
            guard_boxes = _periodic_guard_section_boxes(constraint, x, y, ops)
        else:
            guard_boxes = None
        if not checked_correlated_absence and guard_boxes is not None:
            checked_correlated_absence = True
            guard_relation = _periodic_guard_correlated_branch_relation(
                constraints,
                x,
                y,
                ops,
                allow_periodic_absence=allow_periodic_absence,
                allow_deep_periodic_absence=allow_deep_periodic_absence,
                allow_mod_phase_section_absence=allow_mod_phase_section_absence,
            )
            if guard_relation is not None and _bool_is_false(guard_relation):
                return _BOOL_FALSE
            if guard_relation is not None and not _bool_is_true(result):
                return _BOOL_MAYBE
        elif (
            not checked_correlated_absence
            and digit_relation is not None
            and not _bool_is_true(result)
            and has_decimal_guard_cover
        ):
            # The guard is possible, but its finite periodic cover exceeded a
            # conservative cap (or could not be represented).  Do not expand
            # the guarded digit tree over the original rectangular hull: no
            # proper cover means no sharper conclusion.  Region subdivision
            # will retry on smaller boxes where a bounded cover may exist.
            return _BOOL_MAYBE
    if not defer_optional_pieces and not _bool_is_true(result) and _linear_piece_alternative_is_absent(
        constraints, x, y, ops, receipt=piece_receipt
    ):
        return _BOOL_FALSE
    return result


def _bounded_axis_partition_constraints(constraints: tuple[_Relation, ...]) -> bool:
    """Check whether the bounded optional nonbinary axis cover can run."""
    if len(constraints) > 16:
        return False
    # The cover tries only the first eight constraints, and needs exactly
    # one nonzero coordinate coefficient. Avoid walking the whole formula
    # on every box when none can supply an axis-aligned split.
    if not any(
        residual is not None and bool(residual[1]) != bool(residual[2])
        for residual in (relation.exact_linear_residual for relation in constraints[:8])
    ):
        return False
    pending: list[ast.AST] = [
        node for relation in constraints for node in (relation.left, relation.right)
    ]
    enqueued = len(pending)
    while pending:
        node = pending.pop()
        for child in ast.iter_child_nodes(node):
            if enqueued >= 256:
                return False
            pending.append(child)
            enqueued += 1
    return True


@lru_cache(maxsize=None)
def _constraint_evaluation_order(
    constraints: tuple[_Relation, ...],
) -> tuple[_Relation, ...]:
    # Semicolon constraints are intersections, so false guards can rule out a
    # branch before expensive equation residuals are expanded.
    indexed_constraints = tuple(enumerate(constraints))
    return tuple(
        constraint
        for _, constraint in sorted(
            indexed_constraints,
            key=lambda item: (
                item[1].operator in ("=", "==")
                or _decimal_digit_relation_parts(item[1]) is not None,
                _relation_ast_size(item[1]),
                item[0],
            ),
        )
    )


def _relation_ast_size(relation: _Relation) -> int:
    return sum(1 for _ in ast.walk(relation.left)) + sum(
        1 for _ in ast.walk(relation.right)
    )


def _periodic_guard_correlated_branch_relation(
    constraints: tuple[_Relation, ...],
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    allow_periodic_absence: bool = True,
    allow_deep_periodic_absence: bool = True,
    allow_mod_phase_section_absence: bool = True,
) -> _CBoolInterval | None:
    # Use a finite cover of the guard's periodic residue sections before
    # asking whether the remaining branch constraints can still hold.
    found_guard = False
    for index, constraint in enumerate(constraints):
        guard_boxes = _periodic_guard_section_boxes(constraint, x, y, ops)
        if guard_boxes is None:
            continue
        found_guard = True
        if not guard_boxes:
            return _BOOL_FALSE

        other_constraints = constraints[:index] + constraints[index + 1 :]
        digit_relation = _decimal_digit_relation(other_constraints, x, y, ops)
        non_digit_constraints = tuple(
            other_constraint
            for other_constraint in other_constraints
            if other_constraint is not digit_relation
        )
        if non_digit_constraints and all(
            _constraints_are_false_on_box(
                non_digit_constraints,
                box,
                ops,
                allow_periodic_absence=allow_periodic_absence,
                allow_deep_periodic_absence=allow_deep_periodic_absence,
                allow_mod_phase_section_absence=allow_mod_phase_section_absence,
            )
            for box in guard_boxes
        ):
            return _BOOL_FALSE
        if digit_relation is not None and _decimal_digit_relation_is_false_on_boxes(
            digit_relation,
            guard_boxes,
            ops,
        ):
            return _BOOL_FALSE
    if found_guard:
        return _BOOL_MAYBE
    return None


def _constraints_are_false_on_box(
    constraints: tuple[_Relation, ...],
    box: _ChartDomain,
    ops: _IntervalOps,
    *,
    allow_periodic_absence: bool = True,
    allow_deep_periodic_absence: bool = True,
    allow_mod_phase_section_absence: bool = True,
) -> bool:
    value = _BOOL_TRUE
    for constraint in _constraint_evaluation_order(constraints):
        value = _bool_and(
            value,
            _relation_relation(
                constraint,
                box.x,
                box.y,
                ops,
                allow_periodic_absence=allow_periodic_absence,
                allow_deep_periodic_absence=allow_deep_periodic_absence,
                allow_mod_phase_section_absence=allow_mod_phase_section_absence,
            ),
        )
        if _bool_is_false(value):
            return True
    return False


def _shared_floor_formula_is_absent(
    formula: _Formula,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    """Bounded all-case absence using Tupper SIGGRAPH §12's shared choices.

    Each site is total and has at most two adjacent integer values. Testing
    every combination covers the box even when some combinations are impossible.
    Keep choices across the full conjunction/disjunction; separate comparisons
    may each be possible while no shared choice satisfies the whole formula.
    """
    if not formula.shared_floor_sites or ops._eval_set_scope is not None:
        return False
    choices = []
    for _, node in formula.shared_floor_sites:
        value = _eval_expr_set(node, x, y, ops)
        if not value.branches or not _bool_is_true(value.defined):
            return False
        lo = min(branch.interval.lo for branch in value.branches)
        hi = max(branch.interval.hi for branch in value.branches)
        if not all(
            math.isfinite(endpoint)
            and abs(endpoint) <= _EXACT_BINARY64_INTEGER_LIMIT
            and endpoint.is_integer()
            for endpoint in (lo, hi)
        ):
            return False
        first, last = int(lo), int(hi)
        if not 0 <= last - first <= 1:
            return False
        choices.append(
            tuple(
                _EvalSet(
                    (_EvalResult(ops.point(integer), _BOOL_TRUE, False),),
                    _BOOL_TRUE,
                    False,
                )
                for integer in range(first, last + 1)
            )
        )
    if all(len(values) == 1 for values in choices):
        return False

    processed = 0
    proven = False
    started = perf_counter()
    try:
        for combination in product(*choices):
            processed += 1
            bindings = {
                key: value
                for (key, _), value in zip(formula.shared_floor_sites, combination)
            }
            # Conditional values carry no charts or continuity certificates.
            # Do not invoke geometric proofs or reuse ordinary cached results.
            with ops.bind_eval_sets(bindings):
                for alternative in formula.alternatives:
                    for relation in alternative:
                        left = _eval_expr_set(relation.left, x, y, ops)
                        right = _eval_expr_set(relation.right, x, y, ops)
                        comparison = _compare_eval_sets(
                            left, right, relation.operator, ops
                        )
                        comparison = _refine_constant_set_relation(
                            relation, left, right, comparison
                        )
                        if _bool_is_false(comparison):
                            break
                    else:
                        return False
        proven = True
        return True
    finally:
        ops.record_section_search(
            "shared_floor",
            proven_absent=proven,
            processed_boxes=processed,
            split_boxes=0,
            stop_reason="proven" if proven else "inconclusive",
        )
        ops.record_phase_profile("shared_floor", perf_counter() - started)
