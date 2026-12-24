# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast
from typing import cast

from time import (
    perf_counter,
)

from ..evaluation.context import (
    _ChartDomain,
    _EvalResult,
    _IntervalOps,
)

from .sign_change import _finite_nonempty_coordinates

from .decimal_digits import (
    _decimal_digit_relation,
)

from .periodic_samples import (
    _append_affine_periodic_boundary_samples,
    _append_exact_affine_periodic_boundary_samples,
    _witness_axis_samples,
)

from .modulo import (
    _relation_mod_phase_relation,
    _mod_phase_relation_has_solution,
)

from .periodic_extrema import (
    _periodic_extremum_candidate_has_chart_solution,
    _periodic_extremum_candidate_may_cross_branch,
    _continuous_phase_branches,
)

from ..formulas.model import (
    _Formula,
    _PeriodicExtremumCandidate,
    _Relation,
    _ast_equivalent,
    _single_axis_affine,
    _EXACT_PERIODIC_NEW_CALL_LIMIT,
    _periodic_extremum_candidates,
)

from ..intervals.core import (
    _bool_is_true,
)

from ..intervals.kernel import (
    _CInterval,
)

from .lattice import _exact_affine_guard_witness

from .core import (
    _formula_relation,
)

from .relation_policy import (
    _affine_periodic_relation_section_is_absent,
    _relation_floor_coordinate_square_state,
    _relation_relation,
    _relation_sample_satisfies,
)

from .geometry import (
    _chart_sample_points,
)


def _relation_has_mod_phase_solution(
    self: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    phase_relation = _relation_mod_phase_relation(self, ops)
    if phase_relation is None:
        return False
    return _mod_phase_relation_has_solution(phase_relation, x, y, ops)


def _formula_floor_coordinate_square_has_solution(
    self: _Formula,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    if len(self.alternatives) != 1 or len(self.alternatives[0]) != 1:
        return False
    state = _relation_floor_coordinate_square_state(self.alternatives[0][0], x, y, ops)
    return state is not None and bool(state.hi)


def _formula_sign_change_relation(
    self: _Formula,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _Relation | None:
    relations = _formula_sign_change_relations(self, x, y, ops)
    return relations[0] if relations else None


def _formula_sign_change_relations(
    self: _Formula,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    *,
    cheap: bool = False,
) -> tuple[_Relation, ...]:
    # A witness for any guarded branch is a witness for the relation union.
    relations: list[_Relation] = []
    for constraints in self.alternatives:
        equations = [
            constraint
            for constraint in constraints
            if constraint.operator in ("=", "==")
        ]
        if len(equations) > 1:
            # Reflexive equalities are domain guards, not extra root equations.
            # Their truth is still certified below on the entire proof box.
            if ops._eval_set_scope is not None or not _finite_nonempty_coordinates(
                x, y
            ):
                continue
            active: list[_Relation] = []
            for equation in equations:
                ops.cooperate()
                if not _ast_equivalent(equation.left, equation.right):
                    active.append(equation)
            equations = active
        if len(equations) != 1:
            continue

        guards = [
            _relation_relation(constraint, x, y, ops, preview=True)
            if cheap
            else _relation_relation(constraint, x, y, ops)
            for constraint in constraints
            if constraint is not equations[0]
        ]
        if all(_bool_is_true(guard) for guard in guards):
            relations.append(equations[0])
    return tuple(relations)


def _formula_has_mod_phase_solution(
    self: _Formula,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    if len(self.alternatives) != 1 or len(self.alternatives[0]) != 1:
        return False
    return _relation_has_mod_phase_solution(self.alternatives[0][0], x, y, ops)


def _formula_supports_mod_phase_solution(self: _Formula, ops: _IntervalOps) -> bool:
    return (
        len(self.alternatives) == 1
        and len(self.alternatives[0]) == 1
        and _relation_mod_phase_relation(self.alternatives[0][0], ops) is not None
    )


def _formula_has_periodic_phase_sample_solution(
    self: _Formula,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    if not self.supports_periodic_phase_sample_solution():
        return False

    stage_start = perf_counter()
    extremum_candidates: tuple[_PeriodicExtremumCandidate, ...] = ()
    extremum_operator: str | None = None
    try:
        if len(self.alternatives) == 1 and len(self.alternatives[0]) == 1:
            extremum_operator = self.alternatives[0][0].operator
            extremum_candidates = _periodic_extremum_candidates(self.alternatives[0][0])
    finally:
        ops.record_phase_profile(
            "periodic_phase_sample_candidate_setup",
            perf_counter() - stage_start,
        )

    sampled_points: set[tuple[float, float]] = set()
    for phase in self.composite_periodic_phases:
        stage_start = perf_counter()
        try:
            phase_extremum_candidates = tuple(
                candidate
                for candidate in extremum_candidates
                if _ast_equivalent(candidate.phase, phase)
            )
        finally:
            ops.record_phase_profile(
                "periodic_phase_sample_candidate_match",
                perf_counter() - stage_start,
            )

        stage_start = perf_counter()
        try:
            branches = _continuous_phase_branches(phase, x, y, ops)
        finally:
            ops.record_phase_profile(
                "periodic_phase_sample_phase_envelope",
                perf_counter() - stage_start,
            )

        # Tupper 4.2.4: a defined, true point inside the witness box
        # proves presence even when no continuous phase chart exists.
        # Continuity is still required for the extremum path below.
        if not branches and _periodic_box_sample_satisfies(
            self,
            ops,
            _ChartDomain(x, y),
            sampled_points,
        ):
            return True

        for branch in branches:
            chart = branch.chart
            assert chart is not None
            branch_extremum_candidates: tuple[_PeriodicExtremumCandidate, ...] = ()
            if _periodic_box_sample_satisfies(self, ops, chart, sampled_points):
                return True
            if phase_extremum_candidates and extremum_operator is not None:
                stage_start = perf_counter()
                try:
                    branch_extremum_candidates = tuple(
                        candidate
                        for candidate in phase_extremum_candidates
                        if _periodic_extremum_candidate_may_cross_branch(
                            candidate,
                            extremum_operator,
                            branch.interval,
                            ops,
                        )
                    )
                finally:
                    ops.record_phase_profile(
                        "periodic_phase_sample_extremum_filter",
                        perf_counter() - stage_start,
                    )
            if branch_extremum_candidates:
                for candidate in branch_extremum_candidates:
                    stage_start = perf_counter()
                    try:
                        candidate_has_solution = (
                            _periodic_extremum_candidate_has_chart_solution(
                                candidate,
                                cast(str, extremum_operator),
                                chart,
                                ops,
                            )
                        )
                    finally:
                        ops.record_phase_profile(
                            "periodic_phase_sample_extremum_evaluation",
                            perf_counter() - stage_start,
                        )
                    if candidate_has_solution:
                        return True
    if self.affine_periodic_calls:
        stage_start = perf_counter()
        try:
            affine_sample_satisfies = _affine_periodic_sample_satisfies(
                self,
                x,
                y,
                ops,
            )
        finally:
            ops.record_phase_profile(
                "periodic_phase_sample_affine_evaluation",
                perf_counter() - stage_start,
            )
        if affine_sample_satisfies:
            return True
    return False


def _diagonal_product_witness(
    formula: _Formula, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> bool:
    # Two factors may have compatible signs only near x = y. Tupper §4.2.4
    # needs one contained point satisfying the entire original comparison.
    lo, hi = max(x.lo, y.lo), min(x.hi, y.hi)
    if not lo < hi or not _finite_nonempty_coordinates(x, y):
        return False
    if len(formula.alternatives) != 1:
        return False
    alternative = formula.alternatives[0]
    if len(alternative) != 1:
        return False
    relation = alternative[0]
    if relation.operator not in {"<", ">"} or not any(
        isinstance(side, ast.BinOp) and isinstance(side.op, ast.Mult)
        for side in (relation.left, relation.right)
    ):
        return False
    value = lo * 0.5 + hi * 0.5
    if not (x.lo <= value <= x.hi and y.lo <= value <= y.hi):
        return False
    ops.cooperate()
    return _formula_point_sample_satisfies(formula, ops, value, value)


def _formula_has_subpixel_sample_solution(
    self: _Formula,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    if not self.supports_subpixel_sample_solution():
        return False
    chart = _ChartDomain(x, y)
    if any(
        _formula_point_sample_satisfies(self, ops, x_value, y_value)
        for x_value, y_value in _chart_sample_points(chart)
    ):
        return True
    if _diagonal_product_witness(self, x, y, ops):
        return True
    return _exact_affine_guard_witness(self, x, y, ops).point is not None


def _formula_has_affine_periodic_section_absence(
    self: _Formula,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    return all(
        any(
            constraint.affine_periodic_calls
            and not constraint.composite_periodic_phases
            and _affine_periodic_relation_section_is_absent(constraint, x, y, ops)
            for constraint in alternative
        )
        for alternative in self.alternatives
    )


def _periodic_box_sample_satisfies(
    formula: _Formula,
    ops: _IntervalOps,
    box: _ChartDomain,
    sampled_points: set[tuple[float, float]],
) -> bool:
    stage_start = perf_counter()
    try:
        points = _chart_sample_points(box)
    finally:
        ops.record_phase_profile(
            "periodic_phase_sample_chart_points",
            perf_counter() - stage_start,
        )
    for x_value, y_value in points:
        if (x_value, y_value) in sampled_points:
            continue
        sampled_points.add((x_value, y_value))
        stage_start = perf_counter()
        try:
            satisfies = _formula_sample_satisfies(formula, ops, x_value, y_value)
        finally:
            ops.record_phase_profile(
                "periodic_phase_sample_composite_point_evaluation",
                perf_counter() - stage_start,
            )
        if satisfies:
            return True
    return False


def _formula_sample_satisfies(
    formula: _Formula,
    ops: _IntervalOps,
    x_value: float,
    y_value: float,
) -> bool:
    return _formula_point_sample_satisfies(
        formula,
        ops,
        x_value,
        y_value,
        profile_prefix="periodic_phase_sample_point",
    )


def _formula_point_sample_satisfies(
    formula: _Formula,
    ops: _IntervalOps,
    x_value: float,
    y_value: float,
    *,
    profile_prefix: str | None = None,
) -> bool:
    # Structural sharing is local to this point. The ops-owned cache also
    # reuses separable subexpressions at identical dependency intervals.
    if profile_prefix == "periodic_phase_sample_point":
        ops.record_periodic_sample_point(x_value, y_value)
    eval_cache: dict[str, _EvalResult] = {}
    if profile_prefix is None:
        x = ops.point(x_value)
        y = ops.point(y_value)
    else:
        stage_start = perf_counter()
        try:
            x = ops.point(x_value)
            y = ops.point(y_value)
        finally:
            ops.record_phase_profile(
                f"{profile_prefix}_setup",
                perf_counter() - stage_start,
            )
    if any(
        _decimal_digit_relation(alternative, x, y, ops) is not None
        for alternative in formula.alternatives
    ):
        # Point witnesses are ordinary relation evaluations (Tupper 4.2.4).
        # Reuse the exact decimal-digit model here so outward rounding in the
        # generic floor/mod/power tree does not hide a satisfying sample.
        return _bool_is_true(
            _formula_relation(
                formula,
                x,
                y,
                ops,
                allow_periodic_absence=False,
                allow_deep_periodic_absence=False,
                allow_mod_phase_section_absence=False,
            )
        )
    return any(
        all(
            _relation_sample_satisfies(
                relation,
                ops,
                x,
                y,
                eval_cache=eval_cache,
                profile_prefix=profile_prefix,
            )
            for relation in alternative
        )
        for alternative in formula.alternatives
    )


def _affine_periodic_sample_satisfies(
    formula: _Formula,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    stage_start = perf_counter()
    try:
        x_values = list(_witness_axis_samples(x))
        y_values = list(_witness_axis_samples(y))
        x_seen = set(x_values)
        y_seen = set(y_values)
    finally:
        ops.record_phase_profile(
            "periodic_phase_sample_affine_seed_points",
            perf_counter() - stage_start,
        )
    has_periodic_samples = False

    stage_start = perf_counter()
    try:
        new_calls = 0
        for call in formula.affine_periodic_calls:
            append = _append_affine_periodic_boundary_samples
            if _single_axis_affine(call.args[0]) is None:
                if new_calls >= _EXACT_PERIODIC_NEW_CALL_LIMIT:
                    continue
                new_calls += 1
                append = _append_exact_affine_periodic_boundary_samples
            has_periodic_samples = (
                append(
                    call,
                    x,
                    y,
                    ops,
                    x_values,
                    x_seen,
                    y_values,
                    y_seen,
                )
                or has_periodic_samples
            )
    finally:
        ops.record_phase_profile(
            "periodic_phase_sample_affine_boundary_samples",
            perf_counter() - stage_start,
        )

    if not has_periodic_samples:
        return False

    for x_value in x_values:
        for y_value in y_values:
            stage_start = perf_counter()
            try:
                sample_satisfies = _formula_sample_satisfies(
                    formula,
                    ops,
                    x_value,
                    y_value,
                )
            finally:
                ops.record_phase_profile(
                    "periodic_phase_sample_affine_point_evaluation",
                    perf_counter() - stage_start,
                )
            if sample_satisfies:
                return True
    return False


from typing import Iterable


def _section_samples_have_solution(
    formula: _Formula,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
    samples: Iterable[tuple[float, float]],
) -> bool:
    return any(
        x.lo <= px <= x.hi
        and y.lo <= py <= y.hi
        and _formula_point_sample_satisfies(formula, ops, px, py)
        for px, py in samples
    )
