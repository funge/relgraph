# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast

from ..evaluation.context import _IntervalOps
from ..evaluation.functions.core import _eval_expr, _eval_expr_set
from ..evaluation.functions.sinc import _sinc_interval
from ..formulas.model import _Relation, _ast_equivalent
from ..intervals.core import _bool_is_true
from ..intervals.kernel import _CInterval


def _sinc_quotient_relation_is_absent(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    parts = _sinc_quotient_parts(relation)
    if parts is None:
        return False
    phase, other = parts

    phase_value = _eval_expr(phase, x, y, ops)
    if not _bool_is_true(phase_value.defined):
        return False
    sinc_range = _sinc_interval(phase_value.interval, ops)
    if sinc_range is None:
        return False

    other_value = _eval_expr_set(other, x, y, ops)
    if not other_value.branches or not _bool_is_true(other_value.defined):
        return False
    if all(branch.interval.lo >= 1.0 for branch in other_value.branches):
        # Tupper 4.1.5 and 4.2.1 define the rendered graph over the actual
        # domain of a partial specification, and division is undefined when
        # its denominator is zero (3.2.27).  For every real t != 0,
        # sin(t) / t < 1.  This strict range fact is stronger than the closed
        # interval hull, whose conservative supremum is 1 at the excluded
        # removable hole.  It therefore proves equality impossible when the
        # other side is at least 1, without filling the undefined t = 0 point.
        return True
    return all(
        ops.is_empty(ops.intersect(branch.interval, sinc_range))
        for branch in other_value.branches
    )


def _sinc_quotient_parts(relation: _Relation) -> tuple[ast.AST, ast.AST] | None:
    division_equation = relation.division_equation()
    if division_equation is None:
        return None

    numerator, denominator, other = division_equation
    if not (
        isinstance(numerator, ast.Call)
        and isinstance(numerator.func, ast.Name)
        and numerator.func.id == "sin"
        and len(numerator.args) == 1
        and _ast_equivalent(numerator.args[0], denominator)
    ):
        return None
    return denominator, other
