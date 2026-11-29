# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Shared strict comparisons for interval values and evaluation branch sets."""

from __future__ import annotations

from relgraph_eval.comparisons import (
    _compare_eval_sets as _compare_eval_sets,
    _compare_intervals as _compare_intervals,
)


import ast
from typing import cast

from ..formulas.model import _Relation
from ..formulas.exact_constants import _constant_relation_sign
from .context import _EvalResult, _EvalSet
from ..intervals.core import _bool_is_true
from ..intervals.kernel import _CBoolInterval


def _source_constant_relation_sign(relation: _Relation) -> int | None:
    cached = cast(
        tuple[ast.AST, ast.AST, str, int | None] | None,
        relation.__dict__.get("_bounded_constant_relation_sign"),
    )
    if (
        cached is not None
        and cached[0] is relation.left
        and cached[1] is relation.right
        and cached[2] == relation.operator
    ):
        return cached[3]
    sign = _constant_relation_sign(relation.left, relation.right)
    relation.__dict__["_bounded_constant_relation_sign"] = (
        relation.left,
        relation.right,
        relation.operator,
        sign,
    )
    return sign


def _constant_relation_comparison(
    relation: _Relation, comparison: _CBoolInterval
) -> _CBoolInterval:
    sign = _source_constant_relation_sign(relation)
    if sign is None:
        return comparison
    truth = {
        "=": sign == 0,
        "==": sign == 0,
        "!=": sign != 0,
        "<": sign < 0,
        "<=": sign <= 0,
        ">": sign > 0,
        ">=": sign >= 0,
    }[relation.operator]
    return _CBoolInterval(truth, truth)


def _refine_constant_set_relation(
    relation: _Relation,
    left: _EvalSet,
    right: _EvalSet,
    comparison: _CBoolInterval,
) -> _CBoolInterval:
    """Refine only an ordinary MAYBE after both original set operands."""
    if comparison.lo == comparison.hi:
        return comparison
    if not _bool_is_true(left.defined) or not _bool_is_true(right.defined):
        return comparison
    if not left.branches or not right.branches:
        return comparison
    if any(
        not _bool_is_true(branch.defined)
        or not branch.interval.lo <= branch.interval.hi
        for branch in (*left.branches, *right.branches)
    ):
        return comparison
    return _constant_relation_comparison(relation, comparison)


def _refine_constant_scalar_relation(
    relation: _Relation,
    left: _EvalResult,
    right: _EvalResult,
    comparison: _CBoolInterval,
) -> _CBoolInterval:
    """Same source proof for an original, defined scalar point predicate."""
    if comparison.lo == comparison.hi:
        return comparison
    if not _bool_is_true(left.defined) or not _bool_is_true(right.defined):
        return comparison
    if (
        not left.interval.lo <= left.interval.hi
        or not right.interval.lo <= right.interval.hi
    ):
        return comparison
    return _constant_relation_comparison(relation, comparison)
