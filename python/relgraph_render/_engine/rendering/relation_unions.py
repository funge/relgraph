# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Tupper O08: specialized disjuncts with conservative whole-formula fallback."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from typing import Literal

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import _Formula
from relgraph_render._engine.intervals.kernel import _CInterval
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.rendering.explicit_columns import (
    _explicit_column_expression,
)
from relgraph_render._engine.rendering.explicit_rows import _explicit_row_expression
from relgraph_render._engine.rendering.guarded_explicit import (
    _GuardedExplicit,
    _GuardedExplicitPlan,
    _guarded_explicit_resources,
    _guarded_explicit_plan,
    _guarded_explicit_enclosures,
    _guarded_explicit_state,
)

_MAX_ALTERNATIVES = 8
_MAX_RELATIONS = 32
_MAX_NODES = 256


@dataclass(frozen=True)
class _RelationUnionPlan:
    # None retains an unsupported ORIGINAL alternative, never an absence proof.
    alternatives: tuple[_GuardedExplicitPlan | None, ...]
    input_axis: Literal["x", "y"] | None


@dataclass(frozen=True)
class _UnionCacheEntry:
    geometry: tuple[float, float, float | None, float | None]
    certificate: _GuardedExplicit


@dataclass
class _RelationUnionCache:
    # One last original-axis input certificate per alternative; no guard truth.
    entries: list[_UnionCacheEntry | None]
    # Diagnostic provenance for THIS call only, never a reused truth result.
    winning_alternative: int | None = None


def _relation_union_plan(
    formula: _Formula, ops: _IntervalOps
) -> _RelationUnionPlan | None:
    if not 2 <= len(formula.alternatives) <= _MAX_ALTERNATIVES:
        return None
    count = 0
    relations = 0
    pending: list[ast.AST] = []
    for alternative in formula.alternatives:
        if not alternative:
            return None
        relations += len(alternative)
        if relations > _MAX_RELATIONS:
            return None
        for relation in alternative:
            for node in (relation.left, relation.right):
                count += 1
                if count > _MAX_NODES:
                    return None
                pending.append(node)
    while pending:
        for child in ast.iter_child_nodes(pending.pop()):
            count += 1
            if count > _MAX_NODES:
                return None
            pending.append(child)
    plans: list[_GuardedExplicitPlan | None] = []
    reversed_anchors: list[int] = []
    for alternative in formula.alternatives:
        # These admission helpers read only alternatives. All expression and
        # guard ASTs are ORIGINAL objects; no inherited phase metadata is used.
        isolated = replace(formula, alternatives=(alternative,))
        if len(alternative) > 1:
            plans.append(_guarded_explicit_plan(isolated, ops))
            continue
        if not _guarded_explicit_resources(alternative):
            plans.append(None)
            continue
        expression = _explicit_column_expression(isolated, ops)
        axis: Literal["x", "y"] = "x"
        if expression is None:
            expression = _explicit_row_expression(isolated, ops)
            axis = "y"
        if expression is alternative[0].left:
            reversed_anchors.append(len(plans))
        plans.append(
            None if expression is None else _GuardedExplicitPlan(axis, expression, ())
        )
    # Tupper §§4.3, 4.5: keep the input strip fixed across output pixels.
    # Only extend admission when all alternatives can share strip order.
    # Otherwise keep the original plans, including unsupported branches.
    axes = {p.input_axis if p is not None else None for p in plans}
    if len(axes) != 1:
        for index in reversed_anchors:
            plans[index] = None
    if not any(p is not None for p in plans):
        return None
    return _RelationUnionPlan(tuple(plans), axes.pop() if len(axes) == 1 else None)


def _relation_union_cache(plan: _RelationUnionPlan) -> _RelationUnionCache:
    return _RelationUnionCache([None] * len(plan.alternatives))


def _relation_union_state(
    plan: _RelationUnionPlan,
    cache: _RelationUnionCache,
    x: _CInterval,
    y: _CInterval,
    witness_x: _CInterval,
    witness_y: _CInterval,
    ops: _IntervalOps,
) -> Ternary:
    cache.winning_alternative = None
    unresolved = False
    for index, branch in enumerate(plan.alternatives):
        if branch is None:
            unresolved = True
            continue
        domain, inward = (x, witness_x) if branch.input_axis == "x" else (y, witness_y)
        key = (
            domain.lo,
            domain.hi,
            None if ops.is_empty(inward) else inward.lo,
            None if ops.is_empty(inward) else inward.hi,
        )
        entry = cache.entries[index]
        if entry is None or entry.geometry != key:
            entry = _UnionCacheEntry(
                key, _guarded_explicit_enclosures(branch, domain, inward, ops)
            )
            cache.entries[index] = entry
        state = _guarded_explicit_state(
            branch, entry.certificate, x, y, witness_x, witness_y, ops
        )
        if state == Ternary.PRESENT:
            cache.winning_alternative = index
            return Ternary.PRESENT
        if state != Ternary.ABSENT:
            unresolved = True
    return Ternary.UNDECIDED if unresolved else Ternary.ABSENT
