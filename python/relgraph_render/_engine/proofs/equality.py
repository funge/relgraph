# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast

from ..evaluation.context import _IntervalOps
from ..formulas.model import _Formula
from ..intervals.kernel import _CInterval
from .context import _Box
from . import geometry as _geometry
from . import monotonic as _monotonic_proofs


_EQUALITY_ABSENCE_MAX_BOXES = 64

_EQUALITY_ABSENCE_MAX_DEPTH = 12


def _equality_absence_plan(
    formula: _Formula,
) -> _monotonic_proofs._MonotonicPlan | None:
    """Bounded policy measured in python-equality-absence-prototype.md.

    Guarded/mixed alternatives and unsupported syntax keep ordinary proofs.
    Division is only syntactically eligible here; evaluation must certify its
    domain over the entire original box before any optional cover search.
    """
    if any(
        len(a) != 1 or a[0].operator not in {"=", "=="} for a in formula.alternatives
    ):
        return None
    residuals = tuple(
        ast.BinOp(a[0].left, ast.Sub(), a[0].right) for a in formula.alternatives
    )
    names = [
        n.id for expr in residuals for n in ast.walk(expr) if isinstance(n, ast.Name)
    ]
    if names.count("x") < 2 and names.count("y") < 2:
        return None
    if not any(isinstance(n, ast.Div) for expr in residuals for n in ast.walk(expr)):
        return None
    return _monotonic_proofs._monotonic_expression_plan(residuals, allow_division=True)


def _equality_box_is_absent(
    plan: _monotonic_proofs._MonotonicPlan,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    initial = _monotonic_proofs._monotonic_evaluate(plan, x, y, ops)
    if initial is None:
        return False
    # Every alternative must be false; equality at either endpoint is not
    # absence. No continuous extension across a denominator zero is permitted.
    for index, first in enumerate(initial):
        if first[0].lo > 0.0 or first[0].hi < 0.0:
            continue
        lower = _monotonic_proofs._monotonic_extremum_bound(
            plan,
            x,
            y,
            ops,
            initial,
            index=index,
            upper=False,
            stop_outside_zero=True,
        )
        if lower > 0.0:
            continue
        upper = _monotonic_proofs._monotonic_extremum_bound(
            plan,
            x,
            y,
            ops,
            initial,
            index=index,
            upper=True,
            stop_outside_zero=True,
        )
        if upper >= 0.0:
            return False
    return True


def _equality_cover_is_absent(
    plan: _monotonic_proofs._MonotonicPlan,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    # Tupper 4.2.5: accept only a complete closed cover. Search cost and the
    # eligibility rejection are recorded separately from ordinary pixel boxes.
    processed = split = 0
    proven = False
    reason = "domain"
    try:
        if (
            _monotonic_proofs._monotonic_evaluate(plan, x, y, ops, derivatives=False)
            is None
        ):
            return False
        pending = [_Box(x, y, 0)]
        reason = "box_budget"
        while pending and processed < _EQUALITY_ABSENCE_MAX_BOXES:
            box = pending.pop()
            processed += 1
            if _equality_box_is_absent(plan, box.x, box.y, ops):
                continue
            if box.depth >= _EQUALITY_ABSENCE_MAX_DEPTH:
                reason = "depth_limit"
                return False
            children = _geometry._split_residual_box(box, ops)
            if not children:
                reason = "unsplittable"
                return False
            split += 1
            pending.extend(children)
        proven = not pending
        if proven:
            reason = "proven"
        return proven
    finally:
        ops.record_section_search(
            "equality_monotonic",
            proven_absent=proven,
            processed_boxes=processed,
            split_boxes=split,
            stop_reason=reason,
        )
