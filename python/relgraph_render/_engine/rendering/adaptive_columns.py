# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast
from dataclasses import dataclass, field

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import _Formula
from relgraph_render._engine.intervals.kernel import _CInterval
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.proofs.geometry import _midpoint
from relgraph_render._engine.rendering.explicit_columns import (
    _ExplicitColumn,
    _explicit_column_enclosures,
    _explicit_column_state,
)
from relgraph_render._engine.rendering.guarded_explicit import (
    _guarded_explicit_resources,
)


@dataclass(frozen=True)
class _AdaptiveColumnPiece:
    domain: _CInterval
    column: _ExplicitColumn


@dataclass
class _AdaptiveColumnSearch:
    frontier: list[tuple[_CInterval, int]]
    pieces: list[_AdaptiveColumnPiece] = field(default_factory=list)
    scan_cached: bool = True


def _adaptive_column_eligible(formula: _Formula) -> bool:
    # Resource policy for optional search only; ordinary admission is unchanged.
    return len(formula.alternatives) == 1 and _guarded_explicit_resources(
        formula.alternatives[0]
    )


def _adaptive_column_step(
    search: _AdaptiveColumnSearch,
    expression: ast.AST,
    y: _CInterval,
    witness_y: _CInterval,
    ops: _IntervalOps,
) -> tuple[_AdaptiveColumnPiece | None, Ternary, bool]:
    """One bounded node or cached-certificate attempt, never subset absence.

    At most31 completed nodes/4 calls each per column; failed attempts remain
    retryable and their actual evaluator work is additional and observable.
    """
    if search.scan_cached:
        for piece in search.pieces:
            if (
                _explicit_column_state(piece.column, y, witness_y, ops)
                == Ternary.PRESENT
            ):
                search.scan_cached = False
                return piece, Ternary.PRESENT, not search.frontier
    if not search.frontier:
        search.scan_cached = False
        return None, Ternary.UNDECIDED, True
    domain, depth = search.frontier[-1]
    column = _explicit_column_enclosures(expression, domain, domain, ops)
    piece = _AdaptiveColumnPiece(domain, column)
    state = _explicit_column_state(column, y, witness_y, ops)
    middle = _midpoint(domain)
    children = []
    if depth < 4 and domain.lo < middle < domain.hi:
        children = [
            (ops.make(middle, domain.hi), depth + 1),
            (ops.make(domain.lo, middle), depth + 1),
        ]
    # Complete all possibly-failing proof/allocation work before mutation.
    search.frontier.pop()
    search.pieces.append(piece)
    search.frontier.extend(children)
    search.scan_cached = False
    return (
        piece,
        state if state == Ternary.PRESENT else Ternary.UNDECIDED,
        not search.frontier,
    )
