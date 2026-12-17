# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded scanline proposals; only a contained point or continuous chord can paint."""

import ast
from bisect import bisect_left
from collections import deque
from collections.abc import Generator, Iterator
from functools import lru_cache
from fractions import Fraction
from math import ceil, floor, isfinite, nextafter

from ..evaluation.context import _EvalResult, _IntervalOps
from ..evaluation.functions.core import _eval_expr_set
from ..formulas.lattice import _point_relations_node_budget
from ..formulas.model import (
    _Formula, _Relation, _ast_equivalent, _call_operand, _plain_trig_arithmetic,
)
from ..intervals.core import _bool_is_true
from ..proofs.lattice import _GCDAffinePointPlan
from ..proofs.relation_policy import _relation_sample_satisfies
from ..proofs.residuals import _relation_residual
from ..proofs.sign_change import _relation_has_strict_sign_change, _sample_residual_sign
from ..proofs.witnesses import _formula_point_sample_satisfies, _formula_sign_change_relations
from ...traversal import _Region

_STRIDE = 8


def _midpoint_order(length: int) -> Iterator[int]:
    queue = deque([(0, length)])
    while queue:
        lo, hi = queue.popleft()
        mid = (lo + hi) // 2
        yield mid
        if lo < mid:
            queue.append((lo, mid))
        if mid + 1 < hi:
            queue.append((mid + 1, hi))


def _opposite(a: int | None, b: int | None) -> bool:
    return (a == 1 and b == -1) or (a == -1 and b == 1)


def _two_sided_trig(relation: _Relation, ops: _IntervalOps) -> bool:
    """Scheduling only. Prove the original residual, including any absolute values."""
    for side in (relation.left, relation.right):
        inner = _call_operand(side, "abs") or side
        # Only sin and cos calls survive this bounded grammar.
        if not _plain_trig_arithmetic(inner) or ops.expression_dependency(inner) != "xy":
            return False
        if not any(isinstance(node, ast.Call) for node in ast.walk(inner)):
            return False
    return relation.abs_identity_argument() is None


def _guarded_chord_equation(formula: _Formula) -> _Relation | None:
    """Only one active equation. Reflexive equalities remain domain guards."""
    if len(formula.alternatives) != 1:
        return None
    terms = formula.alternatives[0]
    if not 2 <= len(terms) <= 8:
        return None
    if not _point_relations_node_budget(terms, max_nodes=3072):
        return None
    active = [
        t for t in terms if t.operator in ("=", "==") and not _ast_equivalent(t.left, t.right)
    ]
    if len(active) != 1 or not active[0].repeats_angular_expression:
        return None
    return active[0]


def _chord_probes(
    relation: _Relation,
    ops: _IntervalOps,
    x_edges: tuple[tuple[float, float], ...],
    y_edges: tuple[tuple[float, float], ...],
    *,
    guarded: _Formula | None = None,
) -> Generator[tuple[int, int] | None, None, None]:
    """Each yield charges one bounded probe, including cached point samples."""
    edges = (x_edges, y_edges)
    sizes = tuple(len(axis) - 1 for axis in edges)

    @lru_cache(maxsize=4096)
    def point_sign(x: float, y: float) -> int | None:
        return _sample_residual_sign(relation, ops, x, y)

    def sign(axis: int, u: float, v: float) -> Generator[None, None, int | None]:
        result = point_sign(u, v) if axis == 0 else point_sign(v, u)
        yield None
        return result

    def residual(axis: int, a: float, b: float, v: float) -> _EvalResult:
        u, fixed = ops.make(a, b), ops.point(v)
        x, y = (u, fixed) if axis == 0 else (fixed, u)
        return _relation_residual(relation, x, y, ops)

    def inspect(
        axis: int, fixed: int, lo: int, hi: int, recover: bool
    ) -> Generator[tuple[int, int] | None, None, None]:
        moving, other = edges[axis], edges[1 - axis]
        p, q = other[fixed][1], other[fixed + 1][0]
        v = p / 2 + q / 2
        if not p < v < q:
            yield None
            return
        left = yield from sign(axis, moving[lo][0], v)
        right = yield from sign(axis, moving[hi][0], v)
        if not _opposite(left, right) and recover and hi - lo > 1:
            # A same-sign segment may hide a pair of crossings. Check a
            # staggered midpoint when interval exclusion cannot dismiss it.
            cover = residual(axis, moving[lo][0], moving[hi][1], v).interval
            yield None
            if cover.lo <= 0 <= cover.hi:
                mid = (lo + hi) // 2
                yield from inspect(axis, fixed, lo, mid, False)
                yield from inspect(axis, fixed, mid, hi, False)
            return
        if not _opposite(left, right):
            return
        while hi - lo > 1:
            mid = (lo + hi) // 2
            middle = yield from sign(axis, moving[mid][0], v)
            if _opposite(left, middle):
                hi, right = mid, middle
            elif _opposite(middle, right):
                lo, left = mid, middle
            else:
                return
        # Scanline samples suggest an owner; they do NOT certify it. Rerun
        # signs on endpoints strictly inside the original, exact pixel.
        p, q = moving[lo][1], moving[hi][0]
        a, b = nextafter(p, q), nextafter(q, p)
        if not (isfinite(a) and isfinite(b) and p < a < b < q):
            return
        pixel = (lo, fixed) if axis == 0 else (fixed, lo)
        if guarded is not None:
            # Tupper §4.2.6: recheck the original sides on the inner chord.
            # All guards must hold throughout the same connected segment.
            u, center = ops.make(a, b), ops.point(v)
            x, y = (u, center) if axis == 0 else (center, u)
            allowed = _formula_sign_change_relations(guarded, x, y, ops, cheap=True)
            yield None
            if not any(term is relation for term in allowed):
                return
            lhs = _eval_expr_set(relation.left, x, y, ops)
            yield None
            rhs = _eval_expr_set(relation.right, x, y, ops)
            yield None
            yield pixel if _relation_has_strict_sign_change(relation, x, y, ops, lhs, rhs) else None
            return
        left = yield from sign(axis, a, v)
        right = yield from sign(axis, b, v)
        if _opposite(left, right):
            proof = residual(axis, a, b, v)
            yield pixel if proof.continuous and _bool_is_true(proof.defined) else None

    rows = [_midpoint_order(sizes[1]), _midpoint_order(sizes[0])]
    segment_orders = [
        tuple(_midpoint_order((size + _STRIDE - 1) // _STRIDE)) for size in sizes
    ]
    for index in range(max(sizes)):
        for axis in (0, 1):
            fixed = next(rows[axis], None)
            if fixed is None:
                continue
            if guarded is not None:
                # Offset the dyadic lines away from repeated tile boundaries.
                length = sizes[1 - axis]
                fixed = (fixed + length // 21) % length
            for segment in segment_orders[axis]:
                lo = _STRIDE * segment
                hi = min(lo + _STRIDE, sizes[axis])
                recover = guarded is None and (index + segment) % 8 == 0
                yield from inspect(axis, fixed, lo, hi, recover)


def _gcd_probes(
    relation: _Relation,
    plan: _GCDAffinePointPlan,
    ops: _IntervalOps,
    x_edges: tuple[tuple[float, float], ...],
    y_edges: tuple[tuple[float, float], ...],
) -> Iterator[tuple[int, int] | None]:
    """Try A = k Q/4 on spread-out scanlines. Only the actual point is proof."""
    c, a, b, unit = plan
    vertical = abs(b) > abs(a)
    moving, fixed = (y_edges, x_edges) if vertical else (x_edges, y_edges)
    slope, cross = (b, a) if vertical else (a, b)
    step = unit / 4
    lo, hi = sorted((slope * Fraction(moving[0][1]), slope * Fraction(moving[-1][0])))
    for row in _midpoint_order(len(fixed) - 1):
        p, q = fixed[row][1], fixed[row + 1][0]
        v = p / 2 + q / 2
        if not p < v < q:
            yield None
            continue
        offset = c + cross * Fraction(v)
        first, last = ceil((lo + offset) / step), floor((hi + offset) / step)
        if first > last:
            yield None
            continue
        # Even a very large viewport gets at most 32 proposals per line.
        stride = (last - first) // 32 + 1
        for k in range(first, last + 1, stride):
            u = float((k * step - offset) / slope)
            col = bisect_left(moving, (u,)) - 1
            if not (0 <= col < len(moving) - 1 and moving[col][1] < u < moving[col + 1][0]):
                yield None
                continue
            x, y = (v, u) if vertical else (u, v)
            pixel = (row, col) if vertical else (col, row)
            yield pixel if _relation_sample_satisfies(
                relation, ops, ops.point(x), ops.point(y)
            ) else None


def _alternate_probes(
    streams: list[Iterator[tuple[int, int] | None]],
) -> Iterator[tuple[int, int] | None]:
    """A whole alternative can prove presence. Never pair signs across branches."""
    pending = deque(streams)
    while pending:
        stream = pending.popleft()
        try:
            pixel = next(stream)
        except StopIteration:
            continue
        pending.append(stream)
        yield pixel


def _inequality_probes(
    formula: _Formula,
    ops: _IntervalOps,
    leaves: list[_Region],
    x_edges: tuple[tuple[float, float], ...],
    y_edges: tuple[tuple[float, float], ...],
) -> Iterator[tuple[int, int] | None]:
    """One contained sample per selected leaf. A miss proves nothing."""
    count = min(1024, len(leaves))
    for i in range(count):
        tile = leaves[(2 * i + 1) * len(leaves) // (2 * count)]
        # Vary the position to avoid sampling a periodic pattern at one phase.
        width = tile.x1 - tile.x0
        x = tile.x0 + i % width
        y = tile.y0 + (i // width) % (tile.y1 - tile.y0)
        a, b = x_edges[x][1], x_edges[x + 1][0]
        c, d = y_edges[y][1], y_edges[y + 1][0]
        u, v = a / 2 + b / 2, c / 2 + d / 2
        if a < u < b and c < v < d and _formula_point_sample_satisfies(formula, ops, u, v):
            yield x, y
        else:
            yield None
