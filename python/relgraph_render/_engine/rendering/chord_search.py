# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded scanline proposals; only an owned continuous chord can paint."""

from collections import deque
from collections.abc import Generator, Iterator
from functools import lru_cache
from math import isfinite, nextafter

from ..evaluation.context import _EvalResult, _IntervalOps
from ..formulas.model import _Relation
from ..intervals.core import _bool_is_true
from ..proofs.residuals import _relation_residual
from ..proofs.sign_change import _sample_residual_sign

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


def _chord_probes(
    relation: _Relation,
    ops: _IntervalOps,
    x_edges: tuple[tuple[float, float], ...],
    y_edges: tuple[tuple[float, float], ...],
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
        left = yield from sign(axis, a, v)
        right = yield from sign(axis, b, v)
        if _opposite(left, right):
            proof = residual(axis, a, b, v)
            pixel = (lo, fixed) if axis == 0 else (fixed, lo)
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
            for segment in segment_orders[axis]:
                lo = _STRIDE * segment
                hi = min(lo + _STRIDE, sizes[axis])
                yield from inspect(axis, fixed, lo, hi, (index + segment) % 8 == 0)
