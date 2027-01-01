# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from dataclasses import dataclass
from heapq import merge

from .geometry import _Region


@dataclass(frozen=True)
class _SignReflection:
    """Exact original-grid geometry; the caller certifies predicate invariance."""

    width: int
    height: int
    reflect_x: bool
    reflect_y: bool

    @classmethod
    def for_edges(cls, x_edges, y_edges) -> _SignReflection | None:
        def matches(edges):
            return len(edges) > 2 and all(
                lo == -other_hi and hi == -other_lo
                for (lo, hi), (other_lo, other_hi) in zip(edges, reversed(edges))
            )

        rx, ry = matches(x_edges), matches(y_edges)
        return cls(len(x_edges) - 1, len(y_edges) - 1, rx, ry) if rx or ry else None

    def orbit(self, col: int, row: int) -> tuple[tuple[int, int], ...]:
        mx, my = self.width - 1 - col, self.height - 1 - row
        columns = (col, mx) if self.reflect_x and mx != col else (col,)
        rows = (row, my) if self.reflect_y and my != row else (row,)
        return tuple((x, y) for y in rows for x in columns)

    def representative_tiles(self) -> _RepresentativeTiles:
        return _RepresentativeTiles(self)


def _radial_order(columns: int, rows: int):
    # Every line already runs from near to far. Merge by squared
    # distance, keeping only one head per line on the shorter axis.
    def line(i):
        for j in range(max(columns, rows)):
            row, col = (i, j) if rows <= columns else (j, i)
            yield (2 * i + 1)**2 + (2 * j + 1)**2, row, col

    for _, row, col in merge(*(line(i) for i in range(min(columns, rows)))):
        yield row, col


def _spread_order(columns: int, rows: int):
    # Retain the interleaved order on partially reflected views.
    count = columns * rows
    bits = (count - 1).bit_length()
    for rank in range(1 << bits):
        index = int(f"{rank:0{bits}b}"[::-1], 2)
        if index < count:
            yield divmod(index, columns)


class _RepresentativeTiles:
    """Stream one quadrant outward, or spread work along an unpaired axis."""

    def __init__(self, reflection: _SignReflection):
        self._width, self._height = reflection.width, reflection.height
        self._left = self._width // 2 if reflection.reflect_x else 0
        self._bottom = self._height // 2 if reflection.reflect_y else 0
        centered = reflection.reflect_x and reflection.reflect_y
        self._size = size = 4 if centered else 16
        columns = (self._width - self._left + size - 1) // size
        rows = (self._height - self._bottom + size - 1) // size
        self._remaining = columns * rows
        self._order = (_radial_order if centered else _spread_order)(columns, rows)

    def __iter__(self):
        return self

    def __len__(self):
        return self._remaining

    def __next__(self) -> _Region:
        row, col = next(self._order)
        self._remaining -= 1
        size = self._size
        x, y = self._left + col * size, self._bottom + row * size
        return _Region(x, min(x + size, self._width), y, min(y + size, self._height))
