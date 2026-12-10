# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from dataclasses import dataclass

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


class _RepresentativeTiles:
    """Stream the same spread order without sorting or storing raster tiles."""

    def __init__(self, reflection: _SignReflection):
        self._width, self._height = reflection.width, reflection.height
        self._left = self._width // 2 if reflection.reflect_x else 0
        self._bottom = self._height // 2 if reflection.reflect_y else 0
        self._columns = (self._width - self._left + 15) // 16
        rows = (self._height - self._bottom + 15) // 16
        self._count = self._remaining = self._columns * rows
        self._bits = (self._count - 1).bit_length()
        self._rank = 0

    def __iter__(self):
        return self

    def __len__(self):
        return self._remaining

    def __next__(self) -> _Region:
        while self._remaining:
            rank = self._rank
            self._rank += 1
            index = int(f"{rank:0{self._bits}b}"[::-1], 2)
            if index >= self._count:
                continue
            self._remaining -= 1
            row, col = divmod(index, self._columns)
            x, y = self._left + col * 16, self._bottom + row * 16
            return _Region(x, min(x + 16, self._width), y, min(y + 16, self._height))
        raise StopIteration
