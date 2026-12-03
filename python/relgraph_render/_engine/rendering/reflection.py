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

    def representative_tiles(self) -> list[_Region]:
        # Keep original pixel edges, including the central cell on odd axes.
        left = self.width // 2 if self.reflect_x else 0
        bottom = self.height // 2 if self.reflect_y else 0
        tiles = [
            _Region(x, min(x + 16, self.width), y, min(y + 16, self.height))
            for y in range(bottom, self.height, 16)
            for x in range(left, self.width, 16)
        ]
        # Spread early work across the representative area without changing
        # local tile ownership or the existing proof quantum.
        bits = (len(tiles) - 1).bit_length()
        return [
            tiles[i]
            for i in sorted(
                range(len(tiles)), key=lambda i: int(f"{i:0{bits}b}"[::-1], 2)
            )
        ]
