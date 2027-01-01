# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations
from dataclasses import dataclass, field
from collections.abc import Iterable
from typing import TYPE_CHECKING, Protocol, TypeVar
import math


if TYPE_CHECKING:
    from ._engine.proofs.rewrites import _PhaseCertificate


@dataclass(frozen=True, slots=True)
class _Region:
    x0: int
    x1: int
    y0: int
    y1: int
    depth: int = 0
    # Optional proof data follows this job through queue reordering. Geometry
    # alone identifies a region. Siblings share the same immutable certificate.
    phase_parent: _PhaseCertificate | None = field(default=None, compare=False, repr=False)

    @property
    def is_pixel(self) -> bool:
        return self.x1 - self.x0 == 1 and self.y1 - self.y0 == 1


class Depth(Protocol):
    @property
    def depth(self) -> int: ...


_BoxT = TypeVar("_BoxT", bound=Depth)


class RegionJobHost(Protocol):
    @property
    def _formula_dependency(self) -> str: ...
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    def _activate_pixel_job(
        self, col: int, row: int, *, owner: _Region | None = None
    ) -> bool: ...


_PIXEL_JOB_MAX_DEPTH_LEAD = 8


def _split_region(
    region: _Region, *, dependency: str = "xy", phase_parent: _PhaseCertificate | None = None
) -> list[_Region]:
    x_edges = [region.x0, region.x1]
    y_edges = [region.y0, region.y1]
    if dependency != "y" and region.x1 - region.x0 > 1:
        x_edges.insert(1, (region.x0 + region.x1) // 2)
    if dependency != "x" and region.y1 - region.y0 > 1:
        y_edges.insert(1, (region.y0 + region.y1) // 2)

    regions_by_cell: dict[tuple[int, int], _Region] = {}
    for x0, x1 in zip(x_edges, x_edges[1:]):
        for y0, y1 in zip(y_edges, y_edges[1:]):
            if x0 < x1 and y0 < y1:
                x_index = 0 if x0 == x_edges[0] else 1
                y_index = 0 if y0 == y_edges[0] else 1
                regions_by_cell[(x_index, y_index)] = _Region(
                    x0,
                    x1,
                    y0,
                    y1,
                    region.depth + 1,
                    phase_parent,
                )
    return [
        regions_by_cell[cell]
        for cell in ((0, 0), (1, 0), (1, 1), (0, 1))
        if cell in regions_by_cell
    ]


def _spread_stride(region_count: int, batch_size: int) -> int:
    if region_count <= 0 or batch_size <= 0:
        return 1
    return max(1, math.ceil(region_count / batch_size))


def _spatial_interleave_key(col: int, row: int, coordinate_bits: int) -> int:
    key = 0
    for bit in range(coordinate_bits):
        key = (key << 1) | ((row >> bit) & 1)
        key = (key << 1) | ((col >> bit) & 1)
    return key


def _promote_shallow_pixel_box(pending: list[_BoxT]) -> None:
    if len(pending) < 2:
        return

    # Children are appended to this depth-first stack, so its oldest deferred
    # box remains a shallowest box. Let the active branch run locally until it
    # leads by eight levels, then resume that older sibling. Tupper 4.2.5
    # permits further subpixel testing, but an absence proof must cover the
    # pixel; fair resumption also prevents an infinite singular branch from
    # starving a finite presence proof elsewhere in the pixel.
    shallow = pending[0]
    active = pending[-1]
    if active.depth - shallow.depth >= _PIXEL_JOB_MAX_DEPTH_LEAD:
        pending.append(pending.pop(0))


def fast_forward_regions_to_pixel_jobs(
    self: RegionJobHost,
    regions: Iterable[_Region],
) -> int:
    if self._formula_dependency in {"x", "y"}:
        strips = []
        for region in regions:
            if self._formula_dependency == "x":
                strips.extend(
                    _Region(col, col + 1, region.y0, region.y1)
                    for col in range(region.x0, region.x1)
                )
            else:
                strips.extend(
                    _Region(region.x0, region.x1, row, row + 1)
                    for row in range(region.y0, region.y1)
                )
        coordinate_bits = max(self.width - 1, self.height - 1).bit_length()
        strips.sort(
            key=lambda strip: _spatial_interleave_key(
                strip.x0,
                strip.y0,
                coordinate_bits,
            )
        )
        return sum(
            (strip.x1 - strip.x0) * (strip.y1 - strip.y0)
            for strip in strips
            if self._activate_pixel_job(strip.x0, strip.y0, owner=strip)
        )

    pixels: list[tuple[int, int]] = []
    for region in regions:
        for row in range(region.y0, region.y1):
            for col in range(region.x0, region.x1):
                pixels.append((col, row))

    # Tupper 4.4.1 and 4.4.3 make the pending-cluster order heuristic.
    # Reverse the significance of the interleaved coordinate bits so
    # successive jobs sample different dyadic quadrants instead of
    # exhausting the subdivision queue's first spatial band.
    coordinate_bits = max(self.width - 1, self.height - 1).bit_length()
    pixels.sort(
        key=lambda pixel: _spatial_interleave_key(
            pixel[0],
            pixel[1],
            coordinate_bits,
        )
    )

    activated = 0
    for col, row in pixels:
        activated += self._activate_pixel_job(col, row)
    return activated
