# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from fractions import Fraction
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.formulas.model import _Formula
from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.rendering.geometry import _Region
from relgraph_render._engine.rendering.geometry import _axis_edges
from relgraph_render._engine.proofs.gcd_rays import _gcd_primitive_ray_mask
from relgraph_render._engine.proofs.gcd_rays import _gcd_primitive_ray_plan
from relgraph_render._engine.proofs.gcd_rays import _primitive_ray_intersects_box


def _gcd_primitive_ray_region_states(
    bounds: tuple[float, float, float, float],
    x_edges: tuple[tuple[float, float], ...],
    y_edges: tuple[tuple[float, float], ...],
    ops: _IntervalOps,
    plan: tuple[Fraction, tuple[tuple[int, int], ...]],
    region: _Region,
) -> bytes:
    # Use the original grid, not a new grid interpolated between rounded tile
    # endpoints. Outer boxes exclude solutions; only contained inners witness
    # them (Tupper 4.2.4-4.2.5). The ray proof is unchanged by tiling.
    threshold, directions = plan
    # Reuse the exact box test to omit rays missing the entire outer tile.
    # Testing the inner tile here would wrongly discard boundary solutions.
    tile_x = ops.make(x_edges[region.x0][0], x_edges[region.x1][1])
    tile_y = ops.make(y_edges[region.y0][0], y_edges[region.y1][1])
    directions = tuple(
        (m, n)
        for m, n in directions
        if _primitive_ray_intersects_box(tile_x, tile_y, threshold, m, n)
    )
    outer_x = tuple(
        ops.make(x_edges[col][0], x_edges[col + 1][1])
        for col in range(region.x0, region.x1)
    )
    outer_y = tuple(
        ops.make(y_edges[row][0], y_edges[row + 1][1])
        for row in range(region.y0, region.y1)
    )
    witness_x = tuple(
        ops.make(x_edges[col][1], x_edges[col + 1][0])
        for col in range(region.x0, region.x1)
    )
    witness_y = tuple(
        ops.make(y_edges[row][1], y_edges[row + 1][0])
        for row in range(region.y0, region.y1)
    )
    outer_mask = _gcd_primitive_ray_mask(
        outer_x,
        outer_y,
        bounds,
        threshold,
        directions,
    )
    witness_mask = _gcd_primitive_ray_mask(
        witness_x,
        witness_y,
        bounds,
        threshold,
        directions,
    )
    return bytes(
        Ternary.PRESENT if witness else Ternary.UNDECIDED if outer else Ternary.ABSENT
        for outer, witness in zip(outer_mask, witness_mask)
    )


def _gcd_primitive_ray_raster_states(
    formula: _Formula,
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
    ops: _IntervalOps,
) -> bytes | None:
    plan = _gcd_primitive_ray_plan(formula, bounds)
    if plan is None:
        return None
    return _gcd_primitive_ray_region_states(
        bounds,
        _axis_edges(bounds[0], bounds[1], width),
        _axis_edges(bounds[2], bounds[3], height),
        ops,
        plan,
        _Region(0, width, 0, height),
    )
