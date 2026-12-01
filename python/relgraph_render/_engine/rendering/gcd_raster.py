# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from fractions import Fraction
from relgraph_render._engine.bounded_cache import BoundedCache
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.formulas.model import _Formula
from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.rendering.geometry import _Region
from relgraph_render._engine.rendering.geometry import _axis_edges
from relgraph_render._engine.proofs.gcd_rays import _gcd_primitive_ray_mask
from relgraph_render._engine.proofs.gcd_rays import _gcd_primitive_ray_plan
from relgraph_render._engine.proofs.gcd_rays import _primitive_ray_intersects_box


class _GcdRayCandidateCache:
    """Candidates for enclosing original-grid blocks, never cell truth values.

    Tupper 4.2.4–4.2.5: exclusion uses the outer box. A direction missing
    an enclosing outer block cannot meet any contained original closed cell.
    The existing per-cell inner witness and outer exclusion tests still run.
    Each instance belongs to one immutable session lattice and ray plan.
    """

    def __init__(self, x_edges, y_edges, ops, plan):
        self.x_edges, self.y_edges = x_edges, y_edges
        self.ops, self.plan = ops, plan
        self.storage = BoundedCache(max_entries=256, max_weight=16384)

    def candidates(self, region):
        x0, y0 = region.x0 // 16 * 16, region.y0 // 16 * 16
        x1 = min(len(self.x_edges) - 1, (region.x1 + 15) // 16 * 16)
        y1 = min(len(self.y_edges) - 1, (region.y1 + 15) // 16 * 16)
        key = (x0, x1, y0, y1)
        result = self.storage.get(key)
        if result is None:
            threshold, directions = self.plan
            x = self.ops.make(self.x_edges[x0][0], self.x_edges[x1][1])
            y = self.ops.make(self.y_edges[y0][0], self.y_edges[y1][1])
            result = tuple(
                (m, n)
                for m, n in directions
                if _primitive_ray_intersects_box(x, y, threshold, m, n)
            )
            self.storage.put(key, result, weight=1 + len(result))
        return result


def _gcd_primitive_ray_region_states(
    bounds: tuple[float, float, float, float],
    x_edges: tuple[tuple[float, float], ...],
    y_edges: tuple[tuple[float, float], ...],
    ops: _IntervalOps,
    plan: tuple[Fraction, tuple[tuple[int, int], ...]],
    region: _Region,
    *,
    candidate_cache: _GcdRayCandidateCache | None = None,
) -> bytes:
    # Use the original grid, not a new grid interpolated between rounded tile
    # endpoints. Outer boxes exclude solutions; only contained inners witness
    # them (Tupper 4.2.4-4.2.5). The ray proof is unchanged by tiling.
    threshold, directions = plan
    if candidate_cache is not None:
        if (
            candidate_cache.x_edges is not x_edges
            or candidate_cache.y_edges is not y_edges
            or candidate_cache.plan is not plan
        ):
            raise ValueError("ray cache belongs to a different lattice or plan")
        directions = candidate_cache.candidates(region)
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
