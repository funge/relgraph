# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Prepare bounded polygon pixel decisions on the original raster grid."""

from __future__ import annotations

from dataclasses import dataclass
import ast
from fractions import Fraction
import math

from ..evaluation.context import _IntervalOps
from ..evaluation import linear_pieces as pieces
from ..formulas.model import _Formula, _expression_cache_key
from ..intervals.core import _fraction_lower_float, _fraction_upper_float
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary
from ..intervals.linear_constraints import (
    _LinearConstraintBudget,
    _LinearConstraintLimit,
    _LinearHalfplane,
    _constraint_add,
    _constraint_check,
    _constraint_clip,
    _constraint_div,
    _constraint_mul,
    _constraint_sub,
)
from ..proofs.linear_polygons import (
    _LinearPolygonCertificate,
    _LinearPolygonPresence,
    _linear_polygon_certificate,
    _linear_polygon_presence,
    _polygon_domain_absent,
)
from .geometry import _Region


@dataclass(frozen=True)
class _LinearPolygonPixel:
    region: _Region
    state: Ternary
    outer: tuple[tuple[float, float], tuple[float, float]]
    inner: tuple[tuple[float, float], tuple[float, float]]
    proof_path: str | None
    presence: _LinearPolygonPresence | None = None


@dataclass(frozen=True)
class _LinearPolygonTile:
    region: _Region
    certificate: _LinearPolygonCertificate
    pixels: tuple[_LinearPolygonPixel, ...]
    unresolved: tuple[_Region, ...]


def _linear_polygon_valid_certificate(
    certificate: _LinearPolygonCertificate, formula: _Formula, ops: _IntervalOps
) -> bool:
    attempt = certificate.attempt
    if (
        certificate.formula is not formula
        or attempt.ops is not ops
        or ops._eval_set_scope is not None
        or attempt.decline_reason is not None
        or certificate.budget.reason is not None
    ):
        return False
    if (
        len(certificate.alternatives) != len(formula.alternatives)
        or not 1 <= len(formula.alternatives) <= 8
        or sum(map(len, formula.alternatives)) > 8
        or len(certificate.cells) > 64
    ):
        return False
    roots = tuple(
        node
        for alternative in formula.alternatives
        for r in alternative
        for node in (r.left, r.right)
    )
    if not pieces._linear_piece_source_fits(roots, require_piece_feature=False):
        return False
    if len(attempt.source_nodes) > 128:
        return False
    original_nodes: dict[str, list[ast.AST]] = {}
    for root in roots:
        for node in ast.walk(root):
            if isinstance(node, ast.expr):
                original_nodes.setdefault(_expression_cache_key(node), []).append(node)
    for key, node in attempt.source_nodes.items():
        if key not in original_nodes or not any(
            node is original for original in original_nodes[key]
        ):
            return False
        if _expression_cache_key(node) != key:
            return False
    if any(_expression_cache_key(node) not in attempt.source_nodes for node in roots):
        return False
    for original, alternative in zip(formula.alternatives, certificate.alternatives):
        if (
            not original
            or alternative.relations is not original
            or len(alternative.residual_rows) != len(original)
        ):
            return False
        if alternative.domain_absent:
            try:
                if any(alternative.residual_rows) or not _polygon_domain_absent(
                    original, attempt, certificate.budget
                ):
                    return False
            except _LinearConstraintLimit, pieces._PolynomialDecline:
                return False
        for family in alternative.residual_rows:
            if len(family) > 8 or any(
                not pieces._linear_piece_valid(row.piece, attempt)
                or any(
                    key not in attempt.source_nodes
                    for guard in row.piece.guards
                    for key in guard.sources
                )
                for row in family
            ):
                return False
    return all(
        0 <= cell.alternative < len(formula.alternatives)
        and pieces._linear_piece_valid(cell.piece, attempt)
        and all(
            key in attempt.source_nodes
            for guard in cell.piece.guards
            for key in guard.sources
        )
        for cell in certificate.cells
    )


def _polygon_grid_edge(
    minimum: float,
    maximum: float,
    index: int,
    count: int,
    budget: _LinearConstraintBudget,
) -> tuple[float, float]:
    if count <= 0 or count.bit_length() > 64 or not 0 <= index <= count:
        budget.decline("grid_dimensions")
    # Same exact grid rule as rendering.geometry; all new arithmetic is charged
    # to the shared tile budget before allocation, then existing conversion.
    first, second = (
        _constraint_check(Fraction(minimum), budget),
        _constraint_check(Fraction(maximum), budget),
    )
    value = _constraint_div(
        _constraint_add(
            _constraint_mul(first, Fraction(count - index), budget),
            _constraint_mul(second, Fraction(index), budget),
            budget,
        ),
        Fraction(count),
        budget,
    )
    return _fraction_lower_float(value), _fraction_upper_float(value)


def _polygon_pixel_boxes(
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
    region: _Region,
    x_edges: tuple[tuple[float, float], ...],
    y_edges: tuple[tuple[float, float], ...],
    ops: _IntervalOps,
    budget: _LinearConstraintBudget,
) -> tuple[_CInterval, _CInterval, _CInterval, _CInterval]:
    if (
        not region.is_pixel
        or not (
            0 <= region.x0 < region.x1 <= width and 0 <= region.y0 < region.y1 <= height
        )
        or len(x_edges) != width + 1
        or len(y_edges) != height + 1
    ):
        budget.decline("pixel_grid")
    expected = (
        _polygon_grid_edge(bounds[0], bounds[1], region.x0, width, budget),
        _polygon_grid_edge(bounds[0], bounds[1], region.x1, width, budget),
        _polygon_grid_edge(bounds[2], bounds[3], region.y0, height, budget),
        _polygon_grid_edge(bounds[2], bounds[3], region.y1, height, budget),
    )
    actual = (
        x_edges[region.x0],
        x_edges[region.x1],
        y_edges[region.y0],
        y_edges[region.y1],
    )
    if expected != actual:
        budget.decline("foreign_grid")
    return (
        ops.make(actual[0][0], actual[1][1]),
        ops.make(actual[2][0], actual[3][1]),
        ops.make(actual[0][1], actual[1][0]),
        ops.make(actual[2][1], actual[3][0]),
    )


def _linear_polygon_pixel(
    certificate: _LinearPolygonCertificate,
    region: _Region,
    outer_x: _CInterval,
    outer_y: _CInterval,
    inner_x: _CInterval,
    inner_y: _CInterval,
    ops: _IntervalOps,
) -> _LinearPolygonPixel | None:
    basis, budget = certificate.attempt.basis, certificate.budget
    if (
        ops is not certificate.attempt.ops
        or ops._eval_set_scope is not None
        or not region.is_pixel
    ):
        return None
    if not all(
        math.isfinite(v) for v in (outer_x.lo, outer_x.hi, outer_y.lo, outer_y.hi)
    ) or not (
        basis.x[0] <= outer_x.lo <= outer_x.hi <= basis.x[1]
        and basis.y[0] <= outer_y.lo <= outer_y.hi <= basis.y[1]
    ):
        return None
    if (
        not ops.is_empty(inner_x)
        and not outer_x.lo <= inner_x.lo <= inner_x.hi <= outer_x.hi
    ):
        return None
    if (
        not ops.is_empty(inner_y)
        and not outer_y.lo <= inner_y.lo <= inner_y.hi <= outer_y.hi
    ):
        return None
    xspan = _constraint_sub(Fraction(basis.x[1]), Fraction(basis.x[0]), budget)
    yspan = _constraint_sub(Fraction(basis.y[1]), Fraction(basis.y[0]), budget)
    left = _constraint_div(
        _constraint_sub(Fraction(outer_x.lo), Fraction(basis.x[0]), budget),
        xspan,
        budget,
    )
    right = _constraint_div(
        _constraint_sub(Fraction(outer_x.hi), Fraction(basis.x[0]), budget),
        xspan,
        budget,
    )
    bottom = _constraint_div(
        _constraint_sub(Fraction(outer_y.lo), Fraction(basis.y[0]), budget),
        yspan,
        budget,
    )
    top = _constraint_div(
        _constraint_sub(Fraction(outer_y.hi), Fraction(basis.y[0]), budget),
        yspan,
        budget,
    )
    planes = (
        _LinearHalfplane(
            (_constraint_mul(Fraction(-1), left, budget), Fraction(1), Fraction(0))
        ),
        _LinearHalfplane((right, Fraction(-1), Fraction(0))),
        _LinearHalfplane(
            (_constraint_mul(Fraction(-1), bottom, budget), Fraction(0), Fraction(1))
        ),
        _LinearHalfplane((top, Fraction(0), Fraction(-1))),
    )
    possible = False
    for cell in certificate.cells:
        clipped = _constraint_clip(cell.geometry, planes, budget)
        if clipped is None:
            return None
        possible |= clipped.feasible
    outer, inner = (
        ((outer_x.lo, outer_x.hi), (outer_y.lo, outer_y.hi)),
        ((inner_x.lo, inner_x.hi), (inner_y.lo, inner_y.hi)),
    )
    if not possible:
        return _LinearPolygonPixel(
            region, Ternary.ABSENT, outer, inner, "linear_polygon_absent"
        )
    presence = _linear_polygon_presence(certificate, inner_x, inner_y, ops)
    if presence is not None:
        return _LinearPolygonPixel(
            region,
            Ternary.PRESENT,
            outer,
            inner,
            "linear_polygon_" + presence.kind + "_present",
            presence,
        )
    return _LinearPolygonPixel(region, Ternary.UNDECIDED, outer, inner, None)


@dataclass
class _LinearPolygonWork:
    formula: _Formula
    bounds: tuple[float, float, float, float]
    width: int
    height: int
    region: _Region
    x_edges: tuple[tuple[float, float], ...]
    y_edges: tuple[tuple[float, float], ...]
    ops: _IntervalOps
    certificate: _LinearPolygonCertificate
    pixels: list[_LinearPolygonPixel]
    unresolved: list[_Region]
    failed: bool = False

    @property
    def complete(self) -> bool:
        return len(self.pixels) == (self.region.x1 - self.region.x0) * (
            self.region.y1 - self.region.y0
        )


def _linear_polygon_start(
    formula: _Formula,
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
    region: _Region,
    x_edges: tuple[tuple[float, float], ...],
    y_edges: tuple[tuple[float, float], ...],
    ops: _IntervalOps,
) -> _LinearPolygonWork | None:
    area = (region.x1 - region.x0) * (region.y1 - region.y0)
    if (
        not 1 <= area <= 64
        or not (
            0 <= region.x0 < region.x1 <= width and 0 <= region.y0 < region.y1 <= height
        )
        or not all(math.isfinite(v) for v in bounds)
        or len(x_edges) != width + 1
        or len(y_edges) != height + 1
    ):
        return None
    x = ops.make(x_edges[region.x0][0], x_edges[region.x1][1])
    y = ops.make(y_edges[region.y0][0], y_edges[region.y1][1])
    certificate = _linear_polygon_certificate(formula, x, y, ops)
    if certificate is None or not _linear_polygon_valid_certificate(
        certificate, formula, ops
    ):
        return None
    return _LinearPolygonWork(
        formula,
        bounds,
        width,
        height,
        region,
        x_edges,
        y_edges,
        ops,
        certificate,
        [],
        [],
    )


def _linear_polygon_advance(work: _LinearPolygonWork) -> _LinearPolygonTile | None:
    if work.failed:
        return None
    try:
        if not work.complete:
            work.ops.cooperate()
            width = work.region.x1 - work.region.x0
            position = len(work.pixels)
            row, col = (
                work.region.y0 + position // width,
                work.region.x0 + position % width,
            )
            pixel = _Region(col, col + 1, row, row + 1, work.region.depth + 1)
            boxes = _polygon_pixel_boxes(
                work.bounds,
                work.width,
                work.height,
                pixel,
                work.x_edges,
                work.y_edges,
                work.ops,
                work.certificate.budget,
            )
            decision = _linear_polygon_pixel(work.certificate, pixel, *boxes, work.ops)
            if decision is None:
                work.failed = True
                return None
            work.pixels.append(decision)
            if decision.state == Ternary.UNDECIDED:
                work.unresolved.append(pixel)
        if not work.complete:
            return None
        if all(pixel.state == Ternary.UNDECIDED for pixel in work.pixels):
            work.failed = True
            return None
        return _LinearPolygonTile(
            work.region, work.certificate, tuple(work.pixels), tuple(work.unresolved)
        )
    except _LinearConstraintLimit:
        work.failed = True
        return None


def _linear_polygon_prepare(
    formula: _Formula,
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
    region: _Region,
    x_edges: tuple[tuple[float, float], ...],
    y_edges: tuple[tuple[float, float], ...],
    ops: _IntervalOps,
) -> _LinearPolygonTile | None:
    work = _linear_polygon_start(
        formula, bounds, width, height, region, x_edges, y_edges, ops
    )
    if work is None:
        return None
    while not work.failed:
        tile = _linear_polygon_advance(work)
        if tile is not None:
            return tile
    return None
