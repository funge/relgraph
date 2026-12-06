# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations
import math
from dataclasses import replace
from typing import Protocol
from .raster import Raster
from .contract import (
    ProgressiveSessionAdvance,
    ProgressiveSessionClosedError,
    ProgressiveSessionCounts,
    ProgressiveSessionProvenance,
    ProgressiveSessionSnapshot,
    ProgressiveSessionState,
    ProgressiveSessionPhase,
    ProgressiveSessionInterrupted,
)


class RendererStats(Protocol):
    @property
    def pending_regions(self) -> int: ...
    @property
    def active_pixels(self) -> int: ...
    @property
    def complete(self) -> bool: ...
    @property
    def undecided(self) -> int: ...
    @property
    def direct_present_classifications(self) -> int: ...
    @property
    def semantic_chart_proofs(self) -> int: ...
    @property
    def fallback_chart_proofs(self) -> int: ...
    @property
    def direct_absent_classifications(self) -> int: ...
    @property
    def undecided_classifications(self) -> int: ...
    @property
    def region_subdivisions(self) -> int: ...
    @property
    def pixel_box_subdivisions(self) -> int: ...


class WaitAccounting(Protocol):
    _cooperative_wait_seconds: float


class Renderer(Protocol):
    @property
    def _interactive(self) -> bool: ...
    @property
    def _render_phase(self) -> str: ...
    @property
    def ops(self) -> WaitAccounting: ...
    def stats(self) -> RendererStats: ...
    def snapshot(self) -> Raster: ...
    def request_refinement(self) -> None: ...
    def refine_budget(
        self,
        *,
        max_regions: int = 256,
        max_boxes: int = 4096,
        time_budget_seconds: float = 0.05,
        max_work_quanta: int | None = None,
    ) -> Raster: ...


class _PythonRendererSession:
    def __init__(
        self,
        renderer: Renderer,
        provenance: ProgressiveSessionProvenance,
    ) -> None:
        self._renderer = renderer
        self._provenance = provenance
        self._cancelled = False
        self._closed = False
        self._advance_calls = 0
        self._budget_yields = 0
        # Only advance mutates the privately owned renderer. Retain its latest
        # immutable statistics until the next potentially mutating operation.
        initial_stats = self._last_advance_stats = renderer.stats()
        self._frontier_high_water = (
            initial_stats.pending_regions + initial_stats.active_pixels
        )
        self._last_safe_snapshot = self._snapshot_from(initial_stats)

    @property
    def provenance(self) -> ProgressiveSessionProvenance:
        return self._provenance

    @property
    def state(self) -> ProgressiveSessionState:
        self._require_open()
        if self._cancelled:
            return ProgressiveSessionState.CANCELLED
        return self._state_from(self._renderer.stats())

    def advance(
        self,
        budget: ProgressiveSessionAdvance,
    ) -> ProgressiveSessionSnapshot:
        self._require_open()
        if not isinstance(budget, ProgressiveSessionAdvance):
            raise TypeError("budget must be a ProgressiveSessionAdvance")
        if self._cancelled:
            return self._last_safe_snapshot
        stats_before = self._last_advance_stats or self._renderer.stats()
        if self._state_from(stats_before) is not ProgressiveSessionState.ACTIVE:
            self._record_frontier(stats_before)
            return self._snapshot_from(stats_before)

        self._advance_calls += 1
        advance_regions = stats_before.pending_regions != 0
        # Refinement can change state before raising. A retry must read fresh
        # statistics if refinement or the subsequent statistics read fails.
        self._last_advance_stats = None
        try:
            if self._renderer._interactive:
                raster = self._renderer.refine_budget(
                    max_regions=budget.max_classifications,
                    max_boxes=budget.max_classifications,
                    max_work_quanta=budget.max_classifications,
                    time_budget_seconds=math.inf
                    if budget.time_budget_seconds is None
                    else budget.time_budget_seconds,
                )
            else:
                raster = self._renderer.refine_budget(
                    max_regions=(budget.max_classifications if advance_regions else 0),
                    max_boxes=(0 if advance_regions else budget.max_classifications),
                    time_budget_seconds=math.inf
                    if budget.time_budget_seconds is None
                    else budget.time_budget_seconds,
                )
        except ProgressiveSessionInterrupted:
            self._cancelled = True
            # The popped owner may be half prepared. Only the prior committed
            # raster/counts are safe; discard this obsolete session on unwind.
            self._last_safe_snapshot = replace(
                self._last_safe_snapshot, state=ProgressiveSessionState.CANCELLED
            )
            return self._last_safe_snapshot
        stats = self._last_advance_stats = self._renderer.stats()
        self._record_frontier(stats)
        if self._state_from(stats) is ProgressiveSessionState.ACTIVE:
            self._budget_yields += 1
        # refine_budget already froze the raster. Statistics are a read,
        # so commit that same raster only after the advance succeeds.
        return self._snapshot_from(stats, raster=raster)

    def record_paused_wait(self, seconds: float) -> None:
        """Owner-only accounting; does not inspect a live in-flight proof."""
        self._require_open()
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Paused wait must be finite and non-negative")
        self._renderer.ops._cooperative_wait_seconds += seconds

    def request_refinement(self) -> ProgressiveSessionSnapshot:
        self._require_open()
        if self._cancelled:
            return self._last_safe_snapshot
        self._renderer.request_refinement()
        self._last_advance_stats = None
        return self.snapshot()

    def cancel(self) -> ProgressiveSessionSnapshot:
        self._require_open()
        if self._cancelled:
            return self._last_safe_snapshot
        if self.state is ProgressiveSessionState.ACTIVE:
            self._cancelled = True
            self._last_safe_snapshot = replace(
                self._last_safe_snapshot, state=ProgressiveSessionState.CANCELLED
            )
        return self.snapshot()

    def snapshot(self) -> ProgressiveSessionSnapshot:
        self._require_open()
        if self._cancelled:
            return replace(
                self._last_safe_snapshot, state=ProgressiveSessionState.CANCELLED
            )
        stats = self._renderer.stats()
        self._record_frontier(stats)
        return self._snapshot_from(stats)

    def close(self) -> None:
        self._closed = True

    def _snapshot_from(
        self, stats: RendererStats, *, raster: Raster | None = None
    ) -> ProgressiveSessionSnapshot:
        present_outcomes = (
            stats.direct_present_classifications
            + stats.semantic_chart_proofs
            + stats.fallback_chart_proofs
        )
        absent_outcomes = stats.direct_absent_classifications
        undecided_outcomes = stats.undecided_classifications
        classification_attempts = (
            absent_outcomes + present_outcomes + undecided_outcomes
        )
        state = self._state_from(stats)
        exhausted_pixels = (
            stats.undecided if state is ProgressiveSessionState.EXHAUSTED else 0
        )
        has_depth_limit = self._provenance.max_subdivision_depth is not None
        counts = ProgressiveSessionCounts(
            advance_calls=self._advance_calls,
            classification_attempts=classification_attempts,
            absent_outcomes=absent_outcomes,
            present_outcomes=present_outcomes,
            undecided_outcomes=undecided_outcomes,
            subdivisions=(stats.region_subdivisions + stats.pixel_box_subdivisions),
            budget_yields=self._budget_yields,
            frontier_high_water=self._frontier_high_water,
            pending_regions=stats.pending_regions + stats.active_pixels,
            pixel_exhausted_regions=(0 if has_depth_limit else exhausted_pixels),
            depth_exhausted_regions=(exhausted_pixels if has_depth_limit else 0),
            capacity_exhausted_regions=0,
        )
        snapshot = ProgressiveSessionSnapshot(
            state=state,
            provenance=self._provenance,
            raster=self._renderer.snapshot() if raster is None else raster,
            counts=counts,
            phase=ProgressiveSessionPhase(self._renderer._render_phase),
        )
        self._last_safe_snapshot = snapshot
        return snapshot

    def _state_from(self, stats: RendererStats) -> ProgressiveSessionState:
        if self._cancelled:
            return ProgressiveSessionState.CANCELLED
        if not stats.complete:
            return ProgressiveSessionState.ACTIVE
        if stats.undecided:
            return ProgressiveSessionState.EXHAUSTED
        return ProgressiveSessionState.COMPLETE

    def _record_frontier(self, stats: RendererStats) -> None:
        self._frontier_high_water = max(
            self._frontier_high_water,
            stats.pending_regions + stats.active_pixels,
        )

    def _require_open(self) -> None:
        if self._closed:
            raise ProgressiveSessionClosedError("progressive session is closed")
