# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from relgraph_render._engine.evaluation.context import CacheStats
from relgraph_render._engine.evaluation.context import ChartLossStats
from relgraph_render._engine.evaluation.context import OperatorStats
from relgraph_render._engine.evaluation.context import PhaseProfileStats
from relgraph_render._engine.evaluation.context import SectionSearchStats
from dataclasses import dataclass


@dataclass(frozen=True)
class RegionWaveStats:
    wave: int
    classifications: int
    elapsed_seconds: float
    resolved_pixels: int
    fast_forwarded_pixels: int = 0


@dataclass(frozen=True)
class RenderStats:
    absent: int
    present: int
    undecided: int
    passes: int
    pending_regions: int
    # Active subpixel proof jobs; an axis-independent job can own a strip.
    active_pixels: int = 0
    pending_boxes: int = 0
    complete: bool = False
    direct_present_classifications: int = 0
    direct_absent_classifications: int = 0
    semantic_chart_proofs: int = 0
    salient_residual_sample_proofs: int = 0
    mod_phase_chart_proofs: int = 0
    periodic_phase_chart_proofs: int = 0
    subpixel_sample_proofs: int = 0
    fallback_chart_proofs: int = 0
    undecided_classifications: int = 0
    region_subdivisions: int = 0
    pixel_box_subdivisions: int = 0
    fallback_chart_subdivisions: int = 0
    clearance_stats: tuple[ClearanceStats, ...] = ()
    chart_loss_stats: tuple[ChartLossStats, ...] = ()
    operator_stats: tuple[OperatorStats, ...] = ()
    section_search_stats: tuple[SectionSearchStats, ...] = ()
    cache_stats: tuple[CacheStats, ...] = ()
    phase_profile_stats: tuple[PhaseProfileStats, ...] = ()
    region_wave_stats: tuple[RegionWaveStats, ...] = ()
    region_fast_forwarded_pixels: int = 0
    region_probe_classifications: int = 0
    region_probe_successes: int = 0


@dataclass(frozen=True)
class ClearanceStats:
    source: str
    depth: int | None
    boxes: int
    pixels: int


@dataclass
class _ClearanceCounter:
    boxes: int = 0
    pixels: int = 0
