# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations
import math
import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Protocol
from .raster import Raster
from .logic import Ternary
from ._engine.rendering.display_modes import UNDEFINED_POINT_MODE_STRICT


class ProgressiveSessionState(str, Enum):
    ACTIVE = "active"
    COMPLETE = "complete"
    EXHAUSTED = "exhausted"
    CANCELLED = "cancelled"


class ProgressiveSessionScheduling(str, Enum):
    FULL = "full"
    PREVIEW_THEN_REFINE = "preview_then_refine"


class ProgressiveSessionPhase(str, Enum):
    FULL = "full"
    PREVIEW = "preview"
    PREVIEW_READY = "preview_ready"
    REFINE = "refine"


class ProgressiveSessionInterrupted(BaseException):
    """Owner cancellation, distinct from numeric decline or a user error."""


class ProgressiveSessionClosedError(RuntimeError):
    """Raised when an operation uses a released session."""


@dataclass(frozen=True)
class ProgressiveSessionAdvance:
    """Deterministic classification cap for one session advance."""

    max_classifications: int
    time_budget_seconds: float | None = None

    def __post_init__(self) -> None:
        _require_nonnegative_int(
            self.max_classifications,
            "max_classifications",
        )
        if self.time_budget_seconds is not None and (
            not math.isfinite(self.time_budget_seconds) or self.time_budget_seconds < 0
        ):
            raise ValueError("time_budget_seconds must be finite and non-negative")


@dataclass(frozen=True)
class ProgressiveSessionProvenance:
    backend: str
    canonical_source: str
    source_sha256: str
    bounds: tuple[float, float, float, float]
    width: int
    height: int
    frontier_capacity: int | None
    max_subdivision_depth: int | None
    undefined_point_mode: str
    scheduling: ProgressiveSessionScheduling = ProgressiveSessionScheduling.FULL


@dataclass(frozen=True)
class ProgressiveSessionCounts:
    advance_calls: int
    classification_attempts: int
    absent_outcomes: int
    present_outcomes: int
    undecided_outcomes: int
    subdivisions: int
    budget_yields: int
    frontier_high_water: int
    pending_regions: int
    pixel_exhausted_regions: int
    depth_exhausted_regions: int
    capacity_exhausted_regions: int


@dataclass(frozen=True)
class ProgressiveSessionSnapshot:
    state: ProgressiveSessionState
    provenance: ProgressiveSessionProvenance
    raster: Raster
    counts: ProgressiveSessionCounts
    phase: ProgressiveSessionPhase = ProgressiveSessionPhase.FULL

    @property
    def absent(self) -> int:
        return self.raster.data.count(Ternary.ABSENT)

    @property
    def present(self) -> int:
        return self.raster.data.count(Ternary.PRESENT)

    @property
    def undecided(self) -> int:
        return self.raster.data.count(Ternary.UNDECIDED)


class ProgressiveSession(Protocol):
    @property
    def provenance(self) -> ProgressiveSessionProvenance: ...

    @property
    def state(self) -> ProgressiveSessionState: ...

    def advance(
        self,
        budget: ProgressiveSessionAdvance,
    ) -> ProgressiveSessionSnapshot: ...

    def cancel(self) -> ProgressiveSessionSnapshot: ...

    def snapshot(self) -> ProgressiveSessionSnapshot: ...

    def close(self) -> None: ...


def _require_nonnegative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def progressive_session_snapshot_document(
    snapshot: ProgressiveSessionSnapshot,
) -> dict[str, object]:
    """Return the deterministic record used by later backend comparisons."""

    if not isinstance(snapshot, ProgressiveSessionSnapshot):
        raise TypeError("snapshot must be a ProgressiveSessionSnapshot")
    provenance = snapshot.provenance
    counts = snapshot.counts
    document: dict[str, object] = {
        "backend": provenance.backend,
        "canonicalSource": provenance.canonical_source,
        "sourceSha256": provenance.source_sha256,
        "bounds": [
            float(value).hex() if isinstance(value, int) else value.hex()
            for value in provenance.bounds
        ],
        "width": provenance.width,
        "height": provenance.height,
        "frontierCapacity": provenance.frontier_capacity,
        "maxSubdivisionDepth": provenance.max_subdivision_depth,
        "undefinedPointMode": provenance.undefined_point_mode,
        "state": snapshot.state.value,
        "rasterHex": snapshot.raster.data.hex(),
        "rasterSha256": hashlib.sha256(snapshot.raster.data).hexdigest(),
        "pixels": {
            "absent": snapshot.absent,
            "present": snapshot.present,
            "undecided": snapshot.undecided,
        },
        "counts": {
            "advanceCalls": counts.advance_calls,
            "classificationAttempts": counts.classification_attempts,
            "absentOutcomes": counts.absent_outcomes,
            "presentOutcomes": counts.present_outcomes,
            "undecidedOutcomes": counts.undecided_outcomes,
            "subdivisions": counts.subdivisions,
            "budgetYields": counts.budget_yields,
            "frontierHighWater": counts.frontier_high_water,
            "pendingRegions": counts.pending_regions,
            "pixelExhaustedRegions": counts.pixel_exhausted_regions,
            "depthExhaustedRegions": counts.depth_exhausted_regions,
            "capacityExhaustedRegions": counts.capacity_exhausted_regions,
        },
    }
    # Neutral legacy observations keep their exact schema. Interactive phases
    # are additive scheduling metadata, never a mathematical display mode.
    if provenance.scheduling is not ProgressiveSessionScheduling.FULL:
        document["scheduling"] = provenance.scheduling.value
        document["phase"] = snapshot.phase.value
    return document


DEFAULT_PROGRESSIVE_SESSION_BOUNDS = (-1.5, 1.5, -1.5, 1.5)

DEFAULT_PROGRESSIVE_SESSION_WIDTH = 512

DEFAULT_PROGRESSIVE_SESSION_HEIGHT = 512


@dataclass(frozen=True)
class ProgressiveSessionRequest:
    source: str
    bounds: tuple[float, float, float, float] = DEFAULT_PROGRESSIVE_SESSION_BOUNDS
    width: int = DEFAULT_PROGRESSIVE_SESSION_WIDTH
    height: int = DEFAULT_PROGRESSIVE_SESSION_HEIGHT
    max_subdivision_depth: int | None = None
    early_subpixel_point_samples: bool = False
    zero_yield_region_wave_limit: int | None = None
    undefined_point_mode: str = UNDEFINED_POINT_MODE_STRICT
    region_lookahead: bool = False
    scheduling: ProgressiveSessionScheduling = ProgressiveSessionScheduling.FULL
