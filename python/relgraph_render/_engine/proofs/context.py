# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..evaluation.context import _EvalResult
from ..intervals.kernel import _CInterval

if TYPE_CHECKING:
    from .rewrites import _PhaseCertificate


@dataclass(frozen=True)
class _ResidualChart:
    x: _CInterval
    y: _CInterval
    residual: _EvalResult


@dataclass(frozen=True, slots=True)
class _Box:
    x: _CInterval
    y: _CInterval
    depth: int
    witness_x: _CInterval | None = None
    witness_y: _CInterval | None = None
    phase_parent: _PhaseCertificate | None = field(default=None, compare=False, repr=False)


@dataclass
class _SectionSamples:
    witness_x: _CInterval
    witness_y: _CInterval
    midpoints: list[tuple[float, float]] = field(default_factory=list)
    boundary_points: list[tuple[float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class _SectionAbsenceContinuation:
    deferred_box: _Box
    pending: tuple[_Box, ...]
    conceptual_processed_boxes: int
