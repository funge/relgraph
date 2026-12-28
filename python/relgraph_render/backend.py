# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import hashlib
import os
import math
from dataclasses import replace
from typing import Callable

from .contract import (
    ProgressiveSessionProvenance,
    ProgressiveSessionRequest,
    ProgressiveSessionScheduling,
)
from relgraph_render.session import _PythonRendererSession as _PythonRendererSession
from .renderer import ProgressiveRenderer
from .reflected_session import _ReflectedSession
from ._engine.formulas.reflection import _reflection_axes
from ._engine.rendering.reflection import _SignReflection
from ._engine.rendering.display_modes import UNDEFINED_POINT_MODE_STRICT
from relgraph_parser import normalize_formula


PYTHON_RENDERER_BACKEND = "python-renderer"


class PythonProgressiveSessionBackend:
    """Explicit differential-oracle backend for the Python renderer."""

    backend_id = PYTHON_RENDERER_BACKEND

    def __init__(
        self,
        library_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self._library_path = library_path
        self._level_ranges = None

    def create_interactive(
        self, request: ProgressiveSessionRequest, *, control: Callable[[], None]
    ) -> _PythonRendererSession | _ReflectedSession:
        """Explicit Python extension; neutral backend protocol is unchanged."""
        if request.scheduling is not ProgressiveSessionScheduling.PREVIEW_THEN_REFINE:
            raise ValueError("Interactive creation requires preview_then_refine")
        # Only exact subdivision of an existing grid: zero must be an original
        # edge. The reduced side has half the span AND half the cells.
        if (
            request.undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
            and len(request.source) <= 2048
            and all(math.isfinite(v) for v in request.bounds)
        ):
            left, right, bottom, top = request.bounds
            x_ok = left == -right and right > 0 and request.width % 2 == 0
            y_ok = bottom == -top and top > 0 and request.height % 2 == 0
            if x_ok or y_ok:
                axes = _reflection_axes(request.source)
                rx, ry = x_ok and "x" in axes, y_ok and "y" in axes
                if rx or ry:
                    mapping = _SignReflection(request.width, request.height, rx, ry)
                    inner = self.create(
                        replace(
                            request,
                            bounds=(0.0 if rx else left, right, 0.0 if ry else bottom, top),
                            width=request.width // 2 if rx else request.width,
                            height=request.height // 2 if ry else request.height,
                        ),
                        control=control,
                    )
                    return _ReflectedSession(inner, request, mapping)
        return self.create(request, control=control)

    def create(
        self,
        request: ProgressiveSessionRequest,
        *,
        control: Callable[[], None] | None = None,
    ) -> _PythonRendererSession:
        if not isinstance(request, ProgressiveSessionRequest):
            raise TypeError("request must be a ProgressiveSessionRequest")

        if not isinstance(request.scheduling, ProgressiveSessionScheduling):
            raise ValueError("Invalid progressive scheduling profile")
        canonical_source = normalize_formula(request.source)
        renderer = ProgressiveRenderer(
            canonical_source,
            bounds=request.bounds,
            width=request.width,
            height=request.height,
            max_subdivision_depth=request.max_subdivision_depth,
            library_path=self._library_path,
            early_subpixel_point_samples=request.early_subpixel_point_samples,
            zero_yield_region_wave_limit=request.zero_yield_region_wave_limit,
            region_lookahead=request.region_lookahead,
            undefined_point_mode=request.undefined_point_mode,
            preview=request.scheduling
            is ProgressiveSessionScheduling.PREVIEW_THEN_REFINE,
            cooperative_control=control,
        )
        levels = renderer._radial_levels
        if levels is not None:
            # One bounded geometry cache per backend. The evaluator owns
            # only exact distances and signed bands, never layer decisions.
            previous = self._level_ranges
            if previous is not None and previous[0] == levels.terms:
                levels.sign = previous[1]
            else:
                self._level_ranges = (levels.terms, levels.sign)
        source_bytes = canonical_source.encode("utf-8")
        provenance = ProgressiveSessionProvenance(
            backend=self.backend_id,
            canonical_source=canonical_source,
            source_sha256=hashlib.sha256(source_bytes).hexdigest(),
            bounds=renderer.bounds,
            width=renderer.width,
            height=renderer.height,
            frontier_capacity=None,
            max_subdivision_depth=renderer.max_subdivision_depth,
            undefined_point_mode=renderer.undefined_point_mode,
            scheduling=request.scheduling,
        )
        return _PythonRendererSession(renderer, provenance)
