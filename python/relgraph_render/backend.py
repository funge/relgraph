# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import hashlib
import os
from typing import Callable

from .contract import (
    ProgressiveSessionProvenance,
    ProgressiveSessionRequest,
    ProgressiveSessionScheduling,
)
from relgraph_render.session import _PythonRendererSession as _PythonRendererSession
from .renderer import ProgressiveRenderer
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

    def create_interactive(
        self, request: ProgressiveSessionRequest, *, control: Callable[[], None]
    ) -> _PythonRendererSession:
        """Explicit Python extension; neutral backend protocol is unchanged."""
        if request.scheduling is not ProgressiveSessionScheduling.PREVIEW_THEN_REFINE:
            raise ValueError("Interactive creation requires preview_then_refine")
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
