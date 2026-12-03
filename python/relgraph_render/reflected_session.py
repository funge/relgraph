# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Reflect committed certificates of a representative original-grid subview."""
from __future__ import annotations

from dataclasses import replace

from ._engine.rendering.reflection import _SignReflection
from .raster import Raster


class _ReflectedSession:
    def __init__(self, inner, request, reflection: _SignReflection):
        self._inner = inner
        self._reflection = reflection
        self._provenance = replace(
            inner.provenance, bounds=request.bounds, width=request.width, height=request.height
        )

    @property
    def provenance(self):
        return self._provenance

    @property
    def state(self):
        return self._inner.state

    def _map(self, value):
        r = self._reflection
        data, w = value.raster.data, value.raster.width
        rows = []
        for off in range(0, len(data), w):
            row = data[off:off + w]
            rows.append(row[::-1] + row if r.reflect_x else row)
        if r.reflect_y:
            rows = rows[::-1] + rows
        factor = 1 << (r.reflect_x + r.reflect_y)
        counts = replace(
            value.counts,
            pixel_exhausted_regions=value.counts.pixel_exhausted_regions * factor,
            depth_exhausted_regions=value.counts.depth_exhausted_regions * factor,
        )
        return replace(
            value, provenance=self._provenance, counts=counts,
            raster=Raster(r.width, r.height, self._provenance.bounds, b"".join(rows)),
        )

    def snapshot(self):
        return self._map(self._inner.snapshot())

    def advance(self, budget):
        return self._map(self._inner.advance(budget))

    def request_refinement(self):
        return self._map(self._inner.request_refinement())

    def cancel(self):
        return self._map(self._inner.cancel())

    def close(self):
        self._inner.close()

    def record_paused_wait(self, seconds):
        self._inner.record_paused_wait(seconds)
