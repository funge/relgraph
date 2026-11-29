# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Wave and probe bookkeeping with caller-owned scheduling and proof decisions."""

from __future__ import annotations
from collections import deque
from collections.abc import Callable, Iterable
from typing import Protocol
from .logic import Ternary
from .traversal import _Region


class WaveHost(Protocol):
    _interactive_generic_wave: bool
    _region_wave_resolved_pixels: int
    _consecutive_zero_yield_region_waves: int
    _next_regions: deque[_Region]
    _pending_regions: deque[_Region]
    _region_probes: deque[_Region]
    _region_fast_forwarded_pixels: int
    _region_wave_elapsed_seconds: float
    _passes: int
    _region_wave: int
    _region_wave_position: int
    _region_probe_classifications: int
    _region_probe_successes: int


def complete_region_wave(
    self: WaveHost,
    *,
    blocked: Callable[[], bool],
    should_cut: Callable[[], bool],
    lookahead: Callable[[], bool],
    prepare: Callable[[], None],
    fast_forward: Callable[[Iterable[_Region]], int],
    record: Callable[[int], None],
    clock: Callable[[], float],
) -> None:
    if blocked():
        return
    self._interactive_generic_wave = False
    if self._region_wave_resolved_pixels:
        self._consecutive_zero_yield_region_waves = 0
    else:
        self._consecutive_zero_yield_region_waves += 1
    fast_forwarded_pixels = 0
    if should_cut():
        if lookahead():
            prepare()
        else:
            fast_forward_start = clock()
            fast_forwarded_pixels = fast_forward(self._next_regions)
            self._next_regions.clear()
            self._region_fast_forwarded_pixels += fast_forwarded_pixels
            self._region_wave_elapsed_seconds += clock() - fast_forward_start
    record(fast_forwarded_pixels)
    self._passes += 1
    self._region_wave += 1
    self._region_wave_position = 0
    self._region_wave_elapsed_seconds = 0.0
    self._region_wave_resolved_pixels = 0
    if self._next_regions:
        self._pending_regions, self._next_regions = self._next_regions, deque()


def prepare_region_probes(self: WaveHost, *, limit: int) -> None:
    count = min(limit, len(self._next_regions))
    positions = {
        (2 * i + 1) * len(self._next_regions) // (2 * count) for i in range(count)
    }
    for index, region in enumerate(self._next_regions):
        if index in positions:
            col = (region.x0 + region.x1 - 1) // 2
            row = (region.y0 + region.y1 - 1) // 2
            self._region_probes.append(_Region(col, col + 1, row, row + 1))


def refine_region_probe(
    self: WaveHost,
    *,
    classify: Callable[[_Region], Ternary],
    fast_forward: Callable[[Iterable[_Region]], int],
    record_cut: Callable[[int, float], None],
    clock: Callable[[], float],
) -> None:
    region = self._region_probes.popleft()
    state = classify(region)
    self._region_probe_classifications += 1
    if state != Ternary.UNDECIDED:
        self._region_probe_successes += 1
        self._region_probes.clear()
        self._consecutive_zero_yield_region_waves = 0
    elif not self._region_probes:
        start = clock()
        activated = fast_forward(self._pending_regions)
        self._pending_regions.clear()
        self._region_fast_forwarded_pixels += activated
        record_cut(activated, start)
