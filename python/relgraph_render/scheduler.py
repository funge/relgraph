# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations
from collections import deque
from collections.abc import Callable, Container
from typing import Protocol


class PixelJobHost(Protocol):
    _pixel_job_position: int

    @property
    def _active_pixels(self) -> deque[int]: ...
    @property
    def _pixel_jobs(self) -> Container[int]: ...
    def _process_pixel_job(
        self,
        index: int,
        *,
        max_boxes: int | None = None,
        deadline: float | None = None,
        job_position: int,
        active_queue_length: int,
    ) -> int: ...


def drain_pixel_jobs(
    self: PixelJobHost,
    *,
    clock: Callable[[], float],
    box_quantum: int,
    max_boxes: int | None = None,
    job_limit: int | None = None,
    deadline: float | None = None,
) -> int:
    boxes = 0
    jobs = 0
    while self._active_pixels:
        if max_boxes is not None and boxes >= max_boxes:
            break
        if job_limit is not None and jobs >= job_limit:
            break
        if deadline is not None and clock() > deadline:
            break
        active_queue_length = len(self._active_pixels)
        index = self._active_pixels.popleft()
        job_position = self._pixel_job_position
        self._pixel_job_position += 1
        jobs += 1
        if index not in self._pixel_jobs:
            continue
        remaining_boxes = None if max_boxes is None else max_boxes - boxes
        if remaining_boxes is None and deadline is None:
            job_box_limit = None
        elif remaining_boxes is None:
            job_box_limit = box_quantum
        else:
            job_box_limit = min(box_quantum, remaining_boxes)
        boxes += self._process_pixel_job(
            index,
            max_boxes=job_box_limit,
            deadline=deadline,
            job_position=job_position,
            active_queue_length=active_queue_length,
        )
    return boxes
