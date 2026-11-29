# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Budgeted pending-box traversal with caller-owned proof operations."""

from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from .logic import Ternary
from .traversal import Depth, _promote_shallow_pixel_box


class DepthLimit(Protocol):
    @property
    def max_subdivision_depth(self) -> int | None: ...


@dataclass(frozen=True)
class PixelStep:
    processed: int
    unresolved: bool
    present: bool


def refine_pixel_boxes[BoxT: Depth](
    pending: list[BoxT],
    *,
    processed: int,
    unresolved: bool,
    max_boxes: int | None,
    deadline: float | None,
    limits: DepthLimit,
    clock: Callable[[], float],
    classify: Callable[[BoxT, int], Ternary],
    split: Callable[[BoxT], list[BoxT]],
    subdivided: Callable[[], None],
    on_present: Callable[[], None],
) -> PixelStep:
    while pending:
        _promote_shallow_pixel_box(pending)
        if max_boxes is not None and processed >= max_boxes:
            break
        if deadline is not None and clock() > deadline:
            break

        box_queue_length = len(pending)
        box = pending.pop()
        processed += 1
        state = classify(box, box_queue_length)
        if state == Ternary.PRESENT:
            on_present()
            return PixelStep(processed, unresolved, True)
        if state == Ternary.ABSENT:
            continue
        if (
            limits.max_subdivision_depth is not None
            and box.depth >= limits.max_subdivision_depth
        ):
            unresolved = True
            continue
        children = split(box)
        if not children:
            unresolved = True
            continue
        subdivided()
        pending.extend(children)
    return PixelStep(processed, unresolved, False)
