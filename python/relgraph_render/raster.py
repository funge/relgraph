# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Raster:
    width: int
    height: int
    bounds: tuple[float, float, float, float]
    data: bytes

    def __post_init__(self) -> None:
        expected = self.width * self.height
        if len(self.data) != expected:
            raise ValueError(f"expected {expected} pixels, got {len(self.data)}")
