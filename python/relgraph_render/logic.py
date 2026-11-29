# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from enum import IntEnum


class Ternary(IntEnum):
    ABSENT = 0
    PRESENT = 1
    UNDECIDED = 2
