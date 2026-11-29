# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Shared-choice provenance from the experimental headless owner."""

from relgraph_eval.branches import (
    BranchMap as _BranchMap,
    BRANCH_MAP_MAX_ENTRIES as _BRANCH_MAP_MAX_ENTRIES,
    merge_branch_maps as _merge_branch_maps,
    branch_choice as _branch_choice,
)

# Site allocation belongs to the owning evaluation context, not map merging.
_BRANCH_SITE_MAX_ENTRIES = 256

__all__ = [
    "_BranchMap",
    "_BRANCH_MAP_MAX_ENTRIES",
    "_merge_branch_maps",
    "_branch_choice",
    "_BRANCH_SITE_MAX_ENTRIES",
]
