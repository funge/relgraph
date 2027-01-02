# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations
from relgraph_render.scheduler import drain_pixel_jobs
from relgraph_eval import cells as _cells
from relgraph_render._engine.evaluation.context import CacheActivityStats
from relgraph_render._engine.rendering.stats import ClearanceStats
from fractions import Fraction
from enum import IntEnum
from typing import Callable, Iterable, Iterator
from relgraph_render._engine.evaluation.context import OperatorStats
from relgraph_render._engine.evaluation.context import PhaseCacheActivityStats
from relgraph_render._engine.evaluation.context import PhaseExpressionStats
from relgraph_render._engine.evaluation.context import PhaseProfileStats
from relgraph_render._engine.rendering.raster import Raster
from relgraph_render._engine.rendering.linear_polygons import (
    _linear_polygon_prepare,
    _linear_polygon_start,
    _linear_polygon_advance,
    _LinearPolygonWork,
    _LinearPolygonTile,
    _linear_polygon_valid_certificate,
    _linear_polygon_pixel,
    _polygon_pixel_boxes,
)
from relgraph_render._engine.proofs.linear_polygons import _linear_polygon_certificate
from relgraph_render._engine.intervals.linear_constraints import _LinearConstraintLimit
from relgraph_render._engine.rendering.stats import RegionWaveStats
from relgraph_render._engine.rendering.stats import RenderStats
from relgraph_render._engine.evaluation.context import SectionSearchStats
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.rendering.display_modes import UNDEFINED_POINT_MODES
from relgraph_render._engine.rendering.display_modes import (
    UNDEFINED_POINT_MODE_REMOVABLE_LIMITS,
)
from relgraph_render._engine.rendering.display_modes import UNDEFINED_POINT_MODE_STRICT
from relgraph_render._engine.proofs.context import _Box
from relgraph_render._engine.intervals.kernel import _CInterval
from relgraph_render._engine.evaluation.context import _ClassificationProbe
from relgraph_render._engine.rendering.stats import _ClearanceCounter
from relgraph_render._engine.rendering.adaptive_columns import (
    _AdaptiveColumnSearch,
    _adaptive_column_eligible,
    _adaptive_column_step,
)
from relgraph_render._engine.proofs.sign_union import _sign_union, _union_pixel, _union_region_bound
from relgraph_render._engine.proofs.staggered import _staggered_grid, _grid_region_bound
from relgraph_render._engine.proofs.wave_regions import _wave_region_bound, _wave_region_plan
from relgraph_render._engine.proofs.monotonic import _sine_region_bound, _sine_region_plan
from relgraph_render._engine.proofs.separable_inequality import (
    _SparseTileBatch,
    _separable_batches,
    _separable_inequality,
)
from relgraph_render._engine.proofs.shared_comparison import _ContinuousEquality, _shared_comparison
from relgraph_render._engine.proofs.polar_remainder import _polar_remainder
from relgraph_render._engine.proofs.radial_levels import _radial_levels
from relgraph_render._engine.proofs.radial_comparisons import _radial_comparison
from relgraph_render._engine.proofs.sector_chords import _sector_chords
from relgraph_render._engine.proofs.remainder_waves import _CrossedRemainders, _remainder_waves
from relgraph_render._engine.proofs.projected_sum import (
    _ProjectedSum,
    _projected_sum_directions,
)
from relgraph_render._engine.proofs.cosine_crossings import (
    _CosineSections,
    _crossing_witness_batches,
    _strict_cosine_product,
)
from relgraph_render._engine.rendering.chord_search import (
    _alternate_probes,
    _chord_probes,
    _gcd_probes,
    _guarded_chord_equation,
    _inequality_probes,
    _two_sided_trig,
)
from relgraph_render._engine.rendering.explicit_columns import _ExplicitColumn
from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.proofs.exact_pixel import (
    _exact_pixel_absent,
    _exact_pixel_candidate,
)
from relgraph_render._engine.rendering.geometry import (
    _Region,
    _exact_closed_pixel_bounds,
    _exact_closed_region_bounds,
)
from relgraph_render._engine.formulas.lattice import (
    _joint_point_formula_eligible,
    _point_relations_resources,
)
from relgraph_render._engine.proofs.lattice import (
    _JointPointSearchResult,
    _joint_point_lattice_witness,
    _gcd_affine_point_plan,
    _gcd_affine_point_witness,
    _exact_rational_affine_witness,
    _exact_rational_equality_witness,
)
from relgraph_render._engine.formulas.lcm import _lcm_x_one_formula
from relgraph_render._engine.proofs.lcm import (
    _LCMSearchResult,
    _LCMSearchCounts,
    _lcm_section_witness,
)
from relgraph_render._engine.formulas.model import _Relation
from relgraph_render._engine.proofs.context import _SectionSamples
from relgraph_render._engine.proofs.sign_change import _SignChangeProofKind
from relgraph_render._engine.rendering.geometry import _axis_edges
from relgraph_render._engine.proofs.sign_change import _best_chart_sign_change_proof
from relgraph_render._engine.intervals.core import _bool_is_false
from relgraph_render._engine.intervals.core import _bool_is_true
from relgraph_render._engine.proofs.geometry import _box_witness_intervals
from relgraph_render._engine.proofs.powers import (
    _classify_negative_constant_base_exponential_box,
)
from relgraph_render._engine.proofs.powers import _classify_x_power_x_box
from relgraph_render._engine.proofs.sign_change import (
    _continuous_residual_sign_change_search,
)
from relgraph_render._engine.proofs.equality import _equality_absence_plan
from relgraph_render._engine.proofs.equality import _equality_cover_is_absent
from relgraph_render._engine.rendering.explicit_columns import (
    _explicit_column_enclosures,
)
from relgraph_render._engine.rendering.explicit_columns import (
    _explicit_column_expression,
)
from relgraph_render._engine.rendering.explicit_columns import _explicit_column_state
from relgraph_render._engine.rendering.explicit_rows import (
    _ExplicitRow,
    _explicit_row_expression,
    _explicit_row_enclosures,
    _explicit_row_state,
)
from relgraph_render._engine.rendering.relation_unions import (
    _RelationUnionCache,
    _RelationUnionPlan,
    _relation_union_plan,
    _relation_union_cache,
    _relation_union_state,
)
from relgraph_render._engine.rendering.guarded_explicit import (
    _GuardedExplicit,
    _GuardedExplicitPlan,
    _guarded_explicit_plan,
    _guarded_explicit_enclosures,
    _guarded_explicit_state,
    _guarded_restriction_state,
)
from relgraph_render._engine.evaluation.context import _formula_dependency
from relgraph_render._engine.rendering.reflection import _RepresentativeTiles, _SignReflection
from relgraph_render._engine.proofs.gcd_rays import _gcd_primitive_ray_plan
from relgraph_render._engine.proofs.guarded_gcd_rays import (
    _GuardedGCDRayPlan,
    _guarded_gcd_ray_plan,
    _guarded_gcd_ray_formula_state,
)
from relgraph_render._engine.rendering.gcd_raster import (
    _GcdRayCandidateCache,
    _gcd_primitive_ray_region_states,
)
from relgraph_render._engine.proofs.gcd_rays import _gcd_x_one_formula_state
from relgraph_render._engine.proofs.gcd_rays import (
    _gcd_xy_greater_than_constant_formula_state,
)
from relgraph_render._engine.rendering.geometry import _owned_raster_pixel_index
from relgraph_render.pixel_refinement import refine_pixel_boxes
from relgraph_render.waves import (
    complete_region_wave,
    prepare_region_probes,
    refine_region_probe,
)
from relgraph_render._engine.proofs import core as _proofs
from relgraph_render._engine.proofs.rewrites import (
    _PhaseCertificate,
    _PhaseScope,
    _TrigPhaseProof,
    _compile_phase_program,
)
from relgraph_render._engine.proofs.removable_limits import (
    _recognized_isolated_removable_limit_points,
)
from relgraph_render._engine.proofs.sign_change import _relation_has_noncontinuous_gcd
from relgraph_render._engine.proofs import relation_policy as _relation_policy
from relgraph_render._engine.proofs.witnesses import _section_samples_have_solution
from relgraph_render._engine.proofs.sign_change import _semantic_residual_charts
from relgraph_render._engine.proofs.sign_change import _interval_affine_residual_charts
from relgraph_render.traversal import fast_forward_regions_to_pixel_jobs
from relgraph_render._engine.proofs.geometry import _split_box
from relgraph_render._engine.rendering.traversal import _split_region
from relgraph_render._engine.rendering.traversal import _spread_stride
from relgraph_render._engine.proofs.geometry import _subpixel_point_samples
from relgraph_render._engine.proofs import witnesses as _witnesses
from bisect import bisect_left
from bisect import bisect_right
from itertools import chain
from dataclasses import dataclass
from collections import OrderedDict, deque
import math
from time import monotonic
import os
from relgraph_render._engine.formulas.model import parse_formula
from time import perf_counter
from dataclasses import replace

_GUARDED_STRIP_LIMIT = 128

_GCD_RASTER_PIXEL_QUANTUM = 256


_PIXEL_JOB_BOX_QUANTUM = 1


# Keep sparse certificates only. Larger target sets still take the full path.
_QUEUED_PHASE_TARGET_LIMIT = 4


_MAX_SUBDIVISION_DEPTH = 8


_PI_LO = math.nextafter(-math.pi, -math.inf)


_PI_HI = math.nextafter(math.pi, math.inf)


@dataclass(frozen=True)
class RecordedBox:
    source: str
    x_lo: float
    x_hi: float
    y_lo: float
    y_hi: float
    allow_existence_proof: bool
    witness_x_lo: float | None
    witness_x_hi: float | None
    witness_y_lo: float | None
    witness_y_hi: float | None
    state: Ternary
    allow_mod_phase_section_absence: bool = True
    sequence: int | None = None
    start_seconds: float | None = None
    duration_seconds: float | None = None
    screen_x0: int | None = None
    screen_x1: int | None = None
    screen_y0: int | None = None
    screen_y1: int | None = None
    depth: int | None = None
    region_wave: int | None = None
    wave_position: int | None = None
    queue_index: int | None = None
    queue_length: int | None = None
    cleared_pixels: int = 0
    fallback_chart_subdivisions: int = 0
    proof_path: str | None = None
    phase_profile_stats: tuple[PhaseProfileStats, ...] = ()
    operator_stats: tuple[OperatorStats, ...] = ()
    section_search_stats: tuple[SectionSearchStats, ...] = ()
    cache_activity_stats: tuple[CacheActivityStats, ...] = ()
    phase_expression_stats: tuple[PhaseExpressionStats, ...] = ()
    phase_cache_activity_stats: tuple[PhaseCacheActivityStats, ...] = ()


@dataclass(frozen=True)
class _LCMPixelAttempt:
    view: tuple[float, float, float, float]
    width: int
    height: int
    col: int
    row: int
    result: _LCMSearchResult


@dataclass(frozen=True)
class _JointPointPixelAttempt:
    col: int
    row: int
    x: tuple[float, float]
    y: tuple[float, float]
    result: _JointPointSearchResult


@dataclass(frozen=True)
class _ClassificationTraceContext:
    screen_x0: int
    screen_x1: int
    screen_y0: int
    screen_y1: int
    depth: int
    region_wave: int | None
    wave_position: int | None
    queue_index: int
    queue_length: int


@dataclass(slots=True)
class _PhaseRegionAttempt:
    parent: _PhaseCertificate | None
    certificate: _PhaseCertificate | None = None


class _SignChangeProofSource(IntEnum):
    NONE = 0
    SEMANTIC_CHART = 1
    FALLBACK_CHART = 2
    SEMANTIC_SALIENT_CHART = 3
    FALLBACK_SALIENT_CHART = 4
    SEMANTIC_CHART_MISS = 5
    FALLBACK_CHART_MISS = 6
    FALLBACK_EMPTY_MISS = 7


class _CheapRegionStage(IntEnum):
    PREFLIGHT = 0
    EARLY_PIXELS = 1
    PIXELS = 2
    RICH_REGION = 3
    POLYGON = 4
    COMMIT = 5


@dataclass
class _CheapRegionWork:
    region: _Region
    pixels: list[tuple[_Region, Ternary, int | None]]
    stage: _CheapRegionStage = _CheapRegionStage.PIXELS

    @property
    def fallback_pending(self) -> bool:
        return self.stage == _CheapRegionStage.POLYGON


@dataclass
class _RegionPieceAdmission:
    # Spend a short full trial before changing scheduling. Thereafter give the
    # optional proof a regular full trial; never memoize a truth decision.
    misses: int = 0
    remaining: int = 0

    @property
    def deferred(self) -> bool:
        return self.remaining > 0

    def observe(self, state: Ternary) -> None:
        if self.deferred:
            self.remaining -= 1
        elif state == Ternary.UNDECIDED:
            self.misses = min(8, self.misses + 1)
            if self.misses == 8:
                self.remaining = 31
        else:
            self.misses = 0


class ProgressiveRenderer:
    def __init__(
        self,
        formula: str,
        *,
        bounds: tuple[float, float, float, float] = (-1.5, 1.5, -1.5, 1.5),
        width: int = 512,
        height: int = 512,
        max_subdivision_depth: int | None = 3,
        library_path: str | os.PathLike[str] | None = None,
        track_operator_stats: bool = False,
        track_section_search_stats: bool = False,
        track_chart_loss_stats: bool = False,
        track_phase_profile: bool = False,
        track_phase_activity: bool = False,
        early_subpixel_point_samples: bool = False,
        zero_yield_region_wave_limit: int | None = 5,
        region_lookahead: bool = False,
        record_classification_boxes: bool = False,
        classification_box_record_limit: int | None = None,
        record_periodic_sample_points: bool = False,
        undefined_point_mode: str = UNDEFINED_POINT_MODE_STRICT,
        preview: bool = False,
        cooperative_control: Callable[[], None] | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if max_subdivision_depth is not None and max_subdivision_depth < 0:
            raise ValueError("max_subdivision_depth must be non-negative")
        if (
            max_subdivision_depth is not None
            and max_subdivision_depth > _MAX_SUBDIVISION_DEPTH
        ):
            raise ValueError(
                f"max_subdivision_depth must be <= {_MAX_SUBDIVISION_DEPTH}"
            )
        if (
            zero_yield_region_wave_limit is not None
            and zero_yield_region_wave_limit <= 0
        ):
            raise ValueError("zero_yield_region_wave_limit must be positive")
        if undefined_point_mode not in UNDEFINED_POINT_MODES:
            choices = ", ".join(sorted(UNDEFINED_POINT_MODES))
            raise ValueError(f"undefined_point_mode must be one of: {choices}")
        left, right, bottom, top = bounds
        if not all(math.isfinite(value) for value in bounds):
            raise ValueError("bounds must be finite")
        if not (left < right and bottom < top):
            raise ValueError("bounds must satisfy left < right and bottom < top")

        self.formula = parse_formula(formula, optimize_for_rendering=True)
        self.bounds = (float(left), float(right), float(bottom), float(top))
        self.width = int(width)
        self.height = int(height)
        self._x_edges = _axis_edges(self.bounds[0], self.bounds[1], self.width)
        self._y_edges = _axis_edges(self.bounds[2], self.bounds[3], self.height)
        self.max_subdivision_depth = (
            None if max_subdivision_depth is None else int(max_subdivision_depth)
        )
        self.undefined_point_mode = undefined_point_mode
        self._early_subpixel_point_samples = bool(early_subpixel_point_samples)
        self._zero_yield_region_wave_limit = zero_yield_region_wave_limit
        self._region_lookahead_enabled = region_lookahead
        self._region_probes: deque[_Region] = deque()
        self._region_probe_classifications = 0
        self._region_probe_successes = 0
        self.ops = _IntervalOps(
            library_path,
            track_operator_stats=track_operator_stats,
            track_section_search_stats=track_section_search_stats,
            track_chart_loss_stats=track_chart_loss_stats,
            track_phase_profile=track_phase_profile,
            track_phase_activity=track_phase_activity,
            record_periodic_sample_points=record_periodic_sample_points,
        )
        self.ops.configure_repeated_evaluation(self.formula)
        self._trig_phase_proof: _TrigPhaseProof | None = None
        # Phase admission is about the formula and outer box, not the grid.
        # The phase compiler, per-box targets and retained caches have
        # independent bounds; the advance budget still governs traversal.
        if preview:
            trig_phase = _compile_phase_program(self.formula)
            if trig_phase is not None:
                phase_proof = _TrigPhaseProof(trig_phase, self.ops)
                scope = phase_proof.prepare_scope(
                    self.ops.make(self._x_edges[0][0], self._x_edges[-1][1]),
                    self.ops.make(self._y_edges[0][0], self._y_edges[-1][1]),
                )
                if scope is not _PhaseScope.DECLINED:
                    self._trig_phase_proof = phase_proof
        self._sector_chords = None
        self._remainder_waves = None
        self._projected_sum = None
        if (
            preview
            and self._trig_phase_proof is None
            and undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
        ):
            self._sector_chords = _sector_chords(self.formula, self.bounds, self.ops)
            self._remainder_waves = _remainder_waves(self.formula, self.ops)
            directions = _projected_sum_directions(self.formula)
            if directions is not None:
                self._projected_sum = _ProjectedSum(directions, self.ops)
        self._sine_region_plan = (
            _sine_region_plan(self.formula)
            if preview and self._trig_phase_proof is None
            else None
        )
        self._wave_region_plan = (
            _wave_region_plan(self.formula)
            if preview and self._trig_phase_proof is None
            else None
        )
        self._staggered_grid = (
            _staggered_grid(self.formula)
            if preview and self._trig_phase_proof is None
            else None
        )
        self._radial_comparison = (
            _radial_comparison(self.formula, self._wave_region_plan, self.ops, self._staggered_grid)
            if preview and self._trig_phase_proof is None
            and undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
            else None
        )
        self._polar_remainder = (
            _polar_remainder(self.formula, self.ops)
            if preview and self.max_subdivision_depth is None
            and undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
            and self._trig_phase_proof is None and self._remainder_waves is None
            and all(abs(v) <= 1024 for v in self.bounds)
            else None
        )
        self._radial_levels = (
            _radial_levels(self.formula, self.ops)
            if preview and undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
            and self.max_subdivision_depth is None
            and self._trig_phase_proof is None and self._radial_comparison is None
            else None
        )
        self._shared_comparison = (
            _shared_comparison(self.formula, self.ops)
            if preview and undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
            and self.max_subdivision_depth is None
            and self._trig_phase_proof is None
            and self._sine_region_plan is None
            and self._projected_sum is None
            and self._radial_comparison is None
            and self._sector_chords is None
            and self._remainder_waves is None
            else None
        )
        self._sign_union = (
            _sign_union(self.formula)
            if preview and self._trig_phase_proof is None
            else None
        )
        self._formula_dependency = _formula_dependency(self.formula, self.ops)
        self._data = bytearray([Ternary.UNDECIDED] * (self.width * self.height))
        # Raw raster counts; removable-limit display overlays are applied at read time.
        self._pixel_counts = [0, 0, len(self._data)]
        self._gcd_primitive_ray_raster_pending = (
            len(self.formula.alternatives) == 1
            and len(self.formula.alternatives[0]) == 1
            and _relation_policy._relation_gcd_xy_positive_threshold(
                self.formula.alternatives[0][0]
            )
            is not None
        )
        self._gcd_ray_plan: tuple[Fraction, tuple[tuple[int, int], ...]] | None = None
        self._gcd_ray_candidate_cache = None
        self._gcd_ray_reflection: _SignReflection | None = None
        self._gcd_ray_tiles: _RepresentativeTiles | None = None
        self._guarded_gcd_ray_plan_checked = False
        self._guarded_gcd_ray_plan: _GuardedGCDRayPlan | None = None
        self._explicit_expression = (
            _explicit_column_expression(self.formula, self.ops)
            if undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
            else None
        )
        self._explicit_column_pending = self._explicit_expression is not None
        self._explicit_column: _ExplicitColumn | None = None
        self._adaptive_column_eligible = (
            self._explicit_expression is not None
            and _adaptive_column_eligible(self.formula)
        )
        self._adaptive_column: _AdaptiveColumnSearch | None = None
        self._adaptive_column_pending = False
        # Geometry-only admission for multirow publication. On sub-ULP grids
        # some rows have no binary64 inner witness; retain pixel-local proofs
        # there instead of scanning for exceptional rows during an advance.
        self._explicit_rows_have_witnesses = (
            self._explicit_expression is not None
            and all(
                self._y_edges[row][1] <= self._y_edges[row + 1][0]
                for row in range(self.height)
            )
        )
        self._explicit_row_expression = (
            _explicit_row_expression(self.formula, self.ops)
            if self._explicit_expression is None
            and undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
            else None
        )
        self._explicit_row_pending = self._explicit_row_expression is not None
        self._explicit_row: _ExplicitRow | None = None
        self._explicit_columns_have_witnesses = (
            self._explicit_row_expression is not None
            and all(
                self._x_edges[col][1] <= self._x_edges[col + 1][0]
                for col in range(self.width)
            )
        )
        guarded = (
            _guarded_explicit_plan(self.formula, self.ops, allow_reversed=preview)
            if undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
            else None
        )
        # Reversed guards keep the generic region and joint polygon proofs.
        # Reuse their one-axis bounds on small tiles and individual pixels.
        self._guarded_pixel_plan = (
            guarded if guarded is not None and guarded.reversed_anchor else None
        )
        self._guarded_strips: OrderedDict[int, _GuardedExplicit] | None = (
            OrderedDict() if self._guarded_pixel_plan is not None else None
        )
        self._guarded_explicit_plan = guarded if self._guarded_pixel_plan is None else None
        self._guarded_explicit_pending = self._guarded_explicit_plan is not None
        self._guarded_explicit: _GuardedExplicit | None = None
        self._relation_union_plan = (
            _relation_union_plan(self.formula, self.ops)
            if undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
            else None
        )
        self._relation_union_pending = self._relation_union_plan is not None
        self._relation_union: _RelationUnionCache | None = None
        self._alternative_exclusions = (
            _proofs._AlternativeExclusions(self.formula, self.ops)
            if preview
            and not record_classification_boxes
            and undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
            and self._trig_phase_proof is None
            and self._relation_union_plan is None
            and not self.formula.shared_floor_sites
            and 2 <= len(self.formula.alternatives) <= 8
            else None
        )
        removable_limit_points = (
            _recognized_isolated_removable_limit_points(self.formula, self.ops)
            if undefined_point_mode == UNDEFINED_POINT_MODE_REMOVABLE_LIMITS
            else ()
        )
        self._removable_limit_pixel_indices = tuple(
            sorted(
                {
                    index
                    for point in removable_limit_points
                    if (
                        index := _owned_raster_pixel_index(
                            point,
                            self.bounds,
                            self.width,
                            self.height,
                        )
                    )
                    is not None
                }
            )
        )
        self._pending_regions = deque([_Region(0, self.width, 0, self.height)])
        self._next_regions: deque[_Region] = deque()
        self._linear_polygon_prepare_failed = False
        self._linear_polygon_batch_regions: list[_Region] | None = None
        self._linear_polygon_batch_position = 0
        self._pixel_jobs: dict[int, list[_Box]] = {}
        # Only axis-independent jobs own more than one raster pixel. Keep their
        # exact strip until resolution or exhaustion, including across yields.
        self._pixel_job_regions: dict[int, _Region] = {}
        # Counts only queued boxes. A job is removed while its list is being
        # processed, then its remaining boxes are counted when it is requeued.
        self._pending_pixel_boxes = 0
        self._pixel_jobs_with_unresolved_boxes: set[int] = set()
        self._equality_absence_plan = _equality_absence_plan(self.formula)
        # Failed optional work belongs to an active job, survives yields, and
        # is released with that job. It is never a reusable absence proof.
        self._equality_absence_attempted: set[int] = set()
        self._active_pixels: deque[int] = deque()
        self._passes = 0
        self._direct_present_classifications = 0
        self._direct_absent_classifications = 0
        self._semantic_chart_proofs = 0
        self._salient_residual_sample_proofs = 0
        self._mod_phase_chart_proofs = 0
        self._periodic_phase_chart_proofs = 0
        self._subpixel_sample_proofs = 0
        self._fallback_chart_proofs = 0
        self._undecided_classifications = 0
        self._region_subdivisions = 0
        self._pixel_box_subdivisions = 0
        self._fallback_chart_subdivisions = 0
        self._clearance_counters: dict[tuple[str, int | None], _ClearanceCounter] = {}
        self._record_classification_boxes = bool(record_classification_boxes)
        if (
            classification_box_record_limit is not None
            and classification_box_record_limit < 0
        ):
            raise ValueError("classification_box_record_limit must be non-negative")
        self._classification_box_record_limit = classification_box_record_limit
        self._classification_box_records: list[RecordedBox] = []
        self._joint_point_eligible = _joint_point_formula_eligible(self.formula)
        self._gcd_point_plan = (
            None if self._joint_point_eligible else _gcd_affine_point_plan(self.formula)
        )
        self._joint_point_eligible |= self._gcd_point_plan is not None
        self._cheap_pixel_attempted: set[int] = set()
        # Only the front owner can hold a live cover. Failed owners rotate
        # to the back until their ordinary depth-zero search takes over.
        self._phase_cover: tuple[int, list[tuple[_Box, _PhaseCertificate | None]]] | None = None
        self._phase_cover_parent: tuple[int, _PhaseCertificate] | None = None
        self._phase_cover_spent: set[int] = set()
        # Root boxes in a column or row have identical read-only endpoints.
        self._phase_columns: dict[int, tuple[_CInterval, _CInterval]] = {}
        self._phase_rows: dict[int, tuple[_CInterval, _CInterval]] = {}
        self._exact_pixel_attempted: set[int] = set()
        self._exact_pixel_eligible = _exact_pixel_candidate(self.formula)
        self._joint_point_attempted: set[int] = set()
        self._joint_point_work = 0
        self._joint_point_attempts = 0
        self._joint_point_pixel_records: list[_JointPointPixelAttempt] = []
        self._lcm_section_eligible = _lcm_x_one_formula(self.formula)
        self._lcm_section_attempted: set[int] = set()
        self._lcm_section_work = 0
        self._lcm_section_attempts = 0
        self._lcm_pixel_records: list[_LCMPixelAttempt] = []
        self._classification_trace_origin = perf_counter()
        self._region_wave = 0
        self._region_wave_position = 0
        self._region_wave_elapsed_seconds = 0.0
        self._region_wave_resolved_pixels = 0
        self._region_wave_stats: list[RegionWaveStats] = []
        self._consecutive_zero_yield_region_waves = 0
        self._region_fast_forwarded_pixels = 0
        self._pixel_job_position = 0
        self._interactive = preview
        self._region_piece_bands = (_RegionPieceAdmission(), _RegionPieceAdmission())
        self._interactive_cursor = 0
        self._interactive_generic_wave = False
        self._interactive_region_stride = 1
        self._render_phase = "preview" if preview else "full"
        self._preview_pending: deque[_Region] = (
            deque([_Region(0, width, 0, height)]) if preview else deque()
        )
        self._preview_deferred: list[_Region] = []
        self._preview_classifications = 0
        self._preview_cut_depth: int | None = None
        self._preview_active_seconds = 0.0
        self._foreground_search: Iterator[
            tuple[int, int] | list[tuple[int, int]] | _SparseTileBatch | None
        ] | None = None
        self._cosine_sections: _CosineSections | None = None
        self._crossing_foreground = False
        self._separable_search = False
        self._separable_hits = 0
        self._crossing_regular = 0
        self._foreground_steps = 0
        self._foreground_witnesses = 0
        self._foreground_since_regular = 0
        self._foreground_limit = 16000
        self._foreground_sample = 2048
        self._preview_union_points = False
        self._preview_trig_chords = False
        branches = self.formula.alternatives
        if (
            preview
            and not record_classification_boxes
            and 16 <= min(width, height)
            and width * height <= 512 * 512
            and undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
            and self._formula_dependency == "xy"
            and self._trig_phase_proof is None
            and not (
                self._explicit_column_pending
                or self._explicit_row_pending
                or self._guarded_explicit_pending
                or self._relation_union_pending
            )
            and 1 <= len(branches) <= 8
        ):
            if (
                len(branches) == 1
                and len(branches[0]) == 1
                and region_lookahead
                and branches[0][0].operator in ("<", ">")
                and self._guarded_pixel_plan is None
                and not self._gcd_primitive_ray_raster_pending
            ):
                self._preview_cut_depth = 0
                if self._gcd_point_plan is not None:
                    self._foreground_limit = min(2048, width * height // 16)
                    self._foreground_sample = 64
                    self._foreground_search = _gcd_probes(
                        branches[0][0], self._gcd_point_plan, self.ops, self._x_edges, self._y_edges
                    )
            elif (
                region_lookahead
                and len(branches) == 1
                and 2 <= len(branches[0]) <= 8
                and self._guarded_pixel_plan is None
                and any(
                    term.operator in ("=", "==") and term.repeats_angular_expression
                    for term in branches[0]
                )
            ):
                # Repeated angles predict costly rechecks, never continuity.
                self._preview_cut_depth = 0
            elif (
                len(branches) > 1
                and region_lookahead
                # Earlier paints would block the ordinary 16-cell scan.
                # Composite phases already decline that path.
                and self.formula.composite_periodic_phases
                and not self.formula.shared_floor_sites
                and self._guarded_pixel_plan is None
                and not self._gcd_primitive_ray_raster_pending
                and sum(map(len, branches)) <= 4
                and all(t.operator in ("<", ">", "<=", ">=") for t in self.formula.constraints)
            ):
                self._preview_union_points = True
            elif (len(branches) == 1 or not self.formula.shared_floor_sites) and all(
                len(branch) == 1
                and branch[0].operator in ("=", "==")
                and branch[0].composite_periodic_phases
                for branch in branches
            ):
                streams = [
                    _chord_probes(term, self.ops, self._x_edges, self._y_edges)
                    for (term,) in branches
                ]
                self._foreground_search = (
                    streams[0] if len(streams) == 1 else _alternate_probes(streams)
                )
            elif (
                region_lookahead
                and len(branches) == 1
                and len(branches[0]) == 1
                and branches[0][0].operator in ("=", "==")
            ):
                self._preview_trig_chords = True
        self._pending_polygon: _CheapRegionWork | _LinearPolygonWork | None = None
        self._pending_polygon_context: _ClassificationTraceContext | None = None
        self._inflight_region: _Region | None = None
        self._inflight_pixel_job: int | None = None
        self.ops._cooperative_control = cooperative_control

    @property
    def complete(self) -> bool:
        if self._interactive and self._pixel_counts[Ternary.UNDECIDED] == 0:
            return True
        if (
            self._render_phase in {"preview", "preview_ready"}
            or self._pending_polygon is not None
            or (
                self._interactive
                and (
                    self._inflight_region is not None
                    or self._inflight_pixel_job is not None
                )
            )
        ):
            return False
        return (
            not self._pending_regions
            and not self._next_regions
            and not self._region_probes
            and not self._pixel_jobs
        )

    @property
    def passes(self) -> int:
        return self._passes

    def snapshot(self) -> Raster:
        data = bytearray(self._data)
        for index in self._removable_limit_pixel_indices:
            data[index] = Ternary.PRESENT
        return Raster(self.width, self.height, self.bounds, bytes(data))

    def stats(self) -> RenderStats:
        absent, present, undecided = self._pixel_counts
        for index in self._removable_limit_pixel_indices:
            state = Ternary(self._data[index])
            if state == Ternary.PRESENT:
                continue
            if state == Ternary.ABSENT:
                absent -= 1
            else:
                undecided -= 1
            present += 1
        return RenderStats(
            absent,
            present,
            undecided,
            self._passes,
            (len(self._preview_pending) + len(self._preview_deferred))
            if self._render_phase in {"preview", "preview_ready"}
            else len(self._pending_regions)
            + (0 if self._gcd_ray_tiles is None else len(self._gcd_ray_tiles))
            + len(self._next_regions)
            + len(self._region_probes)
            + int(self._pending_polygon is not None)
            + int(
                self._interactive
                and self._inflight_region is not None
                and (
                    self._pending_polygon is None
                    or self._pending_polygon.region != self._inflight_region
                )
            ),
            len(self._pixel_jobs)
            + int(
                self._interactive
                and self._inflight_pixel_job is not None
                and self._inflight_pixel_job not in self._pixel_jobs
            ),
            self._pending_pixel_boxes,
            self.complete,
            self._direct_present_classifications,
            self._direct_absent_classifications,
            self._semantic_chart_proofs,
            self._salient_residual_sample_proofs,
            self._mod_phase_chart_proofs,
            self._periodic_phase_chart_proofs,
            self._subpixel_sample_proofs,
            self._fallback_chart_proofs,
            self._undecided_classifications,
            self._region_subdivisions,
            self._pixel_box_subdivisions,
            self._fallback_chart_subdivisions,
            self._clearance_stats(),
            self.ops.chart_loss_stats(),
            self.ops.operator_stats(),
            self.ops.section_search_stats(),
            self.ops.cache_stats(),
            self.ops.phase_profile_stats(),
            tuple(self._region_wave_stats),
            self._region_fast_forwarded_pixels,
            self._region_probe_classifications,
            self._region_probe_successes,
        )

    def _clearance_stats(self) -> tuple[ClearanceStats, ...]:
        def sort_key(
            item: tuple[tuple[str, int | None], _ClearanceCounter],
        ) -> tuple[str, int]:
            (source, depth), _ = item
            return source, -1 if depth is None else depth

        return tuple(
            ClearanceStats(source, depth, counter.boxes, counter.pixels)
            for (source, depth), counter in sorted(
                self._clearance_counters.items(),
                key=sort_key,
            )
        )

    def recorded_classification_boxes(self) -> tuple[RecordedBox, ...]:
        return tuple(self._classification_box_records)

    def classify_recorded_box(self, record: RecordedBox) -> Ternary:
        if record.source in ("exact_pixel", "exact_axis_strip") or record.proof_path in (
            "exact_pixel_absent", "exact_axis_strip_absent"
        ):
            if (
                record.allow_existence_proof
                or type(record.screen_x0) is not int
                or type(record.screen_x1) is not int
                or type(record.screen_y0) is not int
                or type(record.screen_y1) is not int
            ):
                return Ternary.UNDECIDED
            region = _Region(
                record.screen_x0,
                record.screen_x1,
                self.height - record.screen_y1,
                self.height - record.screen_y0,
            )
            geometry = (self.bounds, self.width, self.height)
            formula = self.formula
            source = self._exact_absence_source(region)
            if (
                source is None
                or record.source != source
                or record.proof_path != f"{source}_absent"
            ):
                return Ternary.UNDECIDED
            bounds = _exact_closed_region_bounds(*geometry, region)
            if bounds is None:
                return Ternary.UNDECIDED
            x, y = self._region_intervals(region)
            if (record.x_lo, record.x_hi, record.y_lo, record.y_hi) != (
                x.lo,
                x.hi,
                y.lo,
                y.hi,
            ):
                return Ternary.UNDECIDED
            absent = _exact_pixel_absent(formula, bounds, self.ops)
            return (
                Ternary.ABSENT
                if absent
                and geometry == (self.bounds, self.width, self.height)
                and formula is self.formula
                else Ternary.UNDECIDED
            )
        if record.source == "linear_polygon" or record.proof_path in {
            "linear_polygon_absent",
            "linear_polygon_point_present",
            "linear_polygon_sign_present",
        }:
            return self._replay_linear_polygon_record(record)
        if record.proof_path in {
            "exact_rational_equality_point_present",
            "exact_oblique_rational_point_present",
        }:
            if (
                not record.allow_existence_proof
                or record.screen_x0 is None
                or record.screen_x1 is None
                or record.screen_y0 is None
                or record.screen_y1 is None
                or record.witness_x_lo is None
                or record.witness_x_hi is None
                or record.witness_y_lo is None
                or record.witness_y_hi is None
            ):
                return Ternary.UNDECIDED
            region = _Region(
                record.screen_x0,
                record.screen_x1,
                self.height - record.screen_y1,
                self.height - record.screen_y0,
            )
            if not (
                0 <= region.x0 < region.x1 <= self.width
                and 0 <= region.y0 < region.y1 <= self.height
            ):
                return Ternary.UNDECIDED
            outer_x, outer_y = self._region_intervals(region)
            inner_x, inner_y = self._region_witness_intervals(region)
            if not (
                outer_x.lo <= record.x_lo <= record.x_hi <= outer_x.hi
                and outer_y.lo <= record.y_lo <= record.y_hi <= outer_y.hi
                and record.x_lo
                <= record.witness_x_lo
                <= record.witness_x_hi
                <= record.x_hi
                and record.y_lo
                <= record.witness_y_lo
                <= record.witness_y_hi
                <= record.y_hi
                and inner_x.lo
                <= record.witness_x_lo
                <= record.witness_x_hi
                <= inner_x.hi
                and inner_y.lo
                <= record.witness_y_lo
                <= record.witness_y_hi
                <= inner_y.hi
            ):
                return Ternary.UNDECIDED
            witness = (
                _exact_rational_affine_witness
                if record.proof_path == "exact_oblique_rational_point_present"
                else _exact_rational_equality_witness
            )
            result = witness(
                self.formula,
                self.ops.make(record.witness_x_lo, record.witness_x_hi),
                self.ops.make(record.witness_y_lo, record.witness_y_hi),
            )
            return Ternary.PRESENT if result.point is not None else Ternary.UNDECIDED
        if record.source == "joint_point_lattice":
            if (
                not self._joint_point_eligible
                or record.proof_path != "joint_point_lattice_present"
            ):
                return Ternary.UNDECIDED
            if (
                record.screen_x0 is None
                or record.screen_x1 is None
                or record.screen_y0 is None
                or record.screen_y1 is None
            ):
                return Ternary.UNDECIDED
            region = _Region(
                record.screen_x0,
                record.screen_x1,
                self.height - record.screen_y1,
                self.height - record.screen_y0,
            )
            if not region.is_pixel or not (
                0 <= region.x0 < region.x1 <= self.width
                and 0 <= region.y0 < region.y1 <= self.height
            ):
                return Ternary.UNDECIDED
            x, y = self._region_intervals(region)
            wx, wy = self._region_witness_intervals(region)
            if (
                record.x_lo,
                record.x_hi,
                record.y_lo,
                record.y_hi,
                record.witness_x_lo,
                record.witness_x_hi,
                record.witness_y_lo,
                record.witness_y_hi,
            ) != (x.lo, x.hi, y.lo, y.hi, wx.lo, wx.hi, wy.lo, wy.hi):
                return Ternary.UNDECIDED
            return (
                Ternary.PRESENT
                if self._joint_point_search(wx, wy).point is not None
                else Ternary.UNDECIDED
            )
        if record.source == "lcm_section":
            if (
                not self._lcm_section_eligible
                or record.proof_path != "lcm_rational_section_present"
            ):
                return Ternary.UNDECIDED
            if (
                record.screen_x0 is None
                or record.screen_x1 is None
                or record.screen_y0 is None
                or record.screen_y1 is None
            ):
                return Ternary.UNDECIDED
            region = _Region(
                record.screen_x0,
                record.screen_x1,
                self.height - record.screen_y1,
                self.height - record.screen_y0,
            )
            bounds = _exact_closed_pixel_bounds(
                self.bounds, self.width, self.height, region
            )
            if bounds is None:
                return Ternary.UNDECIDED
            x, y = self._region_intervals(region)
            if (record.x_lo, record.x_hi, record.y_lo, record.y_hi) != (
                x.lo,
                x.hi,
                y.lo,
                y.hi,
            ):
                return Ternary.UNDECIDED
            return (
                Ternary.PRESENT
                if _lcm_section_witness(bounds).certificate is not None
                else Ternary.UNDECIDED
            )
        x = self.ops.make(record.x_lo, record.x_hi)
        y = self.ops.make(record.y_lo, record.y_hi)
        witness_x = (
            None
            if record.witness_x_lo is None or record.witness_x_hi is None
            else self.ops.make(record.witness_x_lo, record.witness_x_hi)
        )
        witness_y = (
            None
            if record.witness_y_lo is None or record.witness_y_hi is None
            else self.ops.make(record.witness_y_lo, record.witness_y_hi)
        )
        if record.source == "relation_union":
            plan = self._relation_union_plan
            if plan is None or witness_x is None or witness_y is None:
                return Ternary.UNDECIDED
            if not (
                (
                    self.ops.is_empty(witness_x)
                    or x.lo <= witness_x.lo <= witness_x.hi <= x.hi
                )
                and (
                    self.ops.is_empty(witness_y)
                    or y.lo <= witness_y.lo <= witness_y.hi <= y.hi
                )
            ):
                return Ternary.UNDECIDED
            return _relation_union_state(
                plan, _relation_union_cache(plan), x, y, witness_x, witness_y, self.ops
            )
        if record.source in ("guarded_explicit", "guarded_tile_pixel"):
            plan = (
                self._guarded_pixel_plan
                if record.source == "guarded_tile_pixel"
                else self._guarded_explicit_plan
            )
            if plan is None or witness_x is None or witness_y is None:
                return Ternary.UNDECIDED
            if not (
                (
                    self.ops.is_empty(witness_x)
                    or x.lo <= witness_x.lo <= witness_x.hi <= x.hi
                )
                and (
                    self.ops.is_empty(witness_y)
                    or y.lo <= witness_y.lo <= witness_y.hi <= y.hi
                )
            ):
                return Ternary.UNDECIDED
            domain, inward = (
                (x, witness_x) if plan.input_axis == "x" else (y, witness_y)
            )
            certificate = _guarded_explicit_enclosures(plan, domain, inward, self.ops)
            return _guarded_explicit_state(
                plan, certificate, x, y, witness_x, witness_y, self.ops
            )
        if record.source == "explicit_row":
            if self._explicit_row_expression is None:
                return Ternary.UNDECIDED
            assert witness_x is not None and witness_y is not None
            row = _explicit_row_enclosures(
                self._explicit_row_expression, y, witness_y, self.ops
            )
            if record.proof_path == "explicit_row_continuous_present":
                gap = row.continuous_gap
                return (
                    Ternary.PRESENT
                    if gap is not None
                    and gap.lo <= witness_x.lo <= witness_x.hi <= gap.hi
                    else Ternary.UNDECIDED
                )
            return _explicit_row_state(row, x, witness_x, self.ops)
        if record.source == "adaptive_column" and self._explicit_expression is not None:
            assert witness_x is not None and witness_y is not None
            if (
                record.proof_path
                in {"adaptive_column_undecided", "adaptive_column_no_node"}
                or self.ops.is_empty(witness_x)
                or self.ops.is_empty(witness_y)
                or not (
                    x.lo <= witness_x.lo <= witness_x.hi <= x.hi
                    and y.lo <= witness_y.lo <= witness_y.hi <= y.hi
                )
            ):
                return Ternary.UNDECIDED
            column = _explicit_column_enclosures(
                self._explicit_expression, witness_x, witness_x, self.ops
            )
            if record.proof_path == "adaptive_column_continuous_present":
                gap = column.continuous_gap
                return (
                    Ternary.PRESENT
                    if gap is not None
                    and gap.lo <= witness_y.lo <= witness_y.hi <= gap.hi
                    else Ternary.UNDECIDED
                )
            state = _explicit_column_state(column, y, witness_y, self.ops)
            return state if state == Ternary.PRESENT else Ternary.UNDECIDED
        if record.source == "explicit_column" and self._explicit_expression is not None:
            assert witness_x is not None and witness_y is not None
            column = _explicit_column_enclosures(
                self._explicit_expression, x, witness_x, self.ops
            )
            if record.proof_path == "explicit_column_continuous_present":
                gap = column.continuous_gap
                return (
                    Ternary.PRESENT
                    if gap is not None
                    and gap.lo <= witness_y.lo <= witness_y.hi <= gap.hi
                    else Ternary.UNDECIDED
                )
            return _explicit_column_state(column, y, witness_y, self.ops)
        return self._classify_box(
            x,
            y,
            allow_existence_proof=record.allow_existence_proof,
            cheap_only=record.source in {"cheap_pixel", "cheap_region_pixel"},
            whole_cover_preview=record.source == "early_region_preflight",
            allow_mod_phase_section_absence=record.allow_mod_phase_section_absence,
            witness_x=witness_x,
            witness_y=witness_y,
            profile_source=f"replay:{record.source}",
        )

    def _record_phase_elapsed(self, name: str, elapsed_seconds: float) -> None:
        self.ops.record_phase_profile(name, elapsed_seconds)

    def _record_classification_box(
        self,
        source: str,
        x: _CInterval,
        y: _CInterval,
        *,
        allow_existence_proof: bool,
        witness_x: _CInterval | None,
        witness_y: _CInterval | None,
        state: Ternary,
        allow_mod_phase_section_absence: bool,
        start_seconds: float,
        duration_seconds: float,
        trace_context: _ClassificationTraceContext | None,
        proof_path: str | None,
        probe: _ClassificationProbe | None,
        fallback_chart_subdivisions: int,
    ) -> None:
        if not self._should_record_classification_box():
            return
        self._classification_box_records.append(
            RecordedBox(
                source=source,
                x_lo=x.lo,
                x_hi=x.hi,
                y_lo=y.lo,
                y_hi=y.hi,
                allow_existence_proof=allow_existence_proof,
                witness_x_lo=None if witness_x is None else witness_x.lo,
                witness_x_hi=None if witness_x is None else witness_x.hi,
                witness_y_lo=None if witness_y is None else witness_y.lo,
                witness_y_hi=None if witness_y is None else witness_y.hi,
                state=state,
                allow_mod_phase_section_absence=allow_mod_phase_section_absence,
                sequence=len(self._classification_box_records),
                start_seconds=start_seconds,
                duration_seconds=duration_seconds,
                screen_x0=None if trace_context is None else trace_context.screen_x0,
                screen_x1=None if trace_context is None else trace_context.screen_x1,
                screen_y0=None if trace_context is None else trace_context.screen_y0,
                screen_y1=None if trace_context is None else trace_context.screen_y1,
                depth=None if trace_context is None else trace_context.depth,
                region_wave=None
                if trace_context is None
                else trace_context.region_wave,
                wave_position=None
                if trace_context is None
                else trace_context.wave_position,
                queue_index=None
                if trace_context is None
                else trace_context.queue_index,
                queue_length=None
                if trace_context is None
                else trace_context.queue_length,
                fallback_chart_subdivisions=fallback_chart_subdivisions,
                proof_path=proof_path,
                phase_profile_stats=()
                if probe is None
                else probe.phase_profile_stats(),
                operator_stats=() if probe is None else probe.operator_stats(),
                section_search_stats=()
                if probe is None
                else probe.section_search_stats(),
                cache_activity_stats=()
                if probe is None
                else probe.cache_activity_stats(),
                phase_expression_stats=(
                    () if probe is None else probe.phase_expression_stats()
                ),
                phase_cache_activity_stats=(
                    () if probe is None else probe.phase_cache_activity_stats()
                ),
            )
        )

    def _should_record_classification_box(self) -> bool:
        return self._record_classification_boxes and (
            self._classification_box_record_limit is None
            or len(self._classification_box_records)
            < self._classification_box_record_limit
        )

    def _classification_record_marker(self) -> int:
        return len(self._classification_box_records)

    def _classification_record_since(self, marker: int) -> int | None:
        if len(self._classification_box_records) == marker + 1:
            return marker
        return None

    def _record_classification_clearance(
        self,
        record_index: int | None,
        cleared_pixels: int,
    ) -> None:
        if record_index is None or cleared_pixels <= 0:
            return
        record = self._classification_box_records[record_index]
        self._classification_box_records[record_index] = replace(
            record,
            cleared_pixels=record.cleared_pixels + cleared_pixels,
        )

    def refine(self, passes: int = 1) -> Raster:
        if self._interactive:
            raise RuntimeError(
                "Interactive renderers require phase-aware refine_budget"
            )
        if passes < 0:
            raise ValueError("passes must be non-negative")
        if passes:
            while self._gcd_primitive_ray_raster_pending:
                self._refine_gcd_primitive_ray_raster(self.width * self.height)
            while self._explicit_column_pending:
                self._refine_explicit_column_region()
            while self._explicit_row_pending:
                self._refine_explicit_row_region()
            while self._guarded_explicit_pending:
                self._refine_guarded_explicit_region()
            while self._relation_union_pending:
                self._refine_relation_union_region()
        for _ in range(passes):
            if self.complete:
                break
            if self._region_probes:
                while self._region_probes:
                    self._refine_region_probe()
            elif self._pending_regions:
                current = list(self._pending_regions)
                self._pending_regions.clear()
                self._linear_polygon_batch_regions = current
                try:
                    for position, region in enumerate(current):
                        self._linear_polygon_batch_position = position
                        try:
                            self._refine_region(
                                region,
                                queue_index=0,
                                queue_length=len(current) - position,
                            )
                        except BaseException:
                            if self._linear_polygon_prepare_failed:
                                self._pending_regions.extendleft(
                                    reversed(current[position:])
                                )
                                self._linear_polygon_prepare_failed = False
                            raise
                finally:
                    self._linear_polygon_batch_regions = None
                self._complete_region_wave()
            else:
                self._drain_active_pixel_jobs(job_limit=len(self._active_pixels))
                self._passes += 1
        return self.snapshot()

    def request_refinement(self) -> None:
        if self._render_phase in {"preview", "preview_ready"}:
            blank = (
                self._render_phase == "preview_ready"
                and not self._pixel_counts[Ternary.PRESENT]
            )
            if (
                self._radial_levels is not None
                and not self._record_classification_boxes
                and (tiles := self._radial_levels.batches(
                    self.bounds, self.width, self.height, self._data
                )) is not None
            ):
                self._foreground_search = tiles
                self._foreground_limit = 32768
                self._foreground_sample = 64
            elif self._polar_remainder is not None and not self._record_classification_boxes:
                self._foreground_search = self._polar_remainder.batches(
                    self._x_edges, self._y_edges, self._data
                )
                self._foreground_limit = 32768
                self._foreground_sample = 64
            elif blank and len(self._preview_deferred) >= 64:
                if self._preview_union_points and _point_relations_resources(
                    self.formula.constraints, max_nodes=384
                ):
                    self._foreground_sample = 64
                    self._foreground_search = _inequality_probes(
                        self.formula, self.ops, self._preview_deferred, self._x_edges, self._y_edges
                    )
                elif self._preview_trig_chords:
                    relation = self.formula.constraints[0]
                    if _two_sided_trig(relation, self.ops):
                        self._foreground_search = _chord_probes(
                            relation, self.ops, self._x_edges, self._y_edges
                        )
            # Costly guarded previews can time out before a single leaf
            # is deferred. Their scan uses grid edges, not deferred tiles.
            if (
                blank
                and self._preview_cut_depth is not None
                and self._preview_classifications >= 64
                and self.width * self.height >= 4096
                # Leave ordinary progress alone once 1/16 of the grid is settled.
                and self._pixel_counts[Ternary.UNDECIDED] * 16 > self.width * self.height * 15
                and self._sector_chords is None
                and (equation := _guarded_chord_equation(self.formula)) is not None
            ):
                # Reserve the lead for stalled previews and charge at most
                # one quantum per 8x8 tile, even on small rasters.
                self._foreground_limit = min(512, self.width * self.height // 64)
                self._foreground_sample = 64
                self._foreground_search = _chord_probes(
                    equation, self.ops, self._x_edges, self._y_edges, guarded=self.formula
                )
            if (
                self._foreground_search is None
                and not self._record_classification_boxes
                and self._guarded_pixel_plan is None
                and len(self.formula.alternatives) == 1
                and len(self.formula.alternatives[0]) == 1
            ):
                relation = self.formula.constraints[0]
                factors = _strict_cosine_product(relation.left, relation.right, relation.operator)
                if factors is not None:
                    self._crossing_foreground = True
                    self._foreground_limit = 3300
                    self._foreground_sample = 64
                    self._cosine_sections = _CosineSections()
                    self._foreground_search = _crossing_witness_batches(
                        factors, self._x_edges, self._y_edges, self._data, self._cosine_sections
                    )
                elif (
                    self.undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
                    and (plan := _separable_inequality(
                        relation.left, relation.right, relation.operator, self.ops
                    )) is not None
                ):
                    self._separable_search = True
                    self._foreground_limit = 32768
                    self._foreground_sample = 64
                    self._foreground_search = _separable_batches(
                        plan, self._x_edges, self._y_edges, self.ops, self._data
                    )
            self._preview_pending.clear()
            self._preview_deferred = []
            self._render_phase = "refine"

    def _refine_preview(self, max_regions: int, seconds: float) -> Raster:
        started = monotonic()
        control_started = self.ops._cooperative_wait_seconds
        deadline = started + seconds
        regions = 0
        try:
            while (
                self._preview_pending
                and regions < max_regions
                and seconds > 0
                and monotonic() <= deadline
            ):
                self.ops.cooperate()
                region = self._preview_pending.popleft()
                # FIFO reaches depth d only after finishing every earlier
                # level. Until the first paint, all coarse parents there split.
                if (
                    self._preview_cut_depth is not None
                    and region.depth > self._preview_cut_depth
                    and self._pixel_counts[Ternary.UNDECIDED] == self.width * self.height
                ):
                    self._preview_cut_depth = region.depth
                try:
                    x, y = self._region_intervals(region)
                    state = Ternary.UNDECIDED
                    negative_base = self.formula.negative_constant_base_exponential()
                    if negative_base is not None:
                        # A tile-level existence witness cannot paint every pixel.
                        # The specialized family bypasses unsupported generic powers.
                        state = _classify_negative_constant_base_exponential_box(
                            negative_base, x, y, x, y, self.ops, False
                        )
                    elif (
                        (direct := (
                            self._radial_comparison or self._shared_comparison or self._radial_levels
                            or self._polar_remainder
                        )) is not None
                        and (uniform := direct.classify(x, y)) is not None
                    ):
                        # Tupper §4.4.1. No point proposal on a preview tile.
                        state = uniform
                        if state == Ternary.PRESENT:
                            wx, wy = self._region_witness_intervals(region)
                            if self.ops.is_empty(wx) or self.ops.is_empty(wy):
                                state = Ternary.UNDECIDED
                    elif self._sector_chords is not None:
                        state = self._sector_chords.classify(x, y)
                        if state is None:
                            state = Ternary.UNDECIDED
                    elif (
                        self._trig_phase_proof is not None
                        and (phase_state := self._trig_phase_proof.classify(x, y))
                        is not None
                    ):
                        # A coarse preview can publish only an exclusion.
                        state = phase_state
                    else:
                        relation = _proofs._formula_relation(
                            self.formula, x, y, self.ops, preview=True,
                            exclusions=self._alternative_exclusions,
                        )
                        if _bool_is_false(relation):
                            state = Ternary.ABSENT
                        elif _bool_is_true(relation):
                            wx, wy = self._region_witness_intervals(region)
                            if not self.ops.is_empty(wx) and not self.ops.is_empty(wy):
                                state = Ternary.PRESENT
                    if state == Ternary.UNDECIDED:
                        plan = self._guarded_pixel_plan or self._guarded_explicit_plan
                        if plan is not None:
                            state = _guarded_restriction_state(plan, x, y, self.ops)
                    self._record_classification(state)
                    self._preview_classifications += 1
                    regions += 1
                    if state != Ternary.UNDECIDED:
                        self._paint(region, state, clearance_source="preview")
                    elif (region.x1 - region.x0) * (region.y1 - region.y0) <= 64:
                        self._preview_deferred.append(region)
                    else:
                        self._preview_pending.extend(_split_region(region))
                        self._region_subdivisions += 1
                except BaseException:
                    self._preview_pending.appendleft(region)
                    raise
                active = (
                    monotonic()
                    - started
                    - (self.ops._cooperative_wait_seconds - control_started)
                )
                if (
                    self._preview_active_seconds + active >= 1
                    or self._preview_classifications >= 4096
                ):
                    break
        finally:
            self._preview_active_seconds += max(
                0.0,
                monotonic()
                - started
                - (self.ops._cooperative_wait_seconds - control_started),
            )
        if (
            not self._preview_pending
            or self._preview_active_seconds >= 1
            or self._preview_classifications >= 4096
        ):
            self._render_phase = "preview_ready"
        if self._pixel_counts[Ternary.UNDECIDED] == 0:
            self._pending_regions.clear()
            self._next_regions.clear()
            self._region_probes.clear()
            self._preview_pending.clear()
            self._preview_deferred.clear()
            self._render_phase = "preview_ready"
        self._passes += int(regions != 0)
        return self.snapshot()

    def _advance_polygon(self) -> None:
        work = self._pending_polygon
        assert work is not None
        if isinstance(work, _CheapRegionWork):
            self._advance_cheap_region(work)
            return
        tile = _linear_polygon_advance(work)
        if tile is None and not work.failed:
            return
        context = self._pending_polygon_context
        # Keep the owner held through validation, paint and remainder replacement.
        committed = tile is not None and self._try_linear_polygon_region(
            work.region, context, ready_tile=tile
        )
        if not committed:
            # Numeric or defensive decline publishes no private prefix.
            self._region_subdivisions += 1
            self._next_regions.extend(
                _split_region(work.region, dependency=self._formula_dependency)
            )
        self._pending_polygon = None
        self._pending_polygon_context = None
        if self._interactive:
            self._finish_interactive_wave()
        elif not self._pending_regions:
            self._complete_region_wave()

    def _advance_cheap_region(self, work: _CheapRegionWork) -> None:
        # Hold the original owner through both cheap attempts and rich setup.
        # A miss never subdivides away a coarse polygon certificate opportunity.
        if work.stage == _CheapRegionStage.COMMIT:
            self._commit_cheap_region(work)
            return
        if work.stage in (_CheapRegionStage.PREFLIGHT, _CheapRegionStage.RICH_REGION):
            start = perf_counter()
            failed = False
            try:
                x, y = self._region_intervals(work.region)
                marker = self._classification_record_marker()
                preflight = work.stage == _CheapRegionStage.PREFLIGHT
                state = self._classify_box(
                    x,
                    y,
                    allow_existence_proof=False,
                    allow_mod_phase_section_absence=False,
                    whole_cover_preview=preflight,
                    profile_source="early_region_preflight" if preflight else "region",
                    defer_shared_floor_cases=not work.region.is_pixel,
                    trace_context=self._pending_polygon_context,
                )
            except BaseException:
                failed = True
                raise
            finally:
                elapsed = perf_counter() - start
                self._region_wave_elapsed_seconds += elapsed
                if not failed:
                    self._record_phase_elapsed("region_refine", elapsed)
            if state == Ternary.UNDECIDED:
                work.stage = (
                    _CheapRegionStage.EARLY_PIXELS
                    if preflight
                    else _CheapRegionStage.POLYGON
                )
            else:
                work.pixels = [
                    (work.region, state, self._classification_record_since(marker))
                ]
                work.stage = _CheapRegionStage.COMMIT
                self._commit_cheap_region(work)
            return
        if work.fallback_pending:
            if not self._cheap_region_locally_available(work.region):
                raise RuntimeError("Cheap region lost exclusive ownership")
            polygon = None
            if self._tile_owner_available(work.region, work):
                polygon = _linear_polygon_start(
                    self.formula,
                    self.bounds,
                    self.width,
                    self.height,
                    work.region,
                    self._x_edges,
                    self._y_edges,
                    self.ops,
                )
            if polygon is not None:
                self._pending_polygon = polygon
                return
            children = _split_region(work.region, dependency=self._formula_dependency)
            self._next_regions.extend(children)
            self._region_subdivisions += 1
            self._pending_polygon = None
            self._pending_polygon_context = None
            self._finish_interactive_wave()
            return

        region = work.region
        width = region.x1 - region.x0
        position = len(work.pixels)
        if position >= width * (region.y1 - region.y0):
            # A final append may have completed before an interruption reached
            # the stage assignment. Retry publication before another pixel.
            work.stage = _CheapRegionStage.COMMIT
            self._commit_cheap_region(work)
            return
        row, col = region.y0 + position // width, region.x0 + position % width
        pixel = _Region(col, col + 1, row, row + 1, region.depth + 1)
        context = self._pending_polygon_context
        if context is not None:
            context = replace(
                context,
                screen_x0=col,
                screen_x1=col + 1,
                screen_y0=self.height - row - 1,
                screen_y1=self.height - row,
                depth=pixel.depth,
            )
        marker = self._classification_record_marker()
        plan = self._guarded_pixel_plan
        if plan is not None and work.stage == _CheapRegionStage.EARLY_PIXELS:
            index = col if plan.input_axis == "x" else row
            state = self._classify_cheap_pixel(
                pixel, context, source="guarded_tile_pixel", guarded_strip_index=index
            )
        else:
            state = self._classify_cheap_pixel(pixel, context, source="cheap_region_pixel")
        if state == Ternary.UNDECIDED:
            work.stage = (
                _CheapRegionStage.RICH_REGION
                if work.stage == _CheapRegionStage.EARLY_PIXELS
                else _CheapRegionStage.POLYGON
            )
            return
        work.pixels.append((pixel, state, self._classification_record_since(marker)))
        if len(work.pixels) < width * (region.y1 - region.y0):
            return
        work.stage = _CheapRegionStage.COMMIT
        self._commit_cheap_region(work)

    def _commit_cheap_region(self, work: _CheapRegionWork) -> None:
        # Prepare every allocation/record before bounded publication. A failed
        # preparation retains the completed prefix and retries commit, not pixel 17.
        if (
            self._pending_polygon is not work
            or not self._cheap_region_locally_available(work.region)
        ):
            raise RuntimeError("Cheap region lost exclusive ownership")
        region = work.region
        width = region.x1 - region.x0
        area = width * (region.y1 - region.y0)
        whole_cover = len(work.pixels) == 1 and work.pixels[0][0] is region
        if (
            not 1 <= area <= 64
            or any(
                state not in (Ternary.ABSENT, Ternary.PRESENT)
                for _, state, _ in work.pixels
            )
            or (
                not whole_cover
                and (
                    len(work.pixels) != area
                    or any(
                        pixel
                        != _Region(
                            region.x0 + position % width,
                            region.x0 + position % width + 1,
                            region.y0 + position // width,
                            region.y0 + position // width + 1,
                            region.depth + 1,
                        )
                        for position, (pixel, _, _) in enumerate(work.pixels)
                    )
                )
            )
        ):
            raise RuntimeError("Cheap region has no complete decision cover")
        updates: list[tuple[int, Ternary]] = []
        records: list[tuple[int, RecordedBox]] = []
        counters: dict[tuple[str, int | None], _ClearanceCounter] = {}
        counts = self._pixel_counts.copy()
        for owner, state, record_index in work.pixels:
            area = (owner.x1 - owner.x0) * (owner.y1 - owner.y0)
            updates.extend(
                (row * self.width + col, state)
                for row in range(owner.y0, owner.y1)
                for col in range(owner.x0, owner.x1)
            )
            counts[Ternary.UNDECIDED] -= area
            counts[state] += area
            if state == Ternary.ABSENT:
                key = ("region", owner.depth)
                counter = counters.get(key)
                if counter is None:
                    counter = replace(
                        self._clearance_counters.get(key, _ClearanceCounter())
                    )
                    counters[key] = counter
                counter.boxes += 1
                counter.pixels += area
                if record_index is not None:
                    record = self._classification_box_records[record_index]
                    records.append(
                        (
                            record_index,
                            replace(
                                record, cleared_pixels=record.cleared_pixels + area
                            ),
                        )
                    )
        clearance_counters = self._clearance_counters | counters
        # No numerical, profiling, cooperative or record-construction calls below.
        for index, state in updates:
            self._data[index] = state
        self._pixel_counts = counts
        self._clearance_counters = clearance_counters
        for index, record in records:
            self._classification_box_records[index] = record
        self._region_wave_resolved_pixels += len(updates)
        self._pending_polygon = None
        self._pending_polygon_context = None
        self._finish_interactive_wave()

    def _cheap_region_locally_available(self, region: _Region) -> bool:
        # Pending/next regions remain disjoint by the partition producer invariant.
        # Generic xy jobs own one pixel and are indexed even while queued. Early
        # admission excludes axis strips and inflight jobs before owner transfer.
        return all(
            self._data[index] == Ternary.UNDECIDED
            and index not in self._pixel_jobs
            and index != self._inflight_pixel_job
            for row in range(region.y0, region.y1)
            for col in range(region.x0, region.x1)
            for index in (row * self.width + col,)
        )

    def _early_scan_area(self, region: _Region) -> bool:
        area = (region.x1 - region.x0) * (region.y1 - region.y0)
        return 1 < area <= 16 if self._guarded_pixel_plan is not None else area == 16

    def _early_cheap_region_candidate(self, region: _Region) -> bool:
        # Shared bounded, read-only eligibility for the queue peek and transfer.
        return (
            self._interactive
            and self._early_scan_area(region)
            and self._formula_dependency == "xy"
            and not self._pixel_job_regions
            and self._inflight_pixel_job is None
            and self._explicit_expression is None
            and self._explicit_row_expression is None
            and self._guarded_explicit_plan is None
            and self._relation_union_plan is None
            and not self._gcd_primitive_ray_raster_pending
            and self.formula.dense_rational_state is None
            and self.formula.negative_constant_base_exponential() is None
            and not self.formula.is_x_power_x_relation()
            and (
                self._guarded_pixel_plan is not None
                or self.formula.supports_early_subpixel_sample_solution()
            )
            and self._cheap_region_locally_available(region)
        )

    def _try_early_cheap_region(
        self, region: _Region, context: _ClassificationTraceContext | None
    ) -> bool:
        # Tupper 4.4.1/4.4.3: transfer the exact original partition owner only
        # after setup succeeds; never crop a prefix or replace a busy owner.
        if self._inflight_region is not region or self._pending_polygon is not None:
            return False
        try:
            if not self._early_cheap_region_candidate(region):
                return False
            work = _CheapRegionWork(region, [], _CheapRegionStage.PREFLIGHT)
        except BaseException:
            self._linear_polygon_prepare_failed = True
            raise
        self._pending_polygon = work
        self._pending_polygon_context = context
        self._inflight_region = None
        return True

    def _defer_region_for_early_scan(self) -> bool:
        work = self._pending_polygon
        if (
            not isinstance(work, _CheapRegionWork)
            or not self._early_scan_area(work.region)
            or work.stage
            not in (
                _CheapRegionStage.PREFLIGHT,
                _CheapRegionStage.EARLY_PIXELS,
                _CheapRegionStage.COMMIT,
            )
            or not self._pending_regions
            or self._region_probes
            or self._explicit_column_pending
            or self._explicit_row_pending
            or self._guarded_explicit_pending
            or self._relation_union_pending
            or self._gcd_primitive_ray_raster_pending
        ):
            return False
        # At most seventeen successful held advances (preflight + sixteen
        # pixels); the first miss restores region service before rich/polygon
        # fallback. A completed COMMIT, including a legacy retry, needs only one.
        # Peek the existing selection without rotating/popping or charging a
        # no-op. Active pixel jobs remain eligible throughout this backpressure.
        length = len(self._pending_regions)
        stride = (
            self._interactive_region_stride
            if self._interactive_generic_wave
            else max(1, min(256, length * 5 // 8))
        )
        return self._early_cheap_region_candidate(
            self._pending_regions[(stride - 1) % length]
        )

    def _interactive_region_quantum(self) -> bool:
        """Visit one original region owner; known-owner cleanup is not proof work."""
        before = self._interactive_work_volume()
        if self._explicit_column_pending:
            self._refine_explicit_column_region()
        elif self._explicit_row_pending:
            self._refine_explicit_row_region()
        elif self._guarded_explicit_pending:
            self._refine_guarded_explicit_region()
        elif self._relation_union_pending:
            self._refine_relation_union_region()
        elif self._gcd_primitive_ray_raster_pending:
            return self._refine_gcd_primitive_ray_raster(1) > 0
        elif self._region_probes:
            self._refine_region_probe()
        elif self._pending_regions:
            length = len(self._pending_regions)
            if not self._interactive_generic_wave:
                # A batch-of-one spread stride equals the queue length and
                # repeatedly removes its tail. Keep a broad step for this wave
                # instead; the deque position survives yields and pauses.
                # Bound queue movement, not proof work or the number of owners.
                self._interactive_region_stride = max(1, min(256, length * 5 // 8))
                self._interactive_generic_wave = True
            offset = (self._interactive_region_stride - 1) % length
            self._pending_regions.rotate(-offset)
            region = self._pending_regions.popleft()
            self._inflight_region = region
            try:
                self._refine_region(
                    region,
                    queue_index=offset,
                    queue_length=length,
                )
            except BaseException:
                if self._linear_polygon_prepare_failed:
                    self._pending_regions.appendleft(region)
                    self._pending_regions.rotate(offset)
                    self._linear_polygon_prepare_failed = False
                raise
            finally:
                self._inflight_region = None
        else:
            return False
        return self._interactive_work_volume() != before

    def _interactive_work_volume(self) -> tuple[int, ...]:
        return (
            self._direct_absent_classifications,
            self._direct_present_classifications,
            self._undecided_classifications,
            self._semantic_chart_proofs,
            self._fallback_chart_proofs,
            self._region_subdivisions,
            self._pixel_box_subdivisions,
            self._pixel_counts[Ternary.UNDECIDED],
            int(self._pending_polygon is not None),
        )

    def _finish_interactive_wave(self) -> None:
        if (
            self._interactive_generic_wave
            and not self._pending_regions
            and self._pending_polygon is None
            and self._inflight_region is None
        ):
            self._complete_region_wave()

    def _advance_foreground_search(self) -> bool:
        search = self._foreground_search
        assert search is not None
        try:
            pixel = next(search)
        except StopIteration:
            self._foreground_search = None
            return False
        self._crossing_regular = 0
        self._foreground_steps += 1
        self._foreground_since_regular += 1
        state = Ternary.UNDECIDED
        is_sparse = isinstance(pixel, _SparseTileBatch)
        is_batch = isinstance(pixel, (list, _SparseTileBatch))
        if isinstance(pixel, _SparseTileBatch):
            certificates = pixel.pixels
        else:
            pixels = pixel if isinstance(pixel, list) else (() if pixel is None else (pixel,))
            certificates = tuple((x, y, Ternary.PRESENT) for x, y in pixels)
        for x, y, certificate in certificates:
            index = y * self.width + x
            # A private scan may be between preflight and atomic commit.
            # Leave it and any queued pixel job exclusive, even on a hit.
            held = self._pending_polygon.region if self._pending_polygon else None
            if (
                (self._data[index] == Ternary.UNDECIDED if is_batch
                 else self._data[index] != Ternary.PRESENT)
                and index not in self._pixel_jobs
                and index != self._inflight_pixel_job
                and not self._pixel_job_regions
                and not (held and held.x0 <= x < held.x1 and held.y0 <= y < held.y1)
            ):
                self._paint(_Region(x, x + 1, y, y + 1), certificate)
                if certificate == Ternary.PRESENT:
                    self._foreground_witnesses += 1
                if is_sparse:
                    self._separable_hits += 1
                if state != Ternary.PRESENT:
                    state = certificate
        self._record_classification(state)
        # No gain on the startup sample: give the established renderer all
        # subsequent work. Never depend on a timing threshold for this choice.
        if self._foreground_steps >= self._foreground_limit or (
            self._foreground_steps >= self._foreground_sample
            and not (self._separable_hits if is_sparse else self._foreground_witnesses)
        ):
            self._foreground_search = None
        return True

    def _refine_interactive_budget(
        self,
        *,
        max_regions: int,
        max_boxes: int,
        max_work_quanta: int | None,
        time_budget_seconds: float,
    ) -> Raster:
        deadline = monotonic() + time_budget_seconds
        profile_start = perf_counter()
        limit = max_regions + max_boxes if max_work_quanta is None else max_work_quanta
        completed = regions = boxes = cleanup = 0
        while completed < limit and time_budget_seconds > 0 and monotonic() <= deadline:
            self.ops.cooperate()
            self._finish_interactive_wave()
            eligible = (
                regions < max_regions and self._pending_polygon is not None,
                regions < max_regions
                and bool(
                    self._pending_regions
                    or self._explicit_column_pending
                    or self._explicit_row_pending
                    or self._guarded_explicit_pending
                    or self._relation_union_pending
                    or self._gcd_primitive_ray_raster_pending
                    or self._region_probes
                )
                and not self._defer_region_for_early_scan(),
                boxes < max_boxes and bool(self._active_pixels)
                and not (
                    self._trig_phase_proof is not None
                    and regions < max_regions
                    and self._pending_regions
                ),
            )
            choice = next(
                (
                    i
                    for offset in range(3)
                    if eligible[i := (self._interactive_cursor + offset) % 3]
                ),
                None,
            )
            # Give the startup probe a short lead, then reserve regular
            # service for region and pixel owners regardless of probe yield.
            if (
                self._foreground_search is not None
                and regions < max_regions
                and (
                    (
                        self._crossing_regular >= 6
                        if self._crossing_foreground or self._separable_search
                        else self._foreground_steps < 2048 or self._foreground_since_regular < 15
                    )
                    or choice is None
                )
                and not self.complete
            ):
                if self._advance_foreground_search():
                    completed += 1
                    regions += 1
                continue
            if choice is None:
                break
            self._foreground_since_regular = 0
            reflection = self._gcd_ray_reflection
            if (
                choice == 1 and reflection is not None
                and reflection.reflect_x and reflection.reflect_y and not self._active_pixels
            ):
                # Charge each representative. Reuse one proof setup across
                # a small contiguous batch when no fallback job is waiting.
                count = self._refine_gcd_primitive_ray_raster(
                    min(16, max_regions - regions, limit - completed)
                )
                regions += count
                completed += count
                self._interactive_cursor = 2
                continue
            if choice == 0:
                self._advance_polygon()
                actual = True
                regions += 1
            elif choice == 1:
                actual = self._interactive_region_quantum()
                if actual:
                    regions += 1
            else:
                processed = self._drain_active_pixel_jobs(
                    max_boxes=1, job_limit=1, deadline=deadline
                )
                actual = processed > 0
                boxes += processed
            self._finish_interactive_wave()
            if actual:
                if (
                    (self._crossing_foreground or self._separable_search)
                    and self._foreground_search is not None
                ):
                    self._crossing_regular += 1
                completed += 1
                self._interactive_cursor = (choice + 1) % 3
            else:
                cleanup += 1
                if cleanup >= 4096:
                    break  # Preserve remaining ownership for another soft-budget call.
        if boxes:
            self._passes += 1
        self._record_phase_elapsed("refine_budget", perf_counter() - profile_start)
        return self.snapshot()

    def refine_budget(
        self,
        *,
        max_regions: int = 256,
        max_boxes: int = 4096,
        time_budget_seconds: float = 0.05,
        max_work_quanta: int | None = None,
    ) -> Raster:
        if (
            max_regions < 0
            or max_boxes < 0
            or (max_work_quanta is not None and max_work_quanta < 0)
        ):
            raise ValueError("max_regions and max_boxes must be non-negative")
        if time_budget_seconds < 0:
            raise ValueError("time_budget_seconds must be non-negative")

        if self._render_phase == "preview":
            if self._gcd_primitive_ray_raster_pending and max_work_quanta == 0:
                return self.snapshot()
            # A centered ray sweep is its own progressive preview. The
            # generic pyramid otherwise prepaints scattered empty blocks.
            if (
                self._gcd_primitive_ray_raster_pending and not self._preview_classifications
                and max_regions > 0
                and time_budget_seconds > 0
                and self.bounds[0] == -self.bounds[1] and self.bounds[2] == -self.bounds[3]
                and self.undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
            ):
                self.ops.cooperate()
                self._gcd_ray_plan = _gcd_primitive_ray_plan(self.formula, self.bounds)
                if self._gcd_ray_plan is not None:
                    self.request_refinement()
            if self._render_phase == "preview":
                return self._refine_preview(max_regions, time_budget_seconds)
        if self._render_phase == "preview_ready":
            if (
                time_budget_seconds == 0
                or max_regions + max_boxes == 0
                or max_work_quanta == 0
            ):
                return self.snapshot()
            # The initial image is progress within the same continuous render.
            # Honor queued control before enabling the retained richer owners.
            self.ops.cooperate()
            self.request_refinement()
        if self._interactive:
            return self._refine_interactive_budget(
                max_regions=max_regions,
                max_boxes=max_boxes,
                max_work_quanta=max_work_quanta,
                time_budget_seconds=time_budget_seconds,
            )
        if self._pending_polygon is not None:
            if max_regions > 0 and time_budget_seconds > 0:
                self.ops.cooperate()
                self._advance_polygon()
            return self.snapshot()
        self.ops.cooperate()
        deadline = monotonic() + time_budget_seconds
        profile_start = perf_counter()
        regions = 0
        boxes = 0

        while (
            regions < max_regions
            and time_budget_seconds > 0
            and monotonic() <= deadline
        ):
            self.ops.cooperate()
            if self._explicit_column_pending:
                self._refine_explicit_column_region()
                regions += 1
                continue
            if self._explicit_row_pending:
                self._refine_explicit_row_region()
                regions += 1
                continue
            if self._guarded_explicit_pending:
                self._refine_guarded_explicit_region()
                regions += 1
                continue
            if self._relation_union_pending:
                self._refine_relation_union_region()
                regions += 1
                continue
            if self._gcd_primitive_ray_raster_pending:
                # A tile performs one certificate test per pixel, including
                # inconclusive tests. Charge the region budget before proceeding
                # to ordinary region work. Check time again between small tiles.
                regions += self._refine_gcd_primitive_ray_raster(
                    min(max_regions - regions, _GCD_RASTER_PIXEL_QUANTUM),
                )
                continue
            if self._region_probes:
                self._refine_region_probe()
                regions += 1
                continue
            if not self._pending_regions:
                if self._next_regions:
                    self._pending_regions, self._next_regions = (
                        self._next_regions,
                        deque(),
                    )
                else:
                    break

            remaining = max_regions - regions
            batch_size = min(remaining, len(self._pending_regions))
            stride = _spread_stride(len(self._pending_regions), batch_size)

            for _ in range(batch_size):
                if (
                    regions >= max_regions
                    or monotonic() > deadline
                    or not self._pending_regions
                ):
                    break
                queue_length = len(self._pending_regions)
                queue_index = 0
                if stride > 1:
                    queue_index = min(stride - 1, queue_length - 1)
                    self._pending_regions.rotate(-(stride - 1))
                region = self._pending_regions.popleft()
                self._inflight_region = region
                try:
                    self._refine_region(
                        region,
                        queue_index=queue_index,
                        queue_length=queue_length,
                    )
                except BaseException:
                    if self._linear_polygon_prepare_failed:
                        self._pending_regions.appendleft(region)
                        if stride > 1:
                            self._pending_regions.rotate(stride - 1)
                        self._linear_polygon_prepare_failed = False
                    raise
                finally:
                    self._inflight_region = None
                regions += 1
                if self._pending_polygon is not None:
                    break

            if self._pending_polygon is not None:
                break
            if not self._pending_regions:
                self._complete_region_wave()

        # Pixel jobs are resumable between boxes. Keep the wall-clock deadline
        # after broad-region work ends so an expensive final queue publishes
        # progress instead of draining the entire box budget in one call.
        # Repeated budget calls prevent starvation; max_boxes remains a
        # secondary deterministic cap.
        boxes += self._drain_active_pixel_jobs(
            max_boxes=max_boxes - boxes,
            deadline=deadline,
        )

        if boxes:
            self._passes += 1
        self._record_phase_elapsed("refine_budget", perf_counter() - profile_start)
        return self.snapshot()

    def _refine_explicit_column_region(self) -> None:
        if self._adaptive_column_pending:
            self._refine_adaptive_column_region()
            return
        # Peel one certificate from the current column. Outer exclusion and
        # attained continuity gaps can publish row runs; slice/unknown outcomes
        # remain pixel-local. Locate run ends without evaluating each row.
        region = self._pending_regions[0]
        queue_length = len(self._pending_regions)
        tile = _Region(region.x0, region.x0 + 1, region.y0, region.y0 + 1)
        x, y = self._region_intervals(tile)
        witness_x, witness_y = self._region_witness_intervals(tile)
        start = perf_counter()
        probe = (
            self.ops.begin_classification_probe()
            if self._should_record_classification_box()
            else None
        )
        continuous_run = False
        defer = False
        try:
            if self._explicit_column is None:
                assert self._explicit_expression is not None
                self._explicit_column = _explicit_column_enclosures(
                    self._explicit_expression,
                    x,
                    witness_x,
                    self.ops,
                )
            state = _explicit_column_state(
                self._explicit_column, y, witness_y, self.ops
            )
            if state == Ternary.ABSENT:
                next_value = min(
                    (
                        value.lo
                        for value in self._explicit_column.ranges
                        if value.lo > y.hi
                    ),
                    default=math.inf,
                )
                end = (
                    bisect_left(
                        self._y_edges,
                        next_value,
                        lo=tile.y1,
                        hi=region.y1 + 1,
                        key=lambda edge: edge[1],
                    )
                    - 1
                )
                tile = _Region(tile.x0, tile.x1, tile.y0, end)
                x, y = self._region_intervals(tile)
                witness_x, witness_y = self._region_witness_intervals(tile)
            elif state == Ternary.PRESENT and self._explicit_rows_have_witnesses:
                gap = self._explicit_column.continuous_gap
                if (
                    gap is not None
                    and witness_y.lo <= gap.hi
                    and gap.lo <= witness_y.hi
                ):
                    end = bisect_right(
                        self._y_edges,
                        gap.hi,
                        lo=tile.y1,
                        hi=region.y1,
                        key=lambda edge: edge[1],
                    )
                    tile = _Region(tile.x0, tile.x1, tile.y0, end)
                    x, y = self._region_intervals(tile)
                    # Replay records the required attained band: its ends lie
                    # inside the first/last rows, and every intermediate inner
                    # row intersects it. Replay can check this band without
                    # assuming the original raster dimensions.
                    witness_y = self.ops.make(
                        max(gap.lo, witness_y.lo), min(gap.hi, self._y_edges[end][0])
                    )
                    continuous_run = True
        finally:
            if probe is not None:
                self.ops.end_classification_probe(probe)
            duration = perf_counter() - start
            self._record_phase_elapsed("explicit_column", duration)

        if (
            state == Ternary.UNDECIDED
            and self._adaptive_column_eligible
            and not self.ops.is_empty(witness_x)
        ):
            if self._adaptive_column is None:
                self._adaptive_column = _AdaptiveColumnSearch([(witness_x, 0)])
            if self._adaptive_column.frontier or self._adaptive_column.pieces:
                self._adaptive_column.scan_cached = True
                self._adaptive_column_pending = True
                defer = True

        # Commit only after successful evaluation; a failed proof keeps its
        # queue owner and can be retried without skipping or double charging.
        if not defer:
            self._pending_regions.popleft()
            if region.x1 > tile.x1:
                self._pending_regions.appendleft(
                    _Region(tile.x1, region.x1, region.y0, region.y1)
                )
            if region.y1 > tile.y1:
                self._pending_regions.appendleft(
                    _Region(tile.x0, tile.x1, tile.y1, region.y1)
                )
            else:
                self._explicit_column = None
        self._record_classification(state)
        cleared = 0
        if state == Ternary.UNDECIDED and not defer:
            self._activate_pixel_job(tile.x0, tile.y0)
        elif state != Ternary.UNDECIDED:
            cleared = self._paint(tile, state, clearance_source="explicit_column")
        marker = self._classification_record_marker()
        self._record_classification_box(
            "explicit_column",
            x,
            y,
            allow_existence_proof=True,
            witness_x=witness_x,
            witness_y=witness_y,
            state=state,
            allow_mod_phase_section_absence=False,
            start_seconds=start - self._classification_trace_origin,
            duration_seconds=duration,
            trace_context=_ClassificationTraceContext(
                tile.x0,
                tile.x1,
                self.height - tile.y1,
                self.height - tile.y0,
                0,
                self._region_wave,
                self._region_wave_position,
                0,
                queue_length,
            ),
            proof_path=(
                "explicit_column_continuous_present"
                if continuous_run
                else f"explicit_column_{state.name.lower()}"
            ),
            probe=probe,
            fallback_chart_subdivisions=0,
        )
        self._record_classification_clearance(
            self._classification_record_since(marker), cleared
        )
        if defer:
            return
        if region.y1 == tile.y1:
            self._adaptive_column = None
        self._region_wave_position += 1
        if not self._pending_regions:
            self._explicit_column_pending = False
            self._passes += 1

    def _refine_adaptive_column_region(self) -> None:
        region = self._pending_regions[0]
        tile = _Region(region.x0, region.x0 + 1, region.y0, region.y0 + 1)
        x, y = self._region_intervals(tile)
        witness_x, witness_y = self._region_witness_intervals(tile)
        assert (
            self._adaptive_column is not None and self._explicit_expression is not None
        )
        queue_length = len(self._pending_regions)
        start = perf_counter()
        probe = (
            self.ops.begin_classification_probe()
            if self._should_record_classification_box()
            else None
        )
        try:
            draft = _AdaptiveColumnSearch(
                list(self._adaptive_column.frontier),
                list(self._adaptive_column.pieces),
                self._adaptive_column.scan_cached,
            )
            piece, state, exhausted = _adaptive_column_step(
                draft, self._explicit_expression, y, witness_y, self.ops
            )
            continuous_run = False
            if piece is not None:
                witness_x = piece.domain
            if state == Ternary.PRESENT and piece is not None:
                gap = piece.column.continuous_gap
                if (
                    self._explicit_rows_have_witnesses
                    and gap is not None
                    and witness_y.lo <= gap.hi
                    and gap.lo <= witness_y.hi
                ):
                    end = bisect_right(
                        self._y_edges,
                        gap.hi,
                        lo=tile.y1,
                        hi=region.y1,
                        key=lambda edge: edge[1],
                    )
                    tile = _Region(tile.x0, tile.x1, tile.y0, end)
                    x, y = self._region_intervals(tile)
                    witness_y = self.ops.make(
                        max(gap.lo, witness_y.lo), min(gap.hi, self._y_edges[end][0])
                    )
                    continuous_run = True
        finally:
            if probe is not None:
                self.ops.end_classification_probe(probe)
        self._adaptive_column = draft
        duration = perf_counter() - start
        self._record_phase_elapsed("adaptive_column", duration)
        if state == Ternary.PRESENT or exhausted:
            self._pending_regions.popleft()
            if region.x1 > tile.x1:
                self._pending_regions.appendleft(
                    _Region(tile.x1, region.x1, region.y0, region.y1)
                )
            if region.y1 > tile.y1:
                self._pending_regions.appendleft(
                    _Region(tile.x0, tile.x1, tile.y1, region.y1)
                )
            else:
                self._explicit_column = None
                self._adaptive_column = None
            self._adaptive_column_pending = False
        self._record_classification(state)
        cleared = 0
        if state == Ternary.PRESENT:
            cleared = self._paint(tile, state, clearance_source="explicit_column")
        elif exhausted:
            self._activate_pixel_job(tile.x0, tile.y0)
        marker = self._classification_record_marker()
        self._record_classification_box(
            "adaptive_column",
            x,
            y,
            allow_existence_proof=True,
            witness_x=witness_x,
            witness_y=witness_y,
            state=state,
            allow_mod_phase_section_absence=False,
            start_seconds=start - self._classification_trace_origin,
            duration_seconds=duration,
            trace_context=_ClassificationTraceContext(
                tile.x0,
                tile.x1,
                self.height - tile.y1,
                self.height - tile.y0,
                0,
                self._region_wave,
                self._region_wave_position,
                0,
                queue_length,
            ),
            proof_path="adaptive_column_continuous_present"
            if continuous_run
            else (
                f"adaptive_column_{state.name.lower()}"
                if piece is not None
                else "adaptive_column_no_node"
            ),
            probe=probe,
            fallback_chart_subdivisions=0,
        )
        self._record_classification_clearance(
            self._classification_record_since(marker), cleared
        )
        if state == Ternary.PRESENT or exhausted:
            self._region_wave_position += 1
        if not self._pending_regions:
            self._explicit_column_pending = False
            self._passes += 1

    def _refine_explicit_row_region(self) -> None:
        # One certificate from the current input-y row. Output-x absence and
        # attained gaps may publish runs; slices/unknowns remain pixel-local.
        region = self._pending_regions[0]
        queue_length = len(self._pending_regions)
        tile = _Region(region.x0, region.x0 + 1, region.y0, region.y0 + 1)
        x, y = self._region_intervals(tile)
        witness_x, witness_y = self._region_witness_intervals(tile)
        start = perf_counter()
        probe = (
            self.ops.begin_classification_probe()
            if self._should_record_classification_box()
            else None
        )
        continuous_run = False
        try:
            if self._explicit_row is None:
                assert self._explicit_row_expression is not None
                self._explicit_row = _explicit_row_enclosures(
                    self._explicit_row_expression, y, witness_y, self.ops
                )
            state = _explicit_row_state(self._explicit_row, x, witness_x, self.ops)
            if state == Ternary.ABSENT:
                next_value = min(
                    (
                        value.lo
                        for value in self._explicit_row.ranges
                        if value.lo > x.hi
                    ),
                    default=math.inf,
                )
                end = (
                    bisect_left(
                        self._x_edges,
                        next_value,
                        lo=tile.x1,
                        hi=region.x1 + 1,
                        key=lambda edge: edge[1],
                    )
                    - 1
                )
                tile = _Region(tile.x0, end, tile.y0, tile.y1)
                x, y = self._region_intervals(tile)
                witness_x, witness_y = self._region_witness_intervals(tile)
            elif state == Ternary.PRESENT and self._explicit_columns_have_witnesses:
                gap = self._explicit_row.continuous_gap
                if (
                    gap is not None
                    and witness_x.lo <= gap.hi
                    and gap.lo <= witness_x.hi
                ):
                    end = bisect_right(
                        self._x_edges,
                        gap.hi,
                        lo=tile.x1,
                        hi=region.x1,
                        key=lambda edge: edge[1],
                    )
                    tile = _Region(tile.x0, end, tile.y0, tile.y1)
                    x, y = self._region_intervals(tile)
                    # Required attained x-band is contained in the first/last
                    # output columns; every intermediate inner column meets it.
                    witness_x = self.ops.make(
                        max(gap.lo, witness_x.lo), min(gap.hi, self._x_edges[end][0])
                    )
                    continuous_run = True
        finally:
            if probe is not None:
                self.ops.end_classification_probe(probe)
            duration = perf_counter() - start
            self._record_phase_elapsed("explicit_row", duration)
        # Faults above preserve the original queue owner/counter for retry.
        self._pending_regions.popleft()
        if region.y1 > tile.y1:
            self._pending_regions.appendleft(
                _Region(region.x0, region.x1, tile.y1, region.y1)
            )
        if region.x1 > tile.x1:
            self._pending_regions.appendleft(
                _Region(tile.x1, region.x1, tile.y0, tile.y1)
            )
        else:
            self._explicit_row = None
        self._record_classification(state)
        cleared = 0
        if state == Ternary.UNDECIDED:
            self._activate_pixel_job(tile.x0, tile.y0)
        else:
            cleared = self._paint(tile, state, clearance_source="explicit_row")
        marker = self._classification_record_marker()
        self._record_classification_box(
            "explicit_row",
            x,
            y,
            allow_existence_proof=True,
            witness_x=witness_x,
            witness_y=witness_y,
            state=state,
            allow_mod_phase_section_absence=False,
            start_seconds=start - self._classification_trace_origin,
            duration_seconds=duration,
            trace_context=_ClassificationTraceContext(
                tile.x0,
                tile.x1,
                self.height - tile.y1,
                self.height - tile.y0,
                0,
                self._region_wave,
                self._region_wave_position,
                0,
                queue_length,
            ),
            proof_path="explicit_row_continuous_present"
            if continuous_run
            else f"explicit_row_{state.name.lower()}",
            probe=probe,
            fallback_chart_subdivisions=0,
        )
        self._record_classification_clearance(
            self._classification_record_since(marker), cleared
        )
        self._region_wave_position += 1
        if not self._pending_regions:
            self._explicit_row_pending = False
            self._passes += 1

    def _consume_explicit_prefix(
        self, region: _Region, tile: _Region, *, column_first: bool
    ) -> None:
        # A guarded anchor belongs to one input strip. A skipped tail ends
        # its lifetime just as surely as a classified final pixel.
        if self._guarded_explicit is not None:
            strip_complete = (
                region.y1 == tile.y1 if column_first else region.x1 == tile.x1
            )
            if strip_complete:
                self._guarded_explicit = None
        # Queue the rest of the current input strip before subsequent strips.
        self._pending_regions.popleft()
        if column_first:
            if region.x1 > tile.x1:
                self._pending_regions.appendleft(
                    _Region(tile.x1, region.x1, region.y0, region.y1)
                )
            if region.y1 > tile.y1:
                self._pending_regions.appendleft(
                    _Region(tile.x0, tile.x1, tile.y1, region.y1)
                )
        else:
            if region.y1 > tile.y1:
                self._pending_regions.appendleft(
                    _Region(region.x0, region.x1, tile.y1, region.y1)
                )
            if region.x1 > tile.x1:
                self._pending_regions.appendleft(
                    _Region(tile.x1, region.x1, tile.y0, tile.y1)
                )

    def _skip_settled_explicit_prefix(
        self, region: _Region, *, column_first: bool
    ) -> bool:
        # P §§7–9: only unresolved cells need refinement. Retire a bounded
        # run of preview proofs within this strip without charging a proof.
        if not self._interactive:
            return False
        start = region.y0 * self.width + region.x0
        if self._data[start] == Ternary.UNDECIDED:
            return False
        stride = self.width if column_first else 1
        length = region.y1 - region.y0 if column_first else region.x1 - region.x0
        prefix = self._data[start : start + min(length, 256) * stride : stride]
        unknown = prefix.find(Ternary.UNDECIDED)
        count = len(prefix) if unknown < 0 else unknown
        x, y = region.x0, region.y0
        known = _Region(
            x, x + (1 if column_first else count),
            y, y + (count if column_first else 1),
        )
        self._consume_explicit_prefix(region, known, column_first=column_first)
        return True

    def _refine_relation_union_region(self) -> None:
        plan = self._relation_union_plan
        assert plan is not None
        region = self._pending_regions[0]
        if plan.input_axis is None or not self._skip_settled_explicit_prefix(
            region, column_first=plan.input_axis == "x"
        ):
            self._classify_relation_union_pixel(plan, region)
        if not self._pending_regions:
            self._relation_union_pending = False
            self._relation_union = None
            self._passes += 1

    def _classify_relation_union_pixel(
        self, plan: _RelationUnionPlan, region: _Region
    ) -> None:
        queue_length = len(self._pending_regions)
        tile = _Region(region.x0, region.x0 + 1, region.y0, region.y0 + 1)
        x, y = self._region_intervals(tile)
        wx, wy = self._region_witness_intervals(tile)
        start = perf_counter()
        probe = (
            self.ops.begin_classification_probe()
            if self._should_record_classification_box()
            else None
        )
        try:
            if self._relation_union is None:
                self._relation_union = _relation_union_cache(plan)
            state = _relation_union_state(
                plan, self._relation_union, x, y, wx, wy, self.ops
            )
        finally:
            if probe is not None:
                self.ops.end_classification_probe(probe)
            duration = perf_counter() - start
            self._record_phase_elapsed("relation_union", duration)
        # Commit only after the atomic bounded merge. Failed attempts retain
        # the owner, uncharged counters and keyed valid branch certificates.
        self._consume_explicit_prefix(region, tile, column_first=plan.input_axis == "x")
        self._record_classification(state)
        cleared = 0
        if state == Ternary.UNDECIDED:
            self._activate_pixel_job(tile.x0, tile.y0)
        else:
            cleared = self._paint(tile, state, clearance_source="relation_union")
        marker = self._classification_record_marker()
        self._record_classification_box(
            "relation_union",
            x,
            y,
            allow_existence_proof=True,
            witness_x=wx,
            witness_y=wy,
            state=state,
            allow_mod_phase_section_absence=False,
            start_seconds=start - self._classification_trace_origin,
            duration_seconds=duration,
            trace_context=_ClassificationTraceContext(
                tile.x0,
                tile.x1,
                self.height - tile.y1,
                self.height - tile.y0,
                0,
                self._region_wave,
                self._region_wave_position,
                0,
                queue_length,
            ),
            proof_path=(
                f"relation_union_branch_{self._relation_union.winning_alternative}_present"
                if state == Ternary.PRESENT
                else f"relation_union_{state.name.lower()}"
            ),
            probe=probe,
            fallback_chart_subdivisions=0,
        )
        self._record_classification_clearance(
            self._classification_record_since(marker), cleared
        )
        self._region_wave_position += 1

    def _refine_guarded_explicit_region(self) -> None:
        # Guarded proofs are pixel-local. The cached anchor belongs to one
        # input strip; guard truth belongs to this exact input/output pair.
        plan = self._guarded_explicit_plan
        assert plan is not None
        region = self._pending_regions[0]
        if not self._skip_settled_explicit_prefix(
            region, column_first=plan.input_axis == "x"
        ):
            self._classify_guarded_explicit_pixel(plan, region)
        if not self._pending_regions:
            self._guarded_explicit_pending = False
            self._passes += 1

    def _classify_guarded_explicit_pixel(
        self, plan: _GuardedExplicitPlan, region: _Region
    ) -> None:
        queue_length = len(self._pending_regions)
        tile = _Region(region.x0, region.x0 + 1, region.y0, region.y0 + 1)
        x, y = self._region_intervals(tile)
        wx, wy = self._region_witness_intervals(tile)
        start = perf_counter()
        probe = (
            self.ops.begin_classification_probe()
            if self._should_record_classification_box()
            else None
        )
        try:
            if self._guarded_explicit is None:
                domain, inward = (x, wx) if plan.input_axis == "x" else (y, wy)
                self._guarded_explicit = _guarded_explicit_enclosures(
                    plan, domain, inward, self.ops
                )
            state = _guarded_explicit_state(
                plan, self._guarded_explicit, x, y, wx, wy, self.ops
            )
        finally:
            if probe is not None:
                self.ops.end_classification_probe(probe)
            duration = perf_counter() - start
            self._record_phase_elapsed("guarded_explicit", duration)
        # An exception retains queue owner, cached valid anchor and counters.
        self._consume_explicit_prefix(region, tile, column_first=plan.input_axis == "x")
        self._record_classification(state)
        cleared = 0
        if state == Ternary.UNDECIDED:
            self._activate_pixel_job(tile.x0, tile.y0)
        else:
            cleared = self._paint(tile, state, clearance_source="guarded_explicit")
        marker = self._classification_record_marker()
        self._record_classification_box(
            "guarded_explicit",
            x,
            y,
            allow_existence_proof=True,
            witness_x=wx,
            witness_y=wy,
            state=state,
            allow_mod_phase_section_absence=False,
            start_seconds=start - self._classification_trace_origin,
            duration_seconds=duration,
            trace_context=_ClassificationTraceContext(
                tile.x0,
                tile.x1,
                self.height - tile.y1,
                self.height - tile.y0,
                0,
                self._region_wave,
                self._region_wave_position,
                0,
                queue_length,
            ),
            proof_path=f"guarded_explicit_{state.name.lower()}",
            probe=probe,
            fallback_chart_subdivisions=0,
        )
        self._record_classification_clearance(
            self._classification_record_since(marker), cleared
        )
        self._region_wave_position += 1

    def _refine_gcd_primitive_ray_raster(self, max_pixels: int) -> int:
        start = perf_counter()
        try:
            if self._gcd_ray_plan is None:
                self._gcd_ray_plan = _gcd_primitive_ray_plan(self.formula, self.bounds)
                if self._gcd_ray_plan is None:
                    self._gcd_primitive_ray_raster_pending = False
                    self._gcd_ray_candidate_cache = None
                    return 0

            if self._gcd_ray_candidate_cache is None:
                self._gcd_ray_candidate_cache = _GcdRayCandidateCache(
                    self._x_edges, self._y_edges, self.ops, self._gcd_ray_plan
                )
                if (
                    self._interactive
                    and self.undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
                    and len(self._pending_regions) == 1
                    and self._pending_regions[0] == _Region(0, self.width, 0, self.height)
                ):
                    # The admitted single positive-threshold gcd(x,y) predicate
                    # and its domain are unchanged by either sign flip.
                    reflection = _SignReflection.for_edges(self._x_edges, self._y_edges)
                    if reflection is not None:
                        self._gcd_ray_tiles = reflection.representative_tiles()
                        self._pending_regions = deque((next(self._gcd_ray_tiles),))
                        self._gcd_ray_reflection = reflection
            # Peel a bounded rectangle off the queue, which owns either
            # untested pixels or one representative per untested orbit.
            region = self._pending_regions[0]
            row_width = region.x1 - region.x0
            if max_pixels < row_width:
                tile = _Region(
                    region.x0, region.x0 + max_pixels, region.y0, region.y0 + 1
                )
            else:
                tile = _Region(
                    region.x0,
                    region.x1,
                    region.y0,
                    min(region.y1, region.y0 + max_pixels // row_width),
                )
            states = _gcd_primitive_ray_region_states(
                self.bounds,
                self._x_edges,
                self._y_edges,
                self.ops,
                self._gcd_ray_plan,
                tile,
                candidate_cache=self._gcd_ray_candidate_cache,
            )
            tile_width = tile.x1 - tile.x0
            reflection = self._gcd_ray_reflection
            def outcomes():
                for offset, state in enumerate(states):
                    col = tile.x0 + offset % tile_width
                    row = tile.y0 + offset // tile_width
                    targets = reflection.orbit(col, row) if reflection else ((col, row),)
                    for x, y in targets:
                        yield x, y, y * self.width + x, state

            actual_present = actual_absent = 0
            if self._interactive:
                for _, _, index, state in outcomes():
                    previous = self._data[index]
                    if (
                        state != Ternary.UNDECIDED
                        and previous != Ternary.UNDECIDED
                        and previous != state
                    ):
                        raise RuntimeError("Conflicting definite gcd raster certificates")
                    if previous == Ternary.UNDECIDED:
                        actual_present += int(state == Ternary.PRESENT)
                        actual_absent += int(state == Ternary.ABSENT)

            # Commit the entire small tile only after proof and conflict checks.
            self._pending_regions.popleft()
            if tile.y1 < region.y1:
                self._pending_regions.appendleft(
                    _Region(region.x0, region.x1, tile.y1, region.y1),
                )
            if tile.x1 < region.x1:
                self._pending_regions.appendleft(
                    _Region(tile.x1, region.x1, tile.y0, tile.y1),
                )
            for col, row, index, state in outcomes():
                if self._interactive and self._data[index] != Ternary.UNDECIDED:
                    continue
                self._data[index] = state
                if state == Ternary.UNDECIDED:
                    # Never transfer uncertainty as a decision. Each original
                    # pixel receives its own ordinary fallback work.
                    self._activate_pixel_job(col, row)
            present = states.count(Ternary.PRESENT)
            absent = states.count(Ternary.ABSENT)
            self._pixel_counts[Ternary.PRESENT] += (
                actual_present if self._interactive else present
            )
            self._pixel_counts[Ternary.ABSENT] += (
                actual_absent if self._interactive else absent
            )
            self._pixel_counts[Ternary.UNDECIDED] -= (
                (actual_present + actual_absent)
                if self._interactive
                else (present + absent)
            )
            self._direct_present_classifications += present
            self._direct_absent_classifications += absent
            self._undecided_classifications += len(states) - present - absent
            cleared_absent = actual_absent if self._interactive else absent
            if cleared_absent:
                self._record_clearance("gcd_primitive_ray_raster", None, cleared_absent)
            if not self._pending_regions and self._gcd_ray_tiles:
                self._pending_regions.append(next(self._gcd_ray_tiles))
            if not self._pending_regions:
                self._gcd_primitive_ray_raster_pending = False
                self._gcd_ray_candidate_cache = None
                self._gcd_ray_plan = None
                self._gcd_ray_reflection = None
                self._gcd_ray_tiles = None
                self._passes += 1
            return len(states)
        finally:
            self._record_phase_elapsed(
                "gcd_primitive_ray_raster",
                perf_counter() - start,
            )

    def _drain_active_pixel_jobs(
        self,
        *,
        max_boxes: int | None = None,
        job_limit: int | None = None,
        deadline: float | None = None,
    ) -> int:
        start = perf_counter()
        failed = False
        try:
            return drain_pixel_jobs(
                self,
                clock=monotonic,
                box_quantum=_PIXEL_JOB_BOX_QUANTUM,
                max_boxes=max_boxes,
                job_limit=job_limit,
                deadline=deadline,
            )
        except BaseException:
            failed = True
            raise
        finally:
            if not failed:
                self._record_phase_elapsed("pixel_drain", perf_counter() - start)

    def _complete_region_wave(self) -> None:
        def should_cut() -> bool:
            return bool(
                self._next_regions
                and self._trig_phase_proof is None
                and self._zero_yield_region_wave_limit is not None
                and self._consecutive_zero_yield_region_waves
                >= self._zero_yield_region_wave_limit
            )

        def record(fast_forwarded_pixels: int) -> None:
            self._region_wave_stats.append(
                RegionWaveStats(
                    wave=self._region_wave,
                    classifications=self._region_wave_position,
                    elapsed_seconds=self._region_wave_elapsed_seconds,
                    resolved_pixels=self._region_wave_resolved_pixels,
                    fast_forwarded_pixels=fast_forwarded_pixels,
                )
            )

        complete_region_wave(
            self,
            blocked=lambda: self._interactive and self._pending_polygon is not None,
            should_cut=should_cut,
            lookahead=lambda: self._region_lookahead_enabled,
            prepare=lambda: self._prepare_region_probes(),
            fast_forward=lambda regions: self._fast_forward_regions_to_pixel_jobs(
                regions
            ),
            record=record,
            clock=lambda: perf_counter(),
        )

    def _prepare_region_probes(self) -> None:
        # Preserve the bounded informed-cut heuristic and its existing limit.
        prepare_region_probes(self, limit=32)

    def _refine_region_probe(self) -> None:
        def classify(region: _Region) -> Ternary:
            x, y = self._region_intervals(region)
            return self._classify_box(
                x,
                y,
                allow_existence_proof=False,
                allow_mod_phase_section_absence=False,
                profile_source="region_probe",
            )

        def record_cut(activated: int, start: float) -> None:
            previous = self._region_wave_stats[-1]
            self._region_wave_stats[-1] = replace(
                previous,
                fast_forwarded_pixels=activated,
                elapsed_seconds=previous.elapsed_seconds + perf_counter() - start,
            )

        refine_region_probe(
            self,
            classify=classify,
            fast_forward=lambda regions: self._fast_forward_regions_to_pixel_jobs(
                regions
            ),
            record_cut=record_cut,
            clock=lambda: perf_counter(),
        )

    def _fast_forward_regions_to_pixel_jobs(
        self,
        regions: Iterable[_Region],
    ) -> int:
        return fast_forward_regions_to_pixel_jobs(self, regions)

    def _refine_region(
        self,
        region: _Region,
        *,
        queue_index: int = 0,
        queue_length: int = 1,
    ) -> None:
        trace_context = (
            _ClassificationTraceContext(
                region.x0,
                region.x1,
                self.height - region.y1,
                self.height - region.y0,
                region.depth,
                self._region_wave,
                self._region_wave_position,
                queue_index,
                queue_length,
            )
            if self._record_classification_boxes or self._interactive
            else None
        )
        self._region_wave_position += 1
        start = perf_counter()
        failed = False
        try:
            self._refine_region_inner(region, trace_context)
        except BaseException:
            failed = True
            raise
        finally:
            elapsed = perf_counter() - start
            self._region_wave_elapsed_seconds += elapsed
            if not failed:
                self._record_phase_elapsed("region_refine", elapsed)

    def _refine_region_inner(
        self,
        region: _Region,
        trace_context: _ClassificationTraceContext | None,
    ) -> None:
        phase = self._trig_phase_proof
        phase_attempt = (
            _PhaseRegionAttempt(region.phase_parent)
            if self._interactive and phase is not None and phase.supports_region_inheritance
            else None
        )
        if self._interactive and all(
            self._data[row * self.width + col] != Ternary.UNDECIDED
            for row in range(region.y0, region.y1)
            for col in range(region.x0, region.x1)
        ):
            return
        if self._refine_axis_region(region, trace_context):
            return

        area = (region.x1 - region.x0) * (region.y1 - region.y0)
        if self._interactive and area > 64:
            # Tupper §§4.4.1, 4.4.3: reuse the cut, never a classification.
            # Keep the rich root test and every tile of at most 64 cells.
            reuse_cut = (
                self._preview_cut_depth is not None
                and 0 < region.depth < self._preview_cut_depth
            )
            known = unknown = False
            for row in range(region.y0, region.y1):
                self.ops.cooperate()
                cells = self._data[
                    row * self.width + region.x0 : row * self.width + region.x1
                ]
                known = known or Ternary.ABSENT in cells or Ternary.PRESENT in cells
                unknown = unknown or Ternary.UNDECIDED in cells
                if unknown and (known or reuse_cut):
                    children = _split_region(
                        region, dependency=self._formula_dependency,
                        phase_parent=self._phase_hint(phase_attempt),
                    )
                    sizes = [
                        (child.x1 - child.x0) * (child.y1 - child.y0)
                        for child in children
                    ]
                    if (
                        len(children) > 1
                        and sum(sizes) == area
                        and all(0 < size < area for size in sizes)
                    ):
                        # A valid covering schedule, not an inferred outcome.
                        # Keep visited-wave/zero-yield behavior and real caches.
                        self._region_subdivisions += 1
                        self._next_regions.extend(children)
                        return
                    break

        phase_first = self._trig_phase_proof is not None
        if region.is_pixel:
            state = Ternary.UNDECIDED
            if self._guarded_pixel_plan is not None and not phase_first:
                # Tupper §§4.3, 4.4.2. Only a singleton can be settled
                # by one contained witness. Preserve the region and joint
                # polygon fallbacks on a miss, including the original owner.
                record_marker = self._classification_record_marker()
                try:
                    state = self._classify_cheap_pixel(region, trace_context)
                except BaseException:
                    self._linear_polygon_prepare_failed = True
                    raise
            if state == Ternary.UNDECIDED:
                x_interval, y_interval = self._region_intervals(region)
                allow_witness = (
                    phase_first
                    or self._sector_chords is not None
                    or self._radial_comparison is not None
                    or self._remainder_waves is not None
                    or self._polar_remainder is not None
                    or self._radial_levels is not None
                    or self._shared_comparison is not None
                    or self._projected_sum is not None
                    or (self._cosine_sections is not None and bool(self._cosine_sections.tables))
                )
                wx, wy = self._region_witness_intervals(region) if allow_witness else (None, None)
                record_marker = self._classification_record_marker()
                state = self._classify_box(
                    x_interval,
                    y_interval,
                    allow_existence_proof=allow_witness,
                    witness_x=wx,
                    witness_y=wy,
                    allow_mod_phase_section_absence=False,
                    profile_source="region_pixel",
                    phase_region_attempt=phase_attempt,
                    trace_context=trace_context,
                )
            record_index = self._classification_record_since(record_marker)
            if state == Ternary.UNDECIDED:
                lcm_marker = self._classification_record_marker()
                try:
                    lcm_present = self._try_lcm_pixel(region, trace_context)
                except BaseException:
                    # This existing flag restores an uncommitted region owner
                    # in all three region dispatchers, including LCM preparation.
                    self._linear_polygon_prepare_failed = True
                    raise
                if lcm_present:
                    state = Ternary.PRESENT
                    record_index = self._classification_record_since(lcm_marker)
            if state == Ternary.UNDECIDED and self._early_subpixel_point_samples:
                try:
                    witness_x, witness_y = self._region_witness_intervals(region)
                    state = self._classify_subpixel_point_sample(witness_x, witness_y)
                except BaseException:
                    # Retain the uncommitted owner, as for LCM preparation.
                    self._linear_polygon_prepare_failed = True
                    raise
            if state == Ternary.UNDECIDED:
                # Tupper 4.4.2: joint necessary polygons also apply to one
                # pixel. Independent relation witnesses cannot join a conjunction.
                if any(len(alt) > 1 for alt in self.formula.alternatives):
                    if self._try_linear_polygon_region(region, trace_context):
                        return
                # Only the actual undecided pixel, never its parent, has
                # already tested this root's inward corners.
                prior = (
                    phase_attempt.certificate
                    if phase_attempt is not None
                    and self._formula_dependency == "xy"
                    and not self._record_classification_boxes
                    and self.max_subdivision_depth is None
                    else None
                )
                self._activate_pixel_job(
                    region.x0, region.y0,
                    phase_parent=(
                        prior if prior is not None
                        and len(prior.targets) <= _QUEUED_PHASE_TARGET_LIMIT else None
                    ),
                )
            else:
                self._region_wave_resolved_pixels += 1
                cleared = self._paint(region, state)
                self._record_classification_clearance(record_index, cleared)
            return

        if not phase_first and self._try_early_cheap_region(region, trace_context):
            return

        x_interval, y_interval = self._region_intervals(region)
        record_marker = self._classification_record_marker()
        span = max(region.x1 - region.x0, region.y1 - region.y0)
        pieces = (
            self._region_piece_bands[int(span > 4)]
            if self._interactive and not phase_first and 3 <= span <= 8
            else None
        )
        state = self._classify_box(
            x_interval,
            y_interval,
            allow_existence_proof=False,
            allow_mod_phase_section_absence=False,
            profile_source="region",
            phase_region_attempt=phase_attempt,
            trace_context=trace_context,
            defer_optional_pieces=pieces is not None and pieces.deferred,
            defer_shared_floor_cases=self._interactive,
        )
        if pieces is not None:
            pieces.observe(state)
        record_index = self._classification_record_since(record_marker)
        if state == Ternary.UNDECIDED:
            if not phase_first and self._try_linear_polygon_region(region, trace_context):
                return
            self._region_subdivisions += 1
            children = _split_region(
                region, dependency=self._formula_dependency,
                phase_parent=self._phase_hint(phase_attempt),
            )
            self._next_regions.extend(children)
        else:
            resolved = (
                self._region_unknown_count(region)
                if self._interactive
                else (region.x1 - region.x0) * (region.y1 - region.y0)
            )
            cleared = self._paint(region, state)
            self._region_wave_resolved_pixels += resolved
            self._record_classification_clearance(record_index, cleared)

    @staticmethod
    def _phase_hint(attempt: _PhaseRegionAttempt | None) -> _PhaseCertificate | None:
        # A sparse parent can eliminate work under restriction (Tupper §4.6).
        # Keep only short target lists. Never retain the chain of ancestors.
        if attempt is None:
            return None
        certificate = attempt.certificate or attempt.parent
        if certificate is None or len(certificate.targets) > _QUEUED_PHASE_TARGET_LIMIT:
            return None
        return certificate

    def _tile_owner_available(
        self,
        region: _Region,
        continuation: _CheapRegionWork | _LinearPolygonWork | None = None,
    ) -> bool:
        # Recognize only the exact held continuation; equal descriptors are not
        # interchangeable owners. Keep the original polygon cap and overlaps.
        batch = self._linear_polygon_batch_regions
        remaining = (
            0 if batch is None else len(batch) - self._linear_polygon_batch_position - 1
        )
        held = self._pending_polygon
        committing_held = (
            held is not None
            and held is continuation
            and (
                held.region is region
                if isinstance(held, _CheapRegionWork)
                else held.region == region
            )
        )
        inflight = self._inflight_region if self._interactive else None
        inflight_pixel = self._inflight_pixel_job if self._interactive else None
        pixel_owner = None
        if inflight_pixel is not None:
            row, col = divmod(inflight_pixel, self.width)
            pixel_owner = self._pixel_job_regions.get(
                inflight_pixel, _Region(col, col + 1, row, row + 1)
            )
        # Bound optional ownership validation too; never scan an unlimited
        # unrelated queue to publish a tiny tile.
        if (
            len(self._pending_regions)
            + len(self._next_regions)
            + remaining
            + len(self._pixel_job_regions)
            + len(self._active_pixels)
            + int(held is not None and not committing_held)
            + int(inflight is not None and inflight is not region)
            + int(
                inflight_pixel is not None
                and inflight_pixel not in self._pixel_job_regions
                and inflight_pixel not in self._active_pixels
            )
            > 4096
        ):
            return False

        def overlap(other: _Region) -> bool:
            return (
                region.x0 < other.x1
                and other.x0 < region.x1
                and region.y0 < other.y1
                and other.y0 < region.y1
            )

        if (
            (held is not None and not committing_held and overlap(held.region))
            or (inflight is not None and inflight is not region and overlap(inflight))
            or (pixel_owner is not None and overlap(pixel_owner))
            or any(overlap(other) for other in self._pending_regions)
            or any(overlap(other) for other in self._next_regions)
            or any(overlap(other) for other in self._pixel_job_regions.values())
        ):
            return False
        if batch is not None and any(
            overlap(batch[i])
            for i in range(self._linear_polygon_batch_position + 1, len(batch))
        ):
            return False
        active = set(self._active_pixels)
        indices = tuple(
            row * self.width + col
            for row in range(region.y0, region.y1)
            for col in range(region.x0, region.x1)
        )
        if any(
            self._data[index] != Ternary.UNDECIDED
            or index in self._pixel_jobs
            or index in active
            for index in indices
        ):
            return False
        return True

    def _try_linear_polygon_region(
        self,
        region: _Region,
        trace_context: _ClassificationTraceContext | None,
        *,
        ready_tile: _LinearPolygonTile | None = None,
    ) -> bool:
        self._linear_polygon_prepare_failed = False
        # A busy slot omits optional work before any new certificate/native call.
        # The already completed regional result proceeds to the existing split.
        if (
            self._interactive
            and ready_tile is None
            and self._pending_polygon is not None
        ):
            return False
        marker: int | None = None
        start = 0.0
        profile_started = False
        cheap_work: _CheapRegionWork | None = None
        try:
            marker = len(self._classification_box_records)
            area = (region.x1 - region.x0) * (region.y1 - region.y0)
            if not 1 <= area <= 64:
                return False
            held = self._pending_polygon
            continuation = (
                held
                if isinstance(held, _LinearPolygonWork)
                and ready_tile is not None
                and held.certificate is ready_tile.certificate
                and held.region == region
                else None
            )
            if not self._tile_owner_available(region, continuation):
                return False
            start = perf_counter()
            profile_started = True
            # A singleton has one bounded decision and no smaller region to
            # split on decline. Keep its current owner through preparation so
            # a miss returns to ordinary pixel-job activation below the caller.
            if self._interactive and ready_tile is None and area > 1:
                cheap_work = _CheapRegionWork(region, [])
                return True
            tile = (
                ready_tile
                if ready_tile is not None
                else _linear_polygon_prepare(
                    self.formula,
                    self.bounds,
                    self.width,
                    self.height,
                    region,
                    self._x_edges,
                    self._y_edges,
                    self.ops,
                )
            )
            if tile is None:
                return False
            x, y = self._region_intervals(region)
            if tile.certificate.attempt.basis.x != (
                x.lo,
                x.hi,
            ) or tile.certificate.attempt.basis.y != (y.lo, y.hi):
                return False
            indices = tuple(
                row * self.width + col
                for row in range(region.y0, region.y1)
                for col in range(region.x0, region.x1)
            )
            # Validate complete, disjoint result ownership before any new paint.
            if (
                tile.region != region
                or len(tile.pixels) != area
                or not _linear_polygon_valid_certificate(
                    tile.certificate, self.formula, self.ops
                )
            ):
                return False
            actual = tuple(
                pixel.region.y0 * self.width + pixel.region.x0 for pixel in tile.pixels
            )
            if (
                len(set(actual)) != area
                or set(actual) != set(indices)
                or any(
                    not pixel.region.is_pixel
                    or pixel.state
                    not in {Ternary.ABSENT, Ternary.PRESENT, Ternary.UNDECIDED}
                    for pixel in tile.pixels
                )
            ):
                return False
            for pixel in tile.pixels:
                owner = pixel.region
                if not (
                    region.x0 <= owner.x0 < owner.x1 <= region.x1
                    and region.y0 <= owner.y0 < owner.y1 <= region.y1
                ):
                    return False
                ox, oy = self._region_intervals(owner)
                ix, iy = self._region_witness_intervals(owner)
                if pixel.outer != ((ox.lo, ox.hi), (oy.lo, oy.hi)) or pixel.inner != (
                    (ix.lo, ix.hi),
                    (iy.lo, iy.hi),
                ):
                    return False
                if pixel.state == Ternary.ABSENT:
                    if (
                        pixel.proof_path != "linear_polygon_absent"
                        or pixel.presence is not None
                    ):
                        return False
                elif pixel.state == Ternary.PRESENT:
                    proof = pixel.presence
                    if (
                        proof is None
                        or self.ops.is_empty(ix)
                        or self.ops.is_empty(iy)
                        or pixel.proof_path
                        != "linear_polygon_" + proof.kind + "_present"
                    ):
                        return False
                    points = (
                        (proof.point,)
                        if proof.kind == "point"
                        else proof.endpoints
                        if proof.kind == "sign"
                        else None
                    )
                    if points is None or any(
                        point is None
                        or not all(math.isfinite(v) for v in point)
                        or not (
                            ix.lo <= point[0] <= ix.hi and iy.lo <= point[1] <= iy.hi
                        )
                        for point in points
                    ):
                        return False
                    if proof.kind == "sign" and (
                        proof.alternative is None
                        or not 0 <= proof.alternative < len(self.formula.alternatives)
                    ):
                        return False
                elif pixel.proof_path is not None or pixel.presence is not None:
                    return False
            unknown = tuple(
                pixel.region
                for pixel in tile.pixels
                if pixel.state == Ternary.UNDECIDED
            )
            if unknown != tile.unresolved or len(unknown) == area:
                return False
            next_regions = deque(self._next_regions)
            next_regions.extend(unknown)  # Allocate every remainder before commit.
            x, y = self._region_intervals(region)
            record_indexes: list[int | None] = []
            duration = perf_counter() - start
            first = True
            for pixel in tile.pixels:
                if pixel.state == Ternary.UNDECIDED:
                    record_indexes.append(None)
                    continue
                mark = self._classification_record_marker()
                owner = pixel.region
                context = _ClassificationTraceContext(
                    owner.x0,
                    owner.x1,
                    self.height - owner.y1,
                    self.height - owner.y0,
                    owner.depth,
                    trace_context.region_wave
                    if self._interactive and trace_context is not None
                    else self._region_wave,
                    trace_context.wave_position
                    if self._interactive and trace_context is not None
                    else self._region_wave_position,
                    trace_context.queue_index
                    if self._interactive and trace_context is not None
                    else 0,
                    1
                    if trace_context is None or trace_context.queue_length is None
                    else trace_context.queue_length,
                )
                present = pixel.state == Ternary.PRESENT
                self._record_classification_box(
                    "linear_polygon",
                    x,
                    y,
                    allow_existence_proof=present,
                    witness_x=self.ops.make(*pixel.inner[0]) if present else None,
                    witness_y=self.ops.make(*pixel.inner[1]) if present else None,
                    state=pixel.state,
                    allow_mod_phase_section_absence=False,
                    start_seconds=start - self._classification_trace_origin,
                    duration_seconds=duration if first else 0.0,
                    trace_context=context,
                    proof_path=pixel.proof_path,
                    probe=None,
                    fallback_chart_subdivisions=0,
                )
                record_indexes.append(self._classification_record_since(mark))
                first = False
        except BaseException:
            if marker is not None:
                del self._classification_box_records[marker:]
            self._linear_polygon_prepare_failed = True
            raise
        finally:
            if profile_started:
                try:
                    self._record_phase_elapsed("linear_polygon", perf_counter() - start)
                except BaseException:
                    # Preserve an already propagating preparation exception.
                    if not self._linear_polygon_prepare_failed:
                        if marker is not None:
                            del self._classification_box_records[marker:]
                        self._linear_polygon_prepare_failed = True
                        raise
            if cheap_work is not None:
                # Publish ownership only after failure-prone profiling succeeds.
                self._pending_polygon = cheap_work
                self._pending_polygon_context = trace_context
        # Every result and child descriptor exists. Ordinary classifier counters
        # remain its own; pixel counts/clearance and new proof paths tell the truth.
        for pixel, record_index in zip(tile.pixels, record_indexes):
            if pixel.state != Ternary.UNDECIDED:
                cleared = self._paint(
                    pixel.region, pixel.state, clearance_source="linear_polygon"
                )
                self._record_classification_clearance(record_index, cleared)
        self._region_wave_resolved_pixels += area - len(unknown)
        self._next_regions = next_regions
        return True

    def _replay_linear_polygon_record(self, record: RecordedBox) -> Ternary:
        # Recognized malformed polygon records MUST NOT fall through to regional
        # truth. Neighboring in-basis pixels may freshly prove their own state.
        if record.proof_path not in {
            "linear_polygon_absent",
            "linear_polygon_point_present",
            "linear_polygon_sign_present",
        }:
            return Ternary.UNDECIDED
        if record.source != "linear_polygon" or any(
            v is None
            for v in (
                record.screen_x0,
                record.screen_x1,
                record.screen_y0,
                record.screen_y1,
            )
        ):
            return Ternary.UNDECIDED
        assert (
            record.screen_x0 is not None
            and record.screen_x1 is not None
            and record.screen_y0 is not None
            and record.screen_y1 is not None
        )
        region = _Region(
            record.screen_x0,
            record.screen_x1,
            self.height - record.screen_y1,
            self.height - record.screen_y0,
        )
        if not region.is_pixel or not (
            0 <= region.x0 < region.x1 <= self.width
            and 0 <= region.y0 < region.y1 <= self.height
        ):
            return Ternary.UNDECIDED
        if not all(
            math.isfinite(v)
            for v in (record.x_lo, record.x_hi, record.y_lo, record.y_hi)
        ) or not (
            self.bounds[0] <= record.x_lo < record.x_hi <= self.bounds[1]
            and self.bounds[2] <= record.y_lo < record.y_hi <= self.bounds[3]
        ):
            return Ternary.UNDECIDED
        expected_present = record.proof_path != "linear_polygon_absent"
        if record.allow_existence_proof != expected_present:
            return Ternary.UNDECIDED
        x, y = (
            self.ops.make(record.x_lo, record.x_hi),
            self.ops.make(record.y_lo, record.y_hi),
        )
        try:
            certificate = _linear_polygon_certificate(self.formula, x, y, self.ops)
            if certificate is None or not _linear_polygon_valid_certificate(
                certificate, self.formula, self.ops
            ):
                return Ternary.UNDECIDED
            ox, oy, ix, iy = _polygon_pixel_boxes(
                self.bounds,
                self.width,
                self.height,
                region,
                self._x_edges,
                self._y_edges,
                self.ops,
                certificate.budget,
            )
            if expected_present:
                values = (
                    record.witness_x_lo,
                    record.witness_x_hi,
                    record.witness_y_lo,
                    record.witness_y_hi,
                )
                if any(v is None for v in values):
                    return Ternary.UNDECIDED
                assert (
                    record.witness_x_lo is not None
                    and record.witness_x_hi is not None
                    and record.witness_y_lo is not None
                    and record.witness_y_hi is not None
                )
                if (
                    not all(math.isfinite(v) for v in values if v is not None)
                    or self.ops.is_empty(ix)
                    or self.ops.is_empty(iy)
                    or not (
                        ix.lo <= record.witness_x_lo <= record.witness_x_hi <= ix.hi
                        and iy.lo <= record.witness_y_lo <= record.witness_y_hi <= iy.hi
                    )
                ):
                    return Ternary.UNDECIDED
                ix = self.ops.make(record.witness_x_lo, record.witness_x_hi)
                iy = self.ops.make(record.witness_y_lo, record.witness_y_hi)
            elif any(
                v is not None
                for v in (
                    record.witness_x_lo,
                    record.witness_x_hi,
                    record.witness_y_lo,
                    record.witness_y_hi,
                )
            ):
                return Ternary.UNDECIDED
            decision = _linear_polygon_pixel(
                certificate, region, ox, oy, ix, iy, self.ops
            )
            expected = Ternary.PRESENT if expected_present else Ternary.ABSENT
            return (
                expected
                if decision is not None and decision.state == expected
                else Ternary.UNDECIDED
            )
        except _LinearConstraintLimit:
            return Ternary.UNDECIDED

    def _try_lcm_pixel(
        self,
        region: _Region,
        trace_context: _ClassificationTraceContext | None,
    ) -> bool:
        if not self._lcm_section_eligible or not region.is_pixel:
            return False
        index = region.y0 * self.width + region.x0
        if index in self._lcm_section_attempted:
            return False
        record_marker = len(self._classification_box_records)
        attempt_marker = len(self._lcm_pixel_records)
        try:
            start = perf_counter()
            bounds = _exact_closed_pixel_bounds(
                self.bounds, self.width, self.height, region
            )
            result = (
                _LCMSearchResult(None, _LCMSearchCounts(stop_reason="geometry"))
                if bounds is None
                else _lcm_section_witness(bounds)
            )
            success = result.certificate is not None
            elapsed = perf_counter() - start
            self._record_phase_elapsed("lcm_section", elapsed)
            if self._should_record_classification_box():
                self._lcm_pixel_records.append(
                    _LCMPixelAttempt(
                        self.bounds,
                        self.width,
                        self.height,
                        region.x0,
                        region.y0,
                        result,
                    )
                )
                x, y = self._region_intervals(region)
                context = (
                    trace_context
                    if trace_context is not None
                    else _ClassificationTraceContext(
                        region.x0,
                        region.x1,
                        self.height - region.y1,
                        self.height - region.y0,
                        0,
                        None,
                        None,
                        0,
                        1,
                    )
                )
                self._record_classification_box(
                    "lcm_section",
                    x,
                    y,
                    allow_existence_proof=True,
                    witness_x=None,
                    witness_y=None,
                    state=Ternary.PRESENT if success else Ternary.UNDECIDED,
                    allow_mod_phase_section_absence=False,
                    start_seconds=start - self._classification_trace_origin,
                    duration_seconds=elapsed,
                    trace_context=context,
                    proof_path="lcm_rational_section_present"
                    if success
                    else "lcm_rational_section_miss",
                    probe=None,
                    fallback_chart_subdivisions=0,
                )
        except BaseException:
            # A private result/trace is not a spent attempt until all preparation
            # succeeds. Keep earlier stages and diagnostic records intact.
            del self._classification_box_records[record_marker:]
            del self._lcm_pixel_records[attempt_marker:]
            raise
        self._lcm_section_attempted.add(index)
        self._lcm_section_attempts += 1
        self._lcm_section_work += result.counts.work
        if success:
            self._semantic_chart_proofs += 1
        return success

    def _joint_point_search(
        self, x: _CInterval, y: _CInterval
    ) -> _JointPointSearchResult:
        if self._gcd_point_plan is not None:
            return _gcd_affine_point_witness(
                self.formula, self._gcd_point_plan, x, y, self.ops
            )
        return _joint_point_lattice_witness(self.formula, x, y, self.ops)

    def _try_joint_point_pixel(
        self, region: _Region, trace_context: _ClassificationTraceContext | None
    ) -> bool:
        if not self._joint_point_eligible or not region.is_pixel:
            return False
        index = region.y0 * self.width + region.x0
        if index in self._joint_point_attempted:
            return False
        record_marker = len(self._classification_box_records)
        attempt_marker = len(self._joint_point_pixel_records)
        try:
            start = perf_counter()
            wx, wy = self._region_witness_intervals(region)
            result = self._joint_point_search(wx, wy)
            success = result.point is not None
            elapsed = perf_counter() - start
            self._record_phase_elapsed("joint_point_lattice", elapsed)
            if self._should_record_classification_box():
                self._joint_point_pixel_records.append(
                    _JointPointPixelAttempt(
                        region.x0, region.y0, (wx.lo, wx.hi), (wy.lo, wy.hi), result
                    )
                )
                x, y = self._region_intervals(region)
                context = (
                    trace_context
                    if trace_context is not None
                    else _ClassificationTraceContext(
                        region.x0,
                        region.x1,
                        self.height - region.y1,
                        self.height - region.y0,
                        0,
                        None,
                        None,
                        0,
                        1,
                    )
                )
                self._record_classification_box(
                    "joint_point_lattice",
                    x,
                    y,
                    allow_existence_proof=True,
                    witness_x=wx,
                    witness_y=wy,
                    state=Ternary.PRESENT if success else Ternary.UNDECIDED,
                    allow_mod_phase_section_absence=False,
                    start_seconds=start - self._classification_trace_origin,
                    duration_seconds=elapsed,
                    trace_context=context,
                    proof_path="joint_point_lattice_present"
                    if success
                    else "joint_point_lattice_miss",
                    probe=None,
                    fallback_chart_subdivisions=0,
                )
        except BaseException:
            # A private result/trace is not a spent attempt until all preparation
            # succeeds. Keep earlier stages and diagnostic records intact.
            del self._classification_box_records[record_marker:]
            del self._joint_point_pixel_records[attempt_marker:]
            raise
        self._joint_point_attempted.add(index)
        self._joint_point_attempts += 1
        self._joint_point_work += result.evaluations + result.relations
        if success:
            self._semantic_chart_proofs += 1
        return success

    def _is_axis_strip(self, region: _Region) -> bool:
        width = region.x1 - region.x0
        height = region.y1 - region.y0
        return (
            self._formula_dependency == "x" and width == 1 and height > 1
        ) or (
            self._formula_dependency == "y" and height == 1 and width > 1
        )

    def _refine_axis_region(
        self,
        region: _Region,
        trace_context: _ClassificationTraceContext | None,
    ) -> bool:
        if not self._is_axis_strip(region):
            return False

        x_interval, y_interval = self._region_intervals(region)
        witness_x, witness_y = self._region_witness_intervals(region)
        record_marker = self._classification_record_marker()
        state = self._classify_box(
            x_interval,
            y_interval,
            allow_existence_proof=True,
            witness_x=witness_x,
            witness_y=witness_y,
            profile_source="axis_strip",
            trace_context=trace_context,
        )
        record_index = self._classification_record_since(record_marker)
        if state == Ternary.UNDECIDED:
            # A one-column/row cluster cannot be split along its dependency
            # again. Transfer ownership to the resumable subpixel search.
            self._activate_pixel_job(region.x0, region.y0, owner=region)
            return True

        resolved = (
            self._region_unknown_count(region)
            if self._interactive
            else (region.x1 - region.x0) * (region.y1 - region.y0)
        )
        cleared = self._paint(region, state)
        self._region_wave_resolved_pixels += resolved
        self._record_classification_clearance(record_index, cleared)
        return True

    def _region_unknown_count(self, region: _Region) -> int:
        return sum(
            self._data[row * self.width + col] == Ternary.UNDECIDED
            for row in range(region.y0, region.y1)
            for col in range(region.x0, region.x1)
        )

    def _paint(
        self,
        region: _Region,
        state: Ternary,
        *,
        clearance_source: str = "region",
    ) -> int:
        if self._interactive:
            indices = [
                row * self.width + col
                for row in range(region.y0, region.y1)
                for col in range(region.x0, region.x1)
            ]
            if state != Ternary.UNDECIDED and any(
                self._data[i] != Ternary.UNDECIDED and self._data[i] != state
                for i in indices
            ):
                raise RuntimeError("Conflicting definite raster certificates")
            changed = 0
            if state != Ternary.UNDECIDED:
                for i in indices:
                    if self._data[i] == Ternary.UNDECIDED:
                        self._data[i] = state
                        changed += 1
                self._pixel_counts[Ternary.UNDECIDED] -= changed
                self._pixel_counts[state] += changed
            if state == Ternary.ABSENT and changed:
                self._record_clearance(clearance_source, region.depth, changed)
            return changed if state == Ternary.ABSENT else 0
        cleared = 0
        width = region.x1 - region.x0
        replacement = bytes([state]) * width
        for row in range(region.y0, region.y1):
            start = row * self.width + region.x0
            end = row * self.width + region.x1
            previous = self._data[start:end]
            absent = previous.count(Ternary.ABSENT)
            present = previous.count(Ternary.PRESENT)
            self._data[start:end] = replacement
            self._pixel_counts[Ternary.ABSENT] -= absent
            self._pixel_counts[Ternary.PRESENT] -= present
            self._pixel_counts[Ternary.UNDECIDED] -= width - absent - present
            self._pixel_counts[state] += width
            if state == Ternary.ABSENT:
                cleared += width - absent
        if cleared:
            self._record_clearance(clearance_source, region.depth, cleared)
        return cleared

    def _record_clearance(self, source: str, depth: int | None, pixels: int) -> None:
        counter = self._clearance_counters.setdefault(
            (source, depth),
            _ClearanceCounter(),
        )
        counter.boxes += 1
        counter.pixels += pixels

    def _region_intervals(self, region: _Region) -> tuple[_CInterval, _CInterval]:
        return (
            self.ops.make(self._x_edges[region.x0][0], self._x_edges[region.x1][1]),
            self.ops.make(self._y_edges[region.y0][0], self._y_edges[region.y1][1]),
        )

    def _region_witness_intervals(
        self, region: _Region
    ) -> tuple[_CInterval, _CInterval]:
        return (
            self.ops.make(self._x_edges[region.x0][1], self._x_edges[region.x1][0]),
            self.ops.make(self._y_edges[region.y0][1], self._y_edges[region.y1][0]),
        )

    def _exact_absence_source(self, region: _Region) -> str | None:
        if region.is_pixel:
            return "exact_pixel"
        if self._is_axis_strip(region):
            return "exact_axis_strip"
        return None

    def _try_exact_pixel_absence(
        self,
        region: _Region,
        x: _CInterval,
        y: _CInterval,
        wx: _CInterval,
        wy: _CInterval,
    ) -> bool:
        # Paper section 6: rational original geometry avoids artificial contact
        # in an expanded binary64 cover. Never substitute an inner absence box.
        source = self._exact_absence_source(region)
        if source is None or (x.lo, x.hi, y.lo, y.hi) == (
            wx.lo,
            wx.hi,
            wy.lo,
            wy.hi,
        ):
            return False
        geometry = (self.bounds, self.width, self.height)
        formula = self.formula
        # Prove absence on the full owner, never the transect used by
        # subpixel refinement or the representative queue index.
        bounds = _exact_closed_region_bounds(*geometry, region)
        start = perf_counter()
        if bounds is None or not _exact_pixel_absent(formula, bounds, self.ops):
            return False
        if (
            geometry != (self.bounds, self.width, self.height)
            or formula is not self.formula
        ):
            return False
        self._direct_absent_classifications += 1
        self._record_classification_box(
            source,
            x,
            y,
            allow_existence_proof=False,
            witness_x=None,
            witness_y=None,
            state=Ternary.ABSENT,
            allow_mod_phase_section_absence=False,
            start_seconds=start - self._classification_trace_origin,
            duration_seconds=perf_counter() - start,
            trace_context=_ClassificationTraceContext(
                region.x0,
                region.x1,
                self.height - region.y1,
                self.height - region.y0,
                0,
                None,
                None,
                0,
                1,
            ),
            proof_path=f"{source}_absent",
            probe=None,
            fallback_chart_subdivisions=0,
        )
        return True

    def _activate_pixel_job(
        self,
        col: int,
        row: int,
        *,
        owner: _Region | None = None,
        phase_parent: _PhaseCertificate | None = None,
    ) -> bool:
        index = row * self.width + col
        if (
            self._interactive
            and owner is not None
            and self._data[index] != Ternary.UNDECIDED
        ):
            representative = None
            for y in range(owner.y0, owner.y1):
                self.ops.cooperate()
                for x in range(owner.x0, owner.x1):
                    candidate = y * self.width + x
                    if (
                        self._data[candidate] == Ternary.UNDECIDED
                        and candidate not in self._pixel_jobs
                    ):
                        representative = candidate
                        break
                if representative is not None:
                    break
            if representative is None:
                return False
            index = representative
        if index in self._pixel_jobs or self._data[index] != Ternary.UNDECIDED:
            return False
        region = owner if owner is not None else _Region(col, col + 1, row, row + 1)
        x_interval, y_interval = self._region_intervals(region)
        witness_x, witness_y = self._region_witness_intervals(region)
        # Tupper 4.2.4-4.2.5/4.4.1: truth and definedness are independent
        # of this coordinate. A transect's complete absence cover extends
        # across the strip; its presence witness translates into every pixel.
        # Use a contained coordinate, never an outward-rounded edge.
        if self._formula_dependency == "x" and not self.ops.is_empty(witness_y):
            y_interval = witness_y = self.ops.point(witness_y.lo)
        elif self._formula_dependency == "y" and not self.ops.is_empty(witness_x):
            x_interval = witness_x = self.ops.point(witness_x.lo)
        if phase_parent is not None:
            # These are the same exact axis brackets used by the region pass.
            # Keep outward and inward values separate, including empty interiors.
            x_interval, witness_x = self._phase_columns.setdefault(col, (x_interval, witness_x))
            y_interval, witness_y = self._phase_rows.setdefault(row, (y_interval, witness_y))
        if owner is not None:
            self._pixel_job_regions[index] = owner
        self._pixel_jobs[index] = [
            _Box(x_interval, y_interval, 0, witness_x, witness_y, phase_parent)
        ]
        self._pending_pixel_boxes += 1
        self._active_pixels.append(index)
        return True

    def _finish_pixel_job(self, index: int, state: Ternary) -> int:
        self._cheap_pixel_attempted.discard(index)
        self._phase_cover_spent.discard(index)
        self._exact_pixel_attempted.discard(index)
        self._equality_absence_attempted.discard(index)
        owner = self._pixel_job_regions.pop(index, None)
        if owner is not None:
            return self._paint(owner, state, clearance_source="axis_pixel")
        if self._interactive:
            row, col = divmod(index, self.width)
            return self._paint(
                _Region(col, col + 1, row, row + 1), state, clearance_source="pixel"
            )
        cleared = int(state == Ternary.ABSENT and self._data[index] != state)
        previous = self._data[index]
        self._data[index] = state
        self._pixel_counts[previous] -= 1
        self._pixel_counts[state] += 1
        if cleared:
            self._record_clearance("pixel", None, cleared)
        return cleared

    def _process_pixel_job(
        self,
        index: int,
        *,
        max_boxes: int | None = None,
        deadline: float | None = None,
        job_position: int,
        active_queue_length: int,
    ) -> int:
        start = perf_counter()
        if self._interactive:
            self._inflight_pixel_job = index
        failed = False
        try:
            return self._process_pixel_job_inner(
                index,
                max_boxes=max_boxes,
                deadline=deadline,
                job_position=job_position,
                active_queue_length=active_queue_length,
            )
        except BaseException:
            failed = True
            raise
        finally:
            self._inflight_pixel_job = None
            if not failed:
                self._record_phase_elapsed("pixel_job", perf_counter() - start)

    def _advance_phase_cover(self, index: int) -> bool:
        """Spend one proof quantum on an original pixel's outer cover."""
        phase = self._trig_phase_proof
        if (
            phase is None
            or not self._interactive
            or self._record_classification_boxes
            or self._pending_regions
            or self._next_regions
            or self._region_probes
            or index in self._phase_cover_spent
            or index in self._pixel_job_regions
            or self._data[index] != Ternary.UNDECIDED
        ):
            return False
        depth_limit = 2
        if self.max_subdivision_depth is not None:
            depth_limit = min(depth_limit, self.max_subdivision_depth)
        pending = self._pixel_jobs[index]
        if not depth_limit or len(pending) != 1 or pending[0].depth != 0:
            return False
        cover = self._phase_cover
        parent = self._phase_cover_parent
        root = pending[0]
        if index in self._cheap_pixel_attempted:
            root_certificate = parent[1] if parent is not None and parent[0] == index else None
        else:
            # A failed witness only saves the duplicate probe. Each closed
            # child must still be proved absent for this cover to succeed.
            root_certificate = root.phase_parent
            if root_certificate is None or not phase.matches_box(root_certificate, root.x, root.y):
                return False
        try:
            stack = cover[1] if cover is not None and cover[0] == index else [
                (child, root_certificate)
                for child in reversed(
                    _split_box(pending[0], self.ops, dependency=self._formula_dependency)
                )
            ]
            if not stack:
                return False
            box, certificate = stack[-1]
            self.ops.cooperate()
            restricted = (
                None if certificate is None else
                phase.restrict_certificate(certificate, box.x, box.y)
            )
            absent = (
                phase.classify(box.x, box.y) == Ternary.ABSENT
                if restricted is None else not restricted.targets
            )
            children = (
                _split_box(box, self.ops, dependency=self._formula_dependency)
                if not absent and box.depth < depth_limit else []
            )
        except BaseException:
            # No proof state or work counters were committed for this probe.
            self._active_pixels.appendleft(index)
            raise

        if parent is not None and parent[0] == index:
            self._phase_cover_parent = None
        # Commit the handoff only after a cooperative probe succeeds.
        self._cheap_pixel_attempted.add(index)
        stack.pop()
        if children:
            stack.extend((child, restricted) for child in reversed(children))
        if not absent and not children:
            # An unresolved leaf invalidates the entire cover.
            self._phase_cover = None
            self._phase_cover_spent.add(index)
            self._record_classification(Ternary.UNDECIDED)
            self._active_pixels.append(index)
            return True
        if not stack:
            self._phase_cover = None
            del self._pixel_jobs[index]
            self._pending_pixel_boxes -= len(pending)
            self._pixel_jobs_with_unresolved_boxes.discard(index)
            self._record_classification(Ternary.ABSENT)
            self._finish_pixel_job(index, Ternary.ABSENT)
            return True
        self._phase_cover = (index, stack)
        self._record_classification(Ternary.UNDECIDED)
        self._active_pixels.appendleft(index)
        return True

    def _process_pixel_job_inner(
        self,
        index: int,
        *,
        max_boxes: int | None = None,
        deadline: float | None = None,
        job_position: int,
        active_queue_length: int,
    ) -> int:
        if self._trig_phase_proof is not None:
            if (
                (max_boxes is None or max_boxes >= 1)
                and (deadline is None or monotonic() <= deadline)
                and self._advance_phase_cover(index)
            ):
                return 1
            if self._phase_cover is not None and self._phase_cover[0] == index:
                self._active_pixels.appendleft(index)
                return 0
        witness_processed = 0
        for eligible, kind in (
            (self._interactive, "cheap"),
            (self._exact_pixel_eligible, "exact"),
            (self._lcm_section_eligible, "lcm"),
            (self._joint_point_eligible, "joint"),
        ):
            if not eligible:
                continue
            attempted = (
                self._cheap_pixel_attempted
                if kind == "cheap"
                else self._exact_pixel_attempted
                if kind == "exact"
                else self._lcm_section_attempted
                if kind == "lcm"
                else self._joint_point_attempted
            )
            if index in attempted:
                continue
            owner_region = self._pixel_job_regions.get(index)
            if owner_region is None:
                owner_region = _Region(
                    index % self.width,
                    index % self.width + 1,
                    index // self.width,
                    index // self.width + 1,
                )
            if not owner_region.is_pixel and (
                kind != "exact" or not self._is_axis_strip(owner_region)
            ):
                continue
            if kind == "exact" and all(
                lo == hi
                for lo, hi in (
                    self._x_edges[owner_region.x0],
                    self._x_edges[owner_region.x1],
                    self._y_edges[owner_region.y0],
                    self._y_edges[owner_region.y1],
                )
            ):
                continue
            if (max_boxes is not None and witness_processed >= max_boxes) or (
                deadline is not None and monotonic() > deadline
            ):
                self._active_pixels.append(index)
                return witness_processed
            witness_processed += 1
            marker = self._classification_record_marker()
            context = (
                _ClassificationTraceContext(
                    owner_region.x0,
                    owner_region.x1,
                    self.height - owner_region.y1,
                    self.height - owner_region.y0,
                    0,
                    None,
                    job_position,
                    0,
                    active_queue_length,
                )
                if self._record_classification_boxes
                else None
            )
            if kind in ("cheap", "exact"):
                try:
                    if kind == "cheap":
                        state = self._classify_cheap_pixel(owner_region, context)
                    else:
                        x, y = self._region_intervals(owner_region)
                        wx, wy = self._region_witness_intervals(owner_region)
                        state = (
                            Ternary.ABSENT
                            if self._try_exact_pixel_absence(owner_region, x, y, wx, wy)
                            else Ternary.UNDECIDED
                        )
                except BaseException:
                    # The active queue relinquished this owner before dispatch.
                    # Its original pending box and unspent stage remain intact.
                    self._active_pixels.appendleft(index)
                    raise
                attempted.add(index)  # A raised/interrupted call remains retryable.
            else:
                try_pixel = (
                    self._try_lcm_pixel
                    if kind == "lcm"
                    else self._try_joint_point_pixel
                )
                try:
                    state = (
                        Ternary.PRESENT
                        if try_pixel(owner_region, context)
                        else Ternary.UNDECIDED
                    )
                except BaseException:
                    # Dispatch owns the one entry removed by the active drain.
                    # The helper leaves this failed stage unspent for retry.
                    self._active_pixels.appendleft(index)
                    raise
            if state != Ternary.UNDECIDED:
                old_pending = self._pixel_jobs.pop(index, [])
                self._pending_pixel_boxes -= len(old_pending)
                self._pixel_jobs_with_unresolved_boxes.discard(index)
                cleared = self._finish_pixel_job(index, state)
                self._record_classification_clearance(
                    self._classification_record_since(marker), cleared
                )
                return witness_processed
            if (max_boxes is not None and witness_processed >= max_boxes) or (
                deadline is not None and monotonic() > deadline
            ):
                pending_root = self._pixel_jobs[index]
                if (
                    self._interactive
                    and owner_region.is_pixel
                    and len(pending_root) == 1
                    and pending_root[0].depth == 0
                ):
                    # Keep finite spent stages moving toward the first root;
                    # each still consumes its own quantum. Preserve the box.
                    self._active_pixels.appendleft(index)
                else:
                    self._active_pixels.append(index)
                return witness_processed
        self._phase_cover_spent.discard(index)
        pending = self._pixel_jobs.pop(index, [])
        self._pending_pixel_boxes -= len(pending)
        # A pixel is absent only if every sub-box is absent. Preserve an
        # exhausted undecided child when a budgeted job yields and rotates.
        unresolved = index in self._pixel_jobs_with_unresolved_boxes
        self._pixel_jobs_with_unresolved_boxes.discard(index)
        processed = witness_processed
        last_record_index = None
        col = index % self.width
        row = index // self.width
        owner: _Region | None = None
        if self._record_classification_boxes:
            owner = self._pixel_job_regions.get(index)
            if owner is None:
                owner = _Region(col, col + 1, row, row + 1)

        def classify(box: _Box, box_queue_length: int) -> Ternary:
            nonlocal last_record_index
            witness_x, witness_y = _box_witness_intervals(box)
            record_marker = self._classification_record_marker()
            state = self._classify_box(
                box.x,
                box.y,
                allow_existence_proof=True,
                witness_x=witness_x,
                witness_y=witness_y,
                profile_source="pixel_box",
                pixel_job_index=index,
                trace_context=(
                    _ClassificationTraceContext(
                        owner.x0,
                        owner.x1,
                        self.height - owner.y1,
                        self.height - owner.y0,
                        box.depth,
                        None,
                        job_position,
                        box_queue_length - 1,
                        box_queue_length,
                    )
                    if self._record_classification_boxes and owner is not None
                    else None
                ),
            )
            last_record_index = self._classification_record_since(record_marker)
            return state

        def split(box: _Box) -> list[_Box]:
            return _split_box(box, self.ops, dependency=self._formula_dependency)

        def subdivided() -> None:
            self._pixel_box_subdivisions += 1

        def on_present() -> None:
            self._finish_pixel_job(index, Ternary.PRESENT)

        step = refine_pixel_boxes(
            pending,
            processed=processed,
            unresolved=unresolved,
            max_boxes=max_boxes,
            deadline=deadline,
            limits=self,
            clock=lambda: monotonic(),
            classify=classify,
            split=split,
            subdivided=subdivided,
            on_present=on_present,
        )
        processed, unresolved = step.processed, step.unresolved
        if step.present:
            return processed

        if pending:
            self._pixel_jobs[index] = pending
            self._pending_pixel_boxes += len(pending)
            if unresolved:
                self._pixel_jobs_with_unresolved_boxes.add(index)
            self._active_pixels.append(index)
        elif unresolved:
            self._finish_pixel_job(index, Ternary.UNDECIDED)
        else:
            cleared = self._finish_pixel_job(index, Ternary.ABSENT)
            self._record_classification_clearance(last_record_index, cleared)
        return processed

    def _guarded_tile_strip(
        self, index: int, domain: _CInterval, inward: _CInterval
    ) -> _GuardedExplicit:
        # Tupper §4.5: the fixed plan and raster make each input column
        # (or row) identify both edge pairs across tiles. Only whole pixels
        # use this path. Output and guard decisions remain per pixel.
        strips = self._guarded_strips
        plan = self._guarded_pixel_plan
        assert strips is not None and plan is not None
        cached = strips.get(index)
        if cached is not None:
            strips.move_to_end(index)
            return cached
        certificate = _guarded_explicit_enclosures(plan, domain, inward, self.ops)
        if len(strips) >= _GUARDED_STRIP_LIMIT:
            strips.popitem(last=False)
        strips[index] = certificate
        return certificate

    def _classify_cheap_pixel(
        self,
        region: _Region,
        context: _ClassificationTraceContext | None,
        *,
        source: str = "cheap_pixel",
        guarded_strip_index: int | None = None,
    ) -> Ternary:
        x, y = self._region_intervals(region)
        wx, wy = self._region_witness_intervals(region)
        return self._classify_box(
            x,
            y,
            allow_existence_proof=True,
            witness_x=wx,
            witness_y=wy,
            allow_mod_phase_section_absence=False,
            cheap_only=True,
            guarded_strip_index=guarded_strip_index,
            profile_source=source,
            trace_context=context,
        )

    def _cheap_box_state(
        self,
        x: _CInterval,
        y: _CInterval,
        proof_x: _CInterval,
        proof_y: _CInterval,
        can_prove_existence: bool,
    ) -> tuple[Ternary, str]:
        # Tupper 4.2.4-4.2.6: only a whole outer-box false result proves absence;
        # existence requires a contained witness with original guards/continuity.
        negative_base = self.formula.negative_constant_base_exponential()
        if negative_base is not None:
            state = _classify_negative_constant_base_exponential_box(
                negative_base,
                x,
                y,
                proof_x,
                proof_y,
                self.ops,
                can_prove_existence,
            )
            self._record_classification(state)
            return state, f"negative_base_exponential_{state.name.lower()}"
        relation = _proofs._formula_relation(
            self.formula, x, y, self.ops, preview=True,
            exclusions=self._alternative_exclusions,
        )
        if _bool_is_false(relation):
            self._direct_absent_classifications += 1
            return Ternary.ABSENT, "relation_absent"
        if can_prove_existence:
            if _bool_is_true(relation) or _bool_is_true(
                _proofs._formula_relation(
                    self.formula,
                    proof_x,
                    proof_y,
                    self.ops,
                    preview=True,
                    exclusions=self._alternative_exclusions,
                )
            ):
                self._direct_present_classifications += 1
                return Ternary.PRESENT, "proof_relation_present"
            # Tupper 4.2.4: after an inconclusive interval pixel test, an
            # existing contained full-formula sample proves this pixel only.
            if self.formula.supports_early_subpixel_sample_solution():
                start = perf_counter()
                solution = _witnesses._formula_has_subpixel_sample_solution(
                    self.formula, proof_x, proof_y, self.ops
                )
                self._record_phase_elapsed(
                    "subpixel_sample_solution", perf_counter() - start
                )
                if solution:
                    self._semantic_chart_proofs += 1
                    self._subpixel_sample_proofs += 1
                    return Ternary.PRESENT, "subpixel_sample_solution_present"
            for equation in _witnesses._formula_sign_change_relations(
                self.formula,
                proof_x,
                proof_y,
                self.ops,
                cheap=True,
            ):
                if _relation_has_noncontinuous_gcd(
                    equation, proof_x, proof_y, self.ops
                ):
                    continue
                proof, _ = self._semantic_chart_attempt(equation, proof_x, proof_y)
                if proof != _SignChangeProofKind.NONE:
                    self._semantic_chart_proofs += 1
                    if proof == _SignChangeProofKind.SALIENT_SAMPLE:
                        self._salient_residual_sample_proofs += 1
                        return Ternary.PRESENT, "semantic_salient_sign_change_present"
                    return Ternary.PRESENT, "semantic_sign_change_present"
        # Conditional shared-predicate proof, not an existential Boolean fact.
        # This runs only after existing cheap decisions, retaining one receipt
        # and the caller's original outer cover and inward witness bounds.
        if not self._guarded_gcd_ray_plan_checked:
            self._guarded_gcd_ray_plan = _guarded_gcd_ray_plan(self.formula, self.ops)
            self._guarded_gcd_ray_plan_checked = True
        if self._guarded_gcd_ray_plan is not None:
            ray_state = _guarded_gcd_ray_formula_state(
                self._guarded_gcd_ray_plan,
                x,
                y,
                proof_x,
                proof_y,
                self.ops,
                can_prove_existence,
            )
            if ray_state is not None:
                self._record_classification(ray_state)
                return ray_state, f"guarded_gcd_ray_{ray_state.name.lower()}"
        plan = self._guarded_pixel_plan
        if plan is not None and can_prove_existence:
            domain, inward = (x, proof_x) if plan.input_axis == "x" else (y, proof_y)
            certificate = _guarded_explicit_enclosures(plan, domain, inward, self.ops)
            state = _guarded_explicit_state(
                plan, certificate, x, y, proof_x, proof_y, self.ops
            )
            if state != Ternary.UNDECIDED:
                self._record_classification(state)
                return state, f"guarded_explicit_{state.name.lower()}"
        self._undecided_classifications += 1
        return Ternary.UNDECIDED, "undecided"

    def _classify_box(
        self,
        x: _CInterval,
        y: _CInterval,
        *,
        allow_existence_proof: bool,
        cheap_only: bool = False,
        whole_cover_preview: bool = False,
        allow_mod_phase_section_absence: bool = True,
        witness_x: _CInterval | None = None,
        witness_y: _CInterval | None = None,
        profile_source: str = "classify",
        defer_optional_pieces: bool = False,
        defer_shared_floor_cases: bool = False,
        trace_context: _ClassificationTraceContext | None = None,
        phase_region_attempt: _PhaseRegionAttempt | None = None,
        guarded_strip_index: int | None = None,
        pixel_job_index: int | None = None,
    ) -> Ternary:
        start = perf_counter()
        fallback_chart_subdivisions_start = self._fallback_chart_subdivisions
        probe = (
            self.ops.begin_classification_probe()
            if self._should_record_classification_box()
            else None
        )
        state: Ternary | None = None
        proof_path: str | None = None
        live_phase_alternatives: int | None = None
        try:
            proof_x = x if witness_x is None else self.ops.intersect(x, witness_x)
            proof_y = y if witness_y is None else self.ops.intersect(y, witness_y)
            has_witness = not self.ops.is_empty(proof_x) and not self.ops.is_empty(
                proof_y
            )
            can_prove_existence = allow_existence_proof and has_witness
            if (
                self._sign_union is not None
                and profile_source in ("cheap_pixel", "pixel_box")
                and self.undefined_point_mode == UNDEFINED_POINT_MODE_STRICT
                and can_prove_existence and not whole_cover_preview
                and self.max_subdivision_depth is None
            ):
                result = _union_pixel(self._sign_union, x, y, proof_x, proof_y, self.ops)
                if result is not None and (
                    result != Ternary.UNDECIDED
                    or cheap_only
                    or (1 / 65536 < x.hi - x.lo <= 2 and 1 / 65536 < y.hi - y.lo <= 2)
                ):
                    state = result
                    self._record_classification(state)
                    proof_path = f"sign_union_{state.name.lower()}"
                    return state
            if self._sector_chords is not None and profile_source in (
                "region", "region_pixel", "region_probe", "early_region_preflight",
                "cheap_pixel", "cheap_region_pixel", "pixel_box",
            ):
                witness = can_prove_existence and not whole_cover_preview
                result = self._sector_chords.classify(
                    x, y, proof_x if witness else None, proof_y if witness else None
                )
                if result is not None and (
                    result != Ternary.UNDECIDED or profile_source != "pixel_box"
                ):
                    state = result
                    self._record_classification(state)
                    proof_path = f"sector_chords_{state.name.lower()}"
                    return state
            plan = (
                self._projected_sum or self._remainder_waves or self._polar_remainder
                or self._radial_comparison or self._shared_comparison or self._radial_levels
            )
            if plan is not None and profile_source in (
                "region", "region_pixel", "cheap_pixel", "cheap_region_pixel",
                "early_region_preflight", "region_probe", "pixel_box",
            ):
                witness = can_prove_existence and not whole_cover_preview
                result = plan.classify(
                    x, y, proof_x if witness else None, proof_y if witness else None
                )
                if result == Ternary.PRESENT and not has_witness:
                    result = Ternary.UNDECIDED
                min_width = 1 / 512 if self._projected_sum is not None else 1 / 65536
                if isinstance(plan, _ContinuousEquality) and plan.exclusion is not None:
                    # Near a cancelling diagonal, let the derivative sign
                    # stabilize on a smaller box before rich refinement.
                    min_width = 2**-26
                if isinstance(plan, _CrossedRemainders):
                    # Near small periods the cheap quotient ranges may
                    # still span many integers. Split before rich search.
                    min_width = 2**-28
                if result is not None and (
                    result != Ternary.UNDECIDED
                    or profile_source != "pixel_box"
                    # On a miss, let ordinary subdivision shrink the
                    # enclosure before trying rich refinement.
                    # Keep the fallback for finite budgets and small boxes.
                    or (
                        self.max_subdivision_depth is None
                        and min_width < x.hi - x.lo <= 2
                        and min_width < y.hi - y.lo <= 2
                    )
                ):
                    state = result
                    self._record_classification(state)
                    family = (
                        "projected_sum" if self._projected_sum is not None
                        else "polar_remainder" if self._polar_remainder is not None
                        else "radial_levels" if self._radial_levels is not None
                        else "shared_comparison" if self._shared_comparison is not None
                        else "radial" if self._radial_comparison is not None else "remainder_waves"
                    )
                    proof_path = f"{family}_{state.name.lower()}"
                    return state
            if self._cosine_sections is not None and profile_source in (
                "region", "region_pixel", "cheap_pixel", "cheap_region_pixel",
                "early_region_preflight",
            ):
                self.ops.cooperate()
                inner = None
                if can_prove_existence and not whole_cover_preview:
                    inner = (proof_x.lo, proof_x.hi, proof_y.lo, proof_y.hi)
                state = self._cosine_sections.classify((x.lo, x.hi, y.lo, y.hi), inner)
                if state is not None:
                    if state == Ternary.PRESENT and not has_witness:
                        state = Ternary.UNDECIDED
                    self._record_classification(state)
                    proof_path = f"cosine_sections_{state.name.lower()}"
                    return state
            if profile_source in ("region", "region_pixel"):
                # Tupper §4.4.1. Only a uniform outer bound settles a region.
                # Split a miss or hand the original pixel to rich refinement.
                bound = None
                if self._sine_region_plan is not None:
                    bound = _sine_region_bound(self._sine_region_plan, x, y, self.ops)
                    family = "sine"
                elif self._wave_region_plan is not None:
                    bound = _wave_region_bound(self._wave_region_plan, x, y, self.ops)
                    family = "wave"
                elif self._staggered_grid is not None:
                    bound = _grid_region_bound(self._staggered_grid, x, y, self.ops)
                    family = "staggered"
                elif self._sign_union is not None:
                    bound = _union_region_bound(self._sign_union, x, y, self.ops)
                    family = "sign_union"
                if bound is not None:
                    direct = _cells.interval_cell_state(bound, has_witness=has_witness)
                    if direct is _cells.BoxClassificationState.ABSENT:
                        state = Ternary.ABSENT
                    elif direct is _cells.BoxClassificationState.PRESENT:
                        state = Ternary.PRESENT
                    else:
                        state = Ternary.UNDECIDED
                    self._record_classification(state)
                    proof_path = f"{family}_region_{state.name.lower()}"
                    return state
            if self._trig_phase_proof is not None:
                phase = self._trig_phase_proof
                wx = proof_x if can_prove_existence and not whole_cover_preview else None
                wy = proof_y if can_prove_existence and not whole_cover_preview else None
                owner = self._inflight_pixel_job
                if (
                    profile_source == "cheap_pixel"
                    and owner is not None
                    and not self._record_classification_boxes
                    and not (self._pending_regions or self._next_regions or self._region_probes)
                    and owner not in self._pixel_job_regions
                    and self.max_subdivision_depth != 0
                ):
                    state, certificate = phase.classify_with_certificate(x, y, wx, wy)
                    self._phase_cover_parent = (
                        (owner, certificate) if certificate is not None else None
                    )
                elif phase_region_attempt is not None:
                    state, phase_region_attempt.certificate = (
                        phase.classify_with_certificate(
                            x, y, wx, wy, region_parent=phase_region_attempt.parent
                        )
                    )
                elif (
                    profile_source == "pixel_box"
                    and not cheap_only
                    and not whole_cover_preview
                    and phase.supports_alternative_pruning
                ):
                    state, certificate = phase.classify_with_certificate(
                        x, y, wx, wy, tighten_phase_range=True
                    )
                    live_phase_alternatives = phase.active_alternatives(
                        certificate, x, y
                    )
                else:
                    state = phase.classify(x, y, wx, wy)
                # On a miss, preserve normal subdivision and then queue
                # unresolved original pixels for the rich fallback.
                phase_region = profile_source in (
                    "region", "region_pixel", "region_probe",
                )
                if phase_region and state is None:
                    state = Ternary.UNDECIDED
                if state in (Ternary.PRESENT, Ternary.ABSENT) or (
                    state == Ternary.UNDECIDED
                    and (whole_cover_preview or cheap_only or phase_region)
                ):
                    assert state is not None
                    self._record_classification(state)
                    proof_path = f"trig_phase_{state.name.lower()}"
                    return state
                state = None  # The ordinary rich classifier is the fallback.
            if whole_cover_preview:
                relation = _proofs._formula_relation(
                    self.formula, x, y, self.ops, preview=True,
                    exclusions=self._alternative_exclusions,
                )
                state = (
                    Ternary.ABSENT
                    if _bool_is_false(relation)
                    else Ternary.PRESENT
                    if has_witness and _bool_is_true(relation)
                    else Ternary.UNDECIDED
                )
                self._record_classification(state)
                proof_path = f"whole_cover_preview_{state.name.lower()}"
                return state
            if guarded_strip_index is not None:
                plan = self._guarded_pixel_plan
                assert plan is not None and cheap_only and allow_existence_proof
                domain, inward = (x, proof_x) if plan.input_axis == "x" else (y, proof_y)
                certificate = self._guarded_tile_strip(guarded_strip_index, domain, inward)
                state = _guarded_explicit_state(
                    plan, certificate, x, y, proof_x, proof_y, self.ops
                )
                self._record_classification(state)
                proof_path = f"guarded_explicit_{state.name.lower()}"
                return state
            if cheap_only:
                state, proof_path = self._cheap_box_state(
                    x,
                    y,
                    proof_x,
                    proof_y,
                    can_prove_existence,
                )
                return state
            dense_rational_state = self.formula.dense_rational_state
            if dense_rational_state == Ternary.ABSENT:
                self._direct_absent_classifications += 1
                state = Ternary.ABSENT
                proof_path = "dense_rational_absent"
                return state
            if (
                dense_rational_state == Ternary.PRESENT
                and proof_x.lo < proof_x.hi
                and proof_y.lo < proof_y.hi
            ):
                self._direct_present_classifications += 1
                state = Ternary.PRESENT
                proof_path = "dense_rational_present"
                return state

            gcd_ray_state = _gcd_xy_greater_than_constant_formula_state(
                self.formula,
                x,
                y,
                proof_x,
                proof_y,
                self.ops,
                can_prove_existence,
            )
            if gcd_ray_state is not None:
                self._record_classification(gcd_ray_state)
                state = gcd_ray_state
                proof_path = (
                    "gcd_primitive_ray_present"
                    if state == Ternary.PRESENT
                    else "gcd_primitive_ray_absent"
                )
                return state

            negative_base = self.formula.negative_constant_base_exponential()
            if negative_base is not None:
                state = _classify_negative_constant_base_exponential_box(
                    negative_base,
                    x,
                    y,
                    proof_x,
                    proof_y,
                    self.ops,
                    can_prove_existence,
                )
                proof_path = f"negative_base_exponential_{state.name.lower()}"
                self._record_classification(state)
                return state

            if self.formula.is_x_power_x_relation():
                state = _classify_x_power_x_box(
                    x,
                    y,
                    proof_x,
                    proof_y,
                    self.ops,
                    can_prove_existence,
                )
                proof_path = f"x_power_x_{state.name.lower()}"
                self._record_classification(state)
                return state

            # Existence proofs must witness the represented box, not the
            # outward-rounded enclosure used for interval inclusion.
            early_mod_phase_solution = (
                can_prove_existence
                and _witnesses._formula_supports_mod_phase_solution(
                    self.formula, self.ops
                )
            )
            periodic_phase_sample_solution = (
                can_prove_existence
                and self.formula.supports_periodic_phase_sample_solution()
            )
            defer_periodic_phase_sample = (
                periodic_phase_sample_solution
                and self.formula.defers_periodic_phase_sample_solution()
            )
            if early_mod_phase_solution:
                # Tupper 4.2.3-4.2.6: perform the interval pixel test before
                # applying a subpixel existence witness. Keep this pass free
                # of recursive absence searches so a cheap positive witness
                # can precede those optional exhaustive tests.
                direct_relation_start = perf_counter()
                direct_relation = _proofs._formula_relation(
                    self.formula,
                    x,
                    y,
                    self.ops,
                    allow_periodic_absence=False,
                    allow_deep_periodic_absence=False,
                    allow_mod_phase_section_absence=False,
                    live_phase_alternatives=live_phase_alternatives,
                    exclusions=self._alternative_exclusions,
                )
                self._record_phase_elapsed(
                    "direct_relation_eval",
                    perf_counter() - direct_relation_start,
                )
                if _bool_is_false(direct_relation):
                    self._direct_absent_classifications += 1
                    state = Ternary.ABSENT
                    proof_path = "relation_absent"
                    return state
                if has_witness and _bool_is_true(direct_relation):
                    self._direct_present_classifications += 1
                    state = Ternary.PRESENT
                    proof_path = "relation_present"
                    return state
            if periodic_phase_sample_solution and not defer_periodic_phase_sample:
                sample_state = self._classify_periodic_phase_sample(proof_x, proof_y)
                if sample_state != Ternary.UNDECIDED:
                    state = sample_state
                    proof_path = "periodic_phase_sample_present"
                    return state
            if early_mod_phase_solution:
                mod_phase_start = perf_counter()
                mod_phase_solution = _witnesses._formula_has_mod_phase_solution(
                    self.formula,
                    proof_x,
                    proof_y,
                    self.ops,
                )
                self._record_phase_elapsed(
                    "mod_phase_solution",
                    perf_counter() - mod_phase_start,
                )
                if mod_phase_solution:
                    self._semantic_chart_proofs += 1
                    self._mod_phase_chart_proofs += 1
                    state = Ternary.PRESENT
                    proof_path = "early_mod_phase_solution_present"
                    return state

            section_samples = (
                _SectionSamples(proof_x, proof_y) if can_prove_existence else None
            )
            relation_start = perf_counter()
            relation = _proofs._formula_relation(
                self.formula,
                x,
                y,
                self.ops,
                allow_periodic_absence=can_prove_existence,
                allow_deep_periodic_absence=can_prove_existence,
                section_samples=section_samples,
                allow_mod_phase_section_absence=allow_mod_phase_section_absence,
                defer_optional_pieces=defer_optional_pieces,
                defer_shared_floor_cases=defer_shared_floor_cases,
                live_phase_alternatives=live_phase_alternatives,
                exclusions=self._alternative_exclusions,
            )
            self._record_phase_elapsed("relation_eval", perf_counter() - relation_start)
            direct_state = _cells.interval_cell_state(relation, has_witness=has_witness)
            if direct_state is _cells.BoxClassificationState.ABSENT:
                self._direct_absent_classifications += 1
                state = Ternary.ABSENT
                proof_path = "relation_absent"
                return state
            if direct_state is _cells.BoxClassificationState.PRESENT:
                self._direct_present_classifications += 1
                state = Ternary.PRESENT
                proof_path = "relation_present"
                return state
            if (
                can_prove_existence
                and _witnesses._formula_floor_coordinate_square_has_solution(
                    self.formula,
                    proof_x,
                    proof_y,
                    self.ops,
                )
            ):
                self._semantic_chart_proofs += 1
                state = Ternary.PRESENT
                proof_path = "floor_coordinate_square_present"
                return state
            if can_prove_existence:
                gcd_section_state = _gcd_x_one_formula_state(
                    self.formula,
                    proof_x,
                    proof_y,
                    self.ops,
                )
                if gcd_section_state == Ternary.PRESENT:
                    self._semantic_chart_proofs += 1
                    state = Ternary.PRESENT
                    proof_path = "gcd_rational_section_present"
                    return state
            if can_prove_existence and (proof_x is not x or proof_y is not y):
                relation_start = perf_counter()
                proof_relation = _proofs._formula_relation(
                    self.formula,
                    proof_x,
                    proof_y,
                    self.ops,
                    allow_periodic_absence=True,
                    allow_deep_periodic_absence=True,
                    section_samples=section_samples,
                    exclusions=self._alternative_exclusions,
                )
                self._record_phase_elapsed(
                    "proof_relation_eval", perf_counter() - relation_start
                )
                # False on a contained rectangle says nothing about the
                # rest of the covering box (Tupper 4.2.5).
                if _bool_is_true(proof_relation):
                    self._direct_present_classifications += 1
                    state = Ternary.PRESENT
                    proof_path = "proof_relation_present"
                    return state
            subpixel_sample_attempted = False
            if (
                can_prove_existence
                and self.formula.supports_early_subpixel_sample_solution()
            ):
                subpixel_sample_attempted = True
                subpixel_start = perf_counter()
                subpixel_solution = _witnesses._formula_has_subpixel_sample_solution(
                    self.formula,
                    proof_x,
                    proof_y,
                    self.ops,
                )
                self._record_phase_elapsed(
                    "subpixel_sample_solution",
                    perf_counter() - subpixel_start,
                )
                if subpixel_solution:
                    self._semantic_chart_proofs += 1
                    self._subpixel_sample_proofs += 1
                    state = Ternary.PRESENT
                    proof_path = "subpixel_sample_solution_present"
                    return state
            affine_absence = False
            if can_prove_existence:
                affine_start = perf_counter()
                affine_absence = (
                    _witnesses._formula_has_affine_periodic_section_absence(
                        self.formula,
                        x,
                        y,
                        self.ops,
                    )
                )
                self._record_phase_elapsed(
                    "affine_periodic_absence",
                    perf_counter() - affine_start,
                )
            if affine_absence:
                self._direct_absent_classifications += 1
                state = Ternary.ABSENT
                proof_path = "affine_periodic_absence"
                return state
            if can_prove_existence:
                sign_change_relations = _witnesses._formula_sign_change_relations(
                    self.formula,
                    proof_x,
                    proof_y,
                    self.ops,
                )
            else:
                sign_change_relations = ()
            for sign_change_relation in sign_change_relations:
                if _relation_has_noncontinuous_gcd(
                    sign_change_relation,
                    proof_x,
                    proof_y,
                    self.ops,
                ):
                    # A variable GCD has no continuity chart on this box, so
                    # it cannot support a sign-change existence proof.
                    continue
                profile_relation_index = (
                    self.formula.sign_change_relation_branch_index(sign_change_relation)
                    if self.ops.phase_profile_enabled()
                    else None
                )
                proof_source = self._sign_change_solution_source(
                    sign_change_relation,
                    proof_x,
                    proof_y,
                    profile_relation_index=profile_relation_index,
                )
                if proof_source in {
                    _SignChangeProofSource.SEMANTIC_CHART,
                    _SignChangeProofSource.SEMANTIC_SALIENT_CHART,
                }:
                    self._semantic_chart_proofs += 1
                    if proof_source == _SignChangeProofSource.SEMANTIC_SALIENT_CHART:
                        self._salient_residual_sample_proofs += 1
                    state = Ternary.PRESENT
                    proof_path = (
                        "semantic_salient_sign_change_present"
                        if proof_source == _SignChangeProofSource.SEMANTIC_SALIENT_CHART
                        else "semantic_sign_change_present"
                    )
                    return state
                if proof_source in {
                    _SignChangeProofSource.FALLBACK_CHART,
                    _SignChangeProofSource.FALLBACK_SALIENT_CHART,
                }:
                    self._fallback_chart_proofs += 1
                    if proof_source == _SignChangeProofSource.FALLBACK_SALIENT_CHART:
                        self._salient_residual_sample_proofs += 1
                    state = Ternary.PRESENT
                    proof_path = (
                        "fallback_salient_sign_change_present"
                        if proof_source == _SignChangeProofSource.FALLBACK_SALIENT_CHART
                        else "fallback_sign_change_present"
                    )
                    return state
            if defer_periodic_phase_sample:
                sample_state = self._classify_periodic_phase_sample(proof_x, proof_y)
                if sample_state != Ternary.UNDECIDED:
                    state = sample_state
                    proof_path = "periodic_phase_sample_present"
                    return state
            mod_phase_solution = False
            if can_prove_existence and not early_mod_phase_solution:
                mod_phase_start = perf_counter()
                mod_phase_solution = _witnesses._formula_has_mod_phase_solution(
                    self.formula,
                    proof_x,
                    proof_y,
                    self.ops,
                )
                self._record_phase_elapsed(
                    "mod_phase_solution",
                    perf_counter() - mod_phase_start,
                )
            if mod_phase_solution:
                self._semantic_chart_proofs += 1
                self._mod_phase_chart_proofs += 1
                state = Ternary.PRESENT
                proof_path = "mod_phase_solution_present"
                return state
            subpixel_solution = False
            if can_prove_existence and not subpixel_sample_attempted:
                subpixel_start = perf_counter()
                subpixel_solution = _witnesses._formula_has_subpixel_sample_solution(
                    self.formula,
                    proof_x,
                    proof_y,
                    self.ops,
                )
                self._record_phase_elapsed(
                    "subpixel_sample_solution",
                    perf_counter() - subpixel_start,
                )
            if subpixel_solution:
                self._semantic_chart_proofs += 1
                self._subpixel_sample_proofs += 1
                state = Ternary.PRESENT
                proof_path = "subpixel_sample_solution_present"
                return state
            # Tupper 4.2.4/4.2.5: a sample suggested by an unfinished absence
            # cover is only a candidate. Validate the full formula inside the
            # represented box; relation-local truth or outer rounding is not
            # a presence proof. Pay for these samples only after existing proofs
            # fail, with one bounded list owned by this classification.
            if section_samples is not None and section_samples.midpoints:
                sample_start = perf_counter()
                try:
                    if _section_samples_have_solution(
                        self.formula,
                        proof_x,
                        proof_y,
                        self.ops,
                        chain(
                            section_samples.midpoints, section_samples.boundary_points
                        ),
                    ):
                        self._semantic_chart_proofs += 1
                        self._subpixel_sample_proofs += 1
                        state = Ternary.PRESENT
                        proof_path = "section_frontier_sample_present"
                        return state
                finally:
                    self._record_phase_elapsed(
                        "section_frontier_sample", perf_counter() - sample_start
                    )
            if (
                pixel_job_index is not None
                and self._equality_absence_plan is not None
                and pixel_job_index not in self._equality_absence_attempted
            ):
                self._equality_absence_attempted.add(pixel_job_index)
                absence_start = perf_counter()
                try:
                    if _equality_cover_is_absent(
                        self._equality_absence_plan, x, y, self.ops
                    ):
                        self._direct_absent_classifications += 1
                        state = Ternary.ABSENT
                        proof_path = "equality_monotonic_absent"
                        return state
                finally:
                    self._record_phase_elapsed(
                        "equality_monotonic_absence", perf_counter() - absence_start
                    )
            if can_prove_existence and witness_x is not None and witness_y is not None:
                exact_start = perf_counter()
                try:
                    exact_point = _exact_rational_equality_witness(
                        self.formula, proof_x, proof_y
                    )
                    if exact_point.point is not None:
                        self._semantic_chart_proofs += 1
                        self._subpixel_sample_proofs += 1
                        state = Ternary.PRESENT
                        proof_path = "exact_rational_equality_point_present"
                        return state
                finally:
                    self._record_phase_elapsed(
                        "exact_rational_equality_point", perf_counter() - exact_start
                    )
            if can_prove_existence and witness_x is not None and witness_y is not None:
                oblique_start = perf_counter()
                try:
                    oblique_point = _exact_rational_affine_witness(
                        self.formula, proof_x, proof_y
                    )
                    if oblique_point.point is not None:
                        self._semantic_chart_proofs += 1
                        self._subpixel_sample_proofs += 1
                        state = Ternary.PRESENT
                        proof_path = "exact_oblique_rational_point_present"
                        return state
                finally:
                    self._record_phase_elapsed(
                        "exact_oblique_rational_point", perf_counter() - oblique_start
                    )
            self._undecided_classifications += 1
            state = Ternary.UNDECIDED
            proof_path = "undecided"
            return state
        finally:
            try:
                duration_seconds = perf_counter() - start
                self._record_phase_elapsed("classify_box", duration_seconds)
            finally:
                # Profiling failure must not poison the retained owner's retry.
                if probe is not None:
                    self.ops.end_classification_probe(probe)
            if state is not None:
                self._record_classification_box(
                    profile_source,
                    x,
                    y,
                    allow_existence_proof=allow_existence_proof,
                    witness_x=witness_x,
                    witness_y=witness_y,
                    state=state,
                    allow_mod_phase_section_absence=allow_mod_phase_section_absence,
                    start_seconds=start - self._classification_trace_origin,
                    duration_seconds=duration_seconds,
                    trace_context=trace_context,
                    proof_path=proof_path,
                    probe=probe,
                    fallback_chart_subdivisions=(
                        self._fallback_chart_subdivisions
                        - fallback_chart_subdivisions_start
                    ),
                )

    def _classify_subpixel_point_sample(
        self,
        x: _CInterval,
        y: _CInterval,
    ) -> Ternary:
        start = perf_counter()
        try:
            if self.ops.is_empty(x) or self.ops.is_empty(y):
                return Ternary.UNDECIDED
            for x_value, y_value in _subpixel_point_samples(x, y):
                if _witnesses._formula_point_sample_satisfies(
                    self.formula, self.ops, x_value, y_value
                ):
                    self._semantic_chart_proofs += 1
                    self._subpixel_sample_proofs += 1
                    return Ternary.PRESENT
            return Ternary.UNDECIDED
        finally:
            self._record_phase_elapsed(
                "early_subpixel_point_sample", perf_counter() - start
            )

    def _classify_periodic_phase_sample(
        self,
        x: _CInterval,
        y: _CInterval,
    ) -> Ternary:
        start = perf_counter()
        try:
            if _witnesses._formula_has_periodic_phase_sample_solution(
                self.formula, x, y, self.ops
            ):
                self._semantic_chart_proofs += 1
                self._periodic_phase_chart_proofs += 1
                return Ternary.PRESENT
            return Ternary.UNDECIDED
        finally:
            self._record_phase_elapsed("periodic_phase_sample", perf_counter() - start)

    def _record_classification(self, state: Ternary) -> None:
        if state == Ternary.PRESENT:
            self._direct_present_classifications += 1
        elif state == Ternary.ABSENT:
            self._direct_absent_classifications += 1
        else:
            self._undecided_classifications += 1

    def _sign_change_solution_source(
        self,
        relation: _Relation,
        x: _CInterval,
        y: _CInterval,
        *,
        profile_relation_index: int | None = None,
    ) -> _SignChangeProofSource:
        start = perf_counter()
        source: _SignChangeProofSource | None = None
        try:
            source = self._sign_change_solution_source_inner(relation, x, y)
            return source
        finally:
            elapsed = perf_counter() - start
            self._record_phase_elapsed("sign_change_solution", elapsed)
            if profile_relation_index is not None:
                branch_name = f"sign_change_solution_branch_{profile_relation_index}"
                self._record_phase_elapsed(branch_name, elapsed)
                if source is not None:
                    self._record_phase_elapsed(
                        f"{branch_name}_{source.name.lower()}",
                        elapsed,
                    )

    def _semantic_chart_attempt(
        self,
        relation: _Relation,
        x: _CInterval,
        y: _CInterval,
    ) -> tuple[_SignChangeProofKind, bool]:
        charts = _semantic_residual_charts(relation, x, y, self.ops)
        proof = _best_chart_sign_change_proof(relation, self.ops, charts)
        return proof, bool(charts)

    def _sign_change_solution_source_inner(
        self,
        relation: _Relation,
        x: _CInterval,
        y: _CInterval,
    ) -> _SignChangeProofSource:
        semantic_proof, has_semantic_charts = self._semantic_chart_attempt(
            relation, x, y
        )
        if semantic_proof == _SignChangeProofKind.SALIENT_SAMPLE:
            return _SignChangeProofSource.SEMANTIC_SALIENT_CHART
        if semantic_proof == _SignChangeProofKind.STANDARD_SAMPLE:
            return _SignChangeProofSource.SEMANTIC_CHART
        if has_semantic_charts:
            # Once relation-specific charts establish defined, continuous
            # domains, the bounded fallback would only re-search those domains
            # without carrying the semantic section information.
            return _SignChangeProofSource.SEMANTIC_CHART_MISS

        # Interval-offset recovery supplies sufficient inner witness charts.
        # Their failure cannot suppress a previously available fallback witness.
        recovered_charts = _interval_affine_residual_charts(relation, x, y, self.ops)
        recovered_proof = _best_chart_sign_change_proof(
            relation, self.ops, recovered_charts
        )
        if recovered_proof == _SignChangeProofKind.SALIENT_SAMPLE:
            return _SignChangeProofSource.SEMANTIC_SALIENT_CHART
        if recovered_proof == _SignChangeProofKind.STANDARD_SAMPLE:
            return _SignChangeProofSource.SEMANTIC_CHART

        fallback = _continuous_residual_sign_change_search(relation, x, y, self.ops)
        self._fallback_chart_subdivisions += fallback.subdivisions
        if not fallback.has_charts:
            return _SignChangeProofSource.FALLBACK_EMPTY_MISS
        fallback_proof = fallback.proof
        if fallback_proof == _SignChangeProofKind.SALIENT_SAMPLE:
            return _SignChangeProofSource.FALLBACK_SALIENT_CHART
        if fallback_proof == _SignChangeProofKind.STANDARD_SAMPLE:
            return _SignChangeProofSource.FALLBACK_CHART

        return _SignChangeProofSource.FALLBACK_CHART_MISS


def render(
    formula: str,
    *,
    bounds: tuple[float, float, float, float] = (-1.5, 1.5, -1.5, 1.5),
    width: int = 512,
    height: int = 512,
    max_subdivision_depth: int = 3,
    max_passes: int | None = None,
    library_path: str | os.PathLike[str] | None = None,
    early_subpixel_point_samples: bool = False,
    undefined_point_mode: str = UNDEFINED_POINT_MODE_STRICT,
) -> Raster:
    renderer = ProgressiveRenderer(
        formula,
        bounds=bounds,
        width=width,
        height=height,
        max_subdivision_depth=max_subdivision_depth,
        library_path=library_path,
        early_subpixel_point_samples=early_subpixel_point_samples,
        undefined_point_mode=undefined_point_mode,
    )
    passes = 0
    while not renderer.complete and (max_passes is None or passes < max_passes):
        renderer.refine()
        passes += 1
    return renderer.snapshot()
