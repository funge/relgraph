# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import math
import sys
from relgraph_eval import cells as _cells
from .functions.core import _eval_expr_set as _eval_expr_set
from .comparisons import _refine_constant_set_relation as _refine_constant_set_relation
from relgraph_eval.cells import (
    AlternativeEvaluation as AlternativeEvaluation,
    BoolIntervalRecord as BoolIntervalRecord,
    BoxClassificationProof as BoxClassificationProof,
    BoxClassificationState as BoxClassificationState,
    ChartRecord as ChartRecord,
    EvaluationBranch as EvaluationBranch,
    EvaluationCounts as EvaluationCounts,
    ExpressionEvaluation as ExpressionEvaluation,
    IntervalRecord as IntervalRecord,
    RelationEvaluation as RelationEvaluation,
)
from dataclasses import dataclass
from typing import Any, cast

from ..formulas.compile import (
    CompiledFormula,
    FormulaCompileLimits,
    FormulaCompileResult,
    FormulaEngineIssue,
    FormulaEngineStatus,
    compile_formula,
)
from ..intervals.kernel import _HexFloat
from .context import _IntervalOps


FORMULA_ENGINE_CONTRACT_VERSION = 1
FORMULA_ENGINE_UNDEFINED_POINT_MODE = "strict"
FORMULA_CLASSIFICATION_CONTRACT_VERSION = 1


@dataclass(frozen=True)
class FormulaEvaluation:
    status: FormulaEngineStatus
    truth: BoolIntervalRecord | None
    relations: tuple[RelationEvaluation, ...]
    required_branch_capacity: int
    counts: EvaluationCounts
    alternatives: tuple[AlternativeEvaluation, ...] = ()
    issue: FormulaEngineIssue | None = None


@dataclass(frozen=True)
class ClassificationCounts:
    direct_interval_attempts: int
    absent_proofs: int
    present_proofs: int
    undecided_results: int
    evaluation: EvaluationCounts


@dataclass(frozen=True)
class FormulaClassification:
    status: FormulaEngineStatus
    state: BoxClassificationState
    proof: BoxClassificationProof | None
    truth: BoolIntervalRecord | None
    required_branch_capacity: int
    counts: ClassificationCounts
    issue: FormulaEngineIssue | None = None


class PythonFormulaEngine:
    """Reference adapter for the first native formula-engine contract slice.

    The adapter deliberately calls the renderer's production parser and
    interval evaluator. It defines an ownership and result boundary without
    copying mathematical behavior into a second implementation.
    """

    def __init__(self, library_path: str | None = None) -> None:
        self._ops = _IntervalOps(library_path)

    def compile(
        self,
        canonical_source: str | bytes,
        *,
        limits: FormulaCompileLimits = FormulaCompileLimits(),
    ) -> FormulaCompileResult:
        return compile_formula(canonical_source, limits=limits)

    def evaluate_box(
        self,
        program: CompiledFormula,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        *,
        branch_capacity: int,
    ) -> FormulaEvaluation:
        input_issue = _validate_evaluation_input(
            program,
            x_bounds,
            y_bounds,
            branch_capacity,
        )
        if input_issue is not None:
            return FormulaEvaluation(
                status=FormulaEngineStatus.INVALID_INPUT,
                truth=None,
                relations=(),
                required_branch_capacity=0,
                counts=EvaluationCounts(0, 0, 0),
                issue=input_issue,
            )

        x = self._ops.make(float(x_bounds[0]), float(x_bounds[1]))
        y = self._ops.make(float(y_bounds[0]), float(y_bounds[1]))
        folded = _cells.evaluate_formula(
            program._formula.alternatives,
            x,
            y,
            self._ops,
            host=cast(_cells.FormulaHost, sys.modules[__name__]),
        )
        relations = folded.relations
        alternatives = folded.alternatives
        required_capacity = folded.required_branch_capacity
        counts = folded.counts
        if branch_capacity < required_capacity:
            return FormulaEvaluation(
                status=FormulaEngineStatus.INSUFFICIENT_CAPACITY,
                truth=None,
                relations=(),
                required_branch_capacity=required_capacity,
                counts=counts,
                alternatives=(),
                issue=FormulaEngineIssue(
                    "branch_capacity",
                    f"evaluation requires capacity for {required_capacity} branches",
                ),
            )

        return FormulaEvaluation(
            status=FormulaEngineStatus.OK,
            truth=folded.truth,
            relations=tuple(relations),
            required_branch_capacity=required_capacity,
            counts=counts,
            alternatives=tuple(alternatives),
        )

    def classify_box(
        self,
        program: CompiledFormula,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        *,
        branch_capacity: int,
    ) -> FormulaClassification:
        """Apply the version 1 direct constant-interval pixel test.

        This boundary deliberately contains one proof family. A definitely
        false interval truth proves absence. A definitely true interval truth
        proves presence because at least one complete alternative is definitely
        true under the evaluator's strict-domain relation semantics. Unknown
        truth, invalid input, and capacity exhaustion remain undecided.
        """

        evaluation = self.evaluate_box(
            program,
            x_bounds,
            y_bounds,
            branch_capacity=branch_capacity,
        )
        state = _cells.interval_cell_state(
            evaluation.truth,
            valid=evaluation.status is FormulaEngineStatus.OK,
        )
        proof: BoxClassificationProof | None = None
        if state is BoxClassificationState.ABSENT:
            proof = BoxClassificationProof.DIRECT_INTERVAL_FALSE
        elif state is BoxClassificationState.PRESENT:
            proof = BoxClassificationProof.DIRECT_INTERVAL_TRUE

        return FormulaClassification(
            status=evaluation.status,
            state=state,
            proof=proof,
            truth=evaluation.truth,
            required_branch_capacity=evaluation.required_branch_capacity,
            counts=ClassificationCounts(
                direct_interval_attempts=int(
                    evaluation.status
                    in {
                        FormulaEngineStatus.OK,
                        FormulaEngineStatus.INSUFFICIENT_CAPACITY,
                    }
                ),
                absent_proofs=int(state is BoxClassificationState.ABSENT),
                present_proofs=int(state is BoxClassificationState.PRESENT),
                undecided_results=int(state is BoxClassificationState.UNDECIDED),
                evaluation=evaluation.counts,
            ),
            issue=evaluation.issue,
        )


def _validate_evaluation_input(
    program: object,
    x_bounds: object,
    y_bounds: object,
    branch_capacity: object,
) -> FormulaEngineIssue | None:
    if not isinstance(program, CompiledFormula):
        return FormulaEngineIssue("program_type", "program must be a compiled formula")
    for name, bounds in (("x", x_bounds), ("y", y_bounds)):
        if not isinstance(bounds, tuple) or len(bounds) != 2:
            return FormulaEngineIssue(
                f"{name}_bounds_type",
                f"{name} bounds must be a two-element tuple",
            )
        lo, hi = bounds
        if (
            isinstance(lo, bool)
            or isinstance(hi, bool)
            or not isinstance(lo, (int, float))
            or not isinstance(hi, (int, float))
        ):
            return FormulaEngineIssue(
                f"{name}_bounds_type",
                f"{name} bounds must contain real binary64-compatible values",
            )
        if not math.isfinite(float(lo)) or not math.isfinite(float(hi)):
            return FormulaEngineIssue(
                f"{name}_bounds_finite",
                f"{name} bounds must be finite",
            )
        if float(lo) > float(hi):
            return FormulaEngineIssue(
                f"{name}_bounds_order",
                f"{name} lower bound must not exceed its upper bound",
            )
    if (
        isinstance(branch_capacity, bool)
        or not isinstance(branch_capacity, int)
        or branch_capacity < 0
    ):
        return FormulaEngineIssue(
            "branch_capacity_type",
            "branch capacity must be a nonnegative integer",
        )
    return None


def formula_evaluation_document(evaluation: FormulaEvaluation) -> dict[str, Any]:
    """Return the stable JSON-shaped representation used by retained fixtures."""

    count_document = {
        "relationCount": evaluation.counts.relation_count,
        "expressionCount": evaluation.counts.expression_count,
        "branchCount": evaluation.counts.branch_count,
    }
    if len(evaluation.alternatives) > 1:
        count_document["alternativeCount"] = len(evaluation.alternatives)
    document: dict[str, Any] = {
        "status": evaluation.status.value,
        "requiredBranchCapacity": evaluation.required_branch_capacity,
        "counts": count_document,
    }
    if evaluation.issue is not None:
        document["issue"] = {
            "code": evaluation.issue.code,
            "message": evaluation.issue.message,
        }
    if evaluation.truth is not None:
        document["truth"] = _bool_document(evaluation.truth)
    if evaluation.relations:
        document["relations"] = [
            {
                "operator": relation.operator,
                "truth": _bool_document(relation.truth),
                "left": _expression_document(relation.left),
                "right": _expression_document(relation.right),
            }
            for relation in evaluation.relations
        ]
    if len(evaluation.alternatives) > 1:
        document["alternatives"] = [
            {
                "relationOffset": alternative.relation_offset,
                "relationCount": alternative.relation_count,
                "truth": _bool_document(alternative.truth),
            }
            for alternative in evaluation.alternatives
        ]
    return document


def formula_classification_document(
    classification: FormulaClassification,
) -> dict[str, Any]:
    """Return the stable JSON-shaped direct-classifier contract record."""

    counts = classification.counts
    document: dict[str, Any] = {
        "status": classification.status.value,
        "state": classification.state.value,
        "proof": classification.proof.value
        if classification.proof is not None
        else None,
        "requiredBranchCapacity": classification.required_branch_capacity,
        "counts": {
            "directIntervalAttempts": counts.direct_interval_attempts,
            "absentProofs": counts.absent_proofs,
            "presentProofs": counts.present_proofs,
            "undecidedResults": counts.undecided_results,
            "evaluation": {
                "relationCount": counts.evaluation.relation_count,
                "expressionCount": counts.evaluation.expression_count,
                "branchCount": counts.evaluation.branch_count,
            },
        },
    }
    if classification.issue is not None:
        document["issue"] = {
            "code": classification.issue.code,
            "message": classification.issue.message,
        }
    if classification.truth is not None:
        document["truth"] = _bool_document(classification.truth)
    return document


def _float_document(value: float) -> str:
    return cast(_HexFloat, value).hex()


def _interval_document(value: IntervalRecord) -> dict[str, str]:
    return {"lo": _float_document(value.lo), "hi": _float_document(value.hi)}


def _bool_document(value: BoolIntervalRecord) -> dict[str, bool]:
    return {"lo": value.lo, "hi": value.hi}


def _chart_document(value: ChartRecord | None) -> dict[str, Any] | None:
    if value is None:
        return None
    return {"x": _interval_document(value.x), "y": _interval_document(value.y)}


def _expression_document(value: ExpressionEvaluation) -> dict[str, Any]:
    return {
        "defined": _bool_document(value.defined),
        "continuous": value.continuous,
        "dependency": value.dependency,
        "branches": [
            {
                "interval": _interval_document(branch.interval),
                "defined": _bool_document(branch.defined),
                "continuous": branch.continuous,
                "dependency": branch.dependency,
                "chart": _chart_document(branch.chart),
            }
            for branch in value.branches
        ],
    }
