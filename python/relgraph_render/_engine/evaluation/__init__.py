# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Evaluation package exports."""

from .context import (
    CacheActivityStats as CacheActivityStats,
    CacheStats as CacheStats,
    ChartLossStats as ChartLossStats,
    OperatorStats as OperatorStats,
    PhaseCacheActivityStats as PhaseCacheActivityStats,
    PhaseExpressionStats as PhaseExpressionStats,
    PhaseProfileStats as PhaseProfileStats,
    SectionSearchStats as SectionSearchStats,
    _ChartDomain as _ChartDomain,
    _EvalResult as _EvalResult,
    _EvalSet as _EvalSet,
    _IntervalOps as _IntervalOps,
)
from .comparisons import _compare_eval_sets as _compare_eval_sets
from .functions.core import _eval_expr_set as _eval_expr_set
from .engine import (
    BoxClassificationState as BoxClassificationState,
    BoxClassificationProof as BoxClassificationProof,
    IntervalRecord as IntervalRecord,
    BoolIntervalRecord as BoolIntervalRecord,
    ChartRecord as ChartRecord,
    EvaluationBranch as EvaluationBranch,
    ExpressionEvaluation as ExpressionEvaluation,
    RelationEvaluation as RelationEvaluation,
    AlternativeEvaluation as AlternativeEvaluation,
    EvaluationCounts as EvaluationCounts,
    FormulaEvaluation as FormulaEvaluation,
    ClassificationCounts as ClassificationCounts,
    FormulaClassification as FormulaClassification,
    PythonFormulaEngine as PythonFormulaEngine,
    formula_evaluation_document as formula_evaluation_document,
    formula_classification_document as formula_classification_document,
    FORMULA_ENGINE_CONTRACT_VERSION as FORMULA_ENGINE_CONTRACT_VERSION,
    FORMULA_ENGINE_UNDEFINED_POINT_MODE as FORMULA_ENGINE_UNDEFINED_POINT_MODE,
    FORMULA_CLASSIFICATION_CONTRACT_VERSION as FORMULA_CLASSIFICATION_CONTRACT_VERSION,
)
