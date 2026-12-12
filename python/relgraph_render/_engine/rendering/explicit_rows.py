# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.intervals.kernel import _CInterval
from relgraph_render._engine.intervals.registry import _ELEMENTARY_UNARY_FUNCTIONS
from relgraph_render._engine.evaluation.context import _EvalSet
from relgraph_render._engine.formulas.model import _Formula
from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.intervals.core import _bool_is_true
from relgraph_render._engine.formulas.model import _constant_integer
from relgraph_render._engine.evaluation.functions.core import _eval_expr_set
from relgraph_render._engine.formulas.model import (
    _exact_named_constant_binary64_interval,
)
from relgraph_render._engine.proofs import geometry as _geometry
from relgraph_render._engine.proofs.periodic_extrema import _attained_affine_extrema
from relgraph_render._engine.formulas.model import _is_name
import ast
from dataclasses import dataclass
import math


def _explicit_row_expression(formula: _Formula, ops: _IntervalOps) -> ast.AST | None:
    """Bounded R11 admission; no isolation, guards, or specialized power domains."""
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    relation = formula.alternatives[0][0]
    if (
        relation.operator not in {"=", "=="}
        or not _is_name(relation.left, "x")
        or ops.expression_dependency(relation.right) != "y"
    ):
        return None

    def supported(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (int, float)) and not isinstance(
                node.value, bool
            )
        if isinstance(node, ast.Name):
            return (
                node.id == "y"
                or _exact_named_constant_binary64_interval(node) is not None
            )
        if isinstance(node, ast.UnaryOp):
            return isinstance(node.op, (ast.UAdd, ast.USub)) and supported(node.operand)
        if isinstance(node, ast.BinOp):
            operation = isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)) or (
                isinstance(node.op, ast.Pow)
                and _constant_integer(node.right) is not None
            )
            return operation and supported(node.left) and supported(node.right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return (
                node.func.id
                in {
                    "abs",
                    "atan",
                    "cbrt",
                    "ceil",
                    "cos",
                    "floor",
                    "log2",
                    "sin",
                    "sqrt",
                    "tan",
                    *_ELEMENTARY_UNARY_FUNCTIONS,
                }
                and len(node.args) == 1
                and supported(node.args[0])
            )
        return False

    return relation.right if supported(relation.right) else None


def _explicit_row_enclosures(
    expression: ast.AST,
    y: _CInterval,
    witness_y: _CInterval,
    ops: _IntervalOps,
) -> _ExplicitRow:
    """Tupper 4.3: outer exclusion, defined slices, and a certified attained gap."""
    value = _eval_expr_set(expression, ops.point(0.0), y, ops)
    ranges = tuple(
        branch.interval
        for branch in value.branches
        if not ops.is_empty(branch.interval)
    )
    slices: list[_CInterval] = []

    def retain_slice(result: _EvalSet) -> _CInterval | None:
        # A conditional/empty value is not an existence witness. Enclose ALL
        # branches, rather than mistaking one branch for a total defined value.
        if (
            _bool_is_true(result.defined)
            and result.branches
            and all(
                _bool_is_true(b.defined) and not ops.is_empty(b.interval)
                for b in result.branches
            )
        ):
            slices.append(
                ops.make(
                    min(b.interval.lo for b in result.branches),
                    max(b.interval.hi for b in result.branches),
                )
            )
            return slices[-1]
        return None

    gap = None
    if not ops.is_empty(witness_y):
        retain_slice(value)
        points = []
        for sample in dict.fromkeys(
            (witness_y.lo, _geometry._midpoint(witness_y), witness_y.hi)
        ):
            enclosure = retain_slice(
                _eval_expr_set(expression, ops.point(0.0), ops.point(sample), ops)
            )
            if enclosure is not None:
                points.append(enclosure)
        connected = value
        if not (connected.continuous and _bool_is_true(connected.defined)) and (
            witness_y.lo != y.lo or witness_y.hi != y.hi
        ):
            connected = _eval_expr_set(expression, ops.point(0.0), witness_y, ops)
        if (
            connected.continuous
            and _bool_is_true(connected.defined)
            and len(points) >= 2
        ):
            extrema = _attained_affine_extrema(expression, "y", witness_y, ranges, ops)
            slices.extend(extrema)
            points.extend(extrema)
            # Continuity must hold on the ENTIRE connecting hull. Endpoint
            # enclosures guarantee only [low.hi, high.lo], never their outer
            # hull. The samples attaining these extrema may include the middle
            # sample; no monotonicity of g is assumed.
            lo, hi = min(p.hi for p in points), max(p.lo for p in points)
            if math.isfinite(lo) and math.isfinite(hi) and lo <= hi:
                gap = ops.make(lo, hi)
    return _ExplicitRow(ranges, tuple(slices), gap)


def _explicit_row_state(
    row: _ExplicitRow,
    x: _CInterval,
    witness_x: _CInterval,
    ops: _IntervalOps,
) -> Ternary:
    if all(value.hi < x.lo or value.lo > x.hi for value in row.ranges):
        return Ternary.ABSENT
    if not ops.is_empty(witness_x) and any(
        witness_x.lo <= value.lo and value.hi <= witness_x.hi for value in row.slices
    ):
        return Ternary.PRESENT
    gap = row.continuous_gap
    if (
        gap is not None
        and not ops.is_empty(witness_x)
        and witness_x.lo <= gap.hi
        and gap.lo <= witness_x.hi
    ):
        return Ternary.PRESENT
    return Ternary.UNDECIDED


@dataclass(frozen=True)
class _ExplicitRow:
    ranges: tuple[_CInterval, ...]
    slices: tuple[_CInterval, ...]
    continuous_gap: _CInterval | None = None
