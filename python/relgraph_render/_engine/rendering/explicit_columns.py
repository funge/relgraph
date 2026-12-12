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


def _explicit_column_expression(formula: _Formula, ops: _IntervalOps) -> ast.AST | None:
    """Bounded R11 admission; no isolation, guards, or specialized power domains."""
    if len(formula.alternatives) != 1 or len(formula.alternatives[0]) != 1:
        return None
    relation = formula.alternatives[0][0]
    if (
        relation.operator not in {"=", "=="}
        or not _is_name(relation.left, "y")
        or ops.expression_dependency(relation.right) != "x"
    ):
        return None

    def supported(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (int, float)) and not isinstance(
                node.value, bool
            )
        if isinstance(node, ast.Name):
            return (
                node.id == "x"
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


def _explicit_column_enclosures(
    expression: ast.AST,
    x: _CInterval,
    witness_x: _CInterval,
    ops: _IntervalOps,
) -> _ExplicitColumn:
    """Tupper 4.3: outer exclusion, defined slices, and a certified attained gap."""
    value = _eval_expr_set(expression, x, ops.point(0.0), ops)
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
    if not ops.is_empty(witness_x):
        retain_slice(value)
        points = []
        for sample in dict.fromkeys(
            (witness_x.lo, _geometry._midpoint(witness_x), witness_x.hi)
        ):
            enclosure = retain_slice(
                _eval_expr_set(expression, ops.point(sample), ops.point(0.0), ops)
            )
            if enclosure is not None:
                points.append(enclosure)
        connected = value
        if not (connected.continuous and _bool_is_true(connected.defined)) and (
            witness_x.lo != x.lo or witness_x.hi != x.hi
        ):
            connected = _eval_expr_set(expression, witness_x, ops.point(0.0), ops)
        if (
            connected.continuous
            and _bool_is_true(connected.defined)
            and len(points) >= 2
        ):
            extrema = _attained_affine_extrema(expression, "x", witness_x, ranges, ops)
            slices.extend(extrema)
            points.extend(extrema)
            # Continuity must hold on the ENTIRE connecting hull. Endpoint
            # enclosures guarantee only [low.hi, high.lo], never their outer
            # hull. The samples attaining these extrema may include the middle
            # sample; no monotonicity of g is assumed.
            lo, hi = min(p.hi for p in points), max(p.lo for p in points)
            if math.isfinite(lo) and math.isfinite(hi) and lo <= hi:
                gap = ops.make(lo, hi)
    return _ExplicitColumn(ranges, tuple(slices), gap)


def _explicit_column_state(
    column: _ExplicitColumn,
    y: _CInterval,
    witness_y: _CInterval,
    ops: _IntervalOps,
) -> Ternary:
    if all(value.hi < y.lo or value.lo > y.hi for value in column.ranges):
        return Ternary.ABSENT
    if not ops.is_empty(witness_y) and any(
        witness_y.lo <= value.lo and value.hi <= witness_y.hi for value in column.slices
    ):
        return Ternary.PRESENT
    gap = column.continuous_gap
    if (
        gap is not None
        and not ops.is_empty(witness_y)
        and witness_y.lo <= gap.hi
        and gap.lo <= witness_y.hi
    ):
        return Ternary.PRESENT
    return Ternary.UNDECIDED


@dataclass(frozen=True)
class _ExplicitColumn:
    ranges: tuple[_CInterval, ...]
    slices: tuple[_CInterval, ...]
    continuous_gap: _CInterval | None = None
