# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast
import math

from ..evaluation.context import _IntervalOps
from ..evaluation.functions.core import _eval_expr
from ..formulas.model import (
    _Relation,
    _absolute_value_argument,
    _constant_integer,
    _is_name,
)
from ..intervals.core import _bool_is_true
from ..intervals.kernel import _CInterval


def _parabolic_waves_relation_is_absent(
    relation: _Relation,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> bool:
    """Prove absence for the radial absolute sine/cosine relation.

    The source relation is ``|sin(r)| = |cos(x)|`` with
    ``r = sqrt(x^2 + y^2)``. Squaring both sides and applying double-angle
    identities gives ``cos(r+x) * cos(r-x) = 0``, so every solution lies on one of
    the branches ``r = a + s*x`` where ``a = (2*k+1)*pi/2`` and ``s`` is
    either sign.  Squaring that branch while retaining ``r >= 0`` gives the
    parabola ``y^2 - 2*a*s*x - a^2 = 0``.  If every candidate branch's
    outward-rounded interval excludes zero, the original relation is absent.

    This is an absence-only proof.  Wide or numerically ambiguous boxes return
    ``False`` so the ordinary interval/chart path remains responsible for
    presence and undecided classifications.
    """
    if relation.operator not in {"=", "=="}:
        return False

    radius_node = _parabolic_waves_radius_node(relation.left, relation.right)
    if radius_node is None:
        radius_node = _parabolic_waves_radius_node(relation.right, relation.left)
    if radius_node is None:
        return False

    radius = _eval_expr(radius_node, x, y, ops)
    if not _bool_is_true(radius.defined):
        return False

    for sign in (-1.0, 1.0):
        a_range = ops.sub(radius.interval, ops.mul(ops.point(sign), x))
        if ops.is_empty(a_range):
            continue
        if not math.isfinite(a_range.lo) or not math.isfinite(a_range.hi):
            return False

        first = math.floor((a_range.lo - math.pi / 2.0) / math.pi) - 2
        last = math.ceil((a_range.hi - math.pi / 2.0) / math.pi) + 2
        if last - first > 64:
            return False

        y_squared = ops.mul(y, y)
        for index in range(first, last + 1):
            a = ops.pi_multiple(2 * index + 1, 2)
            if ops.is_empty(ops.intersect(a_range, a)):
                continue

            radius_branch = ops.add(a, ops.mul(ops.point(sign), x))
            if radius_branch.hi < 0.0:
                continue

            parabola = ops.sub(
                ops.sub(
                    y_squared,
                    ops.mul(
                        ops.point(2.0 * sign),
                        ops.mul(a, x),
                    ),
                ),
                ops.mul(a, a),
            )
            if parabola.lo <= 0.0 <= parabola.hi:
                return False

    return True


def _parabolic_waves_radius_node(
    candidate: ast.AST,
    other: ast.AST,
) -> ast.Call | None:
    radial_term = _absolute_value_argument(candidate)
    cosine_term = _absolute_value_argument(other)
    if radial_term is None or cosine_term is None:
        return None
    if not (
        isinstance(radial_term, ast.Call)
        and isinstance(radial_term.func, ast.Name)
        and radial_term.func.id == "sin"
        and len(radial_term.args) == 1
        and not radial_term.keywords
    ):
        return None
    if not (
        isinstance(cosine_term, ast.Call)
        and isinstance(cosine_term.func, ast.Name)
        and cosine_term.func.id == "cos"
        and len(cosine_term.args) == 1
        and not cosine_term.keywords
        and _is_name(cosine_term.args[0], "x")
    ):
        return None

    radius_node = radial_term.args[0]
    if not (
        isinstance(radius_node, ast.Call)
        and isinstance(radius_node.func, ast.Name)
        and radius_node.func.id == "sqrt"
        and len(radius_node.args) == 1
        and not radius_node.keywords
        and _is_xy_square_sum(radius_node.args[0])
    ):
        return None
    return radius_node


def _is_xy_square_sum(node: ast.AST) -> bool:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Add):
        return False
    terms = (node.left, node.right)
    names: list[str] = []
    for term in terms:
        if not (
            isinstance(term, ast.BinOp)
            and isinstance(term.op, ast.Pow)
            and _constant_integer(term.right) == 2
            and isinstance(term.left, ast.Name)
            and term.left.id in {"x", "y"}
        ):
            return False
        names.append(term.left.id)
    return sorted(names) == ["x", "y"]
