# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded composition of one real-GCD predicate with selectors and guards.

Source-to-code contract:
* Tupper thesis 2.11.1-4: inherited operand domains are conjunctive. Every
  selector leaf and the authored threshold retain their original evaluation.
* Thesis 4.9 and native-common-factor-structural-proof-contract.md, "GCD
  primitive rays": gcd(d*m,d*n)=d for positive d and primitive (m,n). The
  existing exact coefficient limits and ray/box intersections remain owners.
* Thesis 4.2.4-5: absence covers the complete outer box; presence requires a
  common contained witness. Neither a failed search nor a ray hit is a
  universal Boolean fact. No continuity theorem is used for variable GCD.

The adaptation is the elementary min/max threshold identities, evaluated
conditionally on the SAME P=gcd(x,y)>c at every occurrence. Recognition admits
one selector relation per branch and a shared total positive rational c.
Original guards and all other operand domains must hold throughout the same
contained box before its one P-witness proves presence. Necessary conditions
may omit uncertain domains for absence, but never prove presence. No witness
for P=false is constructed. Unsupported sources, nonfinite boxes and exhausted
limits decline this optional proof. Tests independently cover Boolean identities,
original domains, shared witnesses, strict endpoints and interruption.

Plans retain the existing finalized, trusted formula AST contract; they are not
external certificates or a verifier for mutated/hostile ASTs.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Literal

from ..evaluation.comparisons import _compare_eval_sets
from ..evaluation.context import _EvalSet, _IntervalOps
from ..evaluation.functions.core import _eval_expr_set
from ..formulas.model import _Formula, _Relation
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary
from .gcd import _gcd_proof_constant
from .gcd_rays import (
    _GCD_PRIMITIVE_RAY_MAX_CANDIDATES,
    _primitive_integer_directions,
    _primitive_ray_intersects_box,
    _strict_integer_coefficient_limit,
)
from .relation_policy import _preview_relation_relation

_GUARDED_GCD_MAX_ALTERNATIVES = 8
_GUARDED_GCD_MAX_CONSTRAINTS = 16
_GUARDED_GCD_MAX_BRANCH_NODES = 1024
_GUARDED_GCD_MAX_AST_DEPTH = 64

_TruthBounds = tuple[bool, bool]


@dataclass(frozen=True)
class _GCDPredicate:
    pass


@dataclass(frozen=True)
class _SelectorLeaf:
    expression: ast.AST


@dataclass(frozen=True)
class _SelectorOperation:
    operator: Literal["min", "max"]
    children: tuple[_SelectorNode, ...]


_SelectorNode = _GCDPredicate | _SelectorLeaf | _SelectorOperation


@dataclass(frozen=True)
class _GuardedGCDRayBranch:
    guards: tuple[_Relation, ...]
    selector: _SelectorNode
    threshold_expression: ast.AST


@dataclass(frozen=True)
class _GuardedGCDRayPlan:
    threshold: Fraction
    branches: tuple[_GuardedGCDRayBranch, ...]


@dataclass(frozen=True)
class _SelectorBounds:
    without_gcd: _TruthBounds
    with_gcd: _TruthBounds
    other_domains_total: bool


@dataclass(frozen=True)
class _GuardedGCDConditions:
    possible_without_gcd: bool
    possible_with_gcd: bool
    sufficient_with_gcd: bool


def _bounded_gcd_subtrees(
    branch: tuple[_Relation, ...], ops: _IntervalOps | None
) -> set[ast.AST] | None:
    """Inventory once, stopping before traversing an oversized source."""
    nodes = 0
    contains_gcd: set[ast.AST] = set()

    def visit(node: ast.AST, depth: int) -> bool | None:
        nonlocal nodes
        if nodes >= _GUARDED_GCD_MAX_BRANCH_NODES or depth > _GUARDED_GCD_MAX_AST_DEPTH:
            return None
        nodes += 1
        if ops is not None:
            ops.cooperate()
        has_gcd = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "gcd"
        )
        for child in ast.iter_child_nodes(node):
            child_has_gcd = visit(child, depth + 1)
            if child_has_gcd is None:
                return None
            has_gcd = has_gcd or child_has_gcd
        if has_gcd:
            contains_gcd.add(node)
        return has_gcd

    for relation in branch:
        for side in (relation.left, relation.right):
            if visit(side, 0) is None:
                return None
    return contains_gcd


def _guarded_gcd_selector(
    node: ast.AST, contains_gcd: set[ast.AST], ops: _IntervalOps | None
) -> _SelectorNode | None:
    if ops is not None:
        ops.cooperate()
    if node not in contains_gcd:
        return _SelectorLeaf(node)
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return None
    if node.keywords:
        return None
    if node.func.id == "gcd":
        if len(node.args) != 2:
            return None
        first, second = node.args
        if (
            isinstance(first, ast.Name)
            and isinstance(second, ast.Name)
            and (first.id, second.id) in (("x", "y"), ("y", "x"))
        ):
            return _GCDPredicate()
        return None
    if node.func.id not in ("min", "max") or not node.args:
        return None
    children: list[_SelectorNode] = []
    for argument in node.args:
        child = _guarded_gcd_selector(argument, contains_gcd, ops)
        if child is None:
            return None
        children.append(child)
    operator: Literal["min", "max"] = "min" if node.func.id == "min" else "max"
    return _SelectorOperation(operator, tuple(children))


def _guarded_gcd_ray_plan(
    formula: _Formula, ops: _IntervalOps | None = None
) -> _GuardedGCDRayPlan | None:
    """Recognize a bounded shared predicate without changing the source AST."""
    if (
        not formula.alternatives
        or len(formula.alternatives) > _GUARDED_GCD_MAX_ALTERNATIVES
    ):
        return None
    threshold: Fraction | None = None
    branches: list[_GuardedGCDRayBranch] = []
    for branch in formula.alternatives:
        if not branch or len(branch) > _GUARDED_GCD_MAX_CONSTRAINTS:
            return None
        contains_gcd = _bounded_gcd_subtrees(branch, ops)
        if contains_gcd is None:
            return None
        selectors = [
            relation
            for relation in branch
            if relation.left in contains_gcd or relation.right in contains_gcd
        ]
        if len(selectors) != 1:
            return None
        relation = selectors[0]
        if relation.operator == ">":
            expression, constant = relation.left, relation.right
        elif relation.operator == "<":
            expression, constant = relation.right, relation.left
        else:
            return None
        value = _gcd_proof_constant(constant)
        if value is None or value <= 0 or expression not in contains_gcd:
            return None
        if threshold is not None and value != threshold:
            return None
        selector = _guarded_gcd_selector(expression, contains_gcd, ops)
        if selector is None:
            return None
        threshold = value
        branches.append(
            _GuardedGCDRayBranch(
                tuple(guard for guard in branch if guard is not relation),
                selector,
                constant,
            )
        )
    return None if threshold is None else _GuardedGCDRayPlan(threshold, tuple(branches))


def _guarded_gcd_selector_bounds(
    node: _SelectorNode,
    right: _EvalSet,
    x: _CInterval,
    y: _CInterval,
    ops: _IntervalOps,
) -> _SelectorBounds:
    ops.cooperate()
    if isinstance(node, _GCDPredicate):
        # These facts are conditional, not universal truth on the rectangle.
        # Definedness of this leaf is supplied by the eventual P=true ray.
        return _SelectorBounds((False, False), (True, True), True)
    if isinstance(node, _SelectorLeaf):
        value = _eval_expr_set(node.expression, x, y, ops)
        comparison = _compare_eval_sets(value, right, ">", ops)
        bounds = bool(comparison.lo), bool(comparison.hi)
        return _SelectorBounds(bounds, bounds, bool(value.defined.lo))
    # Visit every child, including losing max operands, before combining truth.
    children = tuple(
        _guarded_gcd_selector_bounds(child, right, x, y, ops) for child in node.children
    )
    combine = all if node.operator == "min" else any
    return _SelectorBounds(
        (
            combine(child.without_gcd[0] for child in children),
            combine(child.without_gcd[1] for child in children),
        ),
        (
            combine(child.with_gcd[0] for child in children),
            combine(child.with_gcd[1] for child in children),
        ),
        all(child.other_domains_total for child in children),
    )


def _guarded_gcd_conditions(
    plan: _GuardedGCDRayPlan, x: _CInterval, y: _CInterval, ops: _IntervalOps
) -> _GuardedGCDConditions:
    possible_without_gcd = possible_with_gcd = sufficient_with_gcd = False
    for branch in plan.branches:
        ops.cooperate()
        guard_true = True
        for guard in branch.guards:
            ops.cooperate()
            value = _preview_relation_relation(guard, x, y, ops)
            if not value.hi:
                break
            guard_true = guard_true and bool(value.lo)
        else:
            right = _eval_expr_set(branch.threshold_expression, x, y, ops)
            bounds = _guarded_gcd_selector_bounds(branch.selector, right, x, y, ops)
            # Omitting uncertain guards/domains here overapproximates possible
            # truth, which is useful only for necessary-condition exclusion.
            possible_without_gcd |= bounds.without_gcd[1]
            possible_with_gcd |= bounds.with_gcd[1]
            sufficient_with_gcd |= (
                guard_true
                and bool(right.defined.lo)
                and bounds.other_domains_total
                and bounds.with_gcd[0]
            )
    return _GuardedGCDConditions(
        possible_without_gcd, possible_with_gcd, sufficient_with_gcd
    )


def _finite_nonempty_box(x: _CInterval, y: _CInterval) -> bool:
    return (
        all(math.isfinite(value) for value in (x.lo, x.hi, y.lo, y.hi))
        and x.lo <= x.hi
        and y.lo <= y.hi
    )


def _guarded_gcd_ray_intersects(
    x: _CInterval, y: _CInterval, threshold: Fraction, ops: _IntervalOps
) -> bool | None:
    """Consume existing exact ray geometry with a checkpoint per candidate."""
    ops.cooperate()
    x_limit = _strict_integer_coefficient_limit(
        max(abs(Fraction(x.lo)), abs(Fraction(x.hi))), threshold
    )
    y_limit = _strict_integer_coefficient_limit(
        max(abs(Fraction(y.lo)), abs(Fraction(y.hi))), threshold
    )
    if (2 * x_limit + 1) * (2 * y_limit + 1) - 1 > _GCD_PRIMITIVE_RAY_MAX_CANDIDATES:
        return None
    directions = _primitive_integer_directions(x_limit, y_limit)
    for m, n in directions:
        ops.cooperate()
        if _primitive_ray_intersects_box(x, y, threshold, m, n):
            return True
    return False


def _guarded_gcd_ray_formula_state(
    plan: _GuardedGCDRayPlan,
    x: _CInterval,
    y: _CInterval,
    proof_x: _CInterval,
    proof_y: _CInterval,
    ops: _IntervalOps,
    allow_existence_proof: bool,
) -> Ternary | None:
    if (
        type(ops) is not _IntervalOps
        or ops._eval_set_scope is not None
        or not _finite_nonempty_box(x, y)
    ):
        return None
    outer = _guarded_gcd_conditions(plan, x, y, ops)
    if not outer.possible_without_gcd:
        if not outer.possible_with_gcd:
            return Ternary.ABSENT
        if _guarded_gcd_ray_intersects(x, y, plan.threshold, ops) is False:
            return Ternary.ABSENT
    if not allow_existence_proof or not _finite_nonempty_box(proof_x, proof_y):
        return None
    proof_x, proof_y = ops.intersect(x, proof_x), ops.intersect(y, proof_y)
    if not _finite_nonempty_box(proof_x, proof_y):
        return None
    inner = _guarded_gcd_conditions(plan, proof_x, proof_y, ops)
    if (
        inner.sufficient_with_gcd
        and _guarded_gcd_ray_intersects(proof_x, proof_y, plan.threshold, ops) is True
    ):
        return Ternary.PRESENT
    return None
