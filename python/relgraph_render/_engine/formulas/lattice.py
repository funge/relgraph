# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded admission for optional full-formula point witnesses."""

from __future__ import annotations
import ast
import math
from fractions import Fraction
from .model import (
    _Formula,
    _Relation,
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
    _zero_constant_base_power,
    _equal_operand_power,
)
from .syntax import _SUPPORTED_FUNCTIONS, _function_accepts_arity, _is_fallback_function

_MAX_LATTICE_NODES = 128
_MAX_LATTICE_RELATIONS = 16
_MAX_LATTICE_BITS = 4096


def _joint_point_formula_eligible(formula: _Formula) -> bool:
    relations: list[_Relation] = []
    ordinary_equality = False
    for alternative in formula.alternatives:
        for relation in alternative:
            if len(relations) >= _MAX_LATTICE_RELATIONS:
                return False
            relations.append(relation)
            ordinary_equality |= relation.operator in {"=", "=="}
    if not ordinary_equality:
        return False
    if not _point_relations_node_budget(relations, max_nodes=128):
        return False
    return any(
        relation.operator in {"=", "=="} and relation.abs_identity_argument() is None
        for relation in relations
    ) and _point_relations_grammar(relations, allow_zero_base_powers=True)


def _point_relations_resources(
    relations: list[_Relation] | tuple[_Relation, ...], *, max_nodes: int = 128
) -> bool:
    """Scalar witness grammar only; the caller owns relation/branch policy."""
    if not _point_relations_node_budget(relations, max_nodes=max_nodes):
        return False

    return _point_relations_grammar(relations)


def _point_relations_grammar(
    relations: list[_Relation] | tuple[_Relation, ...],
    *,
    allow_zero_base_powers: bool = False,
) -> bool:
    # One optional allowance spans every relation and alternative. The scalar
    # witness still validates all original operands at the same contained point.
    power_certificates = 0

    def literal_bits(node: ast.Constant) -> int | None:
        value = node.value
        if type(value) is int:
            bits = max(1, value.bit_length())
        elif type(value) is float and math.isfinite(value):
            n, d = value.as_integer_ratio()
            bits = max(n.bit_length(), d.bit_length(), 1)
        else:
            return None
        numerator = getattr(node, _EXACT_DECIMAL_NUMERATOR_ATTR, None)
        denominator = getattr(node, _EXACT_DECIMAL_DENOMINATOR_ATTR, None)
        if numerator is not None or denominator is not None:
            if (
                type(numerator) is not int
                or type(denominator) is not int
                or denominator <= 0
            ):
                return None
            bits = max(bits, numerator.bit_length(), denominator.bit_length())
        return bits if bits <= _MAX_LATTICE_BITS else None

    def visit(node: ast.AST) -> int | None:
        nonlocal power_certificates
        if isinstance(node, ast.Constant):
            return literal_bits(node)
        if isinstance(node, ast.Name):
            return (
                1 if node.id in {"x", "y"} else 1075 if node.id in {"pi", "e"} else None
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return visit(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            left, right = visit(node.left), visit(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.Pow):
                if not (
                    isinstance(node.right, ast.Constant)
                    and type(node.right.value) is int
                ):
                    if not allow_zero_base_powers or power_certificates >= 8:
                        return None
                    power_certificates += 1
                    # This bit count describes the discrete values zero/one;
                    # it does not assert operand totality or continuity.
                    if _zero_constant_base_power(node):
                        return 1
                    # A self-power may contain any finite binary64 result.
                    return 1075 if _equal_operand_power(node) else None
                if not 0 <= node.right.value <= 8:
                    return None
                n = getattr(node.right, _EXACT_DECIMAL_NUMERATOR_ATTR, node.right.value)
                d = getattr(node.right, _EXACT_DECIMAL_DENOMINATOR_ATTR, 1)
                if Fraction(n, d) != node.right.value:
                    return None
                bits = max(1, left * node.right.value)
            else:
                bits = left + right + 1
            return bits if bits <= _MAX_LATTICE_BITS else None
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
            and _function_accepts_arity(node.func.id, len(node.args))
            and (
                node.func.id in _SUPPORTED_FUNCTIONS
                or _is_fallback_function(node.func.id)
            )
        ):
            sizes = [visit(arg) for arg in node.args]
            return 1075 if all(size is not None for size in sizes) else None
        return None

    return all(
        visit(node) is not None
        for relation in relations
        for node in (relation.left, relation.right)
    )


def _point_relations_node_budget(
    relations: list[_Relation] | tuple[_Relation, ...], *, max_nodes: int
) -> bool:
    pending: list[ast.AST] = []
    seen = 0
    for relation in relations:
        for root in (relation.left, relation.right):
            seen += 1
            if seen > max_nodes:
                return False
            pending.append(root)
    while pending:
        for child in ast.iter_child_nodes(pending.pop()):
            seen += 1
            if seen > max_nodes:
                return False
            pending.append(child)

    return True
