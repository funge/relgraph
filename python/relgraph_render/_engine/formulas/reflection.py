# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Sufficient, domain-preserving sign-reflection rules for parsed relations."""
from __future__ import annotations

import ast
from functools import lru_cache

from relgraph_parser import parse_formula


_EVEN = 1
_ODD = 2


def _parity(node: ast.expr, axis: str) -> int:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        # A decimal that underflows as Python float is not an exact zero.
        return _EVEN | _ODD if type(node.value) is int and node.value == 0 else _EVEN
    if isinstance(node, ast.Name):
        return _ODD if node.id == axis else _EVEN if node.id in ("x", "y", "pi") else 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _parity(node.operand, axis)
    if isinstance(node, ast.BinOp):
        a = _parity(node.left, axis)
        if isinstance(node.op, ast.Pow):
            exp = node.right
            if (
                a and isinstance(exp, ast.Constant)
                and type(exp.value) is int and 1 <= exp.value <= 64
            ):
                return a if exp.value % 2 else _EVEN
            return 0
        b = _parity(node.right, axis)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return a & b
        if isinstance(node.op, ast.Mult):
            same = bool(a & b)
            opposite = bool((a & _EVEN and b & _ODD) or (a & _ODD and b & _EVEN))
            return (same * _EVEN) | (opposite * _ODD)
    if (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and len(node.args) == 1 and not node.keywords
    ):
        a = _parity(node.args[0], axis)
        if a and node.func.id in ("abs", "cos"):
            return _EVEN
        if node.func.id == "sin":
            return a
        # The argument itself must remain unchanged, including at a domain edge.
        if node.func.id in ("sqrt", "log", "exp") and a & _EVEN:
            return _EVEN
    return 0


@lru_cache(maxsize=128)
def _reflection_axes(source: str) -> tuple[str, ...]:
    if len(source) > 2048:
        return ()
    try:
        relations = tuple(rel for alt in parse_formula(source).alternatives for rel in alt)
        stack = [(e, 0) for rel in relations for e in (rel.left, rel.right)]
        count = 0
        used = set()
        while stack:
            node, depth = stack.pop()
            count += 1
            if count > 256 or depth > 32:
                return ()
            if isinstance(node, ast.Name):
                used.add(node.id)
            stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
        axes = []
        for axis in ("x", "y"):
            if axis not in used:
                continue
            for rel in relations:
                common = _parity(rel.left, axis) & _parity(rel.right, axis)
                if not (
                    common & _EVEN
                    or (common & _ODD and rel.operator in ("=", "==", "!="))
                ):
                    break
            else:
                axes.append(axis)
        return tuple(axes)
    except (TypeError, ValueError, SyntaxError, RecursionError, OverflowError):
        return ()
