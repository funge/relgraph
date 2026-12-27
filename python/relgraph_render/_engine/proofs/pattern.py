# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Exact structural slots for repeated formula terms."""

import ast

from ..formulas.model import _ast_equivalent


def _match(pattern, value, terms: dict[str, ast.expr]) -> bool:
    """Uppercase expression slots must agree at every occurrence."""
    if isinstance(pattern, ast.Name) and pattern.id.isupper():
        if not isinstance(value, ast.expr):
            return False
        previous = terms.setdefault(pattern.id, value)
        return previous is value or _ast_equivalent(previous, value)
    if type(pattern) is not type(value):
        return False
    if isinstance(pattern, ast.AST):
        return all(
            _match(child, getattr(value, name), terms)
            for name, child in ast.iter_fields(pattern)
        )
    if isinstance(pattern, list):
        return len(pattern) == len(value) and all(
            _match(a, b, terms) for a, b in zip(pattern, value)
        )
    return pattern == value
