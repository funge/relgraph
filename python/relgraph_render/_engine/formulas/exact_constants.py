# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded source-only constant certificates; no numeric domain inference."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Literal
import math

from .model import (
    _bounded_numeric_constant,
    _EXACT_DECIMAL_NUMERATOR_ATTR,
    _EXACT_DECIMAL_DENOMINATOR_ATTR,
)

_MAX_NODES = 128
_MAX_BITS = 4096


@dataclass(frozen=True)
class _AffineConstant:
    a: Fraction
    b: Fraction
    radical: Fraction | None = None


def _bits(value: Fraction) -> tuple[int, int]:
    return value.numerator.bit_length(), value.denominator.bit_length()


def _sum(left: Fraction, right: Fraction) -> Fraction | None:
    ln, ld = _bits(left)
    rn, rd = _bits(right)
    if max(max(ln + rd, rn + ld) + 1, ld + rd) > _MAX_BITS:
        return None
    return left + right


def _product(left: Fraction, right: Fraction) -> Fraction | None:
    ln, ld = _bits(left)
    rn, rd = _bits(right)
    if max(ln + rn, ld + rd) > _MAX_BITS:
        return None
    return left * right


def _preflight(
    roots: tuple[ast.AST, ...], kind: Literal["pi", "sqrt"], *, derived: bool = False
) -> int | None:
    pending = list(roots)
    count = 0
    radicals = 0
    pi_leaves = 0
    function_names: set[int] = set()
    while pending:
        node = pending.pop()
        count += 1
        if count > _MAX_NODES:
            return None
        if isinstance(node, ast.Call):
            if kind == "pi" and derived:
                arities = {
                    "floor": (1, 1),
                    "ceil": (1, 1),
                    "abs": (1, 1),
                    "sqrt": (1, 1),
                    "mod": (2, 2),
                    "atan2": (2, 2),
                    "min": (2, 4),
                    "max": (2, 4),
                }
                if (
                    not isinstance(node.func, ast.Name)
                    or node.keywords
                    or node.func.id not in arities
                ):
                    return None
                lo, hi = arities[node.func.id]
                if not lo <= len(node.args) <= hi:
                    return None
                function_names.add(id(node.func))
            else:
                if (
                    kind != "sqrt"
                    or not isinstance(node.func, ast.Name)
                    or node.func.id != "sqrt"
                    or len(node.args) != 1
                    or node.keywords
                ):
                    return None
                radicals += 1
                if radicals > 1:
                    return None
        elif isinstance(node, ast.Name):
            if kind == "pi" and derived and id(node) in function_names:
                pass
            elif node.id == ("pi" if kind == "pi" else "sqrt"):
                if kind == "pi":
                    pi_leaves += 1
            elif not (kind == "pi" and derived and node.id in {"x", "y"}):
                return None
        elif isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                return None
            if derived and (
                (type(node.value) is int and node.value.bit_length() > _MAX_BITS)
                or (type(node.value) is float and not math.isfinite(node.value))
            ):
                return None
            if derived:
                numerator = getattr(node, _EXACT_DECIMAL_NUMERATOR_ATTR, None)
                denominator = getattr(node, _EXACT_DECIMAL_DENOMINATOR_ATTR, None)
                if numerator is not None or denominator is not None:
                    if (
                        type(numerator) is not int
                        or type(denominator) is not int
                        or denominator <= 0
                        or max(numerator.bit_length(), denominator.bit_length())
                        > _MAX_BITS
                    ):
                        return None

        elif not isinstance(
            node,
            (
                ast.UnaryOp,
                ast.BinOp,
                ast.UAdd,
                ast.USub,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.Pow,
                ast.Load,
            ),
        ):
            return None
        # Stop the iterator before forming a wide children list or queue.
        children: list[ast.AST] = []
        for child in ast.iter_child_nodes(node):
            if count + len(pending) + len(children) + 1 > _MAX_NODES:
                return None
            children.append(child)
        pending.extend(children)
    return pi_leaves if kind == "pi" else radicals


def _rational(
    node: ast.AST,
    memo: dict[ast.AST, Fraction | None],
    resolve: Callable[[ast.AST], Fraction | None] | None = None,
) -> Fraction | None:
    if node not in memo:
        # The derived path has already passed the whole-expression preflight.
        # Compose its arithmetic once, rather than repeatedly rescanning dynamic
        # subtrees as pure numeric syntax. Literal provenance and the strict
        # static power contract remain owned by the original recognizer.
        value = (
            _bounded_numeric_constant(node)
            if resolve is None
            or isinstance(node, ast.Constant)
            or isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Pow)
            else None
        )
        if value is None and resolve is not None:
            # Compose exact rational arithmetic from certified leaves. Do not
            # evaluate pi-containing arithmetic merely to rediscover a hull.
            if isinstance(node, ast.UnaryOp) and isinstance(
                node.op, (ast.UAdd, ast.USub)
            ):
                operand = _rational(node.operand, memo, resolve)
                value = (
                    operand
                    if isinstance(node.op, ast.UAdd)
                    else None
                    if operand is None
                    else -operand
                )
            elif isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
            ):
                left = _rational(node.left, memo, resolve)
                right = _rational(node.right, memo, resolve)
                if left is not None and right is not None:
                    if isinstance(node.op, (ast.Add, ast.Sub)):
                        value = _sum(
                            left, right if isinstance(node.op, ast.Add) else -right
                        )
                    elif isinstance(node.op, ast.Mult):
                        value = _product(left, right)
                    elif right != 0:
                        value = _product(
                            left, Fraction(right.denominator, right.numerator)
                        )
            elif (
                isinstance(node, ast.Call)
                or isinstance(node, ast.Name)
                and node.id in {"x", "y"}
            ):
                value = resolve(node)
            if value is not None and max(_bits(value)) > _MAX_BITS:
                value = None
        memo[node] = value
    return memo[node]


def _scale(value: _AffineConstant, scalar: Fraction) -> _AffineConstant | None:
    a = _product(value.a, scalar)
    b = _product(value.b, scalar)
    if a is None or b is None:
        return None
    return _AffineConstant(a, b, value.radical)


def _form(
    node: ast.AST,
    kind: Literal["pi", "sqrt"],
    memo: dict[ast.AST, Fraction | None],
    resolve: Callable[[ast.AST], Fraction | None] | None = None,
) -> _AffineConstant | None:
    rational = _rational(node, memo, resolve)
    if rational is not None:
        return _AffineConstant(rational, Fraction(0))
    if kind == "pi" and isinstance(node, ast.Name) and node.id == "pi":
        return _AffineConstant(Fraction(0), Fraction(1))
    if kind == "sqrt" and isinstance(node, ast.Call):
        # Whole-node shape and the single-call budget were checked first.
        radicand = _rational(node.args[0], memo)
        if radicand is None or radicand < 0:
            return None
        return _AffineConstant(Fraction(0), Fraction(1), radicand)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _form(node.operand, kind, memo, resolve)
        if operand is None:
            return None
        return (
            operand if isinstance(node.op, ast.UAdd) else _scale(operand, Fraction(-1))
        )
    if not isinstance(node, ast.BinOp):
        return None
    if isinstance(node.op, (ast.Add, ast.Sub)):
        left = _form(node.left, kind, memo, resolve)
        right = _form(node.right, kind, memo, resolve)
        if left is None or right is None:
            return None
        if kind == "sqrt" and left.radical is not None and right.radical is not None:
            return None
        if isinstance(node.op, ast.Sub):
            right = _scale(right, Fraction(-1))
            if right is None:
                return None
        a = _sum(left.a, right.a)
        b = _sum(left.b, right.b)
        if a is None or b is None:
            return None
        radical = left.radical if left.radical is not None else right.radical
        return _AffineConstant(a, b, radical)
    if isinstance(node.op, (ast.Mult, ast.Div)):
        scalar = _rational(node.right, memo, resolve)
        argument = node.left
        if scalar is None and isinstance(node.op, ast.Mult):
            scalar = _rational(node.left, memo, resolve)
            argument = node.right
        if scalar is None:
            return None
        if isinstance(node.op, ast.Div):
            if scalar == 0:
                return None
            scalar = Fraction(scalar.denominator, scalar.numerator)
        value = _form(argument, kind, memo, resolve)
        return None if value is None else _scale(value, scalar)
    return None


def _half_integer_pi_value(node: ast.AST, name: str) -> float | None:
    """Exact sin/cos value for a total authored k*pi/2 phase, or decline."""
    if name not in ("sin", "cos") or _preflight((node,), "pi") in (None, 0):
        return None
    value = _form(node, "pi", {})
    if value is None or value.a != 0 or value.b.denominator not in (1, 2):
        return None
    k = value.b.numerator
    if value.b.denominator == 1:
        if k.bit_length() + 1 > _MAX_BITS:
            return None
        k *= 2
    # The already bounded integer is reduced exactly, including negative k.
    residue = k % 4
    return (
        (0.0, 1.0, 0.0, -1.0)[residue]
        if name == "sin"
        else (1.0, 0.0, -1.0, 0.0)[residue]
    )


def _exact_rational_pi_value(
    node: ast.AST,
    name: str,
    resolve: Callable[[ast.AST], Fraction | None] | None = None,
    *,
    derived_preflight: Callable[[ast.AST], int | None] | None = None,
) -> float | None:
    """Dyadic values; optional source validation adapter retains no numeric facts."""
    if name not in {"sin", "cos"}:
        return None
    # Only the evaluation owner's fixed derived-mode validator is reused.
    # Source-only/raw callers retain the original complete validation path.
    leaves = (
        derived_preflight(node)
        if resolve is not None and derived_preflight is not None
        else _preflight((node,), "pi", derived=resolve is not None)
    )
    if leaves in (None, 0):
        return None
    value = _form(node, "pi", {}, resolve)
    if value is None or value.a != 0 or value.b.denominator not in {1, 2, 3, 6}:
        return None
    residue = value.b % 2
    table = (
        {
            Fraction(0): 0.0,
            Fraction(1, 6): 0.5,
            Fraction(1, 2): 1.0,
            Fraction(5, 6): 0.5,
            Fraction(1): 0.0,
            Fraction(7, 6): -0.5,
            Fraction(3, 2): -1.0,
            Fraction(11, 6): -0.5,
        }
        if name == "sin"
        else {
            Fraction(0): 1.0,
            Fraction(1, 3): 0.5,
            Fraction(1, 2): 0.0,
            Fraction(2, 3): -0.5,
            Fraction(1): -1.0,
            Fraction(4, 3): -0.5,
            Fraction(3, 2): 0.0,
            Fraction(5, 3): 0.5,
        }
    )
    return table.get(residue)


def _constant_relation_sign(left: ast.AST, right: ast.AST) -> int | None:
    """Sign of total A+B*sqrt(R), with exactly one original sqrt call."""
    if _preflight((left, right), "sqrt") != 1:
        return None
    memo: dict[ast.AST, Fraction | None] = {}
    first = _form(left, "sqrt", memo)
    second = _form(right, "sqrt", memo)
    if first is None or second is None:
        return None
    negative = _scale(second, Fraction(-1))
    if negative is None:
        return None
    a = _sum(first.a, negative.a)
    b = _sum(first.b, negative.b)
    radical = first.radical if first.radical is not None else second.radical
    if a is None or b is None or radical is None:
        return None
    sa = (a > 0) - (a < 0)
    sb = (b > 0) - (b < 0)
    if b == 0 or radical == 0:
        return sa
    if a == 0:
        return sb
    if sa == sb:
        return sa
    aa = _product(a, a)
    bb = _product(b, b)
    if aa is None or bb is None:
        return None
    bbr = _product(bb, radical)
    if bbr is None:
        return None
    difference = _sum(aa, -bbr)
    if difference is None:
        return None
    return sa * ((difference > 0) - (difference < 0))
