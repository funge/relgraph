# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
from enum import Enum

from .model import _Formula, _exact_decimal_fraction, _parse_expr, parse_formula
from .syntax import (
    _UnsupportedNumericLiteral,
    _split_constraint_segments,
    _split_relation,
    _split_relation_alternatives,
    normalize_formula,
)


class FormulaEngineStatus(str, Enum):
    OK = "ok"
    INVALID_INPUT = "invalid_input"
    UNSUPPORTED = "unsupported"
    INSUFFICIENT_CAPACITY = "insufficient_capacity"


@dataclass(frozen=True)
class FormulaEngineIssue:
    code: str
    message: str


@dataclass(frozen=True)
class FormulaCompileLimits:
    max_source_bytes: int | None = None
    max_alternatives: int | None = None
    max_relations: int | None = None
    max_ast_nodes: int | None = None
    max_ast_depth: int | None = None


@dataclass(frozen=True)
class FormulaRequirements:
    source_bytes: int
    alternative_count: int
    relation_count: int
    expression_count: int
    ast_nodes: int
    max_ast_depth: int


@dataclass(frozen=True)
class CompiledFormula:
    canonical_source: str
    source_sha256: str
    requirements: FormulaRequirements
    _formula: _Formula = field(repr=False, compare=False)


@dataclass(frozen=True)
class FormulaCompileResult:
    status: FormulaEngineStatus
    program: CompiledFormula | None = None
    requirements: FormulaRequirements | None = None
    issue: FormulaEngineIssue | None = None


def compile_formula(
    canonical_source: str | bytes,
    *,
    limits: FormulaCompileLimits = FormulaCompileLimits(),
) -> FormulaCompileResult:
    decoded_source, source_bytes, source_error = _decode_source(canonical_source)
    if source_error is not None:
        return FormulaCompileResult(
            FormulaEngineStatus.INVALID_INPUT,
            issue=source_error,
        )
    assert decoded_source is not None
    assert source_bytes is not None

    limits_error = _validate_compile_limits(limits)
    if limits_error is not None:
        return FormulaCompileResult(
            FormulaEngineStatus.INVALID_INPUT,
            issue=limits_error,
        )

    source_byte_count = len(source_bytes)
    if _capacity_exceeded(source_byte_count, limits.max_source_bytes):
        return FormulaCompileResult(
            FormulaEngineStatus.INSUFFICIENT_CAPACITY,
            issue=FormulaEngineIssue(
                "source_capacity",
                f"source requires {source_byte_count} bytes",
            ),
        )

    try:
        normalized_source = normalize_formula(decoded_source)
    except _UnsupportedNumericLiteral as exc:
        return FormulaCompileResult(
            FormulaEngineStatus.UNSUPPORTED,
            issue=FormulaEngineIssue("constant", str(exc)),
        )
    except (RecursionError, SyntaxError, ValueError) as exc:
        return FormulaCompileResult(
            FormulaEngineStatus.INVALID_INPUT,
            issue=FormulaEngineIssue("invalid_formula", str(exc)),
        )

    if normalized_source != decoded_source:
        return FormulaCompileResult(
            FormulaEngineStatus.UNSUPPORTED,
            issue=FormulaEngineIssue(
                "non_canonical_source",
                "first-slice input must already be in normalized canonical form",
            ),
        )

    try:
        raw_expressions, alternative_relation_counts = _canonical_raw_program(
            decoded_source
        )
    except _UnsupportedNumericLiteral as exc:
        return FormulaCompileResult(
            FormulaEngineStatus.UNSUPPORTED,
            issue=FormulaEngineIssue("constant", str(exc)),
        )
    except _UnsupportedFormula as exc:
        return FormulaCompileResult(
            FormulaEngineStatus.UNSUPPORTED,
            issue=FormulaEngineIssue(exc.code, str(exc)),
        )
    except (RecursionError, SyntaxError, ValueError) as exc:
        return FormulaCompileResult(
            FormulaEngineStatus.INVALID_INPUT,
            issue=FormulaEngineIssue("invalid_formula", str(exc)),
        )

    relation_count = sum(alternative_relation_counts)
    node_count = sum(_ast_node_count(node) for node in raw_expressions)
    max_depth = max(_ast_depth(node) for node in raw_expressions)
    requirements = FormulaRequirements(
        source_bytes=source_byte_count,
        alternative_count=len(alternative_relation_counts),
        relation_count=relation_count,
        expression_count=len(raw_expressions),
        ast_nodes=node_count,
        max_ast_depth=max_depth,
    )
    capacity_issue = _compile_capacity_issue(requirements, limits)
    if capacity_issue is not None:
        return FormulaCompileResult(
            FormulaEngineStatus.INSUFFICIENT_CAPACITY,
            requirements=requirements,
            issue=capacity_issue,
        )

    try:
        formula = parse_formula(decoded_source)
    except (RecursionError, SyntaxError, ValueError) as exc:
        return FormulaCompileResult(
            FormulaEngineStatus.INVALID_INPUT,
            requirements=requirements,
            issue=FormulaEngineIssue("invalid_formula", str(exc)),
        )

    program = CompiledFormula(
        canonical_source=decoded_source,
        source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        requirements=requirements,
        _formula=formula,
    )
    return FormulaCompileResult(
        FormulaEngineStatus.OK,
        program=program,
        requirements=requirements,
    )


class _UnsupportedFormula(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _decode_source(
    source: object,
) -> tuple[str | None, bytes | None, FormulaEngineIssue | None]:
    if isinstance(source, str):
        try:
            source_bytes = source.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            return (
                None,
                None,
                FormulaEngineIssue(
                    "source_utf8", f"formula source is not UTF-8: {exc}"
                ),
            )
        decoded = source
    elif isinstance(source, bytes):
        source_bytes = source
        try:
            decoded = source.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            return (
                None,
                None,
                FormulaEngineIssue(
                    "source_utf8", f"formula source is not UTF-8: {exc}"
                ),
            )
    else:
        return (
            None,
            None,
            FormulaEngineIssue("source_type", "formula source must be text or bytes"),
        )
    if not source_bytes:
        return (
            None,
            None,
            FormulaEngineIssue("empty_source", "formula source must not be empty"),
        )
    if b"\0" in source_bytes:
        return (
            None,
            None,
            FormulaEngineIssue("nul_source", "formula source must not contain NUL"),
        )
    return decoded, source_bytes, None


def _validate_compile_limits(limits: object) -> FormulaEngineIssue | None:
    if not isinstance(limits, FormulaCompileLimits):
        return FormulaEngineIssue(
            "compile_limits_type",
            "compile limits must be a FormulaCompileLimits value",
        )
    for name, value in (
        ("max_source_bytes", limits.max_source_bytes),
        ("max_alternatives", limits.max_alternatives),
        ("max_relations", limits.max_relations),
        ("max_ast_nodes", limits.max_ast_nodes),
        ("max_ast_depth", limits.max_ast_depth),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            return FormulaEngineIssue(
                "compile_limits_value",
                f"{name} must be a nonnegative integer or None",
            )
    return None


def _canonical_raw_program(source: str) -> tuple[tuple[ast.AST, ...], tuple[int, ...]]:
    alternatives = _split_relation_alternatives(source)
    expressions: list[ast.AST] = []
    alternative_relation_counts: list[int] = []
    for alternative in alternatives:
        relation_count = 0
        for segment in _split_constraint_segments(alternative):
            left_source, operator, right_source = _split_relation(segment)
            if operator not in {"=", "<", "<=", ">", ">="}:
                raise _UnsupportedFormula(
                    "relation_operator",
                    f"first slice does not support relation operator {operator!r}",
                )
            left = _parse_expr(left_source)
            right = _parse_expr(right_source)
            _validate_first_slice_ast(left)
            _validate_first_slice_ast(right)
            expressions.extend((left, right))
            relation_count += 1
        if relation_count == 0:
            raise ValueError("formula alternative must contain at least one relation")
        alternative_relation_counts.append(relation_count)
    return tuple(expressions), tuple(alternative_relation_counts)


def _validate_first_slice_ast(node: ast.AST) -> None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, float) and _exact_decimal_fraction(node) is not None:
            return
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise _UnsupportedFormula(
                "constant",
                "first slice supports exact decimal literals and integer literals "
                "with magnitude at most 2^53",
            )
        if abs(node.value) > 2**53:
            raise _UnsupportedFormula(
                "constant",
                "integer literal magnitude exceeds the exact binary64 limit",
            )
        return

    if isinstance(node, ast.Name):
        if node.id not in {"x", "y", "pi", "e"}:
            raise _UnsupportedFormula(
                "variable",
                f"first slice does not support name {node.id!r}",
            )
        return

    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise _UnsupportedFormula(
                "unary_operator",
                "first slice supports only unary plus and minus",
            )
        _validate_first_slice_ast(node.operand)
        return

    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            raise _UnsupportedFormula(
                "binary_operator",
                "first slice supports +, -, *, /, and bounded integer powers",
            )
        if isinstance(node.op, ast.Pow):
            exponent = node.right
            bounded_integer_power = (
                isinstance(exponent, ast.Constant)
                and isinstance(exponent.value, int)
                and not isinstance(exponent.value, bool)
                and 0 <= exponent.value <= 16
            )
            positive_integer_literal_base = (
                isinstance(node.left, ast.Constant)
                and isinstance(node.left.value, int)
                and not isinstance(node.left.value, bool)
                and 1 <= node.left.value <= 2**53
            )
            if not bounded_integer_power and not positive_integer_literal_base:
                raise _UnsupportedFormula(
                    "power",
                    "first slice supports integer powers from 0 through 16 or "
                    "an exact positive integer literal base with a supported exponent",
                )
        _validate_first_slice_ast(node.left)
        _validate_first_slice_ast(node.right)
        return

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise _UnsupportedFormula(
                "function",
                "first slice supports positional calls to its retained functions",
            )
        if node.func.id in {"gcd", "lcm", "min", "max"} and len(node.args) >= 2:
            for argument in node.args:
                _validate_first_slice_ast(argument)
            return
        unary_function = (
            node.func.id
            in {
                "abs",
                "atan",
                "ceil",
                "factorial",
                "floor",
                "log2",
                "sin",
                "cos",
                "tan",
                "sqrt",
            }
            and len(node.args) == 1
        )
        binary_function = (
            node.func.id in {"atan2", "fmod", "mod"} and len(node.args) == 2
        )
        if not unary_function and not binary_function:
            raise _UnsupportedFormula(
                "function",
                "first slice supports one-argument abs, atan, ceil, factorial, floor, "
                "sin, cos, log2, tan, and sqrt calls, two-argument atan2, fmod, and mod calls, plus "
                "gcd/lcm/min/max calls with at least two arguments",
            )
        for argument in node.args:
            _validate_first_slice_ast(argument)
        return

    raise _UnsupportedFormula(
        "expression",
        f"first slice does not support {type(node).__name__} expressions",
    )


def _ast_node_count(node: ast.AST) -> int:
    return sum(1 for _ in ast.walk(node))


def _ast_depth(node: ast.AST) -> int:
    children = tuple(ast.iter_child_nodes(node))
    if not children:
        return 1
    return 1 + max(_ast_depth(child) for child in children)


def _capacity_exceeded(required: int, available: int | None) -> bool:
    return available is not None and required > available


def _compile_capacity_issue(
    requirements: FormulaRequirements,
    limits: FormulaCompileLimits,
) -> FormulaEngineIssue | None:
    capacities = (
        (
            "alternative_capacity",
            requirements.alternative_count,
            limits.max_alternatives,
        ),
        ("relation_capacity", requirements.relation_count, limits.max_relations),
        ("ast_node_capacity", requirements.ast_nodes, limits.max_ast_nodes),
        ("ast_depth_capacity", requirements.max_ast_depth, limits.max_ast_depth),
    )
    for code, required, available in capacities:
        if _capacity_exceeded(required, available):
            return FormulaEngineIssue(code, f"formula requires capacity {required}")
    return None
