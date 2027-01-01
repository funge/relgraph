# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import ast
import math
from bisect import bisect_left
from dataclasses import dataclass
from enum import Enum, auto
from functools import lru_cache

from ..evaluation.context import _IntervalOps
from ..formulas.model import _absolute_value_argument, _constant_integer, _Formula
from ..intervals.kernel import _CInterval
from ..intervals.logic import Ternary

# Adjacent binary64 values enclosing mathematical pi.
_PI_LO = float.fromhex("0x1.921fb54442d18p+1")
_PI_HI = float.fromhex("0x1.921fb54442d19p+1")
_PHASE_MAGNITUDE_LIMIT = 2**20


class _PhaseScope(Enum):
    DECLINED = auto()
    LOCAL_ONLY = auto()
    CACHED = auto()


def _call(node: ast.AST, name: str) -> ast.expr | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
        and len(node.args) == 1
        and not node.keywords
    ):
        return node.args[0]
    return None


def _trig_args(
    left: ast.expr, right: ast.expr
) -> tuple[ast.expr, ast.expr, int] | None:
    """Reduce equality to A±B = pi/2 (mod 2pi, or pi for absolute values)."""
    abs_left, abs_right = map(_absolute_value_argument, (left, right))
    period = 2
    if abs_left is not None and abs_right is not None:
        left, right, period = abs_left, abs_right, 1
    for sine, cosine in ((left, right), (right, left)):
        a, b = _call(sine, "sin"), _call(cosine, "cos")
        if a is not None and b is not None:
            return a, b, period
    return None


class _Decline(Exception):
    pass


@dataclass(frozen=True)
class _PhaseProgram:
    instructions: tuple[tuple[str, int, int], ...]
    roots: tuple[tuple[int, int], ...]
    alternative_root_masks: tuple[int, ...]


def _compile_phase_program(formula: _Formula) -> _PhaseProgram | None:
    if not 0 < len(formula.alternatives) <= 32:
        return None
    instructions = [("x", 0, 0), ("y", 0, 0)]
    interned = {instruction: i for i, instruction in enumerate(instructions)}

    def intern(op: str, a: int, b: int = 0) -> int:
        key = op, a, b
        previous = interned.get(key)
        if previous is not None:
            return previous
        if len(instructions) >= 128:
            raise _Decline
        index = len(instructions)
        instructions.append(key)
        interned[key] = index
        return index

    def compile_expr(node: ast.expr, depth: int = 0) -> int:
        if depth >= 128:
            raise _Decline
        if isinstance(node, ast.Name) and node.id in ("x", "y"):
            return int(node.id == "y")
        if isinstance(node, ast.Constant):
            integer = _constant_integer(node)
            if integer is not None and abs(integer) <= 2**53:
                return intern("constant", integer)
            raise _Decline
        if isinstance(node, ast.UnaryOp):
            arg = compile_expr(node.operand, depth + 1)
            if isinstance(node.op, ast.UAdd):
                return arg
            if isinstance(node.op, ast.USub):
                return intern("neg", arg)
        if isinstance(node, ast.BinOp):
            a = compile_expr(node.left, depth + 1)
            if isinstance(node.op, ast.Pow) and _constant_integer(node.right) == 2:
                return intern("square", a)
            b = compile_expr(node.right, depth + 1)
            for kind, op in ((ast.Add, "add"), (ast.Sub, "sub"), (ast.Mult, "mul")):
                if isinstance(node.op, kind):
                    return intern(op, a, b)
        for op in ("sin", "cos", "sqrt"):
            arg_node = _call(node, op)
            if arg_node is not None:
                return intern(op, compile_expr(arg_node, depth + 1))
        raise _Decline

    roots: dict[tuple[int, int], int] = {}
    alternative_root_masks = []
    try:
        for alternative in formula.alternatives:
            if len(alternative) != 1 or alternative[0].operator not in ("=", "=="):
                return None
            pair = _trig_args(alternative[0].left, alternative[0].right)
            if pair is None:
                return None
            a, b, period = pair
            i, j = compile_expr(a), compile_expr(b)
            difference = (intern("sub", i, j), period)
            summation = (intern("add", i, j), period)
            a_index = roots.setdefault(difference, len(roots))
            b_index = roots.setdefault(summation, len(roots))
            alternative_root_masks.append((1 << a_index) | (1 << b_index))
    except _Decline:
        return None
    return _PhaseProgram(
        tuple(instructions), tuple(roots), tuple(alternative_root_masks)
    )


type _PhaseTargets = list[tuple[int, _CInterval]]
type _PhaseBounds = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class _PhaseCertificate:
    owner: object
    bounds: _PhaseBounds
    targets: tuple[tuple[int, _CInterval], ...]


class _TrigPhaseProof:
    """Share every unique node per box. Admit pure finite branch predicates only."""

    def __init__(self, program: _PhaseProgram, ops: _IntervalOps) -> None:
        self._ops = ops
        self._roots = program.roots
        self._alternative_root_masks = program.alternative_root_masks
        self._instructions = program.instructions[2:]
        self._steps = tuple(
            (i, op, a, b) for i, (op, a, b) in enumerate(self._instructions, 2)
        )
        self._constants = {
            a: ops.point(a) for op, a, _ in self._instructions if op == "constant"
        }
        self._binary = {"add": ops.add, "sub": ops.sub, "mul": ops.mul}
        self._unary = {"neg": ops.neg, "sin": ops.sin, "cos": ops.cos, "sqrt": ops.sqrt}
        dependencies = [0, 0]
        for i, op, a, b in self._steps:
            deps = 0 if op == "constant" else dependencies[a]
            if op in self._binary:
                deps |= dependencies[b]
            dependencies.append(deps | (1 << i))
        self._root_steps = tuple(
            tuple(step for step in self._steps if dependencies[root] & (1 << step[0]))
            for root, _ in self._roots
        )
        self._certificate_owner = object()
        self._sparse_steps = lru_cache(maxsize=2048)(self._make_sparse_steps)
        self._point_slots = lru_cache(maxsize=2048)(self._new_point_slots)
        self._scope: (
            tuple[
                float,
                float,
                float,
                float,
                tuple[tuple[tuple[float, ...], tuple[_CInterval, ...]], ...],
            ]
            | None
        ) = None

    @property
    def supports_region_inheritance(self) -> bool:
        """Avoid the extra bookkeeping on small phase programs."""
        return len(self._roots) >= 8

    @property
    def supports_alternative_pruning(self) -> bool:
        return len(self._alternative_root_masks) >= 3

    def matches_box(self, certificate: _PhaseCertificate, x: _CInterval, y: _CInterval) -> bool:
        return (
            certificate.owner is self._certificate_owner
            and certificate.bounds == (x.lo, x.hi, y.lo, y.hi)
        )

    def active_alternatives(
        self, certificate: _PhaseCertificate | None, x: _CInterval, y: _CInterval
    ) -> int | None:
        """Select original OR branches that could reach a phase target."""
        if certificate is None or not self.matches_box(certificate, x, y):
            return None
        active_roots = 0
        for root, _ in certificate.targets:
            active_roots |= 1 << root
        active = 0
        for i, mask in enumerate(self._alternative_root_masks):
            if active_roots & mask:
                active |= 1 << i
        all_alternatives = (1 << len(self._alternative_root_masks)) - 1
        return active if 0 < active < all_alternatives else None

    def _make_sparse_steps(
        self, roots: tuple[int, ...]
    ) -> tuple[tuple[int, str, int, int], ...]:
        needed = {step[0] for root in roots for step in self._root_steps[root]}
        return tuple(step for step in self._steps if step[0] in needed)

    def _restrict_region_targets(
        self, parent: _PhaseCertificate, x: _CInterval, y: _CInterval
    ) -> _PhaseTargets | None:
        if parent.owner is not self._certificate_owner:
            return None
        x0, x1, y0, y1 = parent.bounds
        if not (x0 <= x.lo <= x.hi <= x1 and y0 <= y.lo <= y.hi <= y1):
            return None
        roots = tuple(dict.fromkeys(index for index, _ in parent.targets))
        if len(roots) * 3 > 2 * len(self._roots):
            return None  # The full DAG is cheaper when most roots remain.
        values = [x, y] + [x] * len(self._steps)
        if not self._execute(values, self._sparse_steps(roots)):
            return None
        return [
            pair
            for pair in parent.targets
            if (value := values[self._roots[pair[0]][0]]).lo <= pair[1].hi
            and pair[1].lo <= value.hi
        ]

    def prepare_scope(self, x: _CInterval, y: _CInterval) -> _PhaseScope:
        """Distinguish a wide catalog from an invalid proof domain.

        For a valid scope with too many targets, try the existing directed
        target enumeration on each smaller box. It keeps the same per-box
        cap and issues no certificate when that cap is exceeded.
        """
        self._scope = None
        phases = self._eval(x, y)
        if phases is None or any(
            max(abs(value.lo), abs(value.hi)) > _PHASE_MAGNITUDE_LIMIT
            for value in phases
        ):
            return _PhaseScope.DECLINED
        catalogs = []
        for (_, period), value in zip(self._roots, phases, strict=True):
            indices = _target_indices(value, period)
            if indices is None:
                return _PhaseScope.LOCAL_ONLY
            targets = tuple(
                self._ops.pi_multiple(2 * period * k + 1, 2) for k in indices
            )
            catalogs.append((tuple(t.hi for t in targets), targets))
        self._scope = (x.lo, x.hi, y.lo, y.hi, tuple(catalogs))
        return _PhaseScope.CACHED

    def _eval(self, x: _CInterval, y: _CInterval) -> tuple[_CInterval, ...] | None:
        values = [x, y] + [x] * len(self._steps)
        if not self._execute(values, self._steps):
            return None
        return tuple(values[index] for index, _ in self._roots)

    def _execute(
        self,
        values: list[_CInterval],
        steps: tuple[tuple[int, str, int, int], ...],
        ready: set[int] | None = None,
    ) -> bool:
        ops = self._ops
        for i, op, a, b in steps:
            if ready is not None and i in ready:
                continue
            if op == "constant":
                value = self._constants[a]
            elif op in self._binary:
                value = self._binary[op](values[a], values[b])
            else:
                arg = values[a]
                if op == "square":
                    lo, hi = arg.lo, arg.hi
                    outer = ops.point(max(abs(lo), abs(hi)))
                    inner = ops.point(min(abs(lo), abs(hi)) if lo * hi > 0 else 0)
                    value = ops.make(ops.mul(inner, inner).lo, ops.mul(outer, outer).hi)
                else:
                    if op == "sqrt" and arg.lo < 0:
                        return False
                    value = self._unary[op](arg)
            if (
                not math.isfinite(value.lo)
                or not math.isfinite(value.hi)
                or value.lo > value.hi
            ):
                return False
            values[i] = value
            if ready is not None:
                ready.add(i)
        return True

    def _new_point_slots(
        self, x: float, y: float
    ) -> tuple[list[_CInterval], set[int]]:
        a, b = self._ops.point(x), self._ops.point(y)
        return [a, b] + [a] * len(self._steps), set()

    def _witness(
        self,
        targets: list[tuple[int, _CInterval]],
        witness_x: _CInterval,
        witness_y: _CInterval,
    ) -> Ternary:
        # Exact inward coordinates, not pixel/edge indices: neighboring
        # cells can have distinct representable endpoints on the same edge.
        corners = tuple(
            self._point_slots(a, b)
            for a in (witness_x.lo, witness_x.hi)
            for b in (witness_y.lo, witness_y.hi)
        )
        for index, target in targets:
            root, _ = self._roots[index]
            steps = self._root_steps[index]
            below = above = False
            for values, ready in corners:
                if not self._execute(values, steps, ready):
                    # Invalid arithmetic cannot supply a directed sign.
                    continue
                value = values[root]
                below |= value.hi < target.lo
                above |= value.lo > target.hi
                if below and above:
                    return Ternary.PRESENT
        return Ternary.UNDECIDED

    def _candidate_targets(
        self, x: _CInterval, y: _CInterval
    ) -> _PhaseTargets | None:
        if not (
            math.isfinite(x.lo)
            and math.isfinite(x.hi)
            and x.lo <= x.hi
            and math.isfinite(y.lo)
            and math.isfinite(y.hi)
            and y.lo <= y.hi
        ):
            return None
        phases = self._eval(x, y)
        if phases is None:
            return None
        targets = []
        scope = self._scope
        if (
            scope is not None
            and scope[0] <= x.lo <= x.hi <= scope[1]
            and scope[2] <= y.lo <= y.hi <= scope[3]
        ):
            for index, (value, (highs, catalog)) in enumerate(
                zip(phases, scope[4], strict=True)
            ):
                start = bisect_left(highs, value.lo)
                for target in catalog[start:]:
                    if target.lo > value.hi:
                        break
                    targets.append((index, target))
        else:
            for i, ((_, period), value) in enumerate(
                zip(self._roots, phases, strict=True)
            ):
                indices = _target_indices(value, period)
                if indices is None:
                    return None
                for k in indices:
                    target = self._ops.pi_multiple(2 * period * k + 1, 2)
                    if target.lo <= value.hi and value.lo <= target.hi:
                        targets.append((i, target))
        return targets

    def _centered_range(
        self, x: _CInterval, y: _CInterval, index: int
    ) -> _CInterval | None:
        """Enclose a smooth phase on its original closed outer box."""
        cx, cy = x.lo / 2 + x.hi / 2, y.lo / 2 + y.hi / 2
        if not (
            math.isfinite(cx)
            and math.isfinite(cy)
            and x.lo <= cx <= x.hi
            and y.lo <= cy <= y.hi
        ):
            return None
        steps = self._root_steps[index]
        # The phase runner also admits sqrt, but this contractor deliberately
        # does not reason about its derivative or one-sided endpoints.
        if any(op == "sqrt" for _, op, _, _ in steps):
            return None
        ops = self._ops
        px, py = ops.point(cx), ops.point(cy)
        size = len(self._steps)
        bounds = [x, y] + [x] * size
        point = [px, py] + [px] * size
        if not self._execute(bounds, steps) or not self._execute(point, steps):
            return None
        zero, one = ops.point(0), ops.point(1)
        dx, dy = [one, zero] + [zero] * size, [zero, one] + [zero] * size

        # Directed automatic differentiation encloses each partial throughout
        # the outer box, not just at the center.
        for j, op, a, b in steps:
            if op == "constant":
                continue
            if op in ("add", "sub"):
                combine = self._binary[op]
                dx[j], dy[j] = combine(dx[a], dx[b]), combine(dy[a], dy[b])
            elif op == "mul":
                dx[j] = ops.add(ops.mul(bounds[a], dx[b]), ops.mul(bounds[b], dx[a]))
                dy[j] = ops.add(ops.mul(bounds[a], dy[b]), ops.mul(bounds[b], dy[a]))
            else:
                if op == "sin":
                    factor = ops.cos(bounds[a])
                elif op == "cos":
                    factor = ops.neg(ops.sin(bounds[a]))
                elif op == "square":
                    factor = ops.add(bounds[a], bounds[a])
                elif op == "neg":
                    factor = ops.neg(one)
                else:
                    return None
                dx[j], dy[j] = ops.mul(factor, dx[a]), ops.mul(factor, dy[a])
            if not all(
                math.isfinite(v.lo) and math.isfinite(v.hi) and v.lo <= v.hi
                for v in (dx[j], dy[j])
            ):
                return None

        # The segment from the center to any point stays in the box; the
        # gradient enclosure along that segment justifies the linear bound.
        root = self._roots[index][0]
        value = ops.add(
            point[root],
            ops.add(
                ops.mul(dx[root], ops.sub(x, px)),
                ops.mul(dy[root], ops.sub(y, py)),
            ),
        )
        if not (
            math.isfinite(value.lo) and math.isfinite(value.hi) and value.lo <= value.hi
        ):
            return None
        return value

    def _centered_targets(
        self, targets: _PhaseTargets, x: _CInterval, y: _CInterval
    ) -> _PhaseTargets:
        # The ordinary phase screen always runs first. Bound the extra work
        # and keep any target that a centered enclosure cannot exclude.
        if not 0 < len(targets) <= 4:
            return targets
        ranges: dict[int, _CInterval | None] = {}
        keep = []
        for index, target in targets:
            if index not in ranges:
                ranges[index] = self._centered_range(x, y, index)
            bound = ranges[index]
            if bound is None or (bound.lo <= target.hi and target.lo <= bound.hi):
                keep.append((index, target))
        return keep

    def _classify_targets(
        self,
        targets: _PhaseTargets,
        x: _CInterval,
        y: _CInterval,
        witness_x: _CInterval | None,
        witness_y: _CInterval | None,
    ) -> Ternary:
        if not targets:
            return Ternary.ABSENT
        if (
            witness_x is None
            or witness_y is None
            or not x.lo <= witness_x.lo <= witness_x.hi <= x.hi
            or not y.lo <= witness_y.lo <= witness_y.hi <= y.hi
        ):
            return Ternary.UNDECIDED
        return self._witness(targets, witness_x, witness_y)

    def classify(
        self,
        x: _CInterval,
        y: _CInterval,
        witness_x: _CInterval | None = None,
        witness_y: _CInterval | None = None,
    ) -> Ternary | None:
        targets = self._candidate_targets(x, y)
        if targets is None:
            return None
        return self._classify_targets(targets, x, y, witness_x, witness_y)

    def classify_with_certificate(
        self,
        x: _CInterval,
        y: _CInterval,
        witness_x: _CInterval | None,
        witness_y: _CInterval | None,
        *,
        region_parent: _PhaseCertificate | None = None,
        tighten_phase_range: bool = False,
    ) -> tuple[Ternary | None, _PhaseCertificate | None]:
        targets = (
            None
            if region_parent is None
            else self._restrict_region_targets(region_parent, x, y)
        )
        if targets is None:
            targets = self._candidate_targets(x, y)
        if targets is None:
            return None, None
        if tighten_phase_range:
            targets = self._centered_targets(targets, x, y)
        state = self._classify_targets(targets, x, y, witness_x, witness_y)
        certificate = (
            _PhaseCertificate(self._certificate_owner, (x.lo, x.hi, y.lo, y.hi),
                              tuple(targets))
            if state == Ternary.UNDECIDED else None
        )
        return state, certificate

    def restrict_certificate(
        self, parent: _PhaseCertificate, x: _CInterval, y: _CInterval
    ) -> _PhaseCertificate | None:
        """Filter live targets only within their directed proof's closed box."""
        if parent.owner is not self._certificate_owner:
            return None
        bounds = (x.lo, x.hi, y.lo, y.hi)
        x0, x1, y0, y1 = bounds
        a, b, c, d = parent.bounds
        if not (a <= x0 <= x1 <= b and c <= y0 <= y1 <= d):
            return None
        values = [x, y] + [x] * len(self._steps)
        ready: set[int] = set()
        live = []
        for i, target in parent.targets:
            if not self._execute(values, self._root_steps[i], ready):
                return None
            value = values[self._roots[i][0]]
            if value.lo <= target.hi and target.lo <= value.hi:
                live.append((i, target))
        return _PhaseCertificate(self._certificate_owner, bounds, tuple(live))


def _target_indices(value: _CInterval, period: int) -> range | None:
    """Enclose the lattice index using directed quotient/subtraction bounds."""
    if max(abs(value.lo), abs(value.hi)) > _PHASE_MAGNITUDE_LIMIT:
        return None
    lo = math.nextafter(value.lo / (_PI_HI if value.lo >= 0 else _PI_LO), -math.inf)
    hi = math.nextafter(value.hi / (_PI_LO if value.hi >= 0 else _PI_HI), math.inf)
    first = math.ceil(math.nextafter(lo - 0.5, -math.inf) / period)
    last = math.floor(math.nextafter(hi - 0.5, math.inf) / period)
    if last - first + 1 > 24:
        return None
    return range(first, last + 1)
