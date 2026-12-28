# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import ast
import itertools
import math
import os
import unittest
from unittest.mock import Mock

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.proofs.shared_comparison import _pairs, _shared_comparison
from relgraph_render.renderer import ProgressiveRenderer


class PairTests(unittest.TestCase):
    def test_exact_complete_graph_only(self):
        for args, complete in (
            ("min(x,y),min(z,x),min(y,z)", True),
            ("min(x,y),min(z,x)", False),
            ("min(x,y),min(z,x),min(y,x)", False),
            ("min(x,y),min(z,x),min(z,z)", False),
            ("min(x,y),min(z,x),max(y,z)", False),
            ("min(x,y),min(z,x),min(y,z,x)", False),
        ):
            with self.subTest(args=args):
                node = ast.parse(f"max({args})", mode="eval").body
                self.assertEqual(_pairs(node, "min") is not None, complete)


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.ops = _IntervalOps(os.environ["RELGRAPH_TEST_LIBRARY"])
        self.point = self.ops.point
        self.box = self.ops.make

    def compile(self, source):
        return _shared_comparison(parse_formula(source, optimize_for_rendering=True), self.ops)

    def test_both_ranks_with_ties(self):
        terms = ("x", "y", "x+y", "1")
        for outer, inner in (("min", "max"), ("max", "min")):
            pairs = tuple(itertools.combinations(terms, 2))
            args = ",".join(f"{inner}({b},{a})" for a, b in pairs)
            plan = self.compile(f"0 < {outer}({args})")
            for x, y in itertools.product(range(-2, 3), repeat=2):
                values = (x, y, x+y, 1)
                edges = itertools.combinations(values, 2)
                value = min(map(max, edges)) if outer == "min" else max(map(min, edges))
                self.assertEqual(
                    plan.classify(self.point(x), self.point(y)),
                    Ternary.PRESENT if value > 0 else Ternary.ABSENT,
                )

    def test_missing_edge_preserves_original(self):
        # The missing edge would change the result at (3, 4).
        for extra in ("", ",min(0,x+1)"):
            plan = self.compile(f"max(min(x+1,0),min(y,0){extra}) > x+1-3")
            self.assertEqual(plan.classify(self.point(3), self.point(4)), Ternary.ABSENT)

    def test_one_per_axis_and_one_per_box(self):
        self.ops.sin = Mock(wraps=self.ops.sin)
        self.ops.cos = Mock(wraps=self.ops.cos)
        plan = self.compile("sin(x)+cos(x+y)+cos(x+y)>sin(y)+sin(x)+cos(pi/3)")
        self.assertEqual(self.ops.cos.call_count, 1)
        for y in (0, 1, 0):
            plan.classify(self.box(0, 1), self.point(y))
        self.assertEqual(self.ops.sin.call_count, 3)
        self.assertEqual(self.ops.cos.call_count, 4)
        plan.classify(self.box(0, math.nextafter(1, 2)), self.point(0))
        self.assertEqual(self.ops.sin.call_count, 4)

    def test_strict_contact_and_inner_ownership(self):
        plan = self.compile("x+y+(x+y)>2")
        a, b = self.point(1), self.point(math.nextafter(1, 2))
        x, y = self.box(a.lo, b.hi), self.point(-0.0)
        self.assertEqual(plan.classify(a, y), Ternary.ABSENT)
        self.assertEqual(plan.classify(x, y), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(x, y, a, y), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(x, y, self.point(2), y), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(x, y, b, y), Ternary.PRESENT)
        self.assertEqual(plan.classify(x, y, a, self.point(0)), Ternary.UNDECIDED)

    def test_both_smooth_branches_required(self):
        x = self.box(-1/2048, 1/2048)
        y = self.point(0)
        cancel = self.compile("(x+y)-(x+y)+abs(y)>0")
        self.assertEqual(cancel.classify(x, y), Ternary.UNDECIDED)
        self.assertEqual(cancel.classify(x, y, x, y), Ternary.ABSENT)
        for sign in ("x+y", "y-x"):
            plan = self.compile(f"({sign})-({sign})+abs({sign})>0")
            # The retained corner alone ties. One sign can be excluded
            # on the entire half-box but the opposite sign has a hit.
            half = self.box(0, x.hi)
            self.assertEqual(plan.classify(half, y, y, y), Ternary.UNDECIDED)
            self.assertEqual(plan.classify(half, y, half, y), Ternary.PRESENT)
        peak = self.compile("1-((x+y)*(x+y))*10000000>0")
        self.assertEqual(peak.classify(x, y, x, y), Ternary.UNDECIDED)
        self.assertEqual(peak.classify(x, y, y, y), Ternary.PRESENT)

    def test_decline(self):
        base = "sin(x)+sin(x)+y"
        for source in (
            f"{base}>0;x<1", f"{base}>0 or y=1", f"{base}=0", f"{base}>=0",
            f"{base}>1/y", f"{base}>1/0", f"{base}>sqrt(x)", f"{base}>x^2",
            f"{base}>0.99999999999999999", f"{base}>9007199254740993",
            "x*sin(x+y)*sin(x+y)>0", "x+y>1", "sin(x)+sin(x)>1",
        ):
            with self.subTest(source=source):
                self.assertIsNone(self.compile(source))
        plan = self.compile(f"{base}>0")
        self.assertIsNone(plan.classify(self.point(1025), self.point(0)))
        self.ops.add = lambda a, b: self.box(0, math.inf)
        plan = self.compile(f"{base}>0")
        self.assertIsNone(plan.classify(self.point(1), self.point(1)))

    def test_interrupt_during_witness_search(self):
        plan = self.compile("x+y+(x+y)>0")
        self.ops._cooperative_control = Mock(side_effect=[None, InterruptedError])
        x = self.box(-1, 1)
        with self.assertRaises(InterruptedError):
            plan.classify(x, x, x, x)

    def test_preview_and_depth_gates(self):
        for preview, depth in ((False, None), (True, 3), (True, None)):
            renderer = ProgressiveRenderer(
                "sin(x)+sin(x)+cos(y)>1", width=4, height=4,
                library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                preview=preview, max_subdivision_depth=depth,
            )
            self.assertEqual(renderer._shared_comparison is not None, preview and depth is None)

    def test_sub_ulp_pixel_cannot_borrow_outer_corner(self):
        renderer = ProgressiveRenderer(
            "x+y+(x+y)>2", bounds=(1, math.nextafter(1, 2), -1, 1),
            width=4, height=1, max_subdivision_depth=None, preview=True,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        edges = renderer._x_edges
        wx = renderer.ops.make(edges[1][1], edges[2][0])
        self.assertTrue(renderer.ops.is_empty(wx))
        x = renderer.ops.make(edges[1][0], edges[2][1])
        y = renderer.ops.point(0)
        state = renderer._classify_box(
            x, y, allow_existence_proof=True, witness_x=wx, witness_y=y,
            profile_source="region_pixel",
        )
        self.assertEqual(state, Ternary.UNDECIDED)
