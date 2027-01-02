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
from relgraph_render._engine.proofs.shared_comparison import (
    _ContinuousEquality, _pairs, _ray_hit, _shared_comparison,
)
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

    def test_cosine_band_requires_exact_open_threshold(self):
        lhs = "cos(sin(x+y)-cos(x-y))"
        for source in (lhs + ">0.75", "0.75<" + lhs):
            plan = self.compile(source)
            self.assertLessEqual(plan.width.lo, math.acos(0.75))
            self.assertGreaterEqual(plan.width.hi, math.acos(0.75))
        for source in (
            lhs + ">1.00000000000000001", lhs + ">1.0", lhs + ">0.0",
            lhs + ">=0.75", lhs + "<0.75", lhs + ">x", lhs + ">0.75;x>0",
            lhs + ">0.75 or y=0", "cos(sin(x+y)+cos(x-y))>0.75",
            "cos((x+y)-cos(x-y))>0.75", "cos(sin(x/y)-cos(x-y))>0.75",
            "cos(sin(sqrt(x+y))-cos(x-y))>0.75", "cos(sin(x)-cos(y))>0.75",
            "cos(sin(floor(x+y))-cos(x-y))>0.75",
        ):
            self.assertIsNone(self.compile(source), source)
        # This decimal rounds to one in binary64 but is strictly smaller.
        plan = self.compile("cos(sin(x+y)-sin(x-y))>0.99999999999999999")
        zero = self.point(0)
        self.assertEqual(plan.classify(zero, zero, zero, zero), Ternary.PRESENT)

    def test_cosine_band_needs_a_contained_hit(self):
        plan = self.compile("cos(sin(x+y)-sin(x-y))>0.999")
        x, y = self.point(0), self.box(-0.25, 0.25)
        self.assertEqual(plan.classify(x, y), Ternary.UNDECIDED)
        # Both endpoints miss. The segment between them crosses zero.
        for b in (y.lo, y.hi):
            self.assertEqual(plan.classify(x, self.point(b)), Ternary.ABSENT)
        self.assertEqual(plan.classify(x, y, x, y), Ternary.PRESENT)
        self.assertEqual(plan.classify(x, y, x, self.point(0.01)), Ternary.PRESENT)
        for inner in (self.box(-1, 1), self.box(0.25, -0.25), self.point(0.25)):
            self.assertEqual(plan.classify(x, y, x, inner), Ternary.UNDECIDED)
        self.assertIsNone(plan.classify(self.point(-1025), y))
        self.ops._cooperative_control = Mock(side_effect=[None, InterruptedError])
        with self.assertRaises(InterruptedError):
            plan.classify(x, y, x, y)

    def test_cosine_band_strict_ties_and_uncertain_endpoints(self):
        zero = self.point(0)
        for endpoint in (-0.5, 0.5):
            bounds = Mock(return_value=(self.point(endpoint), zero))
            exact = _ContinuousEquality(self.ops, bounds, self.point(0.5))
            self.assertEqual(exact.classify(zero, zero, zero, zero), Ternary.ABSENT)
            uncertain = self.box(0.5, math.nextafter(0.5, 1))
            plan = _ContinuousEquality(self.ops, bounds, uncertain)
            self.assertEqual(plan.classify(zero, zero, zero, zero), Ternary.UNDECIDED)

    def test_floor_phase_strip_ownership(self):
        plus = "sin(3**floor(y)*x+pi/2*(y-floor(y))-pi/2)=0"
        minus = plus.replace("+pi", "-pi")
        zero, one = self.point(0), self.point(1)
        row = self.box(0, 1)
        for source in (plus, minus, plus + " or " + minus):
            plan = self.compile(source)
            # At x=0 an integer is reached only at the excluded upper cut.
            self.assertEqual(plan.classify(zero, row, zero, row), Ternary.ABSENT)
            # The next strip owns the cut and contributes a singleton row.
            x = self.box(0.52, 0.53)
            self.assertEqual(plan.classify(x, one, x, one), Ternary.PRESENT)
        plan = self.compile(minus)
        x = self.box(0.52, 0.53)
        self.assertEqual(plan.classify(x, row, x, row), Ternary.PRESENT)
        self.assertEqual(plan.classify(x, row, x, zero), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(x, self.box(0, 0.99)), Ternary.ABSENT)
        x, y = self.box(-4.8, -4.6), self.point(-1)
        self.assertEqual(plan.classify(x, y, x, y), Ternary.PRESENT)
        self.assertIsNone(plan.classify(x, self.point(-33)))
        self.assertIsNone(plan.classify(self.point(1025), y))
        self.ops._cooperative_control = Mock(side_effect=[None, InterruptedError])
        with self.assertRaises(InterruptedError):
            plan.classify(zero, row)

    def test_floor_phase_exact_contact_and_inward_bounds(self):
        source = "sin(3**floor(y)*x+pi/2*(y-floor(y))-pi/4)=0"
        plan = self.compile(source)
        x, y = self.point(0), self.point(-0.5)
        self.assertEqual(plan.classify(x, y), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(x, y, x, y), Ternary.PRESENT)
        self.assertEqual(plan.classify(x, y, self.box(-1, 1), y), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(x, y, x, self.box(0, -1)), Ternary.UNDECIDED)
        swapped = self.compile(source.translate(str.maketrans("xy", "yx")))
        self.assertEqual(swapped.classify(y, x, y, x), Ternary.PRESENT)
        near = self.point(math.pi / 4)
        self.assertEqual(plan.classify(near, x, near, x), Ternary.UNDECIDED)

    def test_floor_phase_rejects_unmatched_branches(self):
        a = "sin(3**floor(y)*x+pi/2*(y-floor(y))-pi/4)=0"
        for other in (
            a.replace("3**", "5**"), a.replace("pi/2", "pi/3"),
            a.replace("pi/4", "pi/5"), a.replace("3**", "x**"),
            a.replace("pi/4", "pi/x"), a.replace("pi/2", "pi/2.00000000000000001"),
            a.replace("y-floor(y)", "y-floor(x)"), a.replace("*x", "*y"),
            a.replace("sin", "cos"), a.replace("=0", ">0"), a + ";y>0",
            a.replace("=0", "=0.0"), a.replace("=0", "=1e-400"),
            "x=0", a + " or " + a,
        ):
            self.assertIsNone(self.compile(a + " or " + other), other)

    def test_floor_phase_sub_ulp_pixel(self):
        for preview, depth, mode in (
            (False, None, "strict"), (True, 5, "strict"),
            (True, None, "removable_limits"), (True, None, "strict"),
        ):
            renderer = ProgressiveRenderer(
                "sin(3**floor(y)*x+pi/2*(y-floor(y))-pi/4)=0",
                bounds=(1, math.nextafter(1, 2), -1, 1), width=4, height=1,
                library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                preview=preview, max_subdivision_depth=depth, undefined_point_mode=mode,
            )
            self.assertEqual(renderer._shared_comparison is not None,
                             preview and depth is None and mode == "strict")
        edges = renderer._x_edges
        inner = renderer.ops.make(edges[1][1], edges[2][0])
        self.assertTrue(renderer.ops.is_empty(inner))
        outer = renderer.ops.make(edges[1][0], edges[2][1])
        y = self.box(-1, 1)
        self.assertEqual(renderer._shared_comparison.classify(outer, y, inner, y), Ternary.UNDECIDED)

    def test_equalities_require_total_continuous_mixed_operands(self):
        a = "sqrt(abs(x**2-y))"
        b = "x**2+y"
        self.assertIsNotNone(self.compile(f"{a}={b}"))
        for other in (
            "sqrt(x**2-y)", "sqrt(abs(x**2-y)+x)", "1/(x**2-y)",
            "floor(x**2-y)", "ln(abs(x**2-y))", "tan(x**2-y)",
            "sqrt(abs(x**3-y))", "sqrt(abs(x**2.000000000000001-y))",
        ):
            self.assertIsNone(self.compile(f"{other}={b}"), other)
        for source in (
            f"{a}={b};x>0", f"{a}={b} or y=x", f"{a}>{b}",
            f"{a}=x**2", f"{a}={a}", "x+y=abs(x+y)", "x+y=x-y",
        ):
            self.assertIsNone(self.compile(source), source)

    def test_contained_chord_or_exact_contact_only(self):
        plan = self.compile("x+y=x+y+x")
        span, zero = self.box(-1, 1), self.point(0)
        self.assertEqual(plan.classify(span, zero), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(span, zero, span, zero), Ternary.PRESENT)
        self.assertEqual(plan.classify(span, zero, zero, zero), Ternary.PRESENT)
        self.assertEqual(plan.classify(self.point(1), zero), Ternary.ABSENT)
        for inner in (self.box(-2, 1), self.box(1, -1), self.box(0.25, 1)):
            self.assertEqual(plan.classify(span, zero, inner, zero), Ternary.UNDECIDED)
        plan.sign = Mock(side_effect=[None, -1, -1, None])
        self.assertEqual(plan.classify(span, span, span, span), Ternary.UNDECIDED)
        self.ops._cooperative_control = Mock(side_effect=[None, InterruptedError])
        with self.assertRaises(InterruptedError):
            plan.classify(span, span, span, span)

    def test_continuity_through_square_root_cusp(self):
        plan = self.compile("sqrt(abs(x**2-y))=x**2+y")
        x, y = self.box(-1, 1), self.point(0)
        left, right = plan.bounds(x, y)
        self.assertEqual((left.lo, left.hi, right.lo, right.hi), (0, 1, 0, 1))
        # An interior zero exists even though both inward endpoints miss.
        small = self.box(-0.5, 0.5)
        self.assertEqual(plan.classify(small, y, small, y), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(small, y, y, y), Ternary.PRESENT)
        across = self.box(0.5, 1.5)
        self.assertEqual(plan.classify(across, y, across, y), Ternary.PRESENT)
        self.assertIsNone(plan.classify(self.point(1025), y))

    def test_paired_phase_comparison_and_ownership(self):
        a, b = "sin(y*cos(x))", "cos(y*sin(x))"
        for source in (f"{a}>{b}", f"{b}<{a}"):
            plan = self.compile(source)
            self.assertIsNotNone(plan)
            self.assertEqual(plan.classify(self.point(0), self.point(1)), Ternary.ABSENT)
        for source in (f"{a}>= {b}", f"{a}>cos(x*sin(y))", f"{a}>cos(y*sin(y))"):
            self.assertIsNone(self.compile(source))
        renderer = ProgressiveRenderer(
            "x+y=x+y+x", bounds=(1, math.nextafter(1, 2), -1, 1),
            width=4, height=1, max_subdivision_depth=None, preview=True,
            library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
        )
        edges = renderer._x_edges
        inner = renderer.ops.make(edges[1][1], edges[2][0])
        self.assertTrue(renderer.ops.is_empty(inner))
        outer = renderer.ops.make(edges[1][0], edges[2][1])
        y = renderer.ops.make(-1, 1)
        self.assertEqual(renderer._shared_comparison.classify(outer, y, inner, y), Ternary.UNDECIDED)

    def test_polar_product_admission(self):
        p = "sin(sqrt((x-2)**2+y**2))*cos(4*atan(y/(x-2)))"
        q = "sin(sqrt(x**2+(y+3)**2))*cos(4*atan((y+3)/x))"
        value = f"{p}*{q}"
        bands = f"{value} in {{[-1/4,0],[1/2,inf]}}"
        self.assertIsNotNone(self.compile(bands))
        self.assertIsNotNone(self.compile(value + ">0"))
        for source in (
            bands.replace("4*atan", "6*atan"),
            bands.replace("4*atan", "8*atan", 1),
            bands.replace("x-2", "x-3", 1),
            bands.replace("x-2", "x-2.00000000000000001"),
            bands.replace("**2", "**3", 1),
            bands.replace("y+3", "y+x"),
            bands.replace("1/2", "1/x"),
            bands.replace("1/4", "1/4.00000000000000001"),
            bands.replace("cos(", "sin(", 1),
            value + ">=0", value + ">1", value + ">0;x>0",
            value + ">0 or y=1", value + "*x>0",
            "*".join([p] * 5) + ">0",
            f"-1/4<={p};{q}<=0 or 1/2<={p}",
            f"-1/4<={p};{p}<=0 or 1/2<={q}",
        ):
            self.assertIsNone(self.compile(source), source)

    def test_polar_product_numeric_symmetry_preserves_original_holes(self):
        plan = self.compile("sin(sqrt((x-2)**2+y**2))*cos(4*atan(y/(x-2)))>0")
        pole, one = self.point(2), self.point(1)
        self.assertEqual(plan.classify(pole, one), Ternary.ABSENT)
        self.assertEqual(plan.classify(pole, self.point(0)), Ternary.ABSENT)
        crossing = self.box(1.99, 2.01)
        self.assertEqual(plan.classify(crossing, one), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(crossing, one, pole, one), Ternary.UNDECIDED)
        for invalid in (self.box(2.01, 2), self.point(3), None):
            self.assertEqual(plan.classify(crossing, one, invalid, one), Ternary.UNDECIDED)
        for x in (math.nextafter(2, 1), math.nextafter(2, 3)):
            self.assertEqual(plan.classify(crossing, one, self.point(x), one), Ternary.PRESENT)
        self.assertEqual(plan.classify(one, one), Ternary.ABSENT)
        self.assertEqual(plan.classify(one, self.point(0)), Ternary.PRESENT)
        self.assertIsNone(plan.classify(self.point(1025), one))
        self.ops._cooperative_control = Mock(side_effect=[None, InterruptedError])
        with self.assertRaises(InterruptedError):
            plan.classify(crossing, one, crossing, one)

    def test_polar_band_contacts_and_adjacent_values(self):
        p = "sin(sqrt(x**2+y**2))*cos(4*atan(y/x))"
        soft = self.compile(p + " in {[-1/4,0],[1/2,inf]}")
        strict = self.compile(p + ">0")
        x, y = self.point(1), self.point(0)
        # Supply exact factor ranges to isolate the comparison at ties.
        for value in (-0.25, 0.0, 0.5):
            for t in (math.nextafter(value, -1), value, math.nextafter(value, 1)):
                soft.factor = strict.factor = Mock(return_value=self.point(t))
                for plan, accepted in ((soft, -0.25 <= t <= 0 or t >= 0.5), (strict, t > 0)):
                    self.assertEqual(plan.classify(x, y), Ternary.PRESENT if accepted else Ternary.ABSENT)
        soft.factor = Mock(return_value=self.box(-0.5, 0.75))
        self.assertEqual(soft.classify(x, y), Ternary.UNDECIDED)

    def test_polar_pixel_needs_inward_ownership(self):
        for preview, depth, mode in (
            (False, None, "strict"), (True, 5, "strict"),
            (True, None, "removable_limits"), (True, None, "strict"),
        ):
            renderer = ProgressiveRenderer(
                "sin(sqrt(x**2+y**2))*cos(4*atan(y/x))>0",
                bounds=(1, math.nextafter(1, 2), -1, 1), width=4, height=1,
                library_path=os.environ["RELGRAPH_TEST_LIBRARY"],
                preview=preview, max_subdivision_depth=depth, undefined_point_mode=mode,
            )
            self.assertEqual(renderer._shared_comparison is not None,
                             preview and depth is None and mode == "strict")
        edges = renderer._x_edges
        inner = renderer.ops.make(edges[1][1], edges[2][0])
        self.assertTrue(renderer.ops.is_empty(inner))
        outer = renderer.ops.make(edges[1][0], edges[2][1])
        y = renderer.ops.point(0)
        self.assertEqual(renderer._shared_comparison.classify(outer, y, inner, y), Ternary.UNDECIDED)

    @staticmethod
    def ranks(a="x+y", b="y-x", threshold="1"):
        g = "gcd(x,y)"
        selectors = (
            f"max({g},{a},{b})",
            f"max(min({g},{a}),min({g},{b}),min({a},{b}))",
            f"min({g},{a},{b})",
        )
        return " or ".join(
            f"floor(2+sin(sqrt(x**2+y**2)))={k};{expr}>{threshold}"
            for k, expr in enumerate(selectors, 1)
        )

    def test_require_complete_ranks_and_total_leaves(self):
        source = self.ranks()
        self.assertIsNotNone(self.compile(source))
        for other in (
            source.split(" or ", 1)[1], source + ";x>0", source + " or x=0",
            source.replace("=3;", "=2;"), source.replace("sin(", "cos(", 1),
            source.replace("x**2", "x**3", 1), source.replace("x+y", "x-y", 1),
            source.replace("min(x+y,y-x)", "min(gcd(x,y),y-x)"),
            source.replace("gcd(x,y)", "gcd(x,x)", 1),
            source.replace(">1", ">=1", 1), source.replace(">1", ">2", 1),
            self.ranks(a="x/y"), self.ranks(a="sqrt(x)"), self.ranks(b="1/x"),
            self.ranks(threshold="1.0000000000000001"), self.ranks(threshold="0"),
            self.ranks(threshold="x"),
        ):
            self.assertNotEqual(other, source)
            self.assertIsNone(self.compile(other), other)

    def test_projected_ray_intersection_matches_primitive_directions(self):
        from fractions import Fraction

        def hit(x, y, t):
            for p, q in itertools.product(range(-4, 5), repeat=2):
                if math.gcd(p, q) != 1:
                    continue
                lo, hi = Fraction(t), Fraction(5)
                for interval, c in ((x, p), (y, q)):
                    if not c:
                        if not interval.lo <= 0 <= interval.hi:
                            break
                        continue
                    a, b = (Fraction(v)/c for v in (interval.lo, interval.hi))
                    lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
                else:
                    if hi > t and lo <= hi:
                        return True
            return False

        for i, j in itertools.product(range(-8, 9, 2), repeat=2):
            for w, h in ((0, 0), (0.25, 0.5), (0.5, 0)):
                x = self.box(i/2, i/2+w)
                y = self.box(j/2, j/2+h)
                for threshold in (1, 2):
                    self.assertEqual(_ray_hit(x, y, threshold), hit(x, y, threshold))
        one = self.point(1)
        above = self.point(math.nextafter(1, 2))
        self.assertFalse(_ray_hit(one, one, 1))
        self.assertTrue(_ray_hit(above, above, 1))
        self.assertFalse(_ray_hit(above, one, 1))
        self.assertFalse(_ray_hit(self.point(0), self.point(0), 1))

    def test_ray_witness_needs_owned_coordinates_and_other_votes(self):
        plan = self.compile(self.ranks())
        # Rank two. Only x+y passes throughout and only x=y has a divisor >1.
        axis = self.box(1.5, 1.75)
        lo, hi = self.point(1.5), self.point(1.75)
        self.assertEqual(plan.classify(axis, axis), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(axis, axis, lo, lo), Ternary.PRESENT)
        for wx in (hi, self.box(1.75, 1.5), self.point(2)):
            self.assertEqual(plan.classify(axis, axis, wx, lo), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(hi, lo), Ternary.ABSENT)
        self.assertEqual(plan.classify(lo, lo, lo, lo), Ternary.PRESENT)
        tied = self.point(1)
        self.assertEqual(plan.classify(tied, tied, tied, tied), Ternary.ABSENT)
        self.assertEqual(plan.classify(self.point(0), self.point(0)), Ternary.ABSENT)
        # Negative sine requires only the ray. Its hit is still not uniform.
        neg = self.box(-3.5, -3.25)
        self.assertEqual(plan.classify(neg, neg), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(neg, neg, neg, neg), Ternary.PRESENT)

    def test_rank_three_at_isolated_maximum(self):
        plan = self.compile(self.ranks(b="x-y"))
        # The closed radius range straddles pi/2. Both smooth terms pass,
        # but 0 < y < 1 rules out a third vote at the peak.
        x, y = self.box(1.5, 1.6), self.point(0.25)
        self.assertEqual(plan.classify(x, y), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(x, y, x, y), Ternary.PRESENT)
        self.assertEqual(plan.classify(self.point(1.5), y), Ternary.PRESENT)
        self.assertIsNone(plan.classify(self.point(32), y))
        self.ops._cooperative_control = Mock(side_effect=InterruptedError)
        with self.assertRaises(InterruptedError):
            plan.classify(x, y)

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

    def test_shared_extremum_power_scope(self):
        base = "cos(max(x+y,x-y))+sin(x+y)"
        for n in ("2", "3"):
            self.assertIsNotNone(self.compile(f"{base}>x^{n}"))
            self.assertIsNotNone(self.compile(f"y^{n}<{base}"))
        for n in ("0", "4", "(-1)", "(1/2)", "2.00000000000000001", "3.0", "y"):
            self.assertIsNone(self.compile(f"{base}>x^{n}"), n)
        for source in (
            f"{base}>(1/x)^2", f"{base}>sqrt(y)^3", f"{base}>x^3;x>0",
            f"{base}>=x^3", f"{base}>x^2 or y=1", f"{base}=(x+y)^3",
            "max(x,y)>x^2", "sin(x+y)+cos(x+y)>y^3",
            "max(x^2,y^2)>x^2", "max((x+y)^3,(x+y)^2)>(x+y)^3",
            "sin(min(x,y))>x^2",
        ):
            self.assertIsNone(self.compile(source), source)

    def test_signed_powers_and_reuse(self):
        self.ops.add = Mock(wraps=self.ops.add)
        x, y = self.box(-3, 1), self.point(1)
        for n, lo, hi in ((2, 0, 4), (3, -8, 8)):
            plan = self.compile(f"sin(min(x+y,x-y))>(x+y)^{n}")
            self.ops.add.reset_mock()
            _, right = plan.bounds(x, y)
            self.ops.add.assert_called_once()
            self.assertEqual((right.lo, right.hi), (lo, hi))
            for k in (-3, -1, 0, 1, 2):
                _, b = plan.bounds(self.point(k), self.point(0))
                self.assertEqual((b.lo, b.hi), (k**n, k**n))

    def test_powered_extrema_need_a_contained_strict_witness(self):
        plan = self.compile("cos(min(x+y,0))<(x+y)^3")
        one, zero = self.point(1), self.point(0)
        edge = math.nextafter(1, 2)
        x = self.box(1, edge)
        self.assertEqual(plan.classify(one, zero), Ternary.ABSENT)
        self.assertEqual(plan.classify(x, zero, x, zero), Ternary.PRESENT)
        for inner in (one, self.box(edge, 1), self.point(2), None):
            self.assertEqual(plan.classify(x, zero, inner, zero), Ternary.UNDECIDED)
        self.ops._cooperative_control = Mock(side_effect=[None, InterruptedError])
        with self.assertRaises(InterruptedError):
            plan.classify(x, zero, x, zero)

    def test_powered_extrema_decline_overflow(self):
        source = "cos(max(x+y,x-y))+sin(x+y)>" + "((((x^3)^3)^3)^3)^3"
        plan = self.compile(source)
        self.assertIsNone(plan.classify(self.point(1024), self.point(1)))

    def test_complementary_guards_and_strict_ties(self):
        a = "cos(x)+y>0;x<=0"
        b = "cos(x)+y>2;x>0"
        zero = self.point(0)
        near = self.box(-0.01, 0.01)
        for source in (a + " or " + b, b + " or " + a):
            plan = self.compile(source)
            self.assertIsNotNone(plan)
            self.assertEqual(plan.classify(zero, zero), Ternary.PRESENT)
            self.assertEqual(plan.classify(zero, self.point(-1)), Ternary.ABSENT)
            self.assertEqual(plan.classify(self.point(0.01), zero), Ternary.ABSENT)
            self.assertEqual(plan.classify(near, zero), Ternary.UNDECIDED)
            self.assertEqual(plan.classify(near, zero, zero, zero), Ternary.PRESENT)
            for wx in (self.point(0.01), self.point(-1), self.ops.empty(), None):
                self.assertEqual(plan.classify(near, zero, wx, zero), Ternary.UNDECIDED)

    def test_guarded_program_requires_exact_partition_and_common_value(self):
        a = "cos(x)+y>0;x<=0"
        b = "cos(x)+y>2;x>0"
        for other in (
            "cos(x)+y>2;y>0", "cos(x)+y>2;x>=0", "cos(x)+y>2;x>1",
            "cos(y)+x>2;x>0", "cos(x)+y>=2;x>0", "cos(x)+y>1/x;x>0",
            "cos(x)+y>y^3;x>0", "cos(x)+y>y^2.00000000000000001;x>0",
            b + ";y<1", b + " or x=1",
        ):
            self.assertIsNone(self.compile(a + " or " + other), other)

    def test_guarded_thresholds_share_values_and_decline_invalid_roots(self):
        source = "cos(x)+y>sqrt(y);x<=0 or cos(x)+y>atan(x)^2;x>0"
        self.ops.cos = Mock(wraps=self.ops.cos)
        plan = self.compile(source)
        x, zero = self.box(-1, 1), self.point(0)
        self.assertEqual(plan.classify(zero, zero), Ternary.PRESENT)
        self.ops.cos.assert_called_once()
        self.assertIsNone(plan.classify(x, self.box(-1, 1)))
        self.assertIsNone(plan.classify(zero, self.point(-1)))
        self.ops._cooperative_control = Mock(side_effect=InterruptedError)
        with self.assertRaises(InterruptedError):
            plan.classify(x, zero)

    def test_separate_oscillations_need_a_contained_witness(self):
        zero = self.point(0)
        x = self.box(-0.25, 0.25)
        for rhs in ("max(sin(x^2),sin(y))", "max(sin(y),sin(x^2))"):
            plan = self.compile("sin(x+y)<" + rhs)
            self.assertIsNotNone(plan)
            self.assertEqual(plan.classify(zero, zero), Ternary.ABSENT)
            self.assertEqual(plan.classify(x, zero), Ternary.UNDECIDED)
            self.assertEqual(plan.classify(x, zero, x, zero), Ternary.PRESENT)
            for wx in (self.point(0.25), self.point(-1), self.ops.empty(), None):
                self.assertEqual(plan.classify(x, zero, wx, zero), Ternary.UNDECIDED)

    def test_separate_oscillations_reuse_axes_and_preserve_real_roots(self):
        self.ops.sin = Mock(wraps=self.ops.sin)
        plan = self.compile("cbrt(2.5*(x+y)*cos(x+y))>2*(sin(x)+sin(y))")
        zero = self.point(0)
        self.assertEqual(plan.classify(zero, zero), Ternary.ABSENT)
        self.assertEqual(plan.classify(zero, self.point(0.125)), Ternary.PRESENT)
        self.assertEqual(plan.classify(zero, self.point(-0.125)), Ternary.ABSENT)
        self.assertEqual(self.ops.sin.call_count, 4)
        self.assertEqual(plan.classify(zero, self.box(-1, 1)), Ternary.UNDECIDED)
        root = self.compile("sin(sqrt(x+y))>sin(x)+sin(y)")
        self.assertIsNone(root.classify(zero, self.box(-1, 1)))
        self.assertIsNone(root.classify(zero, self.point(-1)))
        self.ops._cooperative_control = Mock(side_effect=InterruptedError)
        with self.assertRaises(InterruptedError):
            plan.classify(zero, zero)

    def test_separate_oscillations_require_original_grammar(self):
        for source in (
            "x+y>sin(x)+sin(y)", "x+y<max(sin(x),sin(y))",
            "cbrt(x+y)>sin(y)+sin(x)", "cos(x)+y>sin(x)+sin(y+1)",
            "sin(x+y)<max(cos(x^3),sin(y))", "sin(x+y)<max(cos(x^2.00000000000000001),sin(y))",
            "sin(x+y)>cos(x^2)+sin(y)", "sin(x+y)>sin(x)+sin(x+1)",
            "sin(x+y)>sin(1/x)+sin(y)", "sin(x+y)>=sin(x)+sin(y)",
            "sin(x+y)<max(cos(x),sin(y));x>0", "sin(x+y)<max(cos(x),sin(y)) or y>0",
            "cbrt(2.50000000000000001*(x+y)*cos(x+y))>sin(x)+sin(y)",
        ):
            self.assertIsNone(self.compile(source), source)

    def test_independent_trig_slots_share_across_boxes(self):
        self.ops.sin = Mock(wraps=self.ops.sin)
        self.ops.cos = Mock(wraps=self.ops.cos)
        plan = self.compile("sin(x)+cos(y)=cos(x)+sin(y)")
        zero, positive = self.point(0), self.point(0.25)
        self.assertIsInstance(plan, _ContinuousEquality)
        self.assertEqual(plan.classify(positive, zero), Ternary.ABSENT)
        self.assertEqual(plan.classify(positive, self.point(-0.25)), Ternary.ABSENT)
        self.assertEqual(self.ops.sin.call_count, 3)
        self.assertEqual(self.ops.cos.call_count, 3)
        self.assertEqual(plan.classify(zero, zero, zero, zero), Ternary.PRESENT)

    def test_crossed_trig_chord_preserves_absolute_values_and_ownership(self):
        a, b = "abs(sin(x)+cos(y))", "cos(x)+sin(y)"
        span, zero = self.box(-0.25, 0.25), self.point(0)
        for source in (f"{a}={b}", f"{b}={a}", f"{a}=abs({b})"):
            plan = self.compile(source)
            self.assertEqual(plan.classify(span, zero), Ternary.UNDECIDED)
            self.assertEqual(plan.classify(span, zero, span, zero), Ternary.PRESENT)
            for inner in (self.ops.empty(), self.box(-1, 1), self.box(0.125, 0.25)):
                self.assertEqual(plan.classify(span, zero, inner, zero), Ternary.UNDECIDED)
        signed = self.compile(f"{a}=sin(y)-cos(x)")
        self.assertEqual(signed.classify(span, zero, span, zero), Ternary.ABSENT)
        self.ops._cooperative_control = Mock(side_effect=[None, InterruptedError])
        with self.assertRaises(InterruptedError):
            plan.classify(span, zero, span, zero)

    def test_axis_reuse_does_not_extend_equality_grammar(self):
        a, b = "sin(x)+cos(y)", "cos(x)+sin(y)"
        for source in (
            f"{a}=cos(x)+y", f"{a}=x+sin(y)", f"{a}=cos(x+y)+sin(y)",
            f"{a}={b};x>0", f"{a}={b} or y=0", f"{a}>{b}",
            f"{a}=({b})/x", f"sqrt({a})={b}", f"floor({a})={b}",
            "sin(x)+cos(x)=sin(y)+cos(y)", f"{a}=sin(y)+cos(x^3)",
        ):
            self.assertIsNone(self.compile(source), source)

    def test_signed_exclusion_rejects_a_spurious_reflected_root(self):
        a = "sin(x)+cos(y)-1"
        b = "sin(2*x)+cos(2*y)-1"
        x, y = self.box(-0.00005, 0.00012), self.point(0.01)
        # A-B is strictly positive, while A+B changes sign.
        for source in (f"abs({a})={b}", f"{b}=abs({a})"):
            plan = self.compile(source)
            self.assertIsNotNone(plan.exclusion)
            left, right = plan.bounds(x, y)
            self.assertLessEqual(left.lo, right.hi)
            self.assertLessEqual(right.lo, left.hi)
            self.assertEqual(plan.classify(x, y, x, y), Ternary.ABSENT)
        both = self.compile(f"abs({a})=abs({b})")
        self.assertFalse(both._separated(x, y))
        self.assertEqual(both.classify(x, y, x, y), Ternary.PRESENT)

    def test_extremum_requires_strict_separation_over_outer_rectangle(self):
        plan = self.compile("abs(sin(x)-cos(y))=abs(sin(y)-cos(x))")
        x = self.box(0.02, 0.03)
        y = self.box(0.01, 0.01999)
        # sin(t)+cos(t) is increasing here. Independent ranges overlap.
        left, right = plan.bounds(x, y)
        self.assertLessEqual(left.lo, right.hi)
        self.assertLessEqual(right.lo, left.hi)
        self.assertEqual(plan.classify(x, y, x, y), Ternary.ABSENT)
        touch = self.box(0.01, 0.02)
        self.assertFalse(plan._separated(x, touch))
        self.assertEqual(plan.classify(x, touch, x, y), Ternary.UNDECIDED)

    def test_contained_origin_and_nonmonotone_contact(self):
        plan = self.compile("abs(sin(x)+cos(y)-1)=cos(x)+sin(y)-1")
        x, y = self.box(-0.004, 0.004), self.point(0)
        self.assertEqual(plan.classify(x, y, x, y), Ternary.PRESENT)
        for wx in (None, self.ops.empty(), self.box(0.002, 0.004)):
            self.assertEqual(plan.classify(x, y, wx, y), Ternary.UNDECIDED)
        self.assertFalse(plan._separated(x, y))
        # A nested absolute value is outside the smooth derivative grammar.
        plan = self.compile("abs(sin(abs(x))+cos(y))=cos(x)+sin(y)")
        self.assertIsNone(plan.exclusion)

    def test_floor_equality_keeps_an_integer_cut_closed_on_the_right_piece(self):
        a, b = "floor(sin(x+sin(y)))", "floor(sin(y+sin(x)+1))"
        zero = self.point(0)
        edge = self.box(-0.125, 0)
        for source in (f"{a}={b}", f"{b}={a}"):
            plan = self.compile(source)
            self.assertNotIsInstance(plan, _ContinuousEquality)
            self.assertEqual(plan.classify(edge, zero), Ternary.UNDECIDED)
            self.assertEqual(plan.classify(edge, zero, zero, zero), Ternary.PRESENT)
            for inner in (self.ops.empty(), self.box(-1, 1), self.point(-0.125)):
                self.assertEqual(plan.classify(edge, zero, inner, zero), Ternary.UNDECIDED)
            self.assertEqual(plan.classify(self.box(-0.125, -0.01), zero), Ternary.ABSENT)
            self.assertEqual(plan.classify(self.box(0.01, 0.125), zero), Ternary.PRESENT)

    def test_floor_equality_retains_the_isolated_maximum(self):
        zero = self.point(0)
        a, b = "floor(cos(x+sin(y)))", "floor(sin(y+sin(x)))"
        plan = self.compile(f"{a}={b}")
        self.assertEqual(plan.classify(zero, zero), Ternary.ABSENT)
        self.assertEqual(plan.classify(self.point(0.125), zero), Ternary.PRESENT)
        edge = self.box(0, 0.125)
        self.assertEqual(plan.classify(edge, zero, zero, zero), Ternary.UNDECIDED)
        both = self.compile(f"{a}=floor(cos(y+sin(x)))")
        self.assertEqual(both.classify(zero, zero), Ternary.PRESENT)
        self.assertEqual(both.classify(edge, zero), Ternary.UNDECIDED)
        self.ops._cooperative_control = Mock(side_effect=[None, InterruptedError])
        with self.assertRaises(InterruptedError):
            both.classify(edge, zero, edge, zero)

    def test_floor_equality_requires_two_total_mixed_periodic_operands(self):
        a, b = "floor(sin(x+sin(y)))", "floor(cos(y+cos(x)))"
        for source in (
            f"{a}={a}", f"{a}={b};x>0", f"{a}={b} or x=0", f"{a}<{b}",
            f"{a}=floor(cos(y+cos(x)/y))", f"{a}=floor(cos(sqrt(y)+cos(x)))",
            f"{a}=floor(cos(y+floor(cos(x))))", f"{a}=floor(y+cos(x))",
            f"{a}=floor(cos(x))", f"{a}=floor(cos(x+y))", f"{a}=sin(y+sin(x))",
        ):
            self.assertIsNone(self.compile(source), source)

    def test_floor_equality_does_not_interpolate_across_a_jump(self):
        a, b = "floor(sin(x+sin(y)))", "floor(sin(y-sin(x)))"
        plan = self.compile(f"{a}={b}")
        edge, zero = self.box(-0.125, 0.125), self.point(0)
        self.assertEqual(plan.classify(edge, zero, edge, zero), Ternary.UNDECIDED)
        self.assertEqual(plan.classify(edge, zero, zero, zero), Ternary.PRESENT)
