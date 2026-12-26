# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import math
import os
import unittest

from relgraph_render._engine.evaluation.context import _IntervalOps
from relgraph_render._engine.formulas.model import parse_formula
from relgraph_render._engine.intervals.logic import Ternary
from relgraph_render._engine.proofs.sector_chords import _sector_chords


def _example():
    u, v = "(mod(x,8)-4)", "(mod(y,8)-4)"
    m = "(1+floor(abs(y)/8))"
    k = f"((floor(abs(x)/8)+4)*{m})"
    j = f"floor({k}/(2*pi)*atan2({v},{u}))"

    def vertex(index, offset):
        g = f"(gcd({j}+{offset},{m})-1)"
        r = f"(7/3-(ceil(min(1,max(0,{g})))-ceil(min(1,max(0,-{g})))))"
        phase = f"(2*pi*{index}/{k})"
        return f"{r}*cos{phase}", f"{r}*sin{phase}"

    a, b = vertex(j, 2)
    c, d = vertex(f"({j}+1)", 3)
    return f"({u}-{a})*({d}-{b})=({c}-{a})*({v}-{b});abs({u})+abs({v})>1/3"


def _additive(alternating, base=3):
    u, v = "(mod(x,8)-4)", "(mod(y,8)-4)"
    n = f"(floor(abs(x)/8)+floor(abs(y)/8)+{base})"
    k = f"(2*{n})" if alternating else n
    j = f"floor({k}/(2*pi)*atan2({v},{u}))"

    def vertex(index):
        r = f"(1/2+mod({index},2))*" if alternating else ""
        phase = f"(2*pi*{index}/{k})"
        return f"{r}cos{phase}", f"{r}sin{phase}"

    a, b = vertex(j)
    c, d = vertex(f"({j}+1)")
    return f"({u}-{a})*({d}-{b})=({c}-{a})*({v}-{b});abs({u})+abs({v})>1/2"


_SOURCE = _example()


@unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "native kernel required")
class SectorChordTests(unittest.TestCase):
    def setUp(self):
        self.ops = _IntervalOps(os.environ["RELGRAPH_TEST_LIBRARY"])
        self.plan = self.compile(_SOURCE)
        self.assertIsNotNone(self.plan)

    def compile(self, source, bounds=(-16, 16, -16, 16)):
        return _sector_chords(parse_formula(source, optimize_for_rendering=True), bounds, self.ops)

    def test_guard_binding_and_formula_scope(self):
        m = "(1+floor(abs(y)/8))"
        self.assertIsNotNone(self.compile(_SOURCE + f";{m}={m}"))
        for change in (";x<0", ";1/x=1/x", f";{m}=1", " or x=0"):
            with self.subTest(change=change):
                self.assertIsNone(self.compile(_SOURCE + change))

    def test_require_same_exact_sectors_and_endpoints(self):
        for term, replacement in (
            ("mod(", "fmod("),
            ("atan2((mod(y,8)-4),(mod(x,8)-4))", "atan2((mod(x,8)-4),(mod(y,8)-4))"),
            ("+3,", "+4,"),
            ("+4)", "+2)"),
            ("7/3", "7.00000000000000001/3"),
            ("2*pi", "2.00000000000000001*pi"),
            ("7/3", "12/3"),
            (">1/3", ">=1/3"),
            ("+1)/", "+2)/"),
            ("-4)", "-3)"),
        ):
            with self.subTest(term=term, replacement=replacement):
                self.assertIn(term, _SOURCE)
                self.assertIsNone(self.compile(_SOURCE.replace(term, replacement)))
        self.assertIsNone(self.compile(_SOURCE.replace("cos(", "sin(", 1)))
        self.assertIsNone(self.compile(_SOURCE, (-256, 256, -256, 256)))

    def test_diamond_in_both_half_planes_and_across_angle_cut(self):
        # On the four central tiles m=1. Each solution has L1 distance 7/3.
        for cx in (-4, 4):
            for cy in (-4, 4):
                for dx, dy in ((1, 4/3), (1, -4/3), (-7/3, 0), (0, 7/3)):
                    x = self.ops.make(cx + dx - .01, cx + dx + .01)
                    y = self.ops.make(cy + dy - .01, cy + dy + .01)
                    self.assertEqual(self.plan.classify(x, y), Ternary.UNDECIDED)
                    self.assertEqual(self.plan.classify(x, y, x, y), Ternary.PRESENT)

    def test_seams_centers_and_line_extensions_are_empty(self):
        for a, b in ((4, 4), (0, 4), (-8, 4), (4, 8), (7, 4 - 2/3), (5, 5)):
            x, y = self.ops.make(a - .01, a + .01), self.ops.make(b - .01, b + .01)
            self.assertEqual(self.plan.classify(x, y, x, y), Ternary.ABSENT)

    def test_zero_gcd_argument_and_alternating_radii(self):
        # On row -2, k=8 and m=2. At j=-2 gcd(0,2)=2, so radius is 4/3.
        x = self.ops.make(3.99, 4.01)
        for distance, state in ((4/3, Ternary.PRESENT), (7/3, Ternary.ABSENT)):
            y = self.ops.make(-12 - distance - .01, -12 - distance + .01)
            self.assertEqual(self.plan.classify(x, y, x, y), state)

    def test_no_witness_without_strict_guard_and_owned_crossing(self):
        x, y = self.ops.make(4.9, 5.1), self.ops.make(5.2, 5.4)
        tie = self.compile(_SOURCE.replace(">1/3", ">7/3"))
        self.assertEqual(tie.classify(x, y, x, y), Ternary.UNDECIDED)
        for invalid in (
            self.ops.make(4.8, 5.2), self.ops.point(5),
            self.ops.make(math.nextafter(5, 6), 5), self.ops.make(4.91, 4.92),
        ):
            self.assertEqual(self.plan.classify(x, y, invalid, y), Ternary.UNDECIDED)

    def test_interrupted_setup_does_not_cache_partial_table(self):
        remaining = iter(range(5))
        self.ops._cooperative_control = lambda: next(remaining)
        with self.assertRaises(StopIteration):
            self.plan.tile(0, 0)
        self.ops._cooperative_control = None
        self.assertEqual(self.plan.tile.cache_info().currsize, 0)
        self.assertEqual(len(self.plan.tile(0, 0)), 4)

    def test_additive_counts_on_negative_tiles(self):
        for alternating in (False, True):
            plan = self.compile(_additive(alternating, base=5))
            for col, row, n in ((0, 0, 5), (-1, -1, 5), (-2, 0, 6), (1, -2, 7)):
                self.assertEqual(len(plan.tile(col, row)), n * (2 if alternating else 1))
            for x, y in ((-8, 4), (-4, -4), (4, 0), (0, 0)):
                a, b = self.ops.make(x - .1, x + .1), self.ops.make(y - .1, y + .1)
                self.assertEqual(plan.classify(a, b, a, b), Ternary.ABSENT)

    def test_open_crossing_survives_one_excluded_point(self):
        # The triangle midpoint and the even vertex both fail the
        # strict guard. A rectangle around either contains nearby solutions.
        y = self.ops.make(3.99, 4.01)
        for alternating, coordinate in ((False, 3.5), (True, 4.5)):
            plan = self.compile(_additive(alternating))
            x = self.ops.make(coordinate - .01, coordinate + .01)
            self.assertEqual(plan.classify(x, y), Ternary.UNDECIDED)
            self.assertEqual(plan.classify(x, y, x, y), Ternary.PRESENT)
            for inward in (
                self.ops.point(coordinate),
                self.ops.make(math.nextafter(coordinate, math.inf), coordinate),
                self.ops.make(coordinate - .1, coordinate + .1),
            ):
                self.assertEqual(plan.classify(x, y, inward, y), Ternary.UNDECIDED)
            # A touch on the outward boundary cannot certify an open crossing.
            left = self.ops.make(coordinate - .01, coordinate)
            self.assertNotEqual(plan.classify(left, y, left, y), Ternary.PRESENT)

    def test_negative_odd_index_keeps_outer_radius(self):
        plan = self.compile(_additive(True))
        # j=-1 and j=5 share the same radius, as do j=-3 and j=3.
        for angle in (-math.pi / 3, -math.pi):
            for r, expected in ((1.5, Ternary.PRESENT), (.5, Ternary.ABSENT)):
                u, v = -4 + r * math.cos(angle), -4 + r * math.sin(angle)
                x, y = self.ops.make(u - .01, u + .01), self.ops.make(v - .01, v + .01)
                self.assertEqual(plan.classify(x, y, x, y), expected)

    def test_additive_rejects_inconsistent_parity_and_partial_domains(self):
        source = _additive(True)
        for old, new in (
            ("2*(floor", "3*(floor"),
            ("+3)", "+2)"),
            ("+1),2)", "+2),2)"),
            (",2)", ",3)"),
            ("1/2+", "0/2+"),
            ("1/2+", "3/1+"),
            ("1/2+", "1.00000000000000001/2+"),
            ("2*pi", "2.00000000000000001*pi"),
            ("mod(", "fmod("),
        ):
            with self.subTest(old=old, new=new):
                self.assertIn(old, source)
                self.assertIsNone(self.compile(source.replace(old, new)))
        for alternating in (False, True):
            s = _additive(alternating)
            for bad in (
                s.replace(">1/2", ">3/5"), s.replace(">1/2", ">=1/2"),
                s.replace("cos(", "sin(", 1), s + ";1/x=1/x", s + " or x=0",
            ):
                self.assertIsNone(self.compile(bad))
