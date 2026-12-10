# Copyright (c) 2026 John Funge
# SPDX-License-Identifier: AGPL-3.0-only
import os
import unittest
from dataclasses import replace
from fractions import Fraction as F

from relgraph_render.backend import PythonProgressiveSessionBackend
from relgraph_render.contract import (
    ProgressiveSessionAdvance, ProgressiveSessionClosedError, ProgressiveSessionInterrupted,
    ProgressiveSessionRequest, ProgressiveSessionScheduling, ProgressiveSessionState,
)
from relgraph_render._engine.formulas.reflection import _reflection_axes
from relgraph_render.reflected_session import _ReflectedSession


class FormulaReflectionTests(unittest.TestCase):
    def test_value_domain_and_whole_relation(self):
        self.assertEqual(_reflection_axes("x*x+y*y=1"), ("x", "y"))
        self.assertEqual(_reflection_axes("abs(sin(sqrt(x^2+y^2)))=abs(cos(x))"), ("x", "y"))
        self.assertEqual(_reflection_axes("sin(x)=0"), ("x",))
        self.assertEqual(_reflection_axes("x*x+y*y=1; x>0"), ("y",))
        self.assertEqual(_reflection_axes("sqrt(x)^2=x"), ())
        self.assertEqual(_reflection_axes("0*sqrt(x)=0"), ())
        self.assertEqual(_reflection_axes("sin(x)>0"), ())
        self.assertEqual(_reflection_axes("y=sin(x)/x"), ())
        self.assertEqual(_reflection_axes("x=1e-9999"), ())
        self.assertEqual(_reflection_axes("gcd(x,y)>1"), ())

    @unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "requires built native library")
    def test_original_closed_pixels_and_lifecycle(self):
        b = PythonProgressiveSessionBackend(os.environ["RELGRAPH_TEST_LIBRARY"])
        req = ProgressiveSessionRequest(
            "x^2+y^2=1", (-2.,2.,-2.,2.), 32, 32,
            scheduling=ProgressiveSessionScheduling.PREVIEW_THEN_REFINE,
        )
        cancelled = False
        def check():
            if cancelled:
                raise ProgressiveSessionInterrupted()
        for altered in (
            replace(req, width=33, height=33),
            replace(req, bounds=(-2., 2.001, -2., 2.001)),
            replace(req, undefined_point_mode="removable_limits"),
            replace(req, source="x^2+y^2=1; x>0; y>0"),
        ):
            ordinary = b.create_interactive(altered, control=check)
            self.assertNotIsInstance(ordinary, _ReflectedSession)
            ordinary.close()
        s = b.create_interactive(req, control=check)
        self.assertIsInstance(s,_ReflectedSession)
        before = s.snapshot()
        self.assertEqual((before.raster.width,before.raster.height,before.raster.bounds),(32,32,req.bounds))
        s.record_paused_wait(0.5)
        for _ in range(64):
            frame=s.advance(ProgressiveSessionAdvance(64))
            if frame.state is not ProgressiveSessionState.ACTIVE:
                break
        self.assertGreater(frame.present,0)
        self.assertGreater(frame.absent,0)
        for i,v in enumerate(frame.raster.data):
            if v==2:
                continue
            col,row=i%32,i//32
            def limits(k):
                lo,hi=F(-2)+F(k,8),F(-2)+F(k+1,8)
                return (F(0) if lo<=0<=hi else min(lo*lo,hi*hi),max(lo*lo,hi*hi))
            (a,b1),(c,d)=limits(col),limits(row)
            self.assertEqual(v, int(a+c<=1<=b1+d))
        s.close()
        with self.assertRaises(ProgressiveSessionClosedError):
            s.snapshot()
        s=b.create_interactive(req,control=check)
        before=s.snapshot()
        cancelled=True
        stopped=s.advance(ProgressiveSessionAdvance(64))
        self.assertEqual(stopped.state,ProgressiveSessionState.CANCELLED)
        self.assertEqual(stopped.raster,before.raster)
        s.close()

    @unittest.skipUnless(os.environ.get("RELGRAPH_TEST_LIBRARY"), "requires built native library")
    def test_large_rectangular_grid_matches_exact_circle(self):
        backend = PythonProgressiveSessionBackend(os.environ["RELGRAPH_TEST_LIBRARY"])
        request = ProgressiveSessionRequest(
            "x^2+y^2=1", (-2., 2., -3., 3.), 1024, 768,
            scheduling=ProgressiveSessionScheduling.PREVIEW_THEN_REFINE,
        )
        session = backend.create_interactive(request, control=lambda: None)
        try:
            self.assertIsInstance(session, _ReflectedSession)
            for _ in range(2048):
                frame = session.advance(ProgressiveSessionAdvance(256))
                if frame.state is not ProgressiveSessionState.ACTIVE:
                    break
            self.assertEqual(frame.state, ProgressiveSessionState.COMPLETE)
            # Coordinates in units of 1/256. The y-step is twice the x-step.
            # On a closed box the extrema of x^2+y^2 are sums of axis extrema.
            def limits(lo, hi):
                a, b = lo * lo, hi * hi
                return (0 if lo <= 0 <= hi else min(a, b), max(a, b))

            x_extrema = [limits(i, i + 1) for i in range(-512, 512)]
            y_extrema = [limits(i, i + 2) for i in range(-768, 768, 2)]
            expected = bytes(
                xlo + ylo <= 256**2 <= xhi + yhi
                for ylo, yhi in y_extrema
                for xlo, xhi in x_extrema
            )
            self.assertEqual(frame.raster.data, expected)
        finally:
            session.close()
