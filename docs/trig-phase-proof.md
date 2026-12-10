# Trigonometric equality proofs

For continuous finite real phase expressions A and B, sin(A) = cos(B) if
and only if A+B or A−B is π/2 modulo 2π. If both sides have absolute
values, the period is π instead. The rewrite also accepts a disjunction
of such equalities, but declines other relations and guarded branches.
It does not change the parser or the displayed expression.

The renderer shares identical phase subexpressions within a box. A
finite viewport with a small target lattice admits the first sweep.
All admitted targets are bracketed outward. Exclusion requires
every phase interval to miss every applicable target bracket. To prove
presence, two points inside a single original pixel must straddle the
same target of the same phase with strict outward-rounded signs. The
intermediate value theorem on their connecting segment proves a
solution; a sign from another alternative or another pixel cannot
complete this proof. This follows the contained sign-change rule in
Tupper, *Reliable Two-Dimensional Graphing Methods for Mathematical
Formulae with Two Free Variables* (2001), §10. The trig rewrite is a
separate algebraic reduction, not a claim about GrafEq's implementation.

Only the targets surviving the box check request corner evaluations.
Each root evaluates its dependency closure using the same directed
operations as the whole-box evaluator. Corner subexpressions are
reused within the session using a bounded cache keyed by the exact
inward coordinates. Evaluation stops at the first strict sign pair.
Invalid values cannot supply signs; no signs are combined across
different roots or target brackets.

Admission requires a finite enclosure for every intermediate operation,
including a nonnegative enclosure for each square root. The interactive
phase proof has no raster-area cutoff. Its formula size, target count
per box and retained caches have separate limits. Unsupported operations
and partial domains keep the ordinary proof schedule. Wide target ranges
still use box-local admission and fallback. For admitted interactive renders
the original-grid region sweep runs before richer pixel proofs.
Inconclusive pixels remain owned by the ordinary refinement queue.
The sweep uses the existing per-advance work and cancellation budgets.
