# Phase-only pixel exclusion cover

Tupper, *Graphing Equations with Generalized Interval Arithmetic* (1996),
§4.2.5, and *Reliable Two-Dimensional Graphing Methods* (2001), §9
(Algorithm 2), permit rejecting a pixel only when the entire mapped pixel is
covered by subboxes on which the predicate is false. The renderer takes its
original outward pixel box and uses the existing closed midpoint partition;
the inward witness rectangle is never used to reject a pixel.

After an inconclusive cheap pixel test and the initial region sweep, an
admitted interactive phase program can try two levels of those subboxes before
the ordinary rich pixel search. This is a bounded scheduling choice, not a
change to the phase identity or the directed arithmetic. A child must exclude
all compatible phase targets. An inconclusive or unsupported leaf returns
the untouched owner to ordinary refinement; no partial cover marks pixels.
Every probe consumes one ordinary classification quantum and observes session
control. The pass respects the requested depth limit and is disabled in
classification-box replay, which does not encode nested cover certificates.

## Inheriting exclusions from an existing parent evaluation

Following the containment rule in Tupper's thesis §4.6, reuse only the
targets that intersected the already computed directed phase ranges on the
parent. A target excluded on that closed box cannot occur on a contained
child. The certificate belongs to the exact phase evaluator and stores the
numeric outer bounds; a foreign or widened box cannot inherit it. A child
reevaluates live roots with a shared instruction set. Failed restriction
falls back to the unchanged full child classification. Certificate use is
absent-only and does not change the renderer's existence proofs.
