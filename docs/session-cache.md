# bounded session cache

`BoundedCache` owns only LRU storage, entry/weight limits and replacement.
It does not certify keys, values, exclusions or mathematical equivalence. It is
not global, persistent, shared between renderers, or a stable public API.

The first caller is the primitive-ray raster prover. Each renderer lazily owns
one candidate cache bound to its immutable original edge arrays and exact ray
plan. A 16×16 enclosing outer block excludes directions with the existing exact
ray/box test. The original cell outer exclusion and contained-inner witness
proofs still execute, in the original work order and under the unchanged budget.
No pixel truth, proof result, approximate key or rebuilt crop is cached.

Tupper §§4.2.4–4.2.5 distinguish the containing region used for absence from
the contained region used for a witness. A ray missing the containing block
cannot meet one of its original closed cells. Shared boundaries and strict
thresholds remain owned by the existing proof. Candidate ceilings are unchanged.
The cache is bounded by 256 entries and 16,384 weight units, where a retained
direction costs one unit and each entry one. This bounds references, not bytes.
Oversized entries are computed without retention. Failure or eviction never
changes proof meaning. Only matching lattice/plan identities may reuse it.

A pause retains the renderer and its bounded cache. A finished raster releases
the cache; cancellation performs no further work, and destruction releases all
remaining session storage. There is no cross-session lifetime. A cancelled but
still referenced renderer can retain bounded storage until its owner releases it.

Tests cover storage limits, eviction/release, empty candidate sets, strict
threshold boundaries and cached/uncached original-grid parity. This reasoning
is not a machine-checked proof. New callers must establish their own sound
exclusion rule and complete identity before reusing this storage module.
