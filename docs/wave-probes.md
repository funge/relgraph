# wave and probe bookkeeping

The experimental `relgraph_render.waves` module retains wave counters, frontier
handoff and probe consumption order. The caller supplies blocked-wave and cut
decisions, lookahead selection, proof classification, fast-forward activation,
clock and diagnostic recording. Probe preparation receives an explicit limit;
the module does not choose a limit, threshold or proof strength.

Decisions run at the same transition points: the zero-yield count changes before
the cut decision; diagnostics record before wave reset and frontier handoff.
A probe pops before classification and increments its count only after a returned
result. A decisive result clears remaining probes; an exhausted unknown batch
cuts the pending frontier and attributes the cut through a caller callback.
Exceptions propagate without adding rollback or cancellation polling.

These are reusable scheduling primitives, not a complete formula renderer.
The session wrapper still requires a concrete renderer and provenance. This
package does not yet provide a formula-to-progressive-renderer factory or a
standalone rendering command. Original tests cover callback and queue order,
live decisions, probe selection, result branches and interruption.
