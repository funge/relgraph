# progressive session and pixel scheduling

`relgraph_render` is an experimental first progressive-rendering slice. It owns
immutable raster/state/count records, deterministic advance admission, resumable
session lifecycle and the budgeted active-pixel drain. It is not yet a complete
standalone formula renderer. Interfaces are provisional and retain internal names.

The session receives a typed renderer implementing `Renderer`: snapshots, small
read-only statistics, refinement and paused-time accounting. It preserves the
original object and cache lifetime. Source parsing, renderer construction, proof
selection, request defaults, serialization, diagnostics and hosting remain
caller-owned. No UI, native-library loader or formula catalog is imported.

An advance retains classification caps, wall deadlines, interactive phase
routing, frontier high-water counts and complete/exhausted distinctions. Exhausted
work does not become proven. Cancellation during an in-flight owner returns the
last committed safe snapshot; other exceptions propagate and invalidate cached
statistics before a retry. Paused waiting is accounted separately, and close
rejects subsequent operations. The caller still owns the cooperative control
callback and thread synchronization; this module creates neither a thread nor a
server.

`drain_pixel_jobs` preserves queue order, stale-entry handling, job positions,
queue-length observations, per-job box quanta and deadline comparisons. The host
owns proof work, requeueing and exception recovery. The clock and quantum are
explicit inputs, preserving callers' existing scheduling and test controls.
A zero deterministic budget performs no queue work. Omitting all limits retains
the existing unbounded drain contract; it is not a new responsiveness guarantee.

These are mechanical transfers of project-owned code, with AGPL-3.0-only source
headers. Original standalone fixtures cover safe cancellation, error propagation,
terminal/exhausted states, paused accounting, malformed budgets, queue ordering,
stale jobs, exact deadline boundaries and import isolation. No renderer-policy
improvement is claimed. General region traversal, concrete classification and
multi-relation/layer scheduling remain later integration work.
