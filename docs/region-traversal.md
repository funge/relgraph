# generic region traversal

`relgraph_render.traversal` contains the existing integer region record, ordered
region splitting, spread stride and spatial key, shallow-box promotion, and
region-to-pixel activation. These are mechanical transfers, not new scheduling
policies. Interfaces remain experimental.

The caller supplies a certified coordinate dependency and an activation callback.
An x-only relation preserves vertical strip owners; a y-only relation preserves
horizontal strips. The callback decides whether ownership can be activated, and
only accepted owners contribute their area. General relations retain the exact
bit-interleaved pixel order. Input regions are materialized before activation,
and callback exceptions propagate at the original boundary. No new cancellation
poll or deadline is inserted.

Region splitting preserves its existing child order and depth increments.
Shallow-box promotion preserves object identity and the eight-level lead rule;
it only reads depth and does not interpret a box or classify its domain. The
caller still owns proof coverage, exhausted uncertainty and subdivision safety.

Wave completion, zero-yield thresholds, lookahead/probe policy, source dependency
certification, grid interval construction, activation eligibility, classification,
proof-specific refinement, diagnostics and layer orchestration are outside this
module. This slice alone is not a complete headless formula renderer.

Original standalone controls assert exact visitation order, axis ownership,
accepted-area counts, the fairness threshold, iterable consumption and exception
identity. No application, native loader, fixture corpus or private policy is
required. All new source and tests are AGPL-3.0-only.
