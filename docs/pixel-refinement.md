# bounded pending-box refinement

`refine_pixel_boxes` extracts the existing inner pending-box loop. It mutates the
caller-owned stack and returns processed count, carried unresolved state and
whether presence finished the job. It does not select a proof, construct geometric
boxes, own a native context or decide how to split one.

Typed callbacks retain classification, geometric subdivision, subdivision-count
updates and the presence completion action. The caller retains job maps, pending
counts, requeueing, diagnostics and final absent/undecided completion. In
particular a previously exhausted unknown child remains unresolved after a later
yield; exhausting only the remaining absent children must not prove absence.

The loop preserves shallow promotion before both budget checks, exact deadline
comparison, stack-pop and processed-count order, queue length supplied to the
classifier, LIFO child order and counter updates before appending children.
The depth limit is read live after classification, not snapshotted at entry.
Presence invokes the completion callback before returning. Exceptions propagate
without adding rollback or requeue behavior; callers retain their existing safe
snapshot/cancellation contract and must not infer a committed result from a
partially processed stack.

This is a mechanical ownership transfer with original standalone controls for
budget/deadline boundaries, live depth limits, exhausted uncertainty, presence,
callback order and interruption. Scheduling, proof strength and cancellation
polling are unchanged. Interfaces remain experimental. Specialized stages,
wave/probe policy and complete formula-renderer construction are outside scope.
