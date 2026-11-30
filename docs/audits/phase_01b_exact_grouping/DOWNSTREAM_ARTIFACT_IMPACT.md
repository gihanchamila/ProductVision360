# Phase 1B downstream artifact impact

No existing artifact is invalidated or deleted by this draft implementation. The table
describes the transition required only if the exact methodology is later approved.

| Artifact | Potential disposition after approval | Reason |
| --- | --- | --- |
| Historical audit embeddings | Preserve; not valid as float32 decision input | float16 loss and incomplete producer identity |
| Phase 1B bounded embeddings | Audit evidence only; do not promote | sample-only population and draft identity |
| Group IDs | Regenerate under new version | edge/precision changes alter components |
| Canonical grouped manifest | Build new immutable version | membership and split may change |
| Training/Validation allocation | Regenerate | new groups must remain indivisible |
| Augmentation lineage | Rejoin and revalidate | children inherit new parent split/group/fold |
| Canonical folds | Regenerate | old group keys and balance are obsolete |
| Approved alternative CV map | New binding required | maps old group IDs |
| Training/Validation indexes | Regenerate | population, group, and fold metadata change |
| HOG/HSV per-image values | Potentially reusable | only after independent row/feature/config/hash verification |
| Classical feature-store protocol binding | New binding required | old manifest/protocol identity is incompatible |
| CNN embeddings | Recompute or independently rebind | current caches lack complete identity and may use different populations |
| Six model runs | Historical only | scores cannot be mixed across populations/folds |
| Comparison/freeze artifacts | Regenerate after new runs | depend on old run and validation identities |
| README/readiness records | Superseding documentation required | must distinguish operational and scientific status |

## Reuse rules

Deterministic per-image HOG/HSV arrays may be reused only when ordered row identity,
image digest, preprocessing/configuration, dtype, dimensions, and stored values are
independently verified. Reuse means creating a new protocol binding to verified immutable
values; it does not mean copying an old READY marker.

No new universal feature-store architecture is proposed in Phase 1B.

## Version transition

Use a new workflow/protocol revision with explicit `supersedes` references. Preserve
Decision 0002, the current grouped manifest, CV protocol, and associated reports as
historical evidence. Never overwrite paths or silently reinterpret an old group ID.

