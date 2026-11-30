# Decision Record 0003 (Draft): Exact Proxy Dependency Grouping

## Status

**Draft — not approved and not active.**

## Context

Decision 0002 registered a same-class edge rule requiring MobileNetV2 cosine
similarity `>= 0.980` and dHash Hamming distance `<= 2`. The implementation evaluates
that rule only over a fixed cosine-nearest-neighbour shortlist. A fixed-k shortlist is
not a complete radius query and can omit pairs satisfying both thresholds. The existing
manifest remains historical evidence and must not be overwritten.

Authoritative physical specimen or capture-session identifiers are unavailable. The
resulting components are proxy dependency groups, not verified specimens.

## Proposed decision

Subject to bounded scientific validation and team approval:

1. enumerate every same-label pair satisfying the configured dHash radius exactly;
2. verify those candidates with normalized, stored float32 MobileNetV2 embeddings;
3. accept cosine values only when they are `>=` the threshold, without tolerance-based
   relaxation; recompute near-boundary dot products in float64 over the stored float32
   vectors;
4. take connected components as conservative similarity-derived dependency blocks;
5. use deterministic component identities derived from canonical member identities;
6. preserve the `0.980/2` values as provisional until threshold, precision, component,
   residual-sequence, feasibility, and manual-review evidence is accepted.

## Why connected components remain proposed

Transitive closure avoids separating endpoints connected through plausible dependency
evidence, which is conservative for partitioning. It can merge endpoints that do not
directly satisfy the pair rule and can reduce effective group diversity. Bridge edges,
component concentration, large-component endpoints, and bounded diameter evidence are
therefore mandatory diagnostics. Components must not be called specimen IDs.

## Scientific versus operational readiness

Passing algorithmic tests establishes implementation correctness only. Scientific
authorization additionally requires:

- exact agreement with an independent bounded real-data oracle;
- real float32/float16 precision sensitivity results;
- preregistered threshold and graph-stability evidence;
- residual filename-sequence assessment;
- two-reviewer blinded manual review and adjudication;
- full-population partition and five-fold feasibility evidence; and
- explicit team approval.

## Residual sequence risk

Historical Candidate A evidence reports that 60.454% of Validation images have a
same-family Training frame within index distance 1 and 75.528% within distance 2. Exact
visual/hash grouping does not establish specimen independence or eliminate this risk.
Buffered frame-index experiments remain secondary sensitivity analyses, not an approved
primary protocol.

## Versioning consequences if approved

Approval would require a new audit-cache identity, group IDs, versioned canonical
manifest, partition/fold allocation, CV protocol, indexes, and downstream run bindings.
Existing artifacts remain immutable historical evidence. Deterministic per-image
HOG/HSV values may be reused only after independent feature-identity and integrity
verification under a new protocol binding.

## Outstanding approval conditions

- Review the Phase 1B bounded evidence and manual-review package.
- Approve or supersede the provisional thresholds.
- Approve the component-diagnostic limits and sparse-class handling.
- Approve new workflow/protocol identifiers and downstream invalidation policy.
- Confirm that official Test remains locked and model performance cannot influence the
  grouping decision.

This draft does not authorize a replacement manifest, production READY marker, protocol
activation, full-development graph, or model training.
