# Scientific grouping decision draft

## Status

**ADDITIONAL EVIDENCE REQUIRED. This is not an activated protocol.**

## Proposed method

Use exact same-label dHash-radius candidate enumeration, normalized true-float32
MobileNetV2 cosine verification, and conservative connected components identified by
canonical member identities. Use an independent blockwise/pairwise oracle on bounded
samples before any full-development execution.

## Provisional thresholds

- cosine similarity >= 0.980;
- dHash Hamming distance <= 2;
- both conditions required.

These values reproduce Decision 0002 for validation. They are not final until the
preregistered 0.975/0.980/0.985 by radius 0/2/4 sensitivity grid and blinded review are
accepted. Fold convenience and classifier performance must not select them.

## Required scientific evidence

- zero missing/unexpected exact edges and zero component differences against the real
  bounded oracle;
- measured fixed-k recall and bridge/component effects;
- true-float32 versus float16-round-trip precision evidence;
- threshold/component stability, concentration, chaining, and endpoint evidence;
- bounded cross-label dataset-quality evidence;
- reproduced residual sequence-buffer evidence;
- full-population group-support and partition feasibility;
- two independent reviewers plus adjudication.

## Manual review

**PENDING.** Reviewers assess visual/dependency plausibility, not physical identity.
The package must include blinded accepted edges, near-threshold rejects, bridge edges,
large-component endpoints, cross-label candidates, and sequence-adjacent cases. Agreement
and adjudication must be recorded; no reviewer decision is invented here.

## Residual sequence risk

Historical evidence reports 60.454% of Validation rows within frame distance 1 of a
same-family Training row, 75.528% within distance 2, and 611/613 filename families
crossing partitions. Exact visual/hash groups do not resolve or prove the nature of this
dependence. Buffers 1, 2, 5, 10, and 20 remain a secondary sensitivity design.

## Feasibility conditions

The hard minimum is six pre-partition groups/class, five Training groups/class, one
Validation group/class, and one held-out group/class-fold. The preferred reporting target
is ten Training groups/class and two held-out groups/class-fold. If scientifically
justified grouping violates these targets, change the CV design or report sparse support;
do not weaken grouping to preserve five folds.

## Remaining uncertainty and approvals

The real missed-edge rate, boundary density, component changes, threshold plausibility,
cross-label conflicts, full-population support, and specimen/session independence remain
unknown. Team approval is required for the method, thresholds, connected-component
policy, manual-review decision, version transition, artifact invalidation, and any full
execution. Official Test must remain locked.

