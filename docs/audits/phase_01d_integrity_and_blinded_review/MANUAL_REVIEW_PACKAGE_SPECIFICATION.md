# Manual review package specification

## Frozen selection

The selection seed is `20261201`. It uses only the Phase 1B bounded NPZ, selected-row table, component endpoint diagnostics, and cross-label diagnostics. Recomputed edges serve selection only; this is not a full-development graph.

The registered selection contains 138 unique unordered pairs. The initial diagnostic sample has 108 cases: 24 bridge edges, 12 pairs in each cosine band, 12 pairs in each dHash-radius contrast, 18 adjacent-sequence pairs, and 18 direct accepted edges. A mandatory census adds all 30 eligible endpoint pairs for components larger than 50. This remains a moderate two-reviewer workload while retaining the chaining census. Cross-label review has zero cases because the frozen eligibility set is empty.

Sampling uses deterministic round-robin strata over class, component-size band, cosine-margin band, and dHash distance, followed by global unordered-pair deduplication. Bridge selection is hash-ranked rather than limited to the first canonical indices. This targeted failure-mechanism sample is not a representative random sample of the full dataset.

## Package layout

```text
review-package/
  REVIEW_PREREGISTRATION.json
  COORDINATOR_KEY.csv
  REVIEW_PACKAGE_COMPLETE.json
  reviewer_1/
    index.html
    responses.csv
    REVIEW_PACKAGE.json
    assets/*.png
  reviewer_2/
    ...
```

The root is coordinator-only. Each reviewer receives only their own directory. The two packages independently randomize case order and left/right placement.

## Blinding

Reviewer-facing material exposes only opaque pair IDs, Image A, Image B, five ordered rating choices, a label-quality flag, and optional notes. It does not expose label IDs, paths, row IDs, group IDs, source strata, cosine values, dHash values, thresholds, filenames, or expected decisions. Rendered RGB PNGs do not retain source image metadata.

## Rating scale

1. Strong visual evidence of dependency
2. Plausible dependency
3. Uncertain
4. Weak evidence of dependency
5. Apparent distinct visual content

The label-quality flag is `yes`, `no`, or `uncertain`. Every rating and flag must be completed before export. Physical specimen identity is not asserted by this scale.

## Integrity

Generation requires a fresh output directory. The completion record hashes all reviewer-facing files, the coordinator key, preregistration, source artifacts, and package identity. `Test/`, absolute, and traversing paths fail closed.
