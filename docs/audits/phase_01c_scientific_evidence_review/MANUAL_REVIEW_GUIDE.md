# Phase 1C manual review guide

## Status and purpose

Manual review is **PENDING**. It assesses whether sampled image pairs provide visually
plausible evidence of dependency under the proposed proxy rule. It cannot establish
physical-specimen identity, capture-session identity, or population-wide threshold
optimality.

The Phase 1B `MANUAL_REVIEW_TEMPLATE.csv` must not be used directly as a blinded review
form. It exposes the review category, cosine, dHash distance, class, and split-bearing
paths. Its 25 bridge rows all come from one label because the first canonical bridge
indices were selected. This is unsuitable for the required scientific approval.

## Roles

- A coordinator prepares coded pairs, holds the blinding key, checks completeness, and
  does not score pairs.
- Reviewer 1 and Reviewer 2 work independently and must not discuss cases before both
  submissions are frozen.
- An adjudicator reviews disagreements only after the independent forms are locked. The
  adjudicator may be the coordinator only if that person did not choose cases using
  visual judgement.

## Corrected deterministic sample

Use only the existing development evidence. Do not open official Test images.

1. Retain the six intended strata: direct accepted edges, near-threshold rejects,
   bridge edges, large-component endpoints, cross-label candidates when any exist, and
   adjacent-sequence cross-partition pairs.
2. Use a registered seed and stable row identities. Deduplicate pairs across strata.
3. Stratify bridge edges across labels and component-size bands. Do not take the first
   graph traversal indices. Target at least one bridge from 25 distinct labels when the
   evidence permits.
4. Stratify accepted and rejected pairs across dHash distances and cosine-margin bands.
5. Sample endpoints across component-size bands, including every component above the
   agreed mandatory-review threshold or a separately documented census package.
6. A zero-case stratum is reported as zero; it is not filled with a different case type.
   Phase 1B found no cross-label pair meeting both registered thresholds in its bounded
   2,000-row diagnostic.
7. Generate opaque `pair_id` values from a salted coordinator-only mapping. Randomize
   pair order independently of category and swap left/right presentation with a seeded
   coin flip.

## Blinding

The reviewer form must contain only `pair_id`, two rendered images in a common neutral
layout, the ordinal decision field, a separate label-quality flag, and optional notes.
Hide:

- review category and threshold configuration;
- cosine similarity and dHash distance;
- encoded and textual class labels unless label assessment is a separate pass;
- row IDs, filenames, sequence/frame numbers, and directory prefixes;
- Training/Validation assignment and historical group/component identifiers.

The coordinator keeps a separate key containing paths, identities, strata, metrics, and
split metadata. Reviewers must not access the Phase 1B template or key while scoring.
If repository access makes this impossible, record the review as unblinded rather than
claiming blinding.

## Reviewer question and categories

Primary question: *Based only on visible content, how strong is the evidence that these
two images are dependent observations that should not be separated across evaluation
partitions?*

Allowed responses:

1. Strong visual evidence of dependency.
2. Plausible dependency.
3. Uncertain.
4. Weak evidence of dependency.
5. Apparent distinct visual content.

Use a separate yes/no/uncertain flag for **potential label-quality issue**. A
label-quality flag never authorizes an annotation change or cross-label merge.

Reviewers should consider pose progression, outline, surface marks, stem/calyx geometry,
lighting/background continuity, crop, and acquisition artefacts. Similar colour or
variety alone is not proof of dependency. Neither reviewer should infer physical
identity from filenames or apparent continuity.

## Agreement and adjudication

Freeze both reviewer forms before unblinding. Report:

- exact agreement;
- agreement within one ordinal category;
- linearly weighted Cohen's kappa with a confidence interval or bootstrap interval;
- the full 5-by-5 confusion matrix;
- agreement on the separate label-quality flag; and
- agreement by hidden stratum after the primary analysis is frozen.

The adjudicator records one final category, the reason, and whether more evidence is
required. Never replace the two original ratings. Predefine how the five categories map
to threshold-supporting, threshold-questioning, and indeterminate evidence before
unblinding strata.

## Completion gate

Manual review is complete only when both frozen forms, the coordinator key, agreement
report, adjudication log, reviewer identities/roles, review date, package hash, and
declared blinding limitations are preserved. Team approval remains a separate gate.

