# ProduceVision360 Phase 1C scientific evidence review

**Review date:** 2026-11-30  
**Reviewed run:** `phase1b-20261130-team-review-01`  
**Scope:** independent artifact review, safe NPZ validation, full bounded oracle replay,
metadata reconstruction, numerical recalculation, tests, and recommendations  
**Official Test handling:** no official Test image was listed, opened, decoded, embedded,
predicted, or evaluated  
**Production changes:** none

## 1. Executive summary

The corrected exact dHash-first algorithm passes its bounded mathematical contract.
Phase 1C independently replayed all 3,310,651 same-label pairs and reproduced 153,679
dHash-radius candidates, 27,977 accepted edge identities, zero missing/unexpected/
duplicate optimized edges, and zero component membership differences. All nine threshold
grid points and their monotonic relations also reproduce.

This does **not** authorize a replacement protocol or full-development graph. The
scientific evidence has material blockers:

1. The completion marker is not self-consistent: it hashes `PREREGISTRATION.json` and
   then the runner rewrites that file to `EXECUTED`. Eleven other recorded hashes match.
2. The run does not bind the exact enumerator, oracle, and runner source digests, although
   it correctly binds the embedding producer.
3. The Colab pytest transcript is absent. Local tests pass 47 with the sklearn-dependent
   production regression skipped.
4. Fixed-k recall is only 74.17% at configured `k=5`, and the production components
   differ from the oracle by 69 component sets. Component/bridge effects for larger k
   were not saved.
5. Threshold structure is sensitive. Alternatives have co-assignment Jaccard only
   0.0458-0.6120 against `0.980/2`; nearby settings materially change large components
   and minimum groups per class.
6. Connected components are strongly transitive: primary components reach 176 rows,
   exact graph diameter 54, and minimum large-component endpoint cosine 0.7382.
7. The manual-review form is unblinded and its bridge sample covers one label only.
   Human review is pending.
8. Sequence buffers remove 1,563-9,166 sampled Training rows and eliminate sampled
   classes at buffers 10 and 20. Exact visual/hash grouping does not resolve sequence
   dependence.
9. Full-population support and five-fold feasibility for all 262 classes are unknown.

Recommended scientific posture: use exact same-label dHash enumeration followed by
stored-float32 cosine verification and conservative connected components as the
**algorithmic candidate**. Keep `0.980/2` only as the provisional comparison baseline.
Do not select or activate it until corrected blinded review and the integrity gates pass.

## 2. Evidence inventory

The synchronized run contains 13 files: preflight and preregistration records, selected
metadata, a 54,649,995-byte embedding NPZ and marker, exact validation, the 3x3 graph
grid, endpoint, cross-label and sequence diagnostics, manual-review template, combined
CSV results, and completion marker. Total run size is 57,597,069 bytes.

Notebook 01B is stored with six executed code cells and eight output blocks. The run
status is `BOUNDED_AUDIT_COMPLETE_NOT_SCIENTIFICALLY_APPROVED`; manual review is
`PENDING`; scientific authorization, production readiness, full-development graph, and
model-training flags are all false.

The full Colab test transcript, standalone embedding runtime measurement, source
development manifest, and image archive are not synchronized. The last two identities
are recorded but cannot be independently rehashed locally.

## 3. Artifact integrity findings

### 3.1 Configuration and run identity

The apparently different config hashes are valid and explained:

- raw JSON bytes: `90017ac6703527fcf4eef3bd8cefa3cabbb5fc034d37d5b63ecfe8d829edd808`;
- canonical parsed object: `c4fb3410fae962d0b9bda11a7b5066dbd81580e5795b324b45d71a44512bc3fa`.

Both reproduce with the actual implementation. Run IDs agree throughout.

### 3.2 Completion-hash defect

Eleven of twelve digests in `PHASE_01B_AUDIT_COMPLETE.json` match current bytes. The
recorded preregistration digest is `e7f13b0c...e5aa3`; the actual final digest is
`17e9c58d...55444a`. Source inspection gives a deterministic cause: completion hashes
are calculated before the preregistration status is changed from
`PREREGISTERED_NOT_EXECUTED` to `EXECUTED` and rewritten.

This is not evidence that numerical payloads changed. It is nevertheless a failed
artifact-integrity contract and must be corrected by finalizing preregistration before
hashing, or by a non-overwriting terminal manifest that hashes final bytes.

### 3.3 Embedding payload

The NPZ was opened with `allow_pickle=False`. It contains exactly:

- 16,482 Unicode row IDs;
- 16,482 Unicode development paths;
- 16,482 int32 labels;
- 16,482 Unicode 64-bit dHashes; and
- a finite `(16482, 1280)` float32 embedding matrix.

All identities, paths, labels, and hashes align with selected metadata. Vector norms are
0.9999999885-1.0000000100. The NPZ SHA-256, ordered-row digest, canonical config digest,
and producer source digest reproduce. The current embedding producer hash is the marker
value `41c9f1fd...c53195`.

The marker records a float32 policy, inference mode, frozen ImageNet MobileNetV2,
float32 storage, float64 norms, Pillow BILINEAR resize, exact weight-array fingerprint,
and CPU-only execution. The graph/oracle/runner source hashes are not bound to the run,
which is a provenance gap for future full execution.

## 4. Environment and test verification

Colab evidence records Python 3.13.18, TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.4.6,
Pillow 11.3.0, OpenCV 5.0.0.93, and sklearn 1.6.1 on two CPU cores with no GPU. This is
inside the explicit Phase 1B audit-only envelope and outside production requirements
(Python `<3.13`, TensorFlow `<2.20`, OpenCV `<5`). The exception is consistently labelled
audit-only and must not widen production dependencies.

The float32 policy and CPU execution make mixed-precision and GPU TensorFloat-32 effects
unlikely in this run. They do not prove cross-device or batch-size bitwise
reproducibility. The stored float32 payload and threshold replay are the authority for
this audit.

Local compilation passes. Local pytest passes 47 tests with one sklearn-dependent test
skipped and two existing notebook cell-ID warnings. The real run directly called
production `similarity_groups()` for `k=5`, but no Colab pytest transcript exists, so the
specific regression-test pass is **not verified**.

## 5. Sample verification

The selected CSV SHA-256 matches preregistration. Independent recomputation confirms:

- 16,482 unique image rows and paths;
- 50 classes: 30 registered small and 20 registered larger classes;
- 3,310,651 same-label unordered pairs;
- 12,884 historical Training and 3,598 historical Validation rows;
- only `Training/` and `Validation/` paths; and
- no official Test or `LockedOfficialTest` path.

All registered forced sparse-group and large-component labels are included. The full
138,642-row development manifest is absent locally, so the all-small-class rule,
large-class ranking, deterministic remaining-label selection, and manifest digest cannot
be independently regenerated. No post-registration row change is evident because the
selected-file and ordered-row hashes match.

This is a targeted stress sample, not a representative random sample of 262 classes. It
deliberately covers small classes, historically sparse groups, and historically large
components, which is appropriate for known failure mechanisms. Population prevalence
and full-class feasibility cannot be inferred.

## 6. Exact oracle results

The optimized algorithm and independent oracle are genuinely separate: the oracle has
its own hash parser, pair loop, normalization, union-find, and component construction and
does not import the optimized enumerator/verifier/components.

| Measure | Colab artifact | Independent local replay |
| --- | ---: | ---: |
| Same-label pairs evaluated | 3,310,651 | 3,310,651 |
| dHash-radius candidates | 153,679 | 153,679 |
| Accepted edges | 27,977 | 27,977 |
| Missing edge identities | 0 | 0 |
| Unexpected edge identities | 0 | 0 |
| Duplicate edge identities | 0 | 0 |
| Component-set differences | 0 | 0 |

Unsigned 64-bit XOR/popcount, inclusive radius, canonical undirected identities,
float64 norm calculation, float32 normalized storage, and non-relaxed threshold
acceptance are covered by code review, unit tests, and replay. Four primary accepted
edges used the registered float64 ambiguity-band recalculation over stored float32
vectors. Every edge maps to one and only one connected component.

**Algorithmic conclusion:** exact dHash-first discovery satisfies its bounded
mathematical contract.

## 7. Legacy fixed-k findings

`actual_nonself_neighbors` is one greater than the configured value because the legacy
sklearn call's query semantics return six non-self rows for configured five. This does
not solve the incomplete-radius-query defect.

| k | Actual | Candidates | Accepted | Missing | Extra | Edge recall | Component evidence |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 5 | 6 | 59,130 | 20,751 | 7,226 | 0 | 0.741716 | 69 component-set differences |
| 10 | 11 | 105,872 | 24,448 | 3,530 | 1 | 0.873825 | not saved |
| 20 | 21 | 204,075 | 26,418 | 1,560 | 1 | 0.944240 | not saved |
| 50 | 51 | 524,238 | 27,749 | 229 | 1 | 0.991815 | not saved |
| 100 | 101 | 1,055,773 | 27,978 | 0 | 1 | 1.000000 | not saved |

The 7,226 missing `k=5` edges are candidate-search omissions and materially change
components. The single extra edge at `k>=10` is consistent with a different sklearn
cosine numerical path, but the edge identity was not saved, so its cause is not verified.
Bridge-edge differences and component memberships for `k=10-100` cannot be reconstructed
from aggregate counts. Edge recall here is recall of the registered proxy-edge relation,
not physical-specimen recall.

**Legacy conclusion:** fixed-k discovery must be rejected as the authoritative method.

## 8. Precision sensitivity

Across all 153,679 radius-2 candidates, independent recalculation gives:

| Metric | Value |
| --- | ---: |
| Mean absolute cosine error | 0.000004034794 |
| Median | 0.000003036531 |
| q90 / q95 / q99 | 0.000008872013 / 0.000011243844 / 0.000016613150 |
| Maximum | 0.000036816377 |
| Pairs within `1e-5` of 0.98 | 40 |
| Threshold-decision changes | 3 |
| Float32-only / float16-only edges | 3 / 0 |
| Component-set differences | 0 |

The three flips demonstrate that mean error alone is insufficient. Float32 storage is
justified even though this sample's flips did not change transitive components. The
ambiguity band is also justified as a deterministic higher-precision decision path; it
does not relax `>=0.98`.

The experiment measures float16 storage round-trip sensitivity from one true-float32
backbone run. It does not compare separate float16/mixed-precision backbone computation
or different devices.

## 9. Threshold sensitivity

All nine preregistered combinations are present and independently replayed. Increasing
dHash radius never removes edges; decreasing cosine threshold never removes edges; and
adding edges never increases components. No monotonicity violation exists.

Primary `0.980/2` produces 27,977 edges, 6,667 groups, 5,070 singleton vertices
(30.76% of rows), minimum 10 groups in a sampled class, maximum component 176, 30
components above 50, and 15 above 100.

Sensitivity is substantial:

- `0.975/2` expands to 38,509 edges, maximum component 358, and minimum five groups per
  sampled class, below the hard six-group pre-partition condition.
- `0.985/2` contracts to 16,394 edges and 8,900 groups, with maximum component 149.
- `0.980/4` yields maximum component 378 and only three groups in its sparsest sampled
  class.
- co-assignment Jaccard against `0.980/2` is 0.61198 for `0.975/2`, 0.48471 for
  `0.985/2`, and 0.48650 for `0.980/4`; radius-0 variants are below 0.068.

The full numerical matrix is in `GROUPING_THRESHOLD_DECISION_MATRIX.csv`. Runtime fields
there measure grid edge verification with reused candidates, not embedding generation or
candidate enumeration.

The bounded data do not justify choosing a threshold solely from graph stability.
`0.980/2` is a reasonable provisional comparison anchor because it is the registered
historical rule and lies between tested neighbours, but dependency plausibility must be
decided by corrected blinded review.

## 10. Connected-component analysis

The primary graph has 2,393 bridge edges (8.55% of accepted edges), 197 components larger
than ten rows, and a concentration statistic of 0.00174949. All 197 large-component
endpoint diagnostics are exact because the largest component (176) is below the
registered 500-row exact ceiling. They evaluate 220,829 endpoint pairs.

- minimum endpoint cosine: 0.738234;
- median of per-component minima: 0.922066;
- all 197 large components have an endpoint pair below 0.98;
- 52 have a minimum below 0.90; and
- no recorded minimum is below 0.50.

Phase 1C additionally calculated exact unweighted graph diameter for these components:
median 8, p90 16, p95 21, p99 37.32, maximum 54. The previously missing diameter metric
therefore materially strengthens the chaining finding but does not by itself dictate a
split.

Conservative connected components remain defensible for preventing a plausible edge
chain from crossing partitions. The evidence also demonstrates over-grouping risk and
the need for bridge/endpoint review. Components must not be split for fold convenience
or called physical specimens.

## 11. Cross-label findings

The deterministic 2,000-row, 50-class diagnostic evaluated 1,948,686 different-label
pairs. It found 556 pairs within dHash radius 2 and zero also reaching cosine 0.98. No
labels were merged and no annotation was modified.

This is reassuring only for the bounded sample. It does not establish absence of
cross-label duplicates or label-quality issues in 138,642 development rows. Within-class
grouping cannot control a dependency that crosses labels; any future cases require
separate manual dataset-quality review.

## 12. Residual sequence dependence

The saved buffer counts reproduce exactly:

| Buffer | Training excluded | Training remaining | Classes remaining | Saved groups remaining |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,563 | 11,321 | 50 | 4,065 |
| 2 | 2,866 | 10,018 | 50 | 3,198 |
| 5 | 5,270 | 7,614 | 50 | 1,729 |
| 10 | 7,274 | 5,610 | 49 | 880 |
| 20 | 9,166 | 3,718 | 35 | 368 |

The saved `proxy_groups_remaining` values use the historical Candidate A `group_id`
column, not corrected exact groups. A non-destructive Phase 1C replay maps corrected
groups and obtains 4,045 / 3,181 / 1,713 / 866 / 357. Minimum corrected groups among
remaining sampled classes are 5 / 5 / 4 / 1 / 1. At buffer 10 one sampled class loses
all Training rows; at buffer 20 fifteen do.

Even after buffering, many retained Training rows remain in a filename sequence family
also represented in Validation; the rule removes only rows within the selected frame
distance. Augmentation descendants were not available in this bounded metadata.

This reproduces substantial historical partition/sequence sensitivity. It does not prove
specimen leakage and does not show that exact grouping resolves it. Keep the buffer grid
as a secondary robustness population, not the primary protocol.

## 13. Manual-review requirements

The template has 125 unique pairs: 25 each for direct accepted edges, near-threshold
rejects, bridges, large-component endpoints, and adjacent sequence cases. No cross-label
category exists because no bounded case met both thresholds. Reviewer and adjudication
fields are blank.

It is not adequately blinded: categories, metrics, labels, paths, and split prefixes are
visible. The bridge selection is especially unsuitable because all 25 cases cover one
label. The other strata cover 16-17 labels. Manual review therefore remains **PENDING**
and cannot approve the threshold.

`MANUAL_REVIEW_GUIDE.md` specifies a coordinator-held key, opaque randomized pair IDs,
label-stratified bridge sampling, two independent ordinal ratings, weighted agreement,
and adjudication. Visual review can establish plausibility only, never physical identity.

## 14. Computational feasibility

Measured Colab results include:

- exact primary discovery: 28.13 s and 758,094,912 peak tracemalloc bytes;
- independent oracle: 248.21 s and 338,804,644 bytes;
- fixed-k grid: 8.62-44.54 s for `k=10-100` (35.63 s for `k=5`, including production
  comparison), about 339-347 MB;
- grid verification: 0.146-0.559 s per configuration with reused candidates, about
  424-760 MB;
- cross-label diagnostic: 75.50 s and 51,529,006 bytes.

`tracemalloc` is not total native RSS. Embedding generation elapsed time was not saved.
The run used CPU only. The compressed embedding NPZ is 54.65 MB; its raw float32 matrix
is 84,387,840 bytes.

Bounded hash structure has 9,409 label-qualified hash buckets, 2,897 repeated buckets,
9,970 rows in repeated buckets, maximum bucket size 94, and 33,136 exact-hash unordered
pairs. Radius-2 candidate counts per class range 51-22,130. These data show why runtime
cannot be extrapolated linearly by images.

For 138,642 rows, float32 embeddings require about 676.96 MiB raw. Balanced class counts
give only a mathematical lower bound of 36,613,148 same-label pairs; the actual class
and hash-bucket vectors must drive scheduling. The simplest sufficiently safe design is
classwise processing, immutable per-class checkpoints, sharded embeddings, streamed
typed edges, memory-bounded verification, and deterministic cache reuse. The detailed
plan is in `FULL_DEVELOPMENT_EXECUTION_PLAN.md`.

## 15. Scientific limitations

- There is no physical specimen or capture-session ground truth.
- The sample targets failure modes and is not population-representative.
- Full sampling-rule reproduction, archive identity, and manifest identity are locally
  unavailable.
- Cross-label evidence covers only 2,000 rows.
- Full 262-class graph, allocation, and fold feasibility are unknown.
- Manual visual review is pending and the current package is unsuitable.
- Colab test evidence and several legacy edge identities were not retained.
- CPU float32 replay does not establish universal hardware reproducibility.
- A low endpoint similarity can result from legitimate transitivity; it is not by itself
  proof of an incorrect edge.

## 16. Research implications

The bounded evidence decisively establishes that the historical fixed-k implementation
does not realize Decision 0002's apparent all-pairs relation. Exact dHash-first discovery
is both complete on this sample and computationally practical. Float16 can alter hard
threshold decisions and should not be the decision representation.

Threshold choice remains a scientific definition of dependency, not an optimization for
fold counts or classifier accuracy. Increasing radius or lowering cosine can collapse
sparse classes into few large groups; tightening the rule risks splitting dependencies.
Connected components preserve conservative separation but amplify any false-positive
edge through transitivity. These trade-offs require human review and explicit approval.

The strongest defensible future claim is: exact enforcement of a documented
similarity/hash proxy relation with disjoint resulting dependency groups. The study
still cannot claim specimen independence, session independence, or real-store
generalization.

## 17. Recommended decisions

| Decision | Result | Basis |
| --- | --- | --- |
| A. Algorithmic correctness | **PASS** | Full identity-level oracle agreement and independent replay |
| B. Numerical reliability | **CONDITIONAL PASS** | Float32 payload and decisions verify; cross-device and final provenance gaps remain |
| C. Provisional threshold | **ADDITIONAL EVIDENCE REQUIRED** | Grid is sensitive and manual review is invalid/pending |
| D. Proxy grouping reliability | **CONDITIONAL / NOT YET SCIENTIFICALLY APPROVED** | Chaining and sequence risks measured but not adjudicated |
| E. Full-development graph construction | **BLOCKED** | Integrity, manual review, source binding, and approval gates unresolved |
| F. Replacement protocol activation | **NOT AUTHORIZED** | No full graph, feasibility, threshold approval, or team approval |
| G. Six-model training | **NOT AUTHORIZED** | Active grouped methodology remains unresolved |

Retain `0.980/2` only as a provisional baseline for corrected review. Do not automatically
approve it and do not activate a buffered protocol.

## 18. Remaining blockers

1. Correct terminal hash/finalization order and bind all computational source identities.
2. Preserve a passing sklearn-enabled full test transcript.
3. Restore and independently rehash the development-only manifest and archive.
4. Produce a blinded, label-stratified manual package and complete two-reviewer
   agreement/adjudication.
5. Explain or retain the fixed-k extra numerical edge identity if legacy comparisons are
   used; save bridge/component effects for every k if required.
6. Approve the scientific threshold and conservative component policy explicitly.
7. Only then consider an approved, checkpointed full-development graph run.
8. Verify all 262 classes against hard and preferred partition/fold support before any
   replacement manifest.
9. Keep official Test locked and prohibit model performance from influencing grouping.

