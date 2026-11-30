# ProduceVision360 Phase 1 proxy-grouping methodology review

**Review date:** 2026-11-30  
**Scope:** investigation and corrective design only  
**Repository state:** current working tree at commit `4041b07228715e91afc86cb97630bb1c05c08924`  
**Safety:** no model training, manifest/protocol change, feature-store regeneration, or official Test-image access was performed

## 1. Executive summary

The current grouped-v3 manifest is operationally group-disjoint, but its proxy groups are not yet scientifically validated against the rule recorded in the README and Decision 0002. The implementation constructs a graph from at most a fixed cosine-nearest-neighbour shortlist per image and applies the cosine/dHash rule only to those candidates. It therefore does **not** construct the complete graph implied by “cosine similarity >= 0.980 and dHash Hamming distance <= 2.” This is a confirmed correctness defect, not merely a methodological preference.

The available repository does not contain the 68 audit embedding shards, their shard index, or the canonical manifest payload. Consequently, the number of missed real edges, the float16/float32 disagreement rate on real pairs, and the component changes under exact discovery cannot be measured locally. Existing reports establish structure and counts but cannot answer those questions.

The recommended replacement is:

1. compute or migrate normalized MobileNetV2 embeddings in float32 with a fully bound producer identity;
2. within each class, discover **all** pairs with dHash distance <= 2 using an exact Hamming filter;
3. calculate float32 cosine similarity only for those pairs and retain every pair with cosine >= 0.980;
4. form connected components as conservative dependency blocks, while publishing bridge, diameter, and component-concentration diagnostics;
5. run a predefined threshold/precision/sequence sensitivity study before approving a new primary manifest;
6. version every resulting manifest, fold map, feature store, and downstream run under a new protocol identity.

Exact dHash-first filtering is preferable to unrestricted all-pairs cosine, fixed-k KNN, or unmeasured approximate search. Because `dHash <= 2` is a necessary part of the accepted `both` rule, an exact dHash filter cannot discard any pair satisfying that rule. It reduces expensive 1,280-dimensional dot products without changing the mathematical edge set. Connected components should remain an explicitly conservative partitioning device, not be interpreted as specimen identity.

**Decision status:** methodology correction is recommended, but implementation and artifact invalidation require team approval. Full training remains blocked.

## 2. Evidence and limitations

### 2.1 Inspected evidence

- `README.md` and `docs/audits/PRE_TRAINING_AUDIT_2026-11-30.md`;
- `decisions/0002-grouped-proxy-rule.md` and both grouped-v3 configurations;
- Notebooks 01 through 06B, including stored code, outputs, and metadata-only CV evidence;
- `grouped_protocol.py`, `grouped_leakage_gate.py`, `training_readiness.py`, grouped index code, and applicable tests;
- compact partition, candidate, sequence, readiness, CV-quality, and approved-protocol reports.

### 2.2 Evidence unavailable locally

- SourceTraining MobileNetV2 NPZ embedding shards and `shard_index.csv`;
- canonical grouped manifest and fold CSV payloads;
- canonical Training/Validation Parquet indexes;
- candidate edge lists and full component membership tables;
- a physical specimen, capture-session, or authoritative video-sequence identifier.

The saved notebook outputs and JSON reports are useful prior evidence, but numerical claims depending on those absent payloads are marked report-verified rather than independently reproduced.

### 2.3 Bounded synthetic checks

No repository artifact or image was used by these checks.

- A deterministic 30-point, 1,280-dimensional cluster contained 435 pairs above cosine 0.98. A five-neighbour directed-union shortlist exposed only 111 undirected candidate pairs; one omitted pair had cosine `0.994805`. Assigning only that omitted pair dHash distance <= 2 proves that the KNN implementation can miss an edge satisfying the declared rule.
- Vectors at angles 0, 10, and 20 degrees have `cos(A,B)=cos(B,C)=0.984808`, but `cos(A,C)=0.939693`. Equal dHashes make A-B and B-C edges, so connected components join A and C despite their failing the direct cosine threshold.
- In 20,000 deterministic synthetic 1,280-dimensional pairs sampled within `0.98 +/- 0.0002`, float16 quantization followed by float32 renormalization changed 58 threshold decisions. The maximum absolute cosine change in that bounded construction was `6.24e-6`. This establishes boundary sensitivity, not the real-data flip rate.

## 3. Existing grouping algorithm reconstruction

### 3.1 Development population and embedding generation

Notebook 01 loads the pipeline split manifest and selects all 138,642 `SourceTraining` rows. Official Test rows are not included in the embedding pool. Images are read as RGB, resized bilinearly to 224x224, and passed through Keras MobileNetV2 with ImageNet weights, `include_top=False`, global-average pooling, and MobileNetV2 preprocessing.

For every source image the producer stores:

- normalized relative path;
- encoded label and historical pipeline split;
- a 64-bit dHash computed on the original RGB image after grayscale conversion and 9x8 Lanczos resizing;
- a 1,280-dimensional MobileNetV2 embedding cast to float16.

The shard filename identity binds the archive digest and ordered paths, but not the exact backbone weight artifact, TensorFlow/Keras version, preprocessing implementation, resampling implementation, or producer source digest. When loaded, float16 embeddings are converted to float32 and L2-normalized. Lost float16 precision is not recovered.

### 3.2 Old-partition similarity audit

For each class, every historical Validation row is queried against historical Training embeddings with one cosine-nearest neighbour. The dHash distance is then calculated only for that cosine-nearest pair. Threshold tables therefore describe nearest-neighbour pairs; they are not complete pairwise edge-count tables.

Saved evidence reports median nearest cosine `0.9780769`, p95 `0.9913664`, and median dHash distance 1 for 27,729 old Validation rows. At `(cosine >= 0.98, dHash <= 2)`, 10,061 of those nearest pairs met both conditions. These results diagnose the old frame split but do not validate complete candidate discovery for grouping.

### 3.3 Proxy graph construction

`similarity_groups()` processes each encoded class separately:

1. request `nearest_neighbors_per_image + 1`, currently yielding up to six neighbours because the configuration value is five and sklearn excludes self when querying training data without `X`;
2. rank neighbours using cosine distance on the loaded, normalized embeddings;
3. for only those neighbours, require cosine >= 0.98 and dHash Hamming <= 2;
4. union the two vertices when both conditions pass;
5. assign every connected component a stable ID based on its sorted member paths.

The implementation comment and configuration name imply five neighbours, while the exact sklearn call currently produces up to six non-self neighbours for ordinary classes. This off-by-one detail does not repair completeness: a fixed finite `k` is not a radius query and has no recall guarantee.

Grouping is within label. Cross-label visual duplicates or label conflicts cannot be linked or surfaced by this graph.

### 3.4 Partition and fold assignment

Within each class, entire proxy groups are deterministically ordered by a stable hash. Groups are added to Validation until approximately 20% of class rows are reached while reserving at least five groups for Training. Training groups are greedily assigned to the least-loaded one of five folds by descending group size.

Candidate A produced, according to stored outputs:

| Measure | Saved value |
| --- | ---: |
| SourceTraining images | 138,642 |
| Proxy groups | 93,023 |
| Singleton groups | 79,512 (57.351% of images) |
| p95 component size | 3 |
| Largest component | 176 |
| Components larger than 10 / 50 / 100 | 841 / 47 / 14 |
| Minimum groups in a class before splitting | 10 |
| Final Training / Validation rows | 110,075 / 28,567 |

Notebook 06A later reports 74,323 Training groups, group-size median 1, p95 3, p99 9, and maximum 176. The approved alternative fold allocation preserves all classes, but Cherry Wax 2 has exactly five Training groups—one held-out group per fold.

### 3.5 Readiness criteria

The readiness gate verifies the approved text/configuration, manifest digest and counts, zero group-ID overlap, five-fold class coverage, augmentation lineage, archive checksum/member coverage, and environment facts. It does not reconstruct graph edges, measure KNN candidate recall, compare float precisions, or inspect component chaining. Its `READY` status is therefore operational readiness for the registered artifacts, not scientific evidence that the proxies are complete or specimen-independent.

## 4. Verification and root-cause analysis

### 4.1 Confirmed defects

1. **Threshold semantics and candidate discovery contradict each other.** The decision states a threshold relation over pairs; the code evaluates that relation over a fixed-k subset.
2. **The candidate-recall rate is unknown.** No exact subset benchmark, increasing-k convergence study, or approximate-search recall report exists.
3. **Float16 is used before a hard cosine decision.** Existing sensitivity previews reuse the same quantized cache, so they cannot measure precision-induced edge changes.
4. **Shard identity is incomplete.** Reuse can occur across unbound producer environments.
5. **Readiness does not validate graph construction.** It trusts the already-built manifest and a short approval record.

### 4.2 Residual risks rather than confirmed real-data errors

- The implementation is capable of missing qualifying real pairs, but the actual missed-edge count is unavailable.
- Connected-component chaining can merge visually dissimilar endpoints, but real component diameters and bridge-edge distributions were not saved.
- Float16 can flip boundary decisions, but the real boundary density and real flip rate are unavailable.
- Within-class construction can miss cross-label duplicates, but no complete cross-label duplicate audit is available.

### 4.3 Intentional trade-offs

- Within-class grouping avoids merging distinct class labels and keeps split construction tractable, but sacrifices label-conflict discovery.
- Connected components take the transitive closure of local dependency evidence. For leakage control this is conservative: if A may depend on B and B on C, splitting A and C can still be unsafe. The trade-off is over-grouping and loss of effective group diversity.
- Filename families are treated as evidence rather than specimen IDs. This is correct because rotation markers and frame indices do not establish physical identity.

### 4.4 Inherent limitation

No algorithm using image appearance and filenames alone can certify physical-specimen independence. It can create auditable dependency blocks and reduce obvious near-frame leakage. Claims must remain at that level.

## 5. Alternative methodologies

### 5.1 Exact all-pairs cosine within class

Compute every within-class cosine in bounded blocks, then dHash-filter threshold hits. This exactly implements the rule but spends 1,280-dimensional dot products on pairs that an inexpensive necessary-condition filter can reject. It is a valuable oracle for bounded validation subsets, not the preferred full method.

### 5.2 Memory-bounded blockwise similarity

Normalize float32 embeddings once and multiply class-specific row blocks against the class matrix. Emit upper-triangle pairs above the cosine threshold and then apply dHash. Memory is bounded by block size, but computational complexity remains proportional to the sum of squared class sizes. This is deterministic and maintainable.

### 5.3 Exact radius-neighbour search

Use cosine radius `1 - 0.98 = 0.02` and then apply dHash. A brute-force backend has the same asymptotic work as blockwise similarity; tree structures are generally weak in 1,280 dimensions. It is semantically correct only if the selected implementation/backend is demonstrated to return the complete radius set at the boundary.

### 5.4 Exact dHash-first filtering, then cosine verification

Enumerate all same-class pairs whose 64-bit XOR popcount is <= 2, then compute normalized float32 dot products only for those pairs. This is exactly equivalent to the dual-threshold `both` rule because any accepted pair must pass dHash. It is deterministic, readily tested against a blockwise oracle, and usually reduces expensive embedding comparisons substantially.

Implementations may use grouped identical hashes plus exact Hamming-radius lookup, multi-index hashing, or vectorized classwise XOR/popcount. Radius 2 contains 2,081 possible 64-bit codes per observed hash (`1 + 64 + C(64,2)`); lookup must deduplicate symmetric pairs and handle repeated hash values.

### 5.5 Approximate nearest-neighbour search

FAISS/HNSW/Annoy-style search could be useful for exploratory scaling, but only after measuring recall against an exact oracle stratified by class, threshold margin, and component bridge status. Because the current within-class problem is modest and dHash is an exact necessary filter, approximate search adds dependency and reproducibility risk without a demonstrated need.

### 5.6 Filename-family or frame-index grouping

Grouping an entire class/rotation filename family is not viable: 25 classes have one family, no class has five or more, and an all-class family-disjoint holdout/five-fold design is infeasible. A fixed frame-index buffer can reduce adjacent-frame proximity while retaining all classes, but exclusion does not establish specimen independence and changes the training population.

### 5.7 Hybrid visual and sequence evidence

A conservative hybrid can add an edge for adjacent filename frames only when visual evidence also passes a separately registered relaxed rule. It may recover visually changed adjacent frames, but it risks encoding unreliable filename assumptions. It should be evaluated as a sensitivity protocol, not silently added to the primary graph. A pure logical OR between sequence adjacency and visual similarity is not recommended without manual validation.

## 6. Decision matrix

Scores are relative for this dataset: 5 is strongest/best, except computational cost where 5 means least costly.

| Method | Rule correctness | Candidate recall | Group reliability | Cost | Reproducibility | Maintainability | Scientific defensibility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current fixed-k cosine KNN + dHash | 1 | 1 (unmeasured) | 2 | 5 | 4 | 4 | 1 |
| Exact within-class all-pairs cosine, then dHash | 5 | 5 | 4 | 2 | 5 | 4 | 5 |
| Blockwise exact cosine radius, then dHash | 5 | 5 | 4 | 3 | 5 | 4 | 5 |
| Exact cosine radius via library backend | 4 | 5 if verified | 4 | 3 | 4 | 4 | 4 |
| **Exact dHash-first + float32 cosine** | **5** | **5** | **4** | **5** | **5** | **5** | **5** |
| Approximate NN with measured recall | 3 | 3–5 | 3 | 4 | 3 | 2 | 3 |
| Whole filename-family grouping | 3 | 2 | 1 | 5 | 5 | 5 | 1 |
| Frame-index buffer exclusion | N/A—sensitivity only | N/A | 2 | 5 | 5 | 4 | 3 as sensitivity |
| Hybrid sequence + visual graph | 3 | 4 | 3 | 3 | 4 | 3 | 3 pending evidence |

“Group reliability” is necessarily capped because there is no specimen ground truth.

## 7. Proposed bounded sensitivity investigations

All criteria and sample sizes must be frozen before results are opened. No model performance, Validation labels beyond structural class coverage, or official Test evidence may guide selection.

### Experiment A: candidate-recall audit

- Select all classes with <= 300 rows plus a deterministic stratified sample of 20 larger classes, including the ten classes with the fewest Candidate A groups and the ten largest components.
- Construct an exact blockwise float32 cosine+dHash edge oracle.
- Compare directed-union KNN for `k = 5, 10, 20, 50, 100` and the exact dHash-first method.
- Report edge recall overall, by cosine margin (`<1e-5`, `1e-5–1e-4`, `1e-4–1e-3`, `>1e-3`), by dHash distance, and for bridge edges whose removal changes components.
- Required outcome: exact dHash-first recall 1.0 against the oracle. KNN is acceptable only as an optimization if it also has recall 1.0 on the oracle and a mathematically safe fallback; otherwise reject it.

### Experiment B: float precision sensitivity

- Recompute float32 embeddings for the same bounded, path-locked sample using one pinned environment.
- Compare float32 against current float16-round-trip cosine for all dHash<=2 candidate pairs.
- Report maximum/quantile absolute error, threshold flips, affected components, and counts within predefined margins of 0.98.
- Required outcome: primary grouping uses float32. Float16 may remain a transport/cache format only if a conservative uncertainty band triggers float32 recomputation before every boundary decision.

### Experiment C: threshold and component stability

- Pre-register cosine `{0.975, 0.980, 0.985}` and dHash `{0, 2, 4}` using exact discovery.
- For every grid point report edge count, groups/class, singleton fraction, component-size quantiles, maximum component, edge-biconnected/bridge structure, sampled endpoint minimum cosine, and pairwise partition-stability measures.
- Blind reviewers to candidate name and old split. Review a deterministic sample of direct edges, near-threshold rejects, bridge edges, and endpoints of the largest components.
- Do not choose a threshold because it yields convenient folds. Scientific edge plausibility is decided first; feasibility is assessed second.

### Experiment D: cross-label duplicate diagnostic

- On a bounded deterministic dHash<=2 sample across labels, verify high-cosine pairs and report label conflicts separately.
- Do not merge different labels automatically. Escalate likely duplicate/mislabel cases for dataset-quality review.

### Experiment E: buffered frame-index sensitivity

- Keep the accepted Validation population fixed.
- Exclude Training rows in the same class/filename family within frame distance `b in {1, 2, 5, 10, 20}` of Validation.
- Report excluded rows/groups by class, remaining class/group support, and augmentation descendants removed.
- Existing evidence gives 5,066 excluded rows at buffer 10 and 10,163 at buffer 20 while retaining both partitions for all 262 classes; these saved results must be reproduced from the new manifest before use.
- Treat this as a robustness population, not the primary protocol and not specimen-independent evidence.

## 8. Proposed acceptance criteria

### 8.1 Graph correctness

- 100% edge agreement between exact dHash-first and a separately implemented blockwise oracle on the registered audit sample.
- Deterministic group IDs across repeated runs, row order, batch size, and supported platforms.
- Every accepted edge has same label, dHash<=2, and float32 cosine>=0.98 within a documented numerical tolerance that does not relax the scientific threshold.
- No unmeasured approximate or fixed-k candidate loss.

### 8.2 Precision and provenance

- Float32 decision embeddings and normalization; real-data precision disagreement published.
- Artifact identity binds archive digest, ordered paths/labels, architecture, exact weight identity, preprocessing/resizing, package versions, dtype, and producer source/config digests.
- Shards are immutable and independently hash-verified.

### 8.3 Component diagnostics

- Publish group-size distributions per class, singleton rate, largest components, graph diameter or a bounded endpoint-distance audit, bridge-edge counts, and minimum sampled within-component endpoint similarity.
- Manually adjudicate all components above a predefined size (recommended: >50) plus a deterministic sample of bridge-heavy components. Review determines whether the edge rule is plausible, not whether images are the same specimen.
- Connected components remain named `proxy_dependency_group`, never `specimen_id`.

### 8.4 Partition and CV feasibility

- Hard five-fold-plus-holdout feasibility requires at least six pre-partition groups per class: at least one Validation group and five Training groups.
- After allocation every class must have at least five Training groups and one per held-out fold. This is only a structural minimum.
- A stronger reporting target is at least ten Training groups per class and at least two held-out groups per class-fold. If the scientifically selected grouping fails that target, reduce fold count, aggregate sparse-class uncertainty, or report the limitation; do not weaken grouping thresholds to pass.
- Zero group/path overlap, complete 262-class coverage, deterministic allocation, and bounded class/group imbalance remain mandatory.

### 8.5 Scientific decision gate

- Two reviewers approve the blinded edge/component evidence and document disagreements.
- The decision record explains false-negative versus false-positive priorities, connected-component transitivity, precision, sequence residuals, and unavailable specimen truth.
- Operational readiness and scientific independence are separate fields. Neither may imply physical-specimen independence.

## 9. Recommended methodology

Adopt **exact same-class dHash-radius candidate enumeration followed by float32 cosine verification and conservative connected components**.

This method is preferred because it exactly realizes the registered conjunction, exploits the inexpensive necessary condition, has a simple independent oracle, avoids the current KNN recall gap, and is deterministic. Retaining connected components protects against splitting a dependency chain across partitions. Chaining is controlled through diagnostics and review rather than by silently splitting a graph and potentially restoring leakage.

The `0.98/2` thresholds should be treated as provisional until the predefined real-data sensitivity and blinded review are complete. The report does not recommend a different numeric threshold because the required edge payload and float32 embeddings are unavailable. If review rejects the dual-threshold relation, a new decision record must supersede Decision 0002 before any manifest is built.

Filename/frame information should remain a secondary sensitivity tool. A hybrid rule should become primary only if the bounded review establishes that it adds credible dependency edges without collapsing unrelated sequences.

## 10. Residual leakage and defensible claims

Saved Candidate A evidence remains `REVIEW_REQUIRED`:

- 17,270 of 28,567 Validation images (60.454%) have a same-family Training frame within index distance 1;
- 21,576 (75.528%) are within distance 2;
- 611 of 613 filename families cross Training/Validation;
- 99.668% of development images lie in shared filename families.

These figures show substantial residual sequence dependence. They do not prove specimen leakage, just as different proxy IDs do not prove specimen independence.

After correction, defensible claims are limited to:

- exact enforcement of a documented visual/hash dependency rule within each class;
- no overlap of the resulting proxy dependency groups across the registered partitions/folds;
- reduced obvious near-duplicate/near-frame leakage relative to the old frame split;
- results conditional on this controlled dataset and proxy definition.

The study still cannot claim physical-specimen independence, capture-session independence, real-store generalization, or independence of the locked official Test population.

## 11. Downstream dependency and invalidation analysis

A grouping change is a new dataset protocol, not a patch to existing IDs.

| Artifact | Consequence of corrected groups |
| --- | --- |
| Audit embedding cache | Recompute/migrate to float32 and new complete producer identity |
| Group IDs | Change wherever edge set or precision changes |
| Canonical manifest | Rebuild in a new versioned path; preserve current manifest as historical |
| Training/Validation allocation | Reassign whole new groups; counts and row membership may change |
| Canonical folds | Invalid; regenerate after new partition approval |
| Approved alternative CV map | Invalid because its keys are old group IDs |
| Training/Validation indexes | Invalid; regenerate with augmentation lineage |
| Classical feature values | Image-level HOG/HSV values may be reusable only through a newly verified universal row store; old protocol bindings are invalid |
| CNN embeddings | Existing model-family caches cannot establish equivalence; rebind or recompute under repaired identity |
| Model runs/comparisons/freezes | All grouped-v3 runs tied to old manifest/protocol are historical and cannot be mixed |
| README/readiness/decision records | Must describe the new method, limitations, and supersession chain |

No existing artifact should be overwritten. Use a new workflow/protocol revision and explicit `supersedes` links. Previous results remain comparable only as a named sensitivity baseline; score differences conflate grouping, population, and fold changes.

## 12. Corrective implementation plan (not executed)

1. Add a superseding decision draft under `decisions/` describing the exact candidate semantics and approval gate.
2. Extend `configs/grouped_evaluation_v3.json` with algorithm version, float32 decision dtype, block/oracle settings, threshold grid, and review sampling seed.
3. Refactor `src/producevision360/grouped_protocol.py`:
   - complete producer identity and safe shard validation;
   - exact dHash-radius pair enumeration;
   - vectorized float32 cosine verification;
   - canonical undirected edge table and graph diagnostics;
   - deterministic component generation independent of row order.
4. Add a bounded audit module rather than embedding further ad hoc code in Notebook 01.
5. Revise Notebook 01 to run the exact audit/sensitivity workflow and publish compact evidence before build approval.
6. Revise Notebook 02 to derive its scientific gate from edge recall, precision, component, and sequence evidence.
7. Keep Notebooks 03–04 as sequence diagnostics, adding the predefined buffer grid and explicit proxy terminology.
8. Make Notebook 05/readiness verify graph provenance and distinguish `OPERATIONALLY_READY` from `INDEPENDENCE_NOT_CERTIFIED`.
9. After team approval only, build a new versioned manifest, rerun Notebooks 06–06B, and invalidate/re-register downstream stores.
10. Do not begin six-model training until all new markers and hashes pass.

Affected tests include `tests/test_grouped_protocol.py`, `tests/test_training_readiness.py`, and new exact-edge/property tests. No implementation was made in this phase.

## 13. Testing and validation requirements

- Unit tests for dHash XOR/popcount at distances 0, 1, 2, 3, and 64.
- Property test: exact dHash-first edges equal brute-force dual-threshold edges on many seeded small datasets.
- Regression test reproducing a pair omitted by fixed-k KNN.
- Boundary tests immediately below/equal/above cosine 0.98 with explicit normalization.
- Float16 disagreement test demonstrating why decision precision is float32.
- Connected-component chain test where endpoints fail the direct threshold.
- Duplicate-hash, repeated-path rejection, singleton, one-row class, and all-identical embedding cases.
- Row-order, shard-order, batch-size, and restart determinism tests.
- Cross-label diagnostic tests that report but never auto-merge label conflicts.
- Partition tests for hard minimum groups, no overlap, class coverage, and deterministic balancing.
- Artifact schema/hash tests and stale-shard rejection when any producer identity field changes.
- Bounded oracle comparison on real development embeddings before full graph construction.
- Recompute all saved aggregate counts from the new artifacts; do not accept self-asserted booleans.

## 14. Computational requirements and basis

The exact class-size vector is unavailable locally, so full pair counts cannot be stated. Bounds and transparent references are:

- 138,642 x 1,280 float32 embeddings require about **676.96 MiB** raw; float16 requires 338.48 MiB.
- A balanced 262-class distribution (529 or 530 rows/class) would contain **36,613,148** within-class pairs. By convexity this is the minimum possible within-class pair count for these totals; the actual count is at least this value.
- Ignoring classes gives a deliberately loose upper bound of **9,610,732,761** pairs.
- The current six-neighbour implementation examines at most about **831,852 directed** candidates before duplicates, illustrating why it is cheap but not complete.
- A global cosine block against all 138,642 rows costs about 135.39 MiB at block 256, 270.79 MiB at 512, and 541.57 MiB at 1,024 for the score matrix alone. Classwise blocks are much smaller; actual maxima must be calculated from the restored manifest before scheduling.
- Exact radius-2 hash enumeration has 2,081 possible codes per observed 64-bit hash. Hash-table probes are cheap compared with dense 1,280-dimensional dot products, but repeated hash buckets can create many candidate pairs; measure candidate count before allocating an edge table.
- Edge storage using two int32 endpoints plus float32 cosine and uint8 Hamming is roughly 13 bytes/pair before table/container overhead. Use chunked Parquet/Arrow or equivalent, not an unbounded in-memory Python tuple set.

Recommended execution is two bounded stages: first the registered oracle/precision sample; then, only if accepted, a streaming full-development graph build with per-class checkpoints and explicit disk/RAM preflight. Runtime is unknown and must be measured rather than invented.

## 15. Decisions requiring team approval

1. Supersede Decision 0002 or reaffirm `0.98/2` only after the predefined exact sensitivity review.
2. Approve exact dHash-first plus float32 cosine as the authoritative edge algorithm.
3. Approve connected components as conservative dependency blocks and the proposed component-review limits.
4. Approve the hard and preferred class-group support criteria, including what to do if five-fold support is scientifically inadequate.
5. Approve the buffered frame-index experiment as secondary sensitivity evidence only.
6. Approve recomputation/migration of grouping embeddings and the required producer identity.
7. Approve new versioned manifest/protocol identities and invalidation of old grouped-v3 downstream registrations.
8. Assign two blinded reviewers and resolve how review disagreements are adjudicated.
9. Confirm that official Test remains locked and that no model/Validation performance may influence grouping decisions.

Until these decisions and the bounded real-data investigation are complete, corrective implementation should not start and full model training should remain blocked.
