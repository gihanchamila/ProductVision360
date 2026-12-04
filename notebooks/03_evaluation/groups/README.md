# ProduceVision360 V3 development handover

Status: **paused; incomplete; no final scientifically validated V3 model results**.
This document records the repository state inspected on 2026-12-04. It replaces the
short grouping-notebook index while preserving the purpose of all four notebooks.
No scientific approval, annotation, training, or artifact regeneration accompanies
this documentation.

Evidence precedence: current row-level files and matching current JSON summaries
describe current state; saved notebook outputs establish earlier execution;
source code establishes implemented capability, not execution; phase reports
preserve historical decisions. Recommendations below are not approvals.
In particular, the older Phase 3C report's zero reviewed pairs, three constraints,
and mandatory environment checks are superseded by the current files.

## Contents

1. [V3 overview](#1-v3-overview)
2. [Supervisor requirements](#2-supervisor-requirements)
3. [Original audit findings](#3-original-audit-findings)
4. [Dataset information](#4-dataset-information)
5. [Existing preprocessing pipeline](#5-existing-preprocessing-pipeline)
6. [Completed development phases](#6-completed-development-phases)
7. [Notebook execution guide](#7-notebook-execution-guide)
8. [Source mapping](#8-source-mapping)
9. [Relationship investigation](#9-relationship-investigation)
10. [Provisional grouping rule](#10-provisional-grouping-rule)
11. [Latest grouping results](#11-latest-grouping-results)
12. [Scientific blockers](#12-scientific-blockers)
13. [Relationship review continuation](#13-relationship-review-continuation)
14. [Future evaluation alternatives](#14-future-evaluation-alternatives)
15. [Six-model development](#15-six-model-development)
16. [Frame-level versus grouped comparison](#16-frame-level-versus-grouped-comparison)
17. [Engineering and architecture](#17-engineering-and-architecture)
18. [Repository and artifact catalogue](#18-repository-and-artifact-catalogue)
19. [Environment and reproducibility](#19-environment-and-reproducibility)
20. [Tests and validation](#20-tests-and-validation)
21. [Research references](#21-research-references)
22. [Remaining roadmap](#22-remaining-roadmap)
23. [How to Resume V3 Development](#how-to-resume-v3-development)
24. [Current checklist](#24-current-checklist)

## 1. V3 overview

The original task is classification of **262 Fruits-360 classes**. V3 began after
an audit identified that individual-frame splits do not separate correlated images
from rotating produce captures. High frame-level scores cannot establish unseen-object
performance. V3 aims to establish traceable sample identities, investigate relationships,
justify proxy groups, publish defensible shared partitions, and compare six models
under leakage-aware preprocessing and selection.

Census, relationship retrieval, lineage auditing, raw-source identification, complete
row mapping, and deterministic provisional group diagnostics are available.
Relationship validation, scientific rule approval, evaluation scope, final groups,
splits, and official V3 training are not complete. Development is temporarily paused
at the user's request; there is no recorded decision to abandon the 262-class goal
or approve a reduced cohort.

The current unit is a proposed capture-axis sequence, **not a verified physical
object**. V3 is not certified leakage-free or production-ready. Preserve historical
V2 work as historical evidence, not as corrected V3 results.

## 2. Supervisor requirements

| Requirement | Completed work and evidence | Status and limitation | Remaining work and acceptance criterion |
| --- | --- | --- | --- |
| Explain and justify proxy IDs | Versioned rule, deterministic class/rotation keys, SHA-derived IDs in [groups.py](../../../src/producevision360/groups.py); [rule](../../../data/metadata/final_evaluation/03_groups/group_rule.json) | Construction implemented; scientific approval pending; axes need not be different objects | Document reviewed boundaries, cross-axis relationships, unit of inference and limitations; obtain explicit approval and reproducible assignments |
| Keep related and near-duplicate images out of different train/validation/test sets | Census duplicates, candidate pairs, lineage, must-link validation | Four evaluated constraints pass; retrieval is incomplete and no near-duplicate threshold is approved | Validate accepted relationships and parent-child inheritance across every final partition, investigate missed relationships, publish zero-overlap checks with stated coverage limits |
| Maintain class balance as far as possible | Class-by-group support and stratified grouped splitter | Full-class evaluation blocked; stratification cannot create independence | Approve cohort/fold count; report sample and group support per class per fold, missing classes and imbalance; never split a known group to improve balance |
| Avoid preprocessing, selection and tuning leakage | Existing classical scaler/PCA pipeline refits inside folds; original-only historical CV | Reusable implementation, not a completed V3 protocol; nested support unresolved | Fit all learned transforms, augmentation policies, calibration, selection and tuning only within allowed training data; test isolation and freeze assessment policy |
| Compare frame-level and grouped evaluation | V2 results preserved; controlled comparison planned | No V3 comparison executed | Same cohort/features/configurations/budgets/seeds/metrics; retain historical and controlled-reference results separately |
| Support methodology with literature | Dataset, blocked CV, duplicates, leakage and selection-bias references in section 21 | Research foundation available; literature does not validate these particular proxies | Tie each final claim to evidence and a reference; supervisor accepts the scope and limitations |

## 3. Original audit findings

Primary historical evidence is [V3_REPORT](../../../data/metadata/final_evaluation/V3_REPORT.md),
supplemented by the later phase reports and row-level artifacts.

| Finding | Evidence and interpretation |
| --- | --- |
| Confirmed frame-level design weakness | Historical label/split notebook stratifies individual source-Training images. Rotation-derived neighboring frames can occur in different pipeline partitions. This is related-frame contamination, not proof of every candidate being the same object. |
| Quantified candidate overlap | Later relations metadata reproduces 36,097 rotation-prefixed Test images (78.1388% of 46,196); 19,890 have a same-class/same-marker Validation neighbor within four indices (55.1015% of the prefixed subset). These are filename-candidate statistics. |
| Optimistic-looking historical comparison | Audit reports Logistic Regression macro-F1 0.864816 on legacy sequence-blocked CV versus 0.998169 random-frame Validation. Different protocols can explain differences; this does not isolate a causal leakage penalty. |
| No established fitted-preprocessor/target leakage | Inspected classical pipelines fit scaler and PCA inside folds. Audit found no evidence of labels entering features, Validation/Test augmentation, augmentation in V2 CV, or Test fitting/selection. Do not replace a specific confirmed problem with unsupported accusations. |
| Provenance gaps | Original report lacked upstream version and row-level duplicate evidence. Later inventory recovered the embedded version and census saved duplicate rows; upstream commit and physical-object identities remain unverified. |
| Reproducibility weaknesses | Acquisition/EDA contain stale or mixed-run outputs and path inconsistencies; integrated preprocessing has no saved execution output. Image-preprocessing execution log has an empty stage summary despite separate completed evidence. |
| Environment mismatch | Declared Python/dependency contract differs from recorded local/Colab environments. Passing metadata tests is not validated six-model compatibility. |
| Artifact risks | Existing caches and model paths remain V2-specific; row counts alone cannot certify feature identity. More robust provenance and publication safeguards remain needed. |
| Tests and deployment limits | Synthetic metadata tests do not validate biological independence or retail-domain generalization. Isolated controlled-background images do not establish performance under bags, hands, glare, lighting changes or local-produce variation. |

The historical [final conclusion](../../../results/evaluation/final_evaluation_v2/group_model_comparison/final_conclusion.json)
selects Logistic Regression and reports Test macro-F1 0.9596310481 and top-3 accuracy
0.9851502295. These are saved **V2** results, not rerun or endorsed as independent-object
evaluation here. The original audit's instruction to run census is obsolete: that work
has since been completed.

## 4. Dataset information

Source: Fruits-360, acquired as Kaggle moltean/fruits, with official
[100x100 repository](https://github.com/fruits-360/fruits-360-100x100).
The raw archive is data/raw/fruits.zip in Drive. The authoritative subset is
fruits-360_100x100/fruits-360/{Training,Test}/{class}/{filename}.

The recovered **100x100 version is 2026.8.30.0**, taken from the raw archive's
embedded README captured in [source_inventory.json](../../../data/metadata/final_evaluation/03_groups/source_inventory.json).
This is snapshot-contained version evidence, not a claim about today's upstream release
or a recovered commit. The older dataset_info note saying the version is unknown is
historical. Do not download a newer archive merely to resume this work.

| Property | Verified/reported snapshot value |
| --- | --- |
| Classification originals | 184,838 images; 262 classes |
| Source partitions | Training 138,642; Test 46,196 |
| Historical pipeline originals | Training 110,913; Validation 27,729; Test 46,196 |
| Source image properties | 100 x 100 RGB in cleaning evidence |
| Final processed originals | 184,838 JPEG images, all 224 x 224; zero invalid images in census |
| Class distribution | Complete counts in census.json; 191-1,312 originals/class across partitions; historical source-Training range 144-984 |
| Exact duplicate evidence | Three SHA-256 duplicate groups/six records; all pipeline Training; no cross-partition or conflicting-label duplicate groups |
| Augmentation | 95,281 children; 280,119 total stored images including children; children excluded from census/group discovery |
| Filename parsing | Census reports no unparsed original filenames; parsed fields remain candidate evidence |

All checksum values are preserved in section 19. [dataset_info.json](../../../data/features/final_evaluation_v2/dataset_info.json)
also records the historical class ordering and image/HOG archive hashes.

The raw ZIP contains 339,508 entries and 339,242 images, not 339,242 classification
originals. Inventory distinguishes other variants: original-size (104,444 images,
147 classes, README version 2026.9.03.0), 3-body-problem (49,236 images, three classes),
multi-fruit (724 images), and metadata/previews. Those are **not demonstrated training
inputs for this project**. Metadata previews include 253 classes with full information
for 26; they do not provide complete physical identities for the 262-class snapshot.
Cross-variant matching does not justify borrowing object IDs without validated alignment.

Drive root is /content/drive/MyDrive/ProduceVision360. Large archives remain external
to this local repository inspection. Source inventory and mapping are returned local
evidence; raw-image content and archive checksums were not recomputed during handover.

## 5. Existing preprocessing pipeline

The six staged [baseline preprocessing notebooks](../../02_baseline_preprocessing/)
have saved outputs corroborated by [stage summaries](../../../results/outputs/).
The acquisition and EDA notebooks are in [data preparation](../../01_data_preparation/);
the integrated 03_data_preparation_pipeline notebook is implementation evidence only.

| Stage | Implemented/executed behavior | V3 reuse or correction |
| --- | --- | --- |
| Acquisition | Kaggle snapshot stored in Drive; select 100x100 subset | Reuse identified snapshot; verify archive identity, not latest upstream contents |
| Cleaning and quality audit | Decode/inspect originals, hashes and size/channel distributions; no corrupt images; rename Test Blackberry 4 to BlackBerry 4 | Reuse results and canonical label spelling; retain duplicate evidence rather than silently deleting rows |
| EDA | Class distributions, examples, sizes, channel/pixel plots | Reuse descriptively; do not tune model/protocol using held-out outcomes |
| Label encoding | Stable 262-class label mapping | Preserve explicit class-to-ID mapping; document any approved cohort remapping |
| Historical split | 20% stratified random split of source Training, seed 42 | Do not reuse as independent V3 splits; mapping restores Validation to source Training |
| Resize | RGB, 224 x 224, Pillow LANCZOS | Deterministic per-image transformation can be reused after identity checks |
| Augmentation | Training balanced to 787/class, 95,281 children; flip, rotation, zoom, brightness; Validation/Test unchanged | Historical children are reusable only when their parent belongs to the current training fold; rebalance from that fold only |
| Image standardization | EXIF transpose, RGB uint8 storage, range 0-255; normalization at model input | Do not globally normalize stored bytes or apply MobileNet normalization to every architecture |
| HOG | Grayscale 100 x 100; 9 orientations, 8 x 8 cells, 2 x 2 blocks, L2-Hys; 4,356 values | Reuse shards after unique path/sample/label alignment and spot checks |
| HSV | Package computes normalized 8 x 8 x 8 histogram, 512 values | Deterministic, reusable; HOG+HSV yields 4,868 features |
| CNN inputs | Keras application-specific preprocessing of 224 x 224 RGB; frozen ImageNet backbone | Match architecture, weights, preprocessing and row identity before embedding reuse |

HOG output has 280,119 rows: 206,194 Training including children, 27,729 Validation,
46,196 Test. V2 CV excluded augmented rows. The V3 HOG alignment audit was optional
and disabled in notebook 01; do not equate historical feature availability with current
alignment approval.

Scalers, PCA, feature selectors, learned normalization, probability calibration,
classifier heads, fine-tuned weights, oversampling/balancing and hyperparameter decisions
must be training-fold local. Frozen externally pretrained embeddings and deterministic
features can be computed once across originals without learning from held-out samples,
provided their provenance and alignment are verified. Do not reuse V2 fitted estimators
or preprocessing parameters across new partitions.

Reuse augmentation lineage, not its old split assignment. Every child must inherit
one parent group and remain out of validation/test; old balancing counts are not a new
fold-specific policy. No complete preprocessing rerun is justified unless a concrete
identity, schema, transformation or feature check fails.

## 6. Completed development phases

The links below preserve chronological reasoning; later evidence supersedes earlier
open questions, not the historical reports themselves.

| Phase/objective | Actual work, source and notebook | Artifacts/results and validation | Status and remaining work |
| --- | --- | --- | --- |
| Audit: locate evaluation weaknesses | Inspect preprocessing, model pipelines and V2 results; data.py, classical.py | [V3_REPORT](../../../data/metadata/final_evaluation/V3_REPORT.md), saved stage outputs | Investigation complete; independence and reproducibility corrections pending |
| Plan: define evidence-first development | Supervisor requirements, literature, reuse policy in V3_REPORT | Census -> relationships -> approved groups -> shared splits -> models | Plan preserved; no final evaluation choice |
| Census implementation | [census.py](../../../src/producevision360/census.py), stable IDs, original-only inventory | Determinism/read-only/invalid-member tests; schema and fingerprint | Implemented; validate identity when resuming |
| Census validation | Notebook 01 against processed ZIP | 184,838 originals, 262 classes, JPEG/224x224, three duplicate groups; four census outputs | Executed; reuse, do not repeat blindly |
| Preprocessing evidence investigation | Acquisition, EDA and six staged notebooks, features.py | Counts, labels, transformations, lineage design and feature settings in V3_REPORT | Complete evidence review; V3 feature alignment remains |
| Candidate retrieval | relations.py; notebook 01 | 733,165 scored candidate pairs; schema/endpoints/hashes audited | Executed; retrieval coverage incomplete |
| Lineage audit | data.load_augmentation_manifest, relations.audit_lineage; notebook 01 | 95,281 unique children; zero missing parents, label mismatches or conflicting children | Executed; final fold inheritance still to test |
| Relationship analysis/calibration planning | [Phase 2](../../../data/metadata/final_evaluation/V3_PHASE2_REPORT.md), [Phase 3A](../../../data/metadata/final_evaluation/V3_PHASE3A_REPORT.md), relations.py | Distribution/coverage probes, 524-row review, threshold sensitivity | Analysis executed; annotation/threshold validation incomplete |
| Raw inventory | Notebook 02, ZIP inventory/checksum/README previews | Raw 339,242 image inventory; recovered subset/version | Executed; reuse |
| Source-mapping investigation | Notebook 02 filename-key probe | 184,833 unique processed keys; all found somewhere in raw; original-size-only match about 50% | Probe complete; not itself authoritative row mapping |
| Row mapping | groups.py; standalone notebook 03 | 184,838/184,838 unique rows mapped; fingerprint, zero unresolved | Executed; authoritative subset/partition checks pass |
| Collision investigation | normalized_key_collisions; notebook 03 | Five keys, ten Onion Red 3 records, distinct partition/hash | Complete diagnostic; not object-identity evidence |
| Phase organization | Notebook 03 safe migration; migration manifests | Existing files verified before reuse; Colab output reports 11 artifacts | Completed; do not migrate again unless mismatch |
| Provisional construction | capture_sequence_groups; notebook 04 | 613 groups, full coverage, deterministic fingerprint | Executed artifact evidence; not final groups |
| Focused review | focused_sequence_review; notebook 04 | 64 deterministic pairs; one genuine same_sequence annotation | Partial; 63 unreviewed plus missing cross-group evidence |
| Support analysis | class_group_support; notebook 04 | 25/131/98/8 classes with 1/2/3/4 groups | Complete provisional diagnostic; cohort decision blocked |
| Publication gate | groups.py and notebook 04; [Phase 3C](../../../data/metadata/final_evaluation/V3_PHASE3C_REPORT.md) | Latest decision blocked; four constraints, zero violations | Implemented/diagnosed; improve evidence validation, obtain approvals, no finals published |

## 7. Notebook execution guide

Execution history is not a recommendation to run all notebooks again.

| Notebook | Inputs/prerequisites and stages | Saved evidence/output destination | Manual work, errors and rerun policy |
| --- | --- | --- | --- |
| [01_groups](01_groups.ipynb) | Drive project/package, processed image ZIP; hash, census, filename candidates and scores, lineage, calibration review; optional HOG/embedding audit | Saved counts and final file-existence table; outputs now under 01_census and 02_relations | Has a saved editable-install failure and Python 3.13 output despite old version assertion. Later cells produced outputs, so not a clean uninterrupted run. Lineage alias correction is present. Optional embeddings/HOG flags false. Census cell uses overwrite=True: do not Run All merely to resume. Reuse outputs. |
| [02_source_mapping](02_source_mapping.ipynb) | Existing manifest and raw fruits.zip; inventory hash, README previews, normalized-key probe | Saved successful inventory/probe output and verification; original root outputs now migrated to 03_groups | source_relative_path is supported in current code, addressing earlier path-column error. No annotation. Reuse inventory/probe; no expensive rehash/inventory unless identity uncertain. |
| [03_phase3b](03_phase3b.ipynb) | Standalone Drive imports; existing census/relations/inventory and raw ZIP | Saved successful migration, row mapping, ten collision rows, variant previews, blocked decision and seven-file verification | No earlier in-memory notebook state required. Safe migration rejects differing files. Existing outputs reusable. Old variant checksum lookup is a rerun risk: current artifact was corrected from raw_archive_sha256; inspect before rerun. |
| [04_group_validation](04_group_validation.ipynb) | Standalone; census, pairs, original review, lineage, mapping, inventory, variant evidence and raw ZIP for display | Current notebook has no saved cell outputs. Returned focused_review, sequence_groups, rule/report/decision provide execution evidence independently | Setup no longer checks Python/package versions. Display/save requires deliberate LABEL; blank raises ValueError by design.64-pair review and approvals incomplete. Contains conditional final publication: do not Run All before review/gate corrections and approval. |

Original generation order is **01 -> 02 -> 03 -> 04**. Resume from existing evidence,
then improve the review/gate workflow associated with 04; do not rerun completed 01-03.
Notebook source may have changed after saved outputs: read both, and prefer current
artifacts for progress. A mounted-Drive notice is informational, not an error.

The notebooks are thin orchestration around package functions, but 04 still embeds
scientific decision/publication logic. Future continuation should make that logic
testable without a full Colab run. If a new standalone continuation notebook is needed,
preserve earlier executed notebooks and make dependencies explicit; do not depend on
previous kernel state.

## 8. Source mapping

The initial broad probe searched normalized class/filename keys across all archive
variants. It established coverage but could not uniquely identify the training source.
The row-level implementation in [groups.py](../../../src/producevision360/groups.py)
restricts members to the exact 100x100 root and direct Training/Test/class/file depth.

For each original, restore source partition (pipeline Validation -> source Training;
Training -> Training; Test -> Test), normalize class spelling using case folding and
whitespace normalization, and match the filename within that source partition.
The actual matcher is case-insensitive, not fuzzy visual matching. The exploratory
collision key additionally strips the terminal _100 convention; it must not substitute
for authoritative partition-aware matching.

| Result | Current mapping summary |
| --- | ---: |
| Processed original rows | 184,838 |
| Unique sample IDs | 184,838 |
| Mapped rows | 184,838 |
| Unresolved rows | 0 |
| Source Training / Test | 138,642 / 46,196 |
| Class-source-partition coverage groups | 524 |
| Incomplete coverage groups | 0 |
| Normalized key collisions / records | 5 / 10 |

[Collision rows](../../../data/metadata/final_evaluation/03_groups/mapping_collisions.csv)
are Onion Red 3 filenames 180_100.jpg, 182_100.jpg, 195_100.jpg, 198_100.jpg and
199_100.jpg, each occurring in source Training and Test. Their hashes differ;
retaining the source partition resolves them without dropping records.
Different bytes do not prove different physical objects.

Mapping fingerprint hashes sorted sample_id, raw_path and mapping_status records.
It does not cover every descriptive column or rehash raw image bytes. Recheck set
equality, uniqueness and source identity as well as the fingerprint. Complete image
mapping establishes provenance, **not physical-object identity**.

## 9. Relationship investigation

[relations.py](../../../src/producevision360/relations.py) provides deterministic
unordered-pair IDs, filename-neighborhood retrieval, global exact-byte candidates,
decoded RGB pixel hashing, 64-bit dHash/Hamming scores, optional embedding neighbors,
annotation persistence and threshold diagnostics. Image scoring decodes participating
images efficiently; scoring retrieved pairs is not a global near-duplicate search.

Primary retrieval uses same class and rotation marker, frame distance at most four.
Exact-byte matches can enter outside this window. Rotation markers are capture-axis
clues, not object IDs. Frozen MobileNetV2 embedding retrieval exists but was disabled;
no embedding-derived relationship result is claimed.

Current [relations.json](../../../data/metadata/final_evaluation/02_relations/relations.json):

| Measure | Result |
| --- | ---: |
| Candidate pairs / participating originals | 733,165 / 184,838 |
| Cross-partition / within-partition candidates | 320,659 / 412,506 |
| Filename-only / exact+filename / exact-only | 733,162 / 2 / 1 |
| Exact-byte / decoded-pixel-equal pairs | 3 / 3 |
| Cross-class pairs | 0 |
| Zero-dHash pairs | 125,691 |
| dHash min / 25th / median / 75th / 90th / 95th / 99th / max | 0 / 1 / 2 / 4 / 6 / 7 / 11 / 32 |
| Frame distances 0/1/2/3/4/93 | 6 / 184,212 / 183,597 / 182,980 / 182,369 / 1 |
| Candidate degree min / median / max | 1 / 8 / 11 |

Zero dHash is clearly not synonymous with pixel identity. Three exact pairs are
confirmed duplicates; the rest are candidates unless explicitly reviewed/accepted.
The metadata audit reports zero duplicate pair IDs/endpoints, missing endpoints,
self-pairs, endpoint metadata inconsistencies or score/flag inconsistencies.

Coverage is incomplete despite every image participating. Filename probes found
2,140,408 same-rotation pairs at distances 5-16 and 1,258,785 cross-rotation pairs
at distances 0-4. These are **unscored pools**, not confirmed related pairs.
There are 613 class/rotation buckets, 19 gaps larger than 1, four larger than 4,
largest gap 76. Full-primary-edge connected components yield617 groups, whereas the
current whole-bucket sequence rule yields613: a retrieval gap is not proof of a
new independent object.

Historical dHash sensitivity probes yielded116,898 components at 0, 55,470 at 1,
24,343 at 2 and 4,614 at 4. None is an approved threshold. Threshold diagnostics estimate
precision/recall only on labeled retrieved pairs; they cannot estimate missed
relationships outside retrieval. Choose thresholds from representative evidence and
error costs, never from desired fold counts or model performance.

Lineage evidence ([summary](../../../data/metadata/final_evaluation/02_relations/lineage.json),
[row audit](../../../data/metadata/final_evaluation/02_relations/lineage.parquet)) resolves
95,281 unique children with zero missing parents, conflicting children or label
mismatches. This is a separate parent-child relationship, not evidence about original
capture independence.

## 10. Provisional grouping rule

Current rule: **capture-axis-sequence-v1**, approval pending.

1. Use original sample IDs with normalized class labels.
2. Normalize candidate_rotation_prefix by trimming/case folding; missing/empty markers
   become __unmarked__.
3. Build sequence_key = normalized class + "/" + marker. Ignore released and pipeline
   partitions. Keep all frames in a bucket together, including filename gaps.
4. Union buckets connected by supplied accepted must-link pairs. Reject missing endpoints
   and cross-class edges; choose a lexically canonical component key.
5. Derive group_id as "sequence-" plus the first 20 hexadecimal SHA-256 characters of
   "producevision360-sequence-v1", rule name and component key separated by NUL bytes.
6. Sort assignments by sample_id; fingerprint sorted sample/group pairs. Validate
   complete coverage, unique IDs, class purity, sizes and supplied constraints.

The notebook currently supplies exact-byte pairs plus accepted **focused pilot** pairs.
It does not automatically incorporate every future accepted annotation in the older
524-row review. Consolidation of all genuine accepted evidence is remaining work.
Four constraints currently mean three exact pairs plus one accepted focused pair.

[sequence_groups.parquet](../../../data/metadata/final_evaluation/03_groups/sequence_groups.parquet)
is a diagnostic artifact, not groups.parquet. It records sequence/component keys,
method, size and confidence documented_proxy_not_physical_object.
No dHash/cosine/classifier-score threshold defines the current groups.

Dataset capture documentation motivates holding a capture sequence together.
It does not establish independence between different axes: multiple rotation markers
may depict the same produce item. Even a perfect within-axis review cannot establish
unseen-object generalization. Scientific approval must state the permitted claim,
unresolved cross-axis relationships and error risks.

## 11. Latest grouping results

The [group report](../../../data/metadata/final_evaluation/03_groups/group_report.json)
and [decision](../../../data/metadata/final_evaluation/03_groups/grouping_decision.json)
agree on the following provisional diagnostics:

| Measure | Value |
| --- | ---: |
| Original images / classes | 184,838 / 262 |
| Groups | 613 |
| Missing / extra samples | 0 / 0 |
| Mixed-label / singleton groups | 0 / 0 |
| Smallest / median / largest group | 50 / 314 / 656 |
| Evaluated relationship constraints / violations | 4 / 0 |

| Groups per class | Classes |
| --- | ---: |
| 1 | 25 |
| 2 | 131 |
| 3 | 98 |
| 4 | 8 |

The25 one-group classes are: Almonds 1; Banana 3; Banana 4; Bean pod 1; Blackberry 2;
Cabbage red 1; Cabbage white 1; Caju seed 1; Carrot 1; Celery 1; Cherry Wax 2;
Cucumber 1; Cucumber 11; Eggplant long 1; Nut 1; Nut 2; Nut 3; Nut 4; Nut 5;
Peanut shell 1x 1; Pear 3; Pepper Red 2; Raspberry 5; Zucchini 1; Zucchini Green 1.

No class has five groups. Full262-class five-fold CV with all classes in every
assessment fold is impossible; even two-fold full-class evaluation fails for 25 classes.
By support alone, 237 classes have at least 2 groups, 106 at least 3 and 8 at least 4.
These are arithmetic cohort possibilities, not approved cohorts or guarantees of
stratification/physical independence. Outer assessment, a separate test set and inner
tuning each consume support: two groups/class do not support arbitrary nested CV.
Do not split sequences or choose a hash threshold to manufacture more groups.

## 12. Scientific blockers

| Layer | Current status | What it does not establish |
| --- | --- | --- |
| Construction integrity | Complete coverage and class purity; four supplied constraints pass | Correctness/completeness of all relationship hypotheses |
| Scientific validity | Review1/64; no approved near-duplicate threshold; cross-axis independence unknown; approval pending | Independent objects or comprehensive leakage prevention |
| Cohort feasibility | 25 classes below minimum2 groups; no class reaches 5 | A valid full-class fold scheme, nested tuning or locked test policy |
| Publication readiness | groups_ready=false; splits_ready=false; final_groups_published=false; final_splits_published=false | A training-ready protocol |

Latest blockers are relationship_validation_complete, scientific_approval_recorded,
and all_classes_meet_minimum_group_support. Environment compatibility and feature
alignment are additional training blockers, even though not all are gate JSON fields.

Implementation caveats that future work must address:

- The gate trusts the rule's relationship_validation_complete boolean and approval
  string; it does not derive scientific validity from comprehensive reviewed evidence.
- Mapping validity in the gate uses counts, uniqueness and mapped status, not full
  identity equality/fingerprints. Stronger upstream checks must not be bypassed.
- Assignment validation checks supplied constraints only; null/invalid schema cases,
  conflicting evidence and completeness of the constraint set need explicit testing.
- Notebook 04 equates completed review with all labels being same_sequence. This
  cannot establish independence between groups.
- The splitter enforces group separation and class coverage, but its input is not
  canonically sorted before splitting. Row-permutation reproducibility needs testing.
- The publication cell uses atomic replacement, not immutable/no-overwrite final
  versioning. A protocol text saying to freeze a test fold does not actually implement
  a locked test lifecycle or nested tuning.
- The old global config remains V2; running a model notebook now risks reuse of old
  features/splits/output namespaces.

These are documented limitations, not fixes made during this task.

## 13. Relationship review continuation

| Review | Location | Actual local progress |
| --- | --- | --- |
| Original stratified calibration | [review.csv](../../../data/metadata/final_evaluation/02_relations/review.csv) | 524 rows across 64 classes; 0 annotated, 524 unreviewed |
| Focused sequence pilot | [focused_review.csv](../../../data/metadata/final_evaluation/02_relations/focused_review.csv) | 64 rows; 1 same_sequence, 63 blank; 0 uncertain/negative |

Original sampling uses a bounded target based on represented classes and broad
method/partition strata. The saved sample is not representative of all 262 classes;
later sampler coverage corrections do not retroactively annotate or replace it.
Focused sampling deterministically chooses hard nonexact same-rotation pairs within
the primary window, at most one per sampled class, prioritizing cross-partition,
high dHash and distance; seed 42 and previous pair IDs support resumption.

General annotation categories are same_object, same_sequence, duplicate,
different_object and uncertain. The focused notebook's save cell permits
same_sequence, different_object or uncertain. Its current LABEL default is blank,
not a positive answer. The earlier request to avoid positive defaults should be
preserved as a design requirement, not misreported as an existing positive default.

Use raw mapped images in a contact sheet, inspect the pair and context, record
a deliberate category and reviewer notes, then save immediately. save_review validates
the table; resume_review/focused_sequence_review restore annotations by pair_id.
Preserve the existing genuine annotation, reviewer notes and stable IDs; do not turn
blank values into positives, fabricate labels, or overwrite prior work on regeneration.
A blank LABEL error means no human decision was supplied, not a broken model.

Required future correction, **not implemented here**:

1. Separate annotation completeness from relationship-rule validity and approval.
2. Keep the default unset; display uncertainty honestly and allow meaningful negatives.
3. Add cross-group/cross-rotation pairs, boundaries, long gaps, challenging similarities,
   diverse classes and an explicit retrieval-coverage assessment.
4. Interpret a negative as evidence against a proposed within-group merge or as useful
   between-group evidence; investigate its context rather than treating every negative
   as a failed human answer. Uncertainty remains unresolved, not positive or negative.
5. Consolidate original and focused review evidence; detect contradictions and record
   dispositions. Expand the sample when evidence is ambiguous.
6. Calibrate any proposed threshold with both related and unrelated examples and
   independent validation where feasible. Report uncertainty and retrieval-limited
   recall; never optimize it on model test performance.
7. Require a documented scientific decision about the grouping unit, not merely an
   all-positive pilot or an approval token.

Completion of the remaining 63 focused rows is necessary for the existing pilot, but
is not sufficient to finish the scientific investigation. Avoid requiring all 524 older
rows mechanically if a revised, justified review plan selects a different sufficient
design; preserve the original sample regardless.

## 14. Future evaluation alternatives

No option is selected by this handover. Earlier recommendations favored additional
independent data or an explicitly reduced cohort; they were recommendations, not approvals.

| Option | Advantages | Disadvantages, validity and required evidence | Cost, scope and approval |
| --- | --- | --- | --- |
| A: full262-class grouped evaluation | Retains original target and comparable label coverage | Infeasible now with complete class coverage; additional genuinely independent units or defensible revised identity evidence required; never manufacture groups | Larger data/evidence effort and six-model runs; supervisor approves grouping and feasible protocol |
| B: sufficiently supported classes | Allows a transparent, potentially feasible group-aware assessment | Reduced task; two-group classes severely restrict inner tuning; axes still may be same object; publish exclusions and support at every layer | Smaller training cost; approve cohort, claim, fold count and tuning policy explicitly |
| C:262-class model, restricted grouped assessment | Unsupported classes may remain training-only; keeps full output vocabulary | Metrics cover supported classes only and cannot establish independent performance on training-only classes; report all output labels and resulting errors | Full-model cost with restricted assessment; approve coverage policy and prevent hidden changes to metric denominator |
| D: collect independent data | Can address physical-object identity and retail generalization directly | Requires identifiable objects/sessions, representative conditions and sufficient per-class counts; new images alone do not guarantee independence | Highest collection/annotation cost and possible scope extension; approve acquisition, provenance and held-out collection design |
| E: justified capture-sequence/blocked assessment | Useful estimate of a limited sequence-level transfer task using current data | Not unseen-object evaluation; splitting known dependent sequences arbitrarily is invalid; temporal/axis boundaries need evidence | Potentially modest compute, substantial validation; supervisor must approve narrower claim and support limitations |

For any option, define outer assessment, training-only selection, final test handling,
class exclusions and uncertainty before training. If nested grouped selection is not
feasible, consider a predeclared fixed configuration or externally justified bounded
selection policy, with explicit approval; do not fall back silently to random-frame
inner folds.

## 15. Six-model development

Implementations already exist in [classical.py](../../../src/producevision360/classical.py),
[cnn.py](../../../src/producevision360/cnn.py), [features.py](../../../src/producevision360/features.py)
and the [archived V2 notebooks](../archive_v2_frame_level/). Their existence does not
make them V3-ready: historical loaders, budgets and output paths require adaptation.

| Model and role | Existing input/preprocessing and reusable functions | Planned V3 work and efficient execution |
| --- | --- | --- |
| Logistic Regression: interpretable linear baseline | HOG/HSV feature options; fold-local StandardScaler -> PCA -> classifier; resumable search and prediction scoring | Align originals to approved folds, refit pipeline, verify installed solver/API behavior; bounded regularization/PCA search and pipeline caching; save coefficients, class map and per-sample predictions |
| Linear SVM: margin-based shape/color baseline | Same feature infrastructure and pipeline; decision scores/ablation utilities | Group-safe selection, score/class alignment, optional calibration only within training; bounded C/features search, cached transforms; validate loading and image predictor |
| Random Forest: nonlinear classical baseline | Shared feature pipeline and configured forest; memory/row-per-tree helpers | Validate whether PCA/scaling policy remains justified without held-out tuning; bound trees/depth/jobs, control memory, fit only training rows; record row caps and full prediction artifacts |
| MobileNetV2: efficient pretrained-image baseline | Frozen ImageNet backbone, application preprocessing, pooled embeddings and trainable head | Verify cache identity; train/select heads within approved groups, training-only augmentation; batch/cache embeddings once; image-inference export parity |
| ResNet50: higher-capacity pretrained comparator | Same shared CNN orchestration with ResNet-specific preprocessing/backbone | Do not reuse MobileNet normalization/cache; group-local head fitting and early stopping; bounded head trials, batched extraction; validate exported model |
| EfficientNet-B0: efficient architecture comparator | Keras EfficientNet-specific input preprocessing and frozen backbone/head machinery | Respect application rescaling behavior; avoid double normalization; validate environment/export; cache identity, bounded head trials, equal assessment budget |

Current CNN implementations are frozen-backbone transfer learning, not evidence of
end-to-end V3 fine-tuning. Any fine-tuning would require an approved training-only
protocol and would invalidate assumptions permitting global embedding reuse.

Shared future strategy:

- One canonical sample identity and class mapping, one approved cohort and partition
  manifest across models; preserve prediction/sample alignment.
- Reuse deterministic HOG/HSV and verified fixed-backbone embeddings. Existing
  cache_embeddings reuse checks length, not full provenance: strengthen before trusting.
- Start with dummy baselines and a representative classical/CNN smoke test. These are
  planned, not completed V3 results.
- Use shared accuracy, macro-F1, per-class support/errors, top-k metrics where applicable,
  confusion summaries and clearly defined latency/model-size measurements via
  [evaluation.py](../../../src/producevision360/evaluation.py).
- Record configuration, environment, feature/split/group fingerprints, seed, runtime,
  selection trace, models and per-sample scores. Checkpoint keys must include the new
  data/protocol identity rather than accidentally reusing V2 trials.
- Keep learned preprocessing, early stopping, tuning and calibration inside training
  data; use bounded search only when inner group support is sufficient.
- Verify inference reproduces evaluation preprocessing and output class ordering.

Official six-model training starts only after scientific grouping and evaluation approval,
published validated groups/splits, environment checks and feature alignment. Existing
V2 model weights and scores cannot fill missing V3 results.

## 16. Frame-level versus grouped comparison

Maintain three separate evidence categories:

| Experiment | Purpose | Interpretation |
| --- | --- | --- |
| Historical V2 | Preserve previously executed configurations/results | Context only; not necessarily controlled against the eventual V3 cohort |
| Controlled frame-level reference | Reproduce a frame-level protocol under the approved comparison design | Same samples/cohort/features/model budgets as grouped experiment |
| Corrected grouped V3 | Evaluate the approved unit of separation | Claims limited by actual grouping evidence and cohort |

If a reduced cohort is approved, the controlled frame reference must use that same
cohort, class mapping and metric denominators. Fix feature definitions, model settings
or equivalent tuning budgets, seeds, compute budgets and metric implementations.
Use comparable training/assessment sizes where possible and disclose unavoidable
differences in group sizes and class balance.

Compare per-class and aggregate metrics with suitable uncertainty and dependent-sample
limitations. Differences can arise from training size, cohort, distribution shifts,
selection, stochastic training and dependence; do not attribute the entire delta to
leakage. Preserve historical V2 outputs unchanged, and do not use grouped test results
to redesign groups or choose the reference.

## 17. Engineering and architecture

The canonical package is [src/producevision360](../../../src/producevision360/).
Keep notebooks as readable orchestration, not independent copies of training logic.

| Responsibility | Existing implementation |
| --- | --- |
| Configuration, paths, seeds, model registry | config.py |
| Archive access, manifests, feature alignment helpers | data.py |
| Original-image identity and integrity | census.py |
| Candidate retrieval, scores, annotations, calibration | relations.py |
| Mapping, proxies, support, gate and fold construction | groups.py |
| Deterministic classical features | features.py |
| Classical fitting/search and CNN embeddings/heads | classical.py, cnn.py |
| Metrics, comparison, inference | evaluation.py, comparison.py, demo.py |

Established reusable practices include central configuration, fixed seed 42, stage
summaries/environment logs, checkpointed searches, runtime caching, explicit artifact
paths, dependency declarations and synthetic unit tests. Preserve human-readable
functions, short meaningful names, library implementations and minimal duplication;
there is no need for a new orchestration framework.

Proposed improvements are explicit immutable V3 run namespaces, stronger cache identity,
testable scientific decision logic, conflict-aware annotations, safer final publication,
complete split/selection isolation and inference parity checks. They are not implemented
by this document. Keep scientific approvals separate from passing software assertions.

Crucially, config.WORKFLOW_ID is still final_evaluation_v2, N_FOLDS is 5, and legacy
CV_STRATEGY is per_class_sequence_blocked. These are not approved V3 defaults.
Models/features/logging/comparison paths inherit that namespace and archived notebook
registry. Future changes must preserve V2 and explicitly select V3 artifacts.

## 18. Repository and artifact catalogue

Current relevant structure (paths are repository-relative):

    notebooks/
      01_data_preparation/                  acquisition, EDA, integrated source
      02_baseline_preprocessing/            six staged notebooks
      03_evaluation/
        archive_v2_frame_level/            historical model workflows
        groups/                            this README and notebooks 01-04
    src/producevision360/                   canonical package
    tests/                                 metadata/package/notebook tests
    data/metadata/final_evaluation/
      01_census/                           existing
      02_relations/                        existing
      03_groups/                           existing, provisional evidence
      V3_REPORT.md and V3_PHASE*_REPORT.md  historical decisions
      artifact_migration*.json             existing migration evidence
    data/features/final_evaluation_v2/     historical feature metadata
    results/
      outputs/ and eda_visualizations/      preprocessing evidence
      evaluation/final_evaluation_v2/      historical model summaries
      logs/final_evaluation_v2/            historical checkpoints/logs

04_splits is **not present** in the inspected final_evaluation metadata directory.
Final 03_groups/groups.parquet is also absent. Their configured names are future
publication targets, not missing completed work.

Planned phase labels are 05_baselines, 06_models, 07_tuning, 08_comparison, 09_final.
The previously proposed results/final_evaluation/{phase}/ tree is **not the current
package convention**, which uses results/evaluation/{WORKFLOW_ID},
results/logs/{WORKFLOW_ID} and results/experiments/{WORKFLOW_ID}. Resolve and approve
a V3 namespace/phase mapping before implementation; neither layout was created here.

Artifact catalogue: all linked files below exist locally at inspection. Reuse means
verify identity/schema on resume, not silently accept stale or mismatched artifacts.
Binary archives/models/features may live only in Drive; local metadata is not their
substitute.

| Artifact/path | Purpose and producer | State, dependencies and reuse |
| --- | --- | --- |
| [01_census/manifest.parquet](../../../data/metadata/final_evaluation/01_census/manifest.parquet) | Canonical original rows; census.py/notebook 01 | Completed; depends on processed ZIP; reuse |
| [01_census/census.json](../../../data/metadata/final_evaluation/01_census/census.json), [fingerprint.json](../../../data/metadata/final_evaluation/01_census/fingerprint.json), [duplicates.csv](../../../data/metadata/final_evaluation/01_census/duplicates.csv) | Counts, identity and exact-duplicate evidence; census | Completed bundle; verify against manifest; no planned regeneration |
| [02_relations/pairs.parquet](../../../data/metadata/final_evaluation/02_relations/pairs.parquet), [relations.json](../../../data/metadata/final_evaluation/02_relations/relations.json) | Candidate scores and investigation; notebook 01/relations analysis | Completed primary retrieval; reuse, extend only under revised evidence plan |
| [02_relations/lineage.parquet](../../../data/metadata/final_evaluation/02_relations/lineage.parquet), [lineage.json](../../../data/metadata/final_evaluation/02_relations/lineage.json) | Child-parent audit; notebook 01 | Completed against embedded augmentation manifest; reuse for fold inheritance |
| [02_relations/review.csv](../../../data/metadata/final_evaluation/02_relations/review.csv), [calibration.json](../../../data/metadata/final_evaluation/02_relations/calibration.json) | Original review and design; relations.py |524 blank labels; preserve, revise sampling plan explicitly |
| [02_relations/focused_review.csv](../../../data/metadata/final_evaluation/02_relations/focused_review.csv) | Resumable pilot; notebook 04 |1 genuine annotation; preserve by pair ID, continue only deliberate review |
| [03_groups/source_inventory.json](../../../data/metadata/final_evaluation/03_groups/source_inventory.json), [source_mapping_probe.json](../../../data/metadata/final_evaluation/03_groups/source_mapping_probe.json) | Raw snapshot/README and broad-key coverage; notebook 02 | Completed, migrated; reusable without re-inventory |
| [03_groups/source_mapping_plan.parquet](../../../data/metadata/final_evaluation/03_groups/source_mapping_plan.parquet) | Earlier mapping investigation plan | Historical precursor, not authoritative final row mapping |
| [03_groups/source_mapping.parquet](../../../data/metadata/final_evaluation/03_groups/source_mapping.parquet), [mapping_summary.json](../../../data/metadata/final_evaluation/03_groups/mapping_summary.json) | Authoritative row mapping; notebook 03/groups.py |184,838 mapped; reuse with hash/set checks |
| [03_groups/mapping_collisions.csv](../../../data/metadata/final_evaluation/03_groups/mapping_collisions.csv) | Ten collision records; notebook 03 | Completed; preserve source partition distinctions |
| [03_groups/variant_evidence.json](../../../data/metadata/final_evaluation/03_groups/variant_evidence.json) | Inventory README/metadata previews; notebook 03, corrected in 3C | Corrected inventory_archive_sha256 from raw_archive_sha256; reuse, do not overwrite with old null lookup |
| [03_groups/sequence_groups.parquet](../../../data/metadata/final_evaluation/03_groups/sequence_groups.parquet) | Provisional assignments; notebook 04 |613 groups, not final; reuse for diagnosis, version changes with evidence |
| [03_groups/group_rule.json](../../../data/metadata/final_evaluation/03_groups/group_rule.json), [group_report.json](../../../data/metadata/final_evaluation/03_groups/group_report.json), [grouping_decision.json](../../../data/metadata/final_evaluation/03_groups/grouping_decision.json) | Proposed rule, diagnostics and gate; notebook 04 | Current blockers; do not approve or train from these provisional files |
| [03_groups/grouping_decision_colab.json](../../../data/metadata/final_evaluation/03_groups/grouping_decision_colab.json) | Earlier Phase 3B return | Historical blocked snapshot; not latest pilot progress |
| [artifact_migration.json](../../../data/metadata/final_evaluation/artifact_migration.json), [artifact_migration_colab.json](../../../data/metadata/final_evaluation/artifact_migration_colab.json) | Local/Drive migration checksums | Completed; preserve, no new migration needed |
| [Phase reports](../../../data/metadata/final_evaluation/) | Audit, Phase 2, 3A, 3B, 3C decisions | Historical context; current JSON/CSV takes precedence for status |
| [Historical dataset metadata](../../../data/features/final_evaluation_v2/dataset_info.json) and [V2 results](../../../results/evaluation/final_evaluation_v2/) | Feature provenance and previous six-model evidence | Preserve; no V3 model result or approval |
| data/raw/fruits.zip; data/processed/ProduceVision360_group_pipeline_images.zip; data/processed/IT25102112_hog_feature_engineering.zip | Drive archives used by acquisition/preprocessing | External large inputs; availability/content not reverified here; reuse after identity checks |
| Future 03_groups/groups.parquet and 04_splits/{splits.parquet,protocol.json,fold_report.json} | Approved publication targets | Absent; require corrected gate, rule/scope approvals and validations; do not create placeholders |

## 19. Environment and reproducibility

[pyproject.toml](../../../pyproject.toml) declares Python >=3.10,<3.13. Core constraints:

| Packages | Declared ranges |
| --- | --- |
| numpy; pandas; pyarrow | >=1.26,<3; >=2.2,<3; >=17,<26 |
| scikit-learn; scikit-image; TensorFlow | >=1.5,<2; >=0.24,<1; >=2.17,<2.20 |
| Pillow; OpenCV; joblib | >=10.4,<12; >=4.10,<5; >=1.4,<2 |
| matplotlib; seaborn; tqdm; nbformat | >=3.9,<4; >=0.13,<1; >=4.66,<5; >=5.10,<6 |
| pytest; Ruff; optional Jupyter | >=8.3,<9; >=0.8,<1; >=1.1,<2 |

Phase 3C reported local Python 3.13.2/pandas 3.0.5 outside that contract.
Notebook 01 contains a saved Python 3.13.18 output and pip editable-install
CalledProcessError (exit1). The saved exception alone does not reveal the full installer
cause. Historical final_conclusion records Python 3.13.18, TensorFlow 2.21.0 and
OpenCV 5.0.0, also beyond declared limits. Do not claim these discrepancies are corrected.

Notebook 04's current setup intentionally removed blocking Python/package checks.
Removing a check does not establish compatibility, and Colab does not automatically
honor this project's dependency contract. Before official experiments, record the
actual runtime and validate supported APIs; resolve environment changes explicitly
without silently installing/upgrading during evidence inspection.

Minimal **future read-only setup**, not an instruction to execute publication cells:

    from google.colab import drive
    drive.mount("/content/drive")
    from pathlib import Path
    import sys
    PROJECT = Path("/content/drive/MyDrive/ProduceVision360")
    sys.path.insert(0, str(PROJECT / "src"))
    from producevision360 import groups, relations

This makes local source importable, not its missing dependencies installed. Sync
package files as well as the notebook. A fresh kernel must load saved artifacts;
prior notebook variables are not prerequisites for 03/04. Large archives/cache data use
/content/ProduceVision360_runtime for fast temporary work; Drive is persistent storage.

Identity ledger (algorithm SHA-256; semantic fingerprints are not file-byte hashes):

| Identity | Value |
| --- | --- |
| Raw fruits.zip | da6071256e10b824faae5ac626a6a7d9ec6bebf4a8207532888c2c97e71bbb26 |
| Processed image ZIP | 17d422ab81d9364d4dbcf16767323ba4ed2ddda187fcc37cc60e7550ae5bc396 |
| Historical HOG ZIP | acd24e44e19071692f770f660983acac7c75d03651dc920b6f6fc4f69b8d5589 |
| Census dataset fingerprint | ae7de682a4d95198c983e341fc3ebadb149b69a1ad9a908df6de79d6c65e9453 |
| Source mapping fingerprint | ef1b21dfc6d077cb3ee04ce97b422c9eca70afd2a80b37d2322c5b32178e57f3 |
| Provisional group fingerprint | 653aa32f30965f5a6382fd939324dd4c032c974c0eb2cc807820ecf43509fe01 |

Seed42 is used in split/review/model conventions. Record library versions, hardware,
data ordering and deterministic settings as well: a seed alone does not guarantee
identical GPU training or row-permuted splitting. Migration manifests retain file-byte
checksums. Recompute small semantic fingerprints from saved rows on resume; rehash
large archives when their identity/transfer integrity is uncertain, without rerunning
census or extraction merely because the session is new.

## 20. Tests and validation

| Test source | Existing coverage |
| --- | --- |
| [test_census.py](../../../tests/test_census.py), [test_census_summary.py](../../../tests/test_census_summary.py) | Filename candidates, stable path-sensitive IDs, read-only inventory, duplicate conflicts, deterministic outputs, missing members and summary counts |
| [test_relations.py](../../../tests/test_relations.py) | Deterministic unique candidates, invalid names, decoded hashes/scores, embedding alignment, lineage failures, annotation/resume/thresholds, focused pilot, cache identity, class-round-robin sampling and component audits |
| [test_groups.py](../../../tests/test_groups.py) | Authoritative-root filtering, Validation restoration, case-insensitive mapping, unresolved/ambiguous rows, collisions, transitive groups, cross-label rejection, coverage/support, child inheritance, split overlap, fingerprints, sequence determinism, constraints, publication gate and insufficient fold support |
| [test_package.py](../../../tests/test_package.py), [test_notebook_paths.py](../../../tests/test_notebook_paths.py) | Package/versioned paths, obsolete artifact/path checks, registered notebooks and metadata naming |

Phase 3C reports **28 focused tests passed, 42 repository tests passed, Ruff passed**.
Those are historical reported executions, not test runs performed for this handover.
The report also discloses the out-of-contract local environment. Real-data JSON audits
provide additional snapshot checks, but neither test class proves physical independence.

Before training, add/verify tests for negative/uncertain review dispositions, cross-axis
contradictions, completeness versus validity, approved-evidence provenance, exact mapping
identity, null/duplicate schema failures, all accepted constraints, row-permutation split
stability, final overwrite protection, parent-child isolation, feature/cache fingerprints,
class ordering, outer/inner selection isolation, inference/export parity and environment
API compatibility. Verify metrics independently from saved predictions.

This documentation task performs only read-only inspection and lightweight documentation
validation; no model tests, experiments or metadata generation are implied.

## 21. Research references

These consolidate references already used in the phase reports, not a new literature
review or independent validation of the current proxy. IEEE-style numbering is local
to this handover.

[1] H. Muresan and M. Oltean, "Fruit recognition from images using deep learning,"
Acta Universitatis Sapientiae, Informatica, 2018.
[DOI:10.2478/ausi-2018-0002](https://doi.org/10.2478/ausi-2018-0002).
Supports the rotation/video capture dependence motivating group investigation.

[2] Fruits-360, official [100x100 repository](https://github.com/fruits-360/fruits-360-100x100)
and [original-size README](https://github.com/fruits-360/fruits-360-original-size/blob/main/README.md).
Supports filename/capture and variant-specific split interpretation. Snapshot inventory
previews establish the version used here; current upstream content is not a substitute.
Original-size object metadata must not be assumed to identify100x100 objects.

[3] D. R. Roberts et al., "Cross-validation strategies for data with temporal, spatial,
hierarchical, or phylogenetic structure," Ecography, 2017.
[DOI:10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881).
Supports matching validation blocks to dependence and the intended generalization claim.

[4] B. Barz and J. Denzler, "Do We Train on Test Data? Purging CIFAR of Near-Duplicates,"
Journal of Imaging, 2020.
[DOI:10.3390/jimaging6060041](https://doi.org/10.3390/jimaging6060041).
Supports investigating near-duplicate contamination, not adopting an uncalibrated dHash
threshold for Fruits-360.

[5] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based
science," Patterns, 2023.
[DOI:10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804).
Supports explicit leakage threat models, reproducibility and qualified scientific claims.

[6] S. Varma and R. Simon, "Bias in error estimation when using cross-validation for model
selection," BMC Bioinformatics, 2006.
[DOI:10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91).
Supports separating selection from assessment; nested selection remains conditional on
actual group support, not a mandatory infeasible recipe.

[7] scikit-learn, [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
and [grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data).
Supports group-disjoint splitting while attempting stratification; does not create valid
groups or guarantee exact class balance.

[8] scikit-learn, [data-leakage pitfalls](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
Supports training-only fitting and pipelines for learned preprocessing. Preserve exact
environment/configuration and artifact evidence alongside these methodological references.

## 22. Remaining roadmap

Every phase below is future work. A phase is not accepted merely because its notebook
runs without an exception.

| Phase/objective | Dependencies and concrete tasks/files | Expected outputs and validation/acceptance | Approval |
| --- | --- | --- | --- |
| 1. Restore evidence | This README, phase reports, config/pyproject, current metadata; restore Drive access; compare local/Drive state and semantic fingerprints | Inventory of available evidence/environment, exact sample identity and hashes; reuse completed census/inventory/mapping/migration | Resolve mismatches before proceeding; no scientific scope change implied |
| 2. Correct and complete relationship validation | Existing pairs/reviews/raw mapping; modify relations.py, groups.py decision logic and 04 workflow or a new standalone continuation notebook; retain annotation; expand cross-group/rotation retrieval and review | Revised review protocol, genuine annotations, coverage/contradiction/uncertainty report; completeness separate from validity; tests pass | Approve review plan; humans supply annotations; no automatic approval |
| 3. Finalize grouping | Phase 2 evidence; strongest defensible unit, versioned rule/constraints, deterministic assignments, support recalculation | Approved rule and groups.parquet only when justified; complete identities, no mixed labels, all accepted constraints, fingerprint and limitations | Explicit scientific approval of grouping and claimed independence |
| 4. Approve evaluation protocol | Approved grouping/support; compare optionsA-E; choose cohort, fold count, final test and tuning policy; groups.py splitter | Shared splits/protocol/fold report; no group/duplicate/lineage overlap; class coverage and inner support; locked assessment policy | Supervisor approves scope/exclusions, unit, folds and selection budget |
| 5. Validate shared ML framework | Approved partitions; adapt config/data/features/evaluation; verify feature alignment and APIs, isolate learned transforms, strengthen cache IDs | Dummy and representative model smoke tests, provenance manifests, metric/inference checks; no V2 overwrite | Engineering readiness review; no full runs before checks pass |
| 6. Develop six models | Phase 5; classical.py/cnn.py and concise new V3 orchestration; common partitions/features/labels | Reproducible fits, predictions, scores, logs, models; complete six-model coverage and equivalent evaluation conditions | Approved compute budget and protocol |
| 7. Justified optimization | Inner group support and predeclared search; bounded trials, checkpoint identity, training-only selection | Selection trace and chosen configurations, no assessment reuse; use fixed configurations if approved when tuning infeasible | Approve tuning scope/budget and any deviation |
| 8. Controlled comparison | Stable model methods and approved same-cohort frame reference; comparison.py | Historical V2, controlled frame and grouped results distinguished; differences/uncertainty/confounders reported | Approve comparison controls before inspecting final outcomes |
| 9. Final evaluation | Locked choices/test policy; evaluation/demo/loaders | Independent metric recomputation, error/coverage analysis, inference/model-load parity, reproducibility and generalization limits | Final assessment release under approved protocol |
| 10. Complete V3 documentation | Accepted results/evidence from prior phases | Consolidated methodology/results, supervisor traceability and research support; all acceptance checks met | Completion and broader project documentation updates require approval |

Do not treat the numbered roadmap as permission to resume development during this
documentation task. No planned directory, placeholder split or model artifact is needed now.

## How to Resume V3 Development

1. Read this README, current 03_groups/group_rule.json, group_report.json and
   grouping_decision.json, both review CSVs, then Phase 3A/3B/3C reports for history.
   Inspect current relations.py, groups.py, notebook 04 and environment/config paths.
2. Check git status and preserve user changes. Restore the Drive project, package
   and raw image archive needed for visual review. Compare local and Drive review
   progress before any synchronization; never overwrite newer human labels.
3. Reuse01_census, primary pairs/lineage, inventory/probe, row mapping/collisions,
   corrected variant evidence and migration manifests. Notebooks01-03 have saved
   completed stage evidence; 04's returned files establish provisional progress
   despite no saved notebook outputs.
4. Revalidate sample-ID uniqueness and exact set coverage, schemas, small semantic
   fingerprints, constraint endpoints and local/Drive provenance. Check actual
   environment against required APIs. Rehash external archives if identity is uncertain;
   do not rerun completed inventory/census/mapping without a specific failed check.
5. **First development task: correct the relationship-review and scientific-validation
   methodology.** Inspect focused_sequence_review, validate_annotations,
   grouping_publication_gate and notebook 04's review/approval/publication cells.
   Separate completeness from validity, preserve blank annotation defaults, consolidate
   accepted evidence and design cross-group/cross-rotation checks with tests.
6. Preserve the one genuine focused annotation. Complete the remaining 63 focused
   reviews under a justified continuation plan and investigate required additional
   evidence; original review remains0/524. Negative and uncertain outcomes are useful,
   not values to relabel until a gate passes.
7. Produce a reviewed-evidence/coverage report, explicit rule decision and revised
   support diagnostics. Physical-object independence and near-duplicate criteria remain
   unresolved; no automatic approval token or desired fold count may settle them.
8. Obtain evaluation-scope approval for optionsA-E, feasible fold counts and tuning/test
   policy. Only then publish final groups and shared validated splits.
9. Do not rerun expensive completed preprocessing, regenerate all HOG, overwrite V2,
   fabricate groups, annotate automatically, publish provisional groups as final,
   or begin official models prematurely.
10. Six-model development can start after approvals, final publication, environment and
    feature-alignment checks, followed first by dummy/representative smoke tests.

Copy-ready continuation prompt:

> Resume ProduceVision360 V3 from notebooks/03_evaluation/groups/README.md.
> First verify current local/Drive artifacts and preserve genuine annotations and user
> changes. Reuse completed census, candidate pairs, lineage, source inventory, mapping
> and migration; do not regenerate them without a demonstrated integrity failure.
> The next task is to improve relationship review and scientific validation in
> relations.py, groups.py and a standalone continuation workflow, preserving previous
> notebooks and outputs. Separate review completeness from scientific validity; keep
> labels unset by default; consolidate accepted evidence and plan cross-group,
> cross-rotation, negative and uncertain evidence with tests. Current focused review
> is 1/64, provisional groups 613, one-group classes 25, and publication is blocked.
> Do not fabricate annotations, approve the rule, choose a reduced cohort, publish
> final groups/splits or train models without the required evidence and explicit
> scientific/scope decisions. Present the revised review plan and unresolved decisions
> before consequential publication.

## 24. Current checklist

- [x] Audit and supervisor requirements preserved.
- [x] Existing preprocessing investigated; reusable components identified.
- [x] Original-only census executed and snapshot fingerprint recorded.
- [x] Exact duplicate rows and candidate relationship artifacts available.
- [x] Augmentation parent-child audit completed.
- [x] Raw source archive/subset and embedded version identified.
- [x] Complete row-level source mapping and collision investigation.
- [x] Phase-based metadata migration completed.
- [x] Provisional deterministic capture-axis groups and support diagnostics.
- [x] Focused review prepared; one genuine annotation preserved.
- [x] Publication gate implemented and current blockers recorded.
- [x] Historical test results and methodological references preserved.
- [ ] Complete scientifically sufficient review (focused 1/64; original 0/524).
- [ ] Correct completeness-versus-validity gate and investigate cross-axis dependence.
- [ ] Approve near-duplicate criteria if used.
- [ ] Scientific grouping-rule approval and final group publication.
- [ ] Evaluation cohort, generalization claim, folds and tuning/test policy approved.
- [ ] Final shared group-aware splits published and validated.
- [ ] Compatible training environment and feature/cache alignment verified.
- [ ] V3 namespace, dummy baselines and representative smoke tests.
- [ ] Six-model V3 development and justified optimization.
- [ ] Controlled frame-level versus grouped comparison.
- [ ] Final metric/inference/reproducibility/generalization validation.
- [ ] V3 completion.

Documentation boundary: only this README is changed. The project remains paused.
