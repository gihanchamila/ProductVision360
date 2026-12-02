# V3 Phase 2 - Relationship Investigation Preparation

## A. Executive summary

Phase 2 now has a read-only, resumable workflow for investigating relationships among
the historically reported 184,838 original Fruits-360 images. It generates candidate
pairs from exact hashes and bounded filename neighborhoods, adds decoded-pixel and dHash
evidence, supports optional frozen MobileNetV2 retrieval, audits augmentation lineage,
creates a diverse manual-review sample, and evaluates thresholds without assigning
groups.

All 22 repository tests pass. The Colab notebook is prepared but unexecuted because the
large archives are only in Google Drive. No real-data count, threshold, proxy group,
fold, partition, or model result is claimed.

## B. Research and methodology

Fruits-360 was built from frames of short videos of produce rotating on a motor, so
nearby frames are correlated. The official original-size documentation says r denotes
rotation, r2 another axis, and images of an object can be divided among partitions.
These markers are acquisition clues, not standalone object IDs.

Evidence priority is authoritative object/session identifiers, verified mappings,
acquisition metadata, exact bytes, exact decoded RGB pixels, filename neighborhoods,
perceptual similarity, fixed embeddings, then manual review. The minimal visual stack is
decoded-pixel SHA-256, 64-bit dHash, and optional ImageNet MobileNetV2 embeddings with
the correct preprocessing and a frozen backbone. Neither dHash <= 2 nor cosine >= 0.98
is presumed valid.

Roberts et al. recommend blocked validation when dependence exists. Barz and Denzler
show that near-duplicate train/test contamination can bias image-classification
estimates. Future evaluation should keep accepted groups disjoint; StratifiedGroupKFold
is appropriate only after class-by-group support establishes a feasible fold count.

References:

- [Muresan and Oltean, 2018](https://doi.org/10.2478/ausi-2018-0002)
- [Roberts et al., 2017](https://doi.org/10.1111/ecog.02881)
- [Barz and Denzler, 2020](https://doi.org/10.3390/jimaging6060041)
- [Official Fruits-360 documentation](https://github.com/fruits-360/fruits-360-original-size)
- [scikit-learn grouped CV](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)
- [scikit-learn precision-recall guidance](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html)

The team snapshot has no recorded upstream commit. Current upstream object metadata must
not be projected onto it without verified mapping.

## C. Existing functionality reuse

The workflow reuses census.py for stable IDs, inventory, hashes, duplicates, and dataset
fingerprints; data.py for archive hashing, read-only ZIP access, manifests, paths, and
HOG alignment; cnn.py for frozen pretrained embeddings; features.py for documented fixed
HOG/HSV transforms; and config.py for established Drive locations. It does not rerun
historical resizing, standardization, HOG extraction, or model training.

## D. Implementation

- src/producevision360/relations.py: pair IDs, exact and filename candidates,
  decoded-pixel hashing, dHash, embedding retrieval, lineage audit, diverse review
  sampling, resumable annotations, contact sheets, threshold diagnostics, cache IDs.
- tests/test_relations.py: eight focused synthetic tests.
- notebooks/03_evaluation/groups/01_groups.ipynb: one unexecuted Colab orchestrator.
- This report: evidence boundaries, execution guidance, and next decision.

## E. Candidate relationship workflow

1. Verify archive SHA-256.
2. Run census on embedded original-manifest rows; exclude augmentation children.
3. Find exact-byte pairs globally, including cross-class pairs.
4. Retrieve bounded same-class filename neighborhoods while retaining marker, index, and
   partition evidence. None of these fields proves identity.
5. Decode each image at most once for exact RGB and dHash scores.
6. Optionally retrieve five within-class cosine neighbors from frozen MobileNetV2
   embeddings and merge embedding-only pairs into the same review pool. Targeted
   cross-axis and global probes must measure possible misses.
7. Review positives, hard negatives, cross-partition/class/axis cases, and ambiguity.
8. Preserve uncertain cases; do not create connected components in this phase.

Candidate-generation recall is distinct from pair-classification performance.

## F. Similarity and calibration strategy

The pilot budget is the larger of two pair slots per represented class and 12 per broad
candidate-method/partition stratum, capped at 1,000 for review effort. Round-robin
sampling covers class pairs, rotation relation, frame-distance bands, and dHash-rank
bands. This is a coverage pilot, not a universal power claim. Expand underrepresented
classes, cross-axis cases, score tails, and error regions.

Labels are same_object, same_sequence, duplicate, different_object, and uncertain.
Threshold tables report TP, FP, FN, TN, precision, F1, and explicitly named
recall_on_retrieved_pairs. Before grouping, reviewers must inspect score distributions,
candidate coverage, threshold sensitivity, false decisions, and transitive over-merging.

## G. Augmentation and feature reuse

The configured archive artifact is
_pipeline/ProduceVision360_group_pipeline/04_augmentation_manifest.csv; the earlier
stage notebook separately exported augmentation_manifest.csv. The audit supports its
source_relative_path, augmented_relative_path, and class_name columns and reports
missing parents, conflicting child mappings, and label mismatches. A child can inherit a
future accepted parent group but cannot establish its own.

HOG is reusable only if source identity, path/row/label alignment, 4,356 dimensions,
configuration, augmentation exclusion, and snapshot identity pass. Fixed HSV can be
recomputed. Global scalers, PCA, selectors, and other learned transforms must be fit
inside future grouped training folds. Historical augmentation is not automatically used.

## H. Google Colab execution

Notebook: notebooks/03_evaluation/groups/01_groups.ipynb

Input:
/content/drive/MyDrive/ProduceVision360/data/processed/ProduceVision360_group_pipeline_images.zip

Output namespace:
/content/drive/MyDrive/ProduceVision360/data/metadata/final_evaluation

Execute sections in order. Keep RUN_EMBEDDINGS and RUN_HOG_AUDIT false for the first
census/candidate pass, review discrepancies, then enable optional work. Expected outputs
are manifest.parquet, census.json, duplicates.csv, fingerprint.json, pairs.parquet,
review.csv, lineage.parquet, and lineage.json. Review resumes by stable pair_id.

## I. Tests and validation

Executed locally:

    python -m py_compile src/producevision360/relations.py tests/test_relations.py
    PYTHONPATH=src pytest -q tests/test_relations.py --basetemp=.pytest_tmp_phase2
    PYTHONPATH=src pytest -q --basetemp=.pytest_tmp_all_2

Results: source syntax passed; 8 new tests passed; all 22 repository tests passed; the
28-cell notebook is valid JSON with all code cells unexecuted. Real-data and Colab
TensorFlow validation were not executed.

The local interpreter is Python 3.13, outside the declared 3.10-3.12 range. Tests still
passed after installing the declared scikit-learn dependency. Drive execution must use a
supported Colab runtime and verify versions.

## J. Computational efficiency

There is no exhaustive all-pairs image comparison. Exact hashes are linear in image
count; filename retrieval uses sorted bounded neighborhoods; scoring caches each decoded
image once. All historical dHashes require about 1.4 MiB before container overhead.

The optional 184,838 by 1,280 float16 embedding matrix is 473,185,280 bytes, about
451 MiB before compression and metadata. Batched extraction uses 64 images and
nearest-neighbor search stays within classes, avoiding a 184,838-square matrix and new
ANN dependencies. Verified HOG is mapped, not regenerated.

## K. Remaining scientific decisions

Approval still needs the real archive inventory and duplicate rows; an upstream
snapshot/object mapping; candidate coverage across series, axes, and classes; reviewed
score distributions and ambiguity; threshold sensitivity; component over-merging
analysis; clean lineage and feature alignment; and class-by-group support. Supervisor
requirements 1 and 2 now have an evidence mechanism, not approved groups. Requirements
3-6 remain downstream.

## L. Next task

Run groups/01_groups.ipynb against the verified Drive archive, review the pilot and targeted
coverage probes, and approve or reject a versioned relationship rule. Only then assign
proxy IDs, measure class-by-group support, choose a fold count, and create group-disjoint
partitions.
