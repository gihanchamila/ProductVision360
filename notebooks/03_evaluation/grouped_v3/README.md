# Grouped-v3 Evaluation

Active leakage-aware audit, readiness, and grouped model-evaluation workflow. The
accepted manifest prevents proxy-related images from crossing Training/Validation or
cross-validation boundaries.

Completed partition work:

1. `01_partition_similarity_audit.ipynb`
2. `02_leakage_gate.ipynb`
3. `03_source_sequence_identity_audit.ipynb`
4. `04_sequence_grouping_feasibility_audit.ipynb`

Current execution gate:

5. `05_grouped_training_readiness_gate.ipynb`
6. `06_grouped_training_index.ipynb`
7. `07_grouped_classical_feature_preparation.ipynb`

Run Notebook 05 after syncing the repository and confirming that the Drive-backed image
archive is available. Do not begin grouped feature generation or model training unless
it creates `results/evaluation/final_evaluation_v3_grouped/training_readiness/
TRAINING_READY.json` and its final cell reports `READY`.

After Notebook 05 passes, run Notebook 06 to materialize the canonical grouped Training
and Validation Parquet indexes. Notebook 06 excludes every augmentation whose source
parent moved to Validation and creates a separate `TRAINING_INDEX_READY.json` gate.

After Notebook 06 reports `READY`, run Notebook 07. It verifies the canonical index
digests, constructs balanced and group-diverse classical-model budgets, reuses the
established HOG features, computes HSV colour features, and writes resumable float16
shards. It must create `CLASSICAL_FEATURES_READY.json` before any classical model
notebook is developed or executed. Official Test images remain locked throughout.
