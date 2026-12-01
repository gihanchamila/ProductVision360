# Grouped-v3 Evaluation

## Historical grouped-v3 path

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

Run model notebooks 08–13 independently after their prerequisites pass. When all six
model-specific READY markers exist, run `14_grouped_v3_model_comparison.ipynb`. The
comparison notebook verifies the selected immutable runs and ranks their common grouped
Validation results; it does not retrain models or open the official Test set.

Keep each model notebook beside its support module in a descriptive model folder, for
example `Logistic_Regression/`, `Linear_SVM/`, `Random_Forest/`, and
`EfficientNetB0/`. A notebook must resolve its helper
through that folder and verify the helper SHA-256 before importing it.

## Model result contract

Every model run must use a descriptive directory prefix followed by a short integrity
suffix. Use the pattern
`<model>__<search-method>__<input>__grouped-5fold__v<revision>__build-<digest>`.
The digest prevents collisions; it must not be the only meaningful part of a folder
name. Keep the established `<member-id>_<model>` parent directory for ownership and
comparison-notebook compatibility.

Each completed model run publishes two levels of reporting:

- `model_summary.json`: concise common fields used for people and cross-model comparison.
- `verification_report.json`, the model READY marker, and detailed artifacts: integrity,
  leakage gates, provenance, checkpoints, predictions, and reproducibility evidence.

The final notebook cell must render the important summary tables and key plots inline.
Large detailed tables and the full plot collection may remain in the result directory.
