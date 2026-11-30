# Colab run instructions

Use a fresh Google Colab Free runtime. No package installation or configuration change is required.

1. Upload/sync this repository to `/content/drive/MyDrive/ProduceVision360` with the Phase 1B run, full development manifest, and image archive present.
2. Open `notebooks/03_evaluation/grouped_v3/01C_grouping_scientific_review_preparation.ipynb`.
3. Run all cells in order. Change only the new output run ID if that directory already exists.
4. Require the source compile and targeted test cell to pass. The production regression must execute with scikit-learn, not skip.
5. Require `REGISTERED_INPUT_VERIFICATION.json` to say `VERIFIED` before package generation.
6. Require `REVIEW_PACKAGE_COMPLETE.json` to say `REVIEW_PACKAGE_READY_HUMAN_REVIEW_PENDING`.
7. Download or copy the entire immutable Phase 1D output directory back to the audit custodian.

Stop on any assertion, digest mismatch, missing file, existing output directory, official-Test path, skipped production regression, or incomplete completion marker. Do not rerun into the same output directory; choose a new run ID.
