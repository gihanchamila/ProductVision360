# Reproducing Project Outputs

## Supported workspace

The notebooks target Google Colab with Google Drive mounted at `/content/drive`.
Clone the repository at `/content/drive/MyDrive/ProduceVision360`, then install:

```bash
pip install -r /content/drive/MyDrive/ProduceVision360/requirements.txt
pip install -e /content/drive/MyDrive/ProduceVision360
```

Large datasets, processed ZIP files, feature matrices, embeddings, predictions,
and model binaries are intentionally excluded from a normal Git clone. Restore
them from controlled artifact storage or regenerate them with the preparation
notebooks.

## Preparation order

1. `notebooks/00_project_setup/01_environment_setup.ipynb`
2. `notebooks/01_data_preparation/01_dataset_acquisition.ipynb`
3. `notebooks/01_data_preparation/02_dataset_audit_and_eda.ipynb`
4. `notebooks/02_baseline_preprocessing/01_dataset_cleaning_audit.ipynb`
5. `notebooks/02_baseline_preprocessing/02_label_encoding_and_split.ipynb`
6. `notebooks/02_baseline_preprocessing/03_image_resizing_and_standardization.ipynb`
7. `notebooks/02_baseline_preprocessing/04_training_data_augmentation.ipynb`
8. `notebooks/02_baseline_preprocessing/05_image_preprocessing.ipynb`
9. `notebooks/02_baseline_preprocessing/06_hog_feature_engineering.ipynb`

`03_data_preparation_pipeline.ipynb` is an all-in-one alternative to steps 4-9;
do not mix its intermediate artifacts with the staged pipeline in one run.

The notebooks under `03_evaluation/archive_v2_frame_level/` are historical
evidence. Avoid rerunning their file-writing cells in an active workspace.

## Output contract

| Output | Location |
| --- | --- |
| Downloaded source data | `data/raw/` |
| Processed stage ZIP files | `data/processed/` |
| Dataset and split metadata | `data/metadata/` |
| Feature matrices and embeddings | `data/features/<workflow_id>/` |
| Serialized models | `models/<workflow_id>/<IT-number_model>/` |
| EDA figures | `results/eda_visualizations/<stage_key>/` |
| Compact stage outputs | `results/outputs/<stage_key>/` |
| Execution logs | `results/logs/<workflow_id or stage_key>/` |
| Experiment registry | `results/experiments/<workflow_id>/` |
| Model evaluation | `results/evaluation/<workflow_id>/<IT-number_model>/` |

Artifact-producing code must create parent directories, avoid overwriting another
workflow, and record its workflow ID, owner, seed, environment, and checksums.
