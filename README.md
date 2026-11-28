# ProductVision360

Leakage-aware produce recognition for smart-retail and assisted-checkout systems.
ProductVision360 compares classical computer-vision models with transfer-learning
backbones across 262 produce classes while enforcing group-safe data partitions,
reproducible experiments, and a locked-Test evaluation policy.

> **Current status:** the grouped-v3 partition, leakage audit, training-readiness gate,
> and canonical Training/Validation indexes are complete. Classical feature preparation
> is the current stage; grouped-v3 model training has not started. Artifacts under
> `final_evaluation_v2` are archived frame-level evidence and must not be reported as
> grouped-v3 or final-Test performance.

## Contents

- [Project goals](#project-goals)
- [System architecture](#system-architecture)
- [Data and model pipeline](#data-and-model-pipeline)
- [Algorithms](#algorithms)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [Running the project](#running-the-project)
- [Evaluation protocol](#evaluation-protocol)
- [Artifacts and reproducibility](#artifacts-and-reproducibility)
- [Development workflow](#development-workflow)
- [Future work](#future-work)

## Project goals

The project is designed to:

- recognize fruit and vegetable varieties from RGB images;
- compare interpretable classical baselines with pretrained CNN representations;
- prevent near-duplicate frames of the same physical item from leaking across splits;
- use the same grouped folds and evaluation policy for every model family;
- support repeatable execution in Google Colab with persistent Google Drive storage;
- keep reusable logic in a tested Python package instead of notebook-only code; and
- preserve experiment ownership and provenance through workflow IDs and contributor IT
  numbers.

## Project status and dataset protocol

The active workflow is `final_evaluation_v3_grouped`. Related images are linked only
when they belong to the same class, their MobileNetV2 embedding cosine similarity is at
least `0.98`, and their dHash Hamming distance is at most `2`. Connected components are
kept intact across Training, Validation, and cross-validation folds.

| Measure | Approved grouped-v3 value |
| --- | ---: |
| Manifest rows | 184,838 |
| Classes | 262 |
| SourceTraining rows | 138,642 |
| Training rows | 110,075 |
| Validation rows | 28,567 |
| Locked Test rows | 46,196 |
| Proxy groups | 93,023 |
| Cross-validation folds | 5 |
| Training/Validation group overlap | 0 |

The authoritative configuration is
[`configs/grouped_evaluation_v3.json`](configs/grouped_evaluation_v3.json), and the
approved decision is recorded in
[`decisions/0002-grouped-proxy-rule.md`](decisions/0002-grouped-proxy-rule.md).

## System architecture

Notebooks provide human-readable orchestration and analysis. Reusable validation,
feature extraction, training, evaluation, and artifact handling live in the installable
`producevision360` package.

```mermaid
flowchart LR
    A[Source dataset] --> B[Acquisition and audit]
    B --> C[Cleaning and label encoding]
    C --> D[Grouped manifest and fold assignment]
    D --> E{Representation}
    E -->|Classical| F[HOG and HSV features]
    E -->|Deep learning| G[ImageNet CNN embeddings]
    F --> H[LR / Linear SVM / Random Forest]
    G --> I[MobileNetV2 / ResNet50 / EfficientNet-B0 heads]
    H --> J[Grouped cross-validation]
    I --> J
    J --> K[Validation comparison]
    K --> L[Freeze selected model]
    L --> M[One-time locked-Test evaluation]
    N[Configs and decisions] -. control .-> D
    N -. control .-> J
    O[src/producevision360] -. reusable logic .-> E
    P[Notebooks] -. orchestration .-> B
    P -. orchestration .-> J
    J --> Q[Models and results namespaces]
```

### Package responsibilities

| Module | Responsibility |
| --- | --- |
| `config.py` | Workflow IDs, paths, seeds, model registry, and search spaces |
| `data.py` | Dataset metadata, manifests, split loading, and integrity checks |
| `features.py` | HOG, HSV, and reusable feature preparation |
| `classical.py` | Classical pipelines, tuning, prediction, and serialization |
| `cnn.py` | Pretrained backbones, embedding extraction, and classifier heads |
| `evaluation.py` | Metrics, per-class analysis, latency, and evaluation artifacts |
| `comparison.py` | Cross-model comparison and selection policy |
| `grouped_protocol.py` | Grouped manifest construction and validation |
| `grouped_leakage_gate.py` | Candidate grouping audits and leakage gates |
| `demo.py` | Inference and demonstration utilities |

Files directly under `src/` are temporary compatibility shims for archived notebooks.
New implementation logic belongs in `src/producevision360/`.

## Data and model pipeline

### 1. Acquisition and audit

The source dataset is downloaded to `data/raw/`. The preparation workflow checks file
integrity, class distribution, image properties, corrupted files, and duplicate or
near-duplicate risks. Raw images and archives remain outside Git.

### 2. Baseline preprocessing

The maintained preprocessing sequence is:

1. dataset cleaning and audit;
2. label encoding and split metadata generation;
3. image resizing and standardization;
4. Training-only data augmentation;
5. image preprocessing; and
6. HOG feature engineering.

For grouped-v3, every augmented image must inherit the `final_split`, `fold_id`, and
group identity of its source parent. Augmentation must never move related content across
partitions.

### 3. Group construction

MobileNetV2 embeddings and dHash fingerprints identify candidate relationships within
each class. The accepted dual-threshold rule forms connected components, which become
indivisible proxy groups. The grouped manifest assigns complete groups to Training,
Validation, and five grouped folds.

### 4. Representation generation

- **Classical branch:** grayscale HOG describes shape and edge structure; HSV histograms
  add colour information. Features are standardized and reduced with PCA inside each
  training pipeline to avoid fitting transformations on held-out data.
- **CNN branch:** ImageNet-pretrained backbones are initially frozen and used to extract
  embeddings. A lightweight softmax head is trained for the 262 classes. Limited
  fine-tuning is permitted only under the registered selection rule.

### 5. Training and selection

All algorithms use the same Training rows and group-safe folds. Hyperparameters are
selected from cross-validation only. Registered candidates are compared once on
Validation using macro-F1 as the primary metric, with latency and model size as
tie-breakers. Test stays locked until the complete configuration is frozen.

## Algorithms

| Algorithm | Input and implementation | Why it is included | Recommended use |
| --- | --- | --- | --- |
| Logistic Regression | StandardScaler → PCA → linear classifier on HOG/HSV | Fast, interpretable baseline with class probabilities | Smoke tests, baseline comparison, constrained inference |
| Linear SVM | StandardScaler → PCA → one-vs-rest LinearSVC on HOG/HSV | Strong high-dimensional linear boundaries | Accuracy-focused classical baseline when probabilities are unnecessary |
| Random Forest | StandardScaler → PCA → memory-constrained forest on HOG/HSV | Nonlinear feature interactions and a tree-based comparison | Nonlinear experiments using the registered Colab RAM limits |
| MobileNetV2 | Frozen ImageNet backbone plus trainable head | Compact embeddings and comparatively low inference cost | Mobile or checkout-edge candidates and partition-audit embeddings |
| ResNet50 | Frozen residual ImageNet backbone plus trainable head | Higher-capacity transfer-learning benchmark | Server-side comparison where compute is less constrained |
| EfficientNet-B0 | Frozen compound-scaled ImageNet backbone plus trainable head | Strong accuracy/efficiency trade-off | Resource-aware deployment comparison |

The model registry, owners, baseline parameters, and search spaces are defined in
`src/producevision360/config.py`. Each CNN family has independent tuning runs; do not
blindly reuse another backbone's optimum.

| Owner | Model |
| --- | --- |
| IT25100025 | Logistic Regression |
| IT25102112 | Linear SVM |
| IT25101896 | Random Forest |
| IT25101958 | MobileNetV2 |
| IT25102050 | ResNet50 |
| IT25100874 | EfficientNet-B0 |

## Repository structure

```text
ProductVision360/
├── .github/                    CI quality and notebook checks
├── configs/                    Reviewed workflow configuration
├── data/
│   ├── raw/                    External source data; ignored by Git
│   ├── processed/              Generated datasets; ignored by Git
│   ├── features/               Workflow-scoped features and metadata
│   └── metadata/               Manifests, folds, labels, and lineage
├── decisions/                  Scientific and architecture decision records
├── docs/                       Structure and reproducibility documentation
├── models/                     Workflow-scoped serialized models
├── notebooks/
│   ├── 00_project_setup/       Environment and Git workflow tools
│   ├── 01_data_preparation/    Acquisition, audit, and EDA
│   ├── 02_baseline_preprocessing/
│   └── 03_evaluation/
│       ├── archive_v2_frame_level/  Historical evidence only
│       └── grouped_v3/              Active leakage-aware workflow
├── results/                    Metrics, audits, logs, and selected figures
├── src/producevision360/       Installable project package
├── tests/                      Package, path, and protocol tests
├── pyproject.toml              Packaging and tool configuration
└── requirements*.txt           Runtime and development dependencies
```

See [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md) for ownership and artifact
policies.

## Setup

### Requirements

- Python 3.10-3.12;
- Git;
- enough local or Drive storage for external datasets and generated artifacts; and
- a GPU runtime for practical CNN embedding extraction and training.

Python 3.13 is excluded until the selected TensorFlow release supports it reliably.

### Local development

```bash
git clone https://github.com/gihanchamila/ProductVision360.git
cd ProductVision360

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev,notebooks]"
python -m pytest
```

### Google Colab and Google Drive

1. Clone the repository into a folder under `/content/drive/MyDrive/`.
2. Open `notebooks/00_project_setup/01_environment_setup.ipynb` in Colab.
3. Install the project in editable mode from the detected repository path.
4. Use `02_github_repository_sync.ipynb` for guarded status, fetch, fast-forward pull,
   selective staging, commit, push, and stash operations.

Example after mounting Drive:

```python
from pathlib import Path

REPO_PATH = Path("/content/drive/MyDrive/ProductVision360")
```

```bash
pip install -r /content/drive/MyDrive/ProductVision360/requirements.txt
pip install -e /content/drive/MyDrive/ProductVision360
```

If the Drive folder has a different name or is nested, use the Git workflow notebook's
automatic discovery instead of hard-coding the example path. After installation:

```python
from producevision360 import config, data, features
```

## Running the project

### Notebook execution order

1. `notebooks/00_project_setup/01_environment_setup.ipynb`
2. `notebooks/01_data_preparation/01_dataset_acquisition.ipynb`
3. `notebooks/01_data_preparation/02_dataset_audit_and_eda.ipynb`
4. `notebooks/02_baseline_preprocessing/01_dataset_cleaning_audit.ipynb`
5. `notebooks/02_baseline_preprocessing/02_label_encoding_and_split.ipynb`
6. `notebooks/02_baseline_preprocessing/03_image_resizing_and_standardization.ipynb`
7. `notebooks/02_baseline_preprocessing/04_training_data_augmentation.ipynb`
8. `notebooks/02_baseline_preprocessing/05_image_preprocessing.ipynb`
9. `notebooks/02_baseline_preprocessing/06_hog_feature_engineering.ipynb`
10. grouped-v3 manifest, fold, and augmentation-lineage validation;
11. grouped-v3 feature generation, training, comparison, and final evaluation notebooks
    as they are added.

`03_data_preparation_pipeline.ipynb` is an all-in-one alternative to preprocessing steps
4-9. Do not mix its intermediate outputs with the staged pipeline in the same run.

Do not rerun `%%writefile` cells from `archive_v2_frame_level` in the active workspace;
those notebooks are historical evidence.

### Grouped protocol commands

```bash
pv360-grouped-protocol --help
pv360-leakage-gate --help
```

Do not change accepted thresholds without a new decision record and audit evidence.

### Before grouped-v3 training

The shared loader must first:

- read `data/metadata/final_evaluation_v3_grouped_manifest.csv`;
- select rows using `final_split`;
- expose committed `fold_id` assignments for Training rows;
- reject duplicate paths, invalid folds, or group overlap;
- join augmented images to source parents; and
- reject inconsistent split, fold, or group lineage.

Then smoke-train one Logistic Regression fold and one MobileNetV2 head fold before
launching all registered experiments.

## Evaluation protocol

The primary metric is **macro-F1**, giving each class equal importance. Supporting
outputs include accuracy, weighted-F1, top-3 accuracy, per-class metrics, confusion
analysis, model size, and batch-1/batch-64 latency.

1. Tune with grouped Training folds.
2. Register the best configuration for each model family.
3. Compare registered candidates on grouped Validation.
4. Use latency and model size only as registered tie-breakers.
5. Freeze preprocessing, features, model parameters, and random seed.
6. Unlock Test exactly once.
7. Report Test results without further tuning.

Required gates include unique paths, complete class coverage, valid fold IDs, zero
split/fold group overlap, a verified manifest digest, and consistent augmentation
lineage. Test images must not be decoded, embedded, or inspected during selection.

## Artifacts and reproducibility

| Artifact | Location |
| --- | --- |
| Downloaded source data | `data/raw/` |
| Processed datasets and archives | `data/processed/` |
| Split and lineage metadata | `data/metadata/` |
| Features and embeddings | `data/features/<workflow_id>/` |
| Serialized models | `models/<workflow_id>/<IT-number_model>/` |
| EDA figures | `results/eda_visualizations/<stage_key>/` |
| Compact stage outputs | `results/outputs/<stage_key>/` |
| Logs and checkpoints | `results/logs/<workflow_or_stage>/` |
| Experiment records | `results/experiments/<workflow_id>/` |
| Model evaluations | `results/evaluation/<workflow_id>/` |

Commit source, configuration, tests, decisions, compact summaries, reports, and selected
figures. Keep raw/processed images, archives, feature matrices, embeddings, predictions,
checkpoints, and large models in Drive or an artifact store. Commit checksums and
metadata for external artifacts.

Never overwrite archived-v2 evidence with grouped-v3 output. Every generated path must
contain its workflow namespace. See
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the complete output contract.

## Development workflow

Run these checks before committing or starting a training job:

```bash
python -m compileall -q src
python -m pytest
ruff check src tests
```

The Colab Git manager at
`notebooks/00_project_setup/02_github_repository_sync.ipynb` provides progress reporting
and guarded operations. Use `status → pull → stage → status → commit → push`, with a
focused Conventional Commit message:

```text
feat(training): add grouped logistic regression runner
fix(data): enforce augmentation parent fold
docs: update grouped training instructions
```

Do not commit secrets, credentials, raw datasets, notebook checkpoints, or generated
environment files.

## Known limitations

- Grouped-v3 training and locked-Test evaluation are not yet complete.
- Proxy groups approximate source-item identity because authoritative object or video
  sequence identifiers are unavailable.
- The runtime is optimized for Colab/Drive rather than a managed training platform.
- Archived-v2 metrics use a superseded frame-level partition and are not valid final
  performance claims.
- Real checkout conditions—clutter, occlusion, lighting changes, packaging, and multiple
  items—need broader validation.

## Future work

### Immediate: reach grouped-v3 training

- Run Notebook 07 to generate and validate grouped HOG/HSV feature shards.
- Develop the first classical-model notebook only after
  `CLASSICAL_FEATURES_READY.json` exists.
- Generate CNN embeddings from grouped Training only after the classical branch is
  executable.
- Smoke-test classical and CNN branches, then train all six registered families.
- Compare on grouped Validation, freeze the winner, and run the one-time Test evaluation.

### Engineering and MLOps

- Move large artifacts to versioned object storage with checksum verification.
- Add experiment tracking with MLflow or an equivalent registry.
- Add dataset and model versioning with DVC or a comparable system.
- Convert long notebook jobs into resumable command-line training pipelines.
- Add CI smoke tests using a small synthetic or sampled dataset.
- Build containers for repeatable CPU and GPU execution.
- Add data-drift, prediction-drift, latency, and model-health monitoring.

### Modeling and product research

- Evaluate partial and full CNN fine-tuning after frozen-head baselines.
- Explore lightweight backbones and knowledge distillation for edge deployment.
- Add calibrated confidence, abstention, and top-k suggestions for uncertain predictions.
- Investigate ensembles only after individual grouped evaluations are complete.
- Collect real checkout images with clutter, occlusion, varied lighting, and multiple
  produce items.
- Extend classification toward detection, counting, and multi-item checkout scenes.
- Benchmark quantized TensorFlow Lite or ONNX models on target hardware.
- Add human-in-the-loop correction and active learning for difficult or new classes.

## Documentation

- [Project structure and ownership](docs/PROJECT_STRUCTURE.md)
- [Reproducibility and output contracts](docs/REPRODUCIBILITY.md)
- [Grouped proxy-rule decision](decisions/0002-grouped-proxy-rule.md)
- [Notebook workflow](notebooks/README.md)
- [Source package responsibilities](src/producevision360/README.md)
