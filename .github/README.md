# ProductVision360

Leakage-aware image classification for produce recognition in smart-retail and
assisted-checkout systems.

ProductVision360 studies how reliably classical computer-vision models and
ImageNet-pretrained convolutional neural networks can distinguish **262 fruit and
vegetable classes** from the team-assigned **Fruits-360 100×100 classification
snapshot**. The project began with a conventional frame-level experiment and then moved
to a stricter grouped protocol after identifying the risk that visually similar frames
of the same physical item could occur in different partitions.

> **Status snapshot — 30 November 2026:** the original frame-level v2 experiment is
> complete and retained as historical evidence. In the active grouped-v3 workflow, the
> leakage audit, grouped partition, five-fold protocol, training-readiness gate,
> Training/Validation indexes, and HOG/HSV feature store are complete. Grouped-v3 model
> training, comparison, candidate freezing, and locked-Test evaluation are not complete.
> Active grouped files also contain unresolved merge-conflict markers that must be fixed
> before training starts.

## Contents

- [Project introduction](#project-introduction)
- [Problem](#problem)
- [Proposed solution](#proposed-solution)
- [Aim and objectives](#aim-and-objectives)
- [Scope](#scope)
- [Research questions](#research-questions)
- [Dataset and experimental protocols](#dataset-and-experimental-protocols)
- [Methodology](#methodology)
- [Models](#models)
- [Work completed so far](#work-completed-so-far)
- [Frame-level v2 results](#frame-level-v2-results)
- [Current grouped-v3 results](#current-grouped-v3-results)
- [Final model-selection status](#final-model-selection-status)
- [Problems and limitations](#problems-and-limitations)
- [Ethics and responsible use](#ethics-and-responsible-use)
- [Repository structure](#repository-structure)
- [Setup and execution](#setup-and-execution)
- [Evaluation and reproducibility](#evaluation-and-reproducibility)
- [Next steps](#next-steps)

## Project introduction

Visual produce recognition can reduce manual product lookup at checkout, assist staff,
and provide top-k suggestions when barcodes are unavailable. It is also a difficult
classification problem: many varieties have similar shape and colour, appearance changes
with ripeness and lighting, and a laboratory dataset does not fully represent a busy
checkout environment.

This repository therefore treats model accuracy and experimental validity as separate
requirements. It compares six model families, preserves the original experiment for
reproducibility, and develops a second evaluation protocol designed to reduce leakage
between related frames.

## Problem

Fruits and vegetables are often sold without individual barcodes. At supermarket
self-checkout counters, customers may have to search manually through a long list of
produce items. Cashiers and new employees can also find it difficult to distinguish
visually similar items or varieties. This slows checkout and increases the risk of
selecting the wrong product code, which can cause pricing, stock, and customer-service
errors.

The technical challenge is not only to obtain a high classification score. A useful
system must return understandable alternatives when classes look alike, respond quickly,
and be evaluated without allowing related images to leak between training and evaluation
partitions.

## Proposed solution

ProduceVision360 is a prototype image-classification application for smart-retail
decision support. A user uploads—or, in a future checkout interface, captures—a
photograph containing one clearly visible produce item. The inference pipeline:

1. checks that the supplied value is a supported image input and attempts to decode it;
2. corrects EXIF orientation and converts the image to RGB;
3. resizes and white-letterboxes it to `224 × 224` pixels;
4. applies the feature extraction or model-specific preprocessing required by the
   selected model;
5. calculates class scores; and
6. returns the predicted class, its score, and the top three suggestions for user
   confirmation.

For probabilistic classifiers and CNN softmax outputs, the displayed scores are class
probabilities. For a model such as Linear SVM, the raw output is a decision margin and
must not be described as a calibrated probability. The current reusable inference core
is implemented in [`src/producevision360/demo.py`](src/producevision360/demo.py). A full
camera, kiosk, or point-of-sale user interface is future integration work.

## Aim and objectives

The main objective is to develop and evaluate an intelligent image-classification
application, ProduceVision360, that accurately identifies fruits and vegetables from
images to support faster and more reliable supermarket checkout operations.

### Specific objectives

1. **Build and compare six machine-learning models**, one per group member, using the
   team-assigned Fruits-360 100×100 classification snapshot: Logistic Regression,
   Linear SVM, Random Forest, MobileNetV2, ResNet50, and EfficientNet-B0.
2. **Tune each model systematically** and evaluate it using validation methods suited to
   a 262-class problem, including macro-F1, accuracy, weighted-F1, top-3 accuracy,
   per-class analysis, model size, and latency.
3. **Select the most appropriate algorithm and final hyperparameters** for the checkout
   problem using a selection rule fixed before the official Test set is accessed. The
   active protocol uses group-safe folds, a common Validation population, and a locked
   Test partition.
4. **Report limitations, ethical considerations, reproducibility evidence, and the use
   of AI-assisted tools transparently**, without presenting provisional frame-level
   results as leakage-safe or production-ready performance.

Supporting engineering objectives include reproducible preprocessing and augmentation,
group-based leakage controls, checksum-verified artifacts, and clear experiment
ownership.

## Scope

### Included

- Single-label classification of **one centred, clearly visible produce item** per image.
- The 262 classes represented in the assigned Fruits-360 100×100 snapshot.
- Uploaded image inputs; a future interface may connect the same inference pipeline to a
  camera.
- RGB conversion, orientation correction, resizing/letterboxing, preprocessing,
  classification, and top-three suggestions.
- Comparison of three classical models and three transfer-learning CNNs.
- Decision support in which the customer or staff member confirms the final item.

### Excluded from the current prototype

- Autonomous product selection, payment, or price decisions without human confirmation.
- Multiple-item recognition, object detection, segmentation, counting, and produce
  weighing.
- Reliable recognition of products outside the registered 262 classes.
- Guaranteed operation with severe occlusion, packaging, clutter, poor lighting, or
  non-centred items.
- A completed production camera/kiosk/POS interface or target-hardware deployment.
- Production approval based only on the controlled Fruits-360-style dataset.

## Research questions

- How do classical HOG/HSV models compare with pretrained CNN representations?
- Which model offers the best balance of macro-F1, latency, and storage?
- How much do results change when related frames are grouped instead of randomly split?
- Can a model selected on controlled images generalize to unseen objects and real
  checkout conditions?

The first two questions have provisional frame-level answers. Grouped-v3 is required
before making a defensible answer to the third. The fourth requires a new,
deployment-representative dataset and remains outside the available evidence.

## Dataset and experimental protocols

### Dataset used

This project did **not** use every component of the wider Fruits-360 project. The data
preparation pipeline extracted only the `fruits-360_100x100` classification subtree from
the team-provided archive. It used the Training and Test folders in that snapshot rather
than other Fruits-360 resolutions, detection datasets, generated variants, or unrelated
repository content.

The extracted snapshot contained 262 matching Training/Test classes and 184,838 original
images: 138,642 source-Training images and 46,196 source-Test images. The pipeline later
created Validation from source Training and, for model compatibility, converted images
to RGB and resized or letterboxed them to `224 × 224`. Resizing a 100×100 source image
does not create new visual detail; it only produces the input dimensions expected by the
feature and CNN pipelines.

Using this subtree is valid for a controlled 262-class image-classification experiment,
provided the dataset is named precisely and conclusions remain within that scope. The
manifest counts and checksums are the authority for the snapshot actually evaluated,
because the exact upstream Fruits-360 release/commit date was not recorded.

The source material contains controlled RGB images of produce varieties, including many
adjacent or near-duplicate views. The project uses two clearly separated workflows.

| Workflow | Purpose | Status | Interpretation |
| --- | --- | --- | --- |
| `final_evaluation_v2` | Frame-level training, comparison, selection, and Test evaluation | Complete and archived | Historical/provisional evidence; potentially optimistic |
| `final_evaluation_v3_grouped` | Leakage-aware grouping, grouped CV, Validation comparison, and locked Test | Preparation complete; training pending | Active protocol for final research conclusions |

Frame-level v2 artifacts must never be described as grouped-v3 results. The archived
workflow is documented in
[`notebooks/03_evaluation/archive_v2_frame_level/`](notebooks/03_evaluation/archive_v2_frame_level/),
and the active workflow is in
[`notebooks/03_evaluation/grouped_v3/`](notebooks/03_evaluation/grouped_v3/).

### Approved grouped-v3 partition

Within each class, two images are linked only when both conditions hold:

- MobileNetV2 embedding cosine similarity is at least `0.98`; and
- dHash Hamming distance is at most `2`.

Connected components from these links form indivisible proxy groups. A complete proxy
group is assigned to only one of Training, Validation, or Test. Training groups are also
assigned to exactly one of five cross-validation folds.

| Measure | Approved value |
| --- | ---: |
| Manifest rows | 184,838 |
| Classes | 262 |
| Source-Training rows | 138,642 |
| Training originals | 110,075 |
| Validation originals | 28,567 |
| Locked-Test rows | 46,196 |
| Proxy groups | 93,023 |
| Grouped CV folds | 5 |
| Training/Validation group overlap | 0 |
| Training/Validation path overlap | 0 |
| Test rows in training indexes | 0 |

The thresholds and rationale are recorded in
[`decisions/0002-grouped-proxy-rule.md`](decisions/0002-grouped-proxy-rule.md). The
authoritative settings are in
[`configs/grouped_evaluation_v3.json`](configs/grouped_evaluation_v3.json) and
[`configs/grouped_training_v3.json`](configs/grouped_training_v3.json).

## Methodology

### End-to-end process

```mermaid
flowchart TD
    A[Acquire source images] --> B[Integrity audit and EDA]
    B --> C[Cleaning and label encoding]
    C --> D[Resize and standardize]
    D --> E[Training-only augmentation]
    E --> F[Source identity and similarity audit]
    F --> G[Build proxy groups]
    G --> H[Assign Training, Validation, locked Test]
    H --> I[Create five grouped Training folds]
    I --> J{Representation branch}
    J -->|Classical| K[HOG shape + HSV colour]
    J -->|CNN| L[ImageNet backbone + classifier head]
    K --> M[Grouped cross-validation and tuning]
    L --> M
    M --> N[Register one candidate per family]
    N --> O[Common grouped Validation comparison]
    O --> P[Freeze one final candidate]
    P --> Q[One-time locked-Test evaluation]
    Q --> R[Deployment-oriented validation]
```

The process through grouped feature preparation is complete. Grouped training,
comparison, candidate freezing, and Test evaluation are pending.

### Data preparation

The maintained preparation sequence performs:

1. dataset acquisition and archive verification;
2. dataset audit, class-distribution analysis, and exploratory visualisation;
3. corrupted-image and cleaning checks;
4. label encoding and split metadata generation;
5. image resizing and standardisation;
6. Training-only augmentation with parent lineage;
7. model-specific image preprocessing; and
8. HOG and HSV feature engineering.

An augmented child inherits its parent's `final_split`, `group_id`, and `fold_id`.
Augmentations linked to Validation or Test parents are excluded from training.

### Leakage-aware grouping

```mermaid
flowchart LR
    A[Images within one class] --> B[MobileNetV2 embeddings]
    A --> C[dHash fingerprints]
    B --> D{Cosine >= 0.98?}
    C --> E{Hamming <= 2?}
    D --> F[Dual-threshold edge]
    E --> F
    F --> G[Connected component]
    G --> H[Indivisible proxy group]
    H --> I{One partition only}
    I --> J[Training + one CV fold]
    I --> K[Validation]
    I --> L[Locked Test]
```

This is a proxy for physical-item or source-sequence identity; it is not proof of true
specimen independence because the dataset does not provide authoritative object or
video-sequence identifiers.

### Feature representations

- **Classical branch:** 4,356 HOG dimensions describe edge/shape structure, 512 HSV
  dimensions describe colour, and the combined vector has 4,868 dimensions. Scaling and
  PCA are fitted inside training pipelines to prevent held-out-data fitting.
- **CNN branch:** MobileNetV2, ResNet50, and EfficientNet-B0 use ImageNet-pretrained
  backbones with model-specific preprocessing and trainable 262-class heads. Frozen-head
  baselines precede any explicitly registered fine-tuning.

### Training and selection policy

```mermaid
flowchart LR
    A[Grouped Training] --> B[Five-fold grouped CV]
    B --> C[Hyperparameter selection inside each family]
    C --> D[One immutable candidate per family]
    D --> E[Six candidates on common Validation]
    E --> F[Rank by macro-F1]
    F --> G[Registered tie-breakers: latency, then size]
    G --> H[Freeze model and preprocessing]
    H --> I[Unlock Test once]
```

Macro-F1 is primary because it gives each class equal importance. Accuracy,
weighted-F1, top-3 accuracy, per-class metrics, latency, and size provide supporting
evidence. Test data must not influence tuning, family selection, or thresholds.

## Models

| Owner | Model | Representation | Role |
| --- | --- | --- | --- |
| IT25100025 | Logistic Regression | HOG + HSV, StandardScaler, PCA | Fast probabilistic linear baseline |
| IT25102112 | Linear SVM | HOG + HSV, StandardScaler, PCA | High-dimensional margin baseline |
| IT25101896 | Random Forest | HOG + HSV with constrained tree search | Nonlinear classical baseline |
| IT25101958 | MobileNetV2 | ImageNet transfer learning | Compact CNN/edge candidate |
| IT25102050 | ResNet50 | ImageNet transfer learning | Higher-capacity CNN benchmark |
| IT25100874 | EfficientNet-B0 | ImageNet transfer learning | Accuracy/efficiency CNN candidate |

Reusable code lives in `src/producevision360/`. Notebooks provide human-readable
orchestration, analysis, and artifact publication.

## Work completed so far

```mermaid
flowchart LR
    A[Data acquisition]:::done --> B[Audit and preprocessing]:::done
    B --> C[Frame-level v2 training]:::done
    C --> D[v2 comparison and Test]:::done
    D --> E[Leakage investigation]:::done
    E --> F[Grouped manifest and gates]:::done
    F --> G[Grouped indexes and CV protocol]:::done
    G --> H[Grouped HOG/HSV store]:::done
    H --> I[Repair active merge conflicts]:::blocked
    I --> J[Grouped six-model training]:::todo
    J --> K[Grouped Validation comparison]:::todo
    K --> L[Candidate freeze]:::todo
    L --> M[One-time grouped Test]:::todo

    classDef done fill:#d8f3dc,stroke:#2d6a4f,color:#081c15;
    classDef blocked fill:#ffe5b4,stroke:#b5651d,color:#5f370e;
    classDef todo fill:#e9ecef,stroke:#6c757d,color:#212529;
```

Completed deliverables include:

- environment, acquisition, audit, EDA, cleaning, labels, resizing, augmentation,
  preprocessing, and HOG notebooks;
- six trained frame-level models with experiment logs and serialized artifacts;
- frame-level comparison, provisional selection, and Test report;
- similarity, source-identity, sequence-feasibility, and leakage audits;
- an approved grouped manifest and five-fold protocol;
- a passing training-readiness gate and canonical Training/Validation indexes;
- augmentation-lineage validation; and
- a READY grouped feature store covering 110,075 Training originals and 28,567
  Validation originals across 68 HOG/HSV shards.

## Frame-level v2 results

The archived v2 workflow trained and evaluated all six families. The table reports the
saved cross-validation and Validation evidence. Batch-1 latency is useful only as an
approximate within-experiment comparison.

| Model | CV macro-F1 mean | Validation macro-F1 | Batch-1 latency (ms) | Size (MB) |
| --- | ---: | ---: | ---: | ---: |
| EfficientNet-B0 | 0.976963 | **0.999973** | 93.39 | 21.08 |
| ResNet50 | **0.978751** | 0.999676 | 333.20 | 101.46 |
| MobileNetV2 | 0.962527 | 0.999469 | 84.19 | 13.65 |
| Logistic Regression | 0.864816 | 0.998169 | **10.82** | **10.38** |
| Linear SVM | 0.833547 | 0.994488 | 66.38 | 10.39 |
| Random Forest | 0.642036 | 0.962449 | 41.61 | 38.82 |

EfficientNet-B0 produced the highest raw Validation macro-F1. Under the v2 selection
rule, models within a `0.005` quality tolerance were tie-broken by latency and size;
therefore **Logistic Regression was selected as the provisional v2 model**.

| Selected v2 result | Value |
| --- | ---: |
| Validation macro-F1 | 0.998169 |
| Frame-level Test macro-F1 | 0.959631 |
| Frame-level Test top-3 accuracy | 0.985150 |
| Batch-1 latency | 10.82 ms |
| Model size | 10.38 MB |

The decision package is in
[`results/evaluation/final_evaluation_v2/group_model_comparison/`](results/evaluation/final_evaluation_v2/group_model_comparison/).
The very high Validation scores and their difference from Test reinforce the need for
grouped-v3. These numbers must not be interpreted as unbiased real-store performance.

## Current grouped-v3 results

Grouped-v3 currently provides validated dataset and feature evidence, not trained-model
performance.

| Gate or artifact | Result |
| --- | --- |
| Approved proxy-grouping decision | PASS |
| Grouped manifest | PASS |
| Five-fold manifest | PASS; all 262 classes represented in every fold |
| Training-readiness mandatory checks | 7/7 PASS |
| Augmentation lineage | PASS |
| Canonical Training index | READY; 185,432 rows including eligible augmentations |
| Canonical Validation index | READY; 28,567 originals and no augmentations |
| Common grouped CV protocol | READY and approved |
| Classical HOG/HSV feature store | READY; 138,642 originals, 68 shards |
| Test images decoded during preparation | No |
| Grouped model READY markers | 0 of 6 |
| Grouped model comparison | Not available |
| Frozen grouped candidate | Not available |
| Grouped Test result | Not available |

Current authority files:

- [`training_readiness_report.json`](results/evaluation/final_evaluation_v3_grouped/training_readiness/training_readiness_report.json)
- [`training_index_summary.json`](results/evaluation/final_evaluation_v3_grouped/training_index/training_index_summary.json)
- [`classical_feature_report.json`](results/evaluation/final_evaluation_v3_grouped/classical_features_universal/universal_originals_v1__bc3a80fcee634bdc60e4ef2a/alternative_5_full__20261129T040729-24a9a592/classical_feature_report.json)

## Final model-selection status

There are two selection statements, and they must not be mixed:

1. **Archived frame-level selection:** Logistic Regression is the provisional v2 choice
   under the registered quality-tolerance, latency, and size policy. EfficientNet-B0 had
   the highest raw v2 Validation macro-F1.
2. **Current grouped selection:** no final model has been selected. A grouped-v3 model
   can be selected only after all six notebooks publish verified READY runs, the common
   grouped Validation comparison succeeds, and Notebook 15 freezes one exact candidate.

Even the future grouped winner will initially be a research candidate, not an approved
production model. Production approval requires representative checkout data, calibrated
confidence/abstention tests, target-device latency measurements, and monitoring.

## Problems and limitations

### Current repository blockers

Unresolved merge-conflict markers are committed in active grouped-v3 files, including:

- `14_grouped_v3_model_comparison.ipynb`;
- the Logistic Regression, MobileNetV2, and ResNet50 grouped notebooks; and
- the MobileNetV2 and ResNet50 support modules.

Several notebooks are therefore invalid JSON or contain conflicting implementations,
and affected support files are not safely executable. With `src` on the local import
path, the current test run has **18 passing and 2 failing tests**; both failures arise
from an invalid conflicted notebook. Resolve the conflicts and rerun all checks before
grouped training.

### Scientific limitations

- Frame-level v2 may place related views across folds and partitions, so its metrics can
  be optimistic.
- Grouped-v3 proxy groups are inferred from embeddings and hashes; true physical-item
  identity is unavailable and not certified.
- Validation has historical project exposure, so a future grouped Validation leader is
  provisional until the one-time locked-Test evaluation.
- Controlled, isolated-object imagery does not represent cluttered checkout scenes.
- The source images come from the Fruits-360 100×100 classification snapshot. Their low
  source resolution limits fine texture and defect information, and resizing them to
  224×224 does not restore missing detail.
- The exact upstream Fruits-360 release or commit date is not recorded; reproducibility
  therefore relies on the saved manifest, row counts, and archive/checksum evidence.
- Coverage of bags, hands, glare, occlusion, multiple items, unusual lighting, local
  varieties, damage, and ripeness variation is inadequate.
- A closed 262-class classifier cannot identify unknown products without explicit
  out-of-distribution or abstention behaviour.
- Top-1 classification does not solve detection, counting, segmentation, or multi-item
  checkout.
- Latency results are experiment-environment measurements, not target-device benchmarks.
- CNN training is compute-intensive and currently depends heavily on Colab and Drive.
- Some large artifacts are external; reproducibility depends on checksums and continued
  artifact availability.

## Ethics and responsible use

ProduceVision360 is designed as decision support, not as an autonomous checkout
authority. The user must be able to inspect the top suggestions and confirm or correct
the chosen item. Low-confidence or ambiguous inputs should be referred to manual search
or staff assistance rather than forced into a class.

Responsible development and reporting require the project to:

- avoid claiming that a confidence score is a calibrated probability unless calibration
  has been verified;
- measure errors across classes so minority or visually difficult varieties are not
  hidden by overall accuracy;
- avoid using customer images for retraining without notice, a lawful basis, appropriate
  consent, retention limits, and access controls;
- document dataset origin, licenses, preprocessing, model versions, and known domain
  gaps;
- disclose that controlled-image performance may not transfer to local produce,
  checkout hardware, stores, or demographic/geographic contexts;
- retain human override and an auditable correction path for misclassification; and
- disclose where generative-AI or coding-assistant tools contributed to code,
  documentation, analysis, or editing, while keeping dataset decisions, model outputs,
  citations, and final conclusions subject to human verification.

AI-tool assistance is not experimental evidence. Reported metrics must come from saved,
reproducible runs and verified artifacts, not from generated or inferred values.

## Repository structure

```text
ProductVision360/
|-- .github/                         CI and notebook checks
|-- configs/                         Reviewed workflow configuration
|-- data/
|   |-- raw/                         External source data; ignored by Git
|   |-- processed/                   Generated datasets; ignored by Git
|   |-- features/                    Workflow-scoped feature stores
|   `-- metadata/                    Manifests, folds, labels, and lineage
|-- decisions/                       Scientific decision records
|-- docs/                            Structure and reproducibility documentation
|-- models/                          Workflow-scoped serialized models
|-- notebooks/
|   |-- 00_project_setup/            Environment and repository workflow
|   |-- 01_data_preparation/         Acquisition, audit, and EDA
|   |-- 02_baseline_preprocessing/   Cleaning and feature preparation
|   `-- 03_evaluation/
|       |-- archive_v2_frame_level/  Historical frame-level evidence
|       `-- grouped_v3/              Active leakage-aware workflow
|-- results/                         Metrics, audits, logs, and figures
|-- src/producevision360/            Installable Python package
|-- tests/                            Package, path, and protocol tests
|-- pyproject.toml                   Package and tool configuration
`-- requirements-dev.txt             Development dependency reference
```

See [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md) for artifact ownership and
storage policies.

## Setup and execution

### Requirements

- Python 3.10-3.12;
- Git;
- sufficient local or Google Drive storage; and
- a GPU runtime for practical CNN feature extraction and training.

The package declares Python `<3.13` because its registered TensorFlow range is not
intended for Python 3.13.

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

### Google Colab

1. Open the repository under `/content/drive/MyDrive/`.
2. Run `notebooks/00_project_setup/01_environment_setup.ipynb`.
3. Install the repository in editable mode.
4. Run the staged notebooks in their documented order.
5. Keep outputs in their workflow-specific namespaces.

```bash
pip install -e "/content/drive/MyDrive/ProductVision360[dev,notebooks]"
```

Do not rerun `%%writefile` cells from archived v2 notebooks in the active workspace;
they can overwrite current package modules.

### Grouped-v3 notebook order

1. `01_partition_similarity_audit.ipynb`
2. `02_leakage_gate.ipynb`
3. `03_source_sequence_identity_audit.ipynb`
4. `04_sequence_grouping_feasibility_audit.ipynb`
5. `05_grouped_training_readiness_gate.ipynb`
6. `06_grouped_training_index.ipynb`
7. `06A_grouped_cv_quality_audit.ipynb`
8. `06B_grouped_cv_protocol_finalization.ipynb`
9. `07_grouped_classical_feature_preparation.ipynb`
10. `08`-`13`: six model-family notebooks
11. `14_grouped_v3_model_comparison.ipynb`
12. `15_final_candidate_freeze.ipynb`
13. a separately authorized one-time Test-evaluation stage, not yet added or executed

Steps 1-9 are complete. Resolve repository conflicts before steps 10-13.

```bash
pv360-grouped-protocol --help
pv360-leakage-gate --help
python -m compileall -q src
python -m pytest
ruff check src tests
```

## Evaluation and reproducibility

Every grouped model run must publish:

- the selected CV configuration and fold metrics;
- predictions and metrics for the common grouped Validation population;
- per-class metrics and error analysis;
- preprocessing, feature, model, seed, and environment metadata;
- model size and clearly scoped latency measurements;
- checksums for immutable comparison inputs; and
- a model-specific READY marker confirming that Test was not accessed.

| Artifact | Location |
| --- | --- |
| Raw source data | `data/raw/` |
| Processed images/archives | `data/processed/` |
| Manifests and lineage | `data/metadata/` |
| Features and embeddings | `data/features/<workflow_id>/` |
| Serialized models | `models/<workflow_id>/` |
| Experiment records | `results/experiments/<workflow_id>/` |
| Logs and checkpoints | `results/logs/<workflow_id>/` |
| Evaluations and gates | `results/evaluation/<workflow_id>/` |

Never overwrite v2 evidence with v3 outputs. Raw data, feature matrices, predictions,
checkpoints, and large models should remain in Drive or artifact storage; source,
configuration, compact reports, decisions, and checksums belong in Git. See
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the full contract.

## Next steps

### Immediate

1. Resolve every merge-conflict marker in active grouped notebooks and support modules.
2. Validate every notebook as JSON and run `compileall`, `pytest`, and Ruff successfully.
3. Smoke-test one Logistic Regression fold and one MobileNetV2 head fold.
4. Train and register all six grouped-v3 model families using the approved folds.
5. Run the common grouped Validation comparison.
6. Freeze the exact provisional leader without opening Test.
7. Implement and authorize the one-time locked-Test evaluation.
8. Publish uncertainty, per-class errors, latency, size, and limitations.

### Engineering and research

- Convert long notebook jobs into resumable command-line pipelines.
- Add managed experiment tracking and versioned artifact storage.
- Add CI smoke tests over a small synthetic or sampled grouped dataset.
- Benchmark TensorFlow Lite or ONNX models on intended checkout hardware.
- Add calibrated confidence, abstention, and out-of-distribution evaluation.
- Collect independent checkout images covering clutter, occlusion, packaging, lighting,
  multiple items, and local varieties.
- Extend classification toward detection, segmentation, counting, and active learning.
- Add data-drift, prediction-drift, latency, and model-health monitoring.

## Documentation

- [Project structure and ownership](docs/PROJECT_STRUCTURE.md)
- [Reproducibility and output contracts](docs/REPRODUCIBILITY.md)
- [Grouped proxy-rule decision](decisions/0002-grouped-proxy-rule.md)
- [Notebook workflow](notebooks/README.md)
- [Grouped-v3 workflow](notebooks/03_evaluation/grouped_v3/README.md)
- [Source package responsibilities](src/producevision360/README.md)
