# ProductVision360

ProductVision360 is a research-oriented multi-class image-classification system
for recognizing fruits, vegetables, nuts, and seeds from a single isolated
image. It compares three classical computer-vision pipelines with three
ImageNet-pretrained convolutional neural networks across 262 classes from a
team-assigned Fruits-360 100x100 snapshot.

The repository contains the reusable Python package, ordered Google Colab
notebooks, dataset and experiment metadata, serialized models, evaluation
evidence, a leakage-correction investigation, and an in-progress direct-RGB
ablation. The system can return a ranked top-3 class list. It does **not**
detect, segment, count, price, or automatically approve products in a retail
scene.

> **Research status (9 December 2026):** the six-model V2 experiment is
> complete and retained as historical frame-level evidence. Its scores are not
> object-independent or production measurements. The proposed V3 grouped
> evaluation is blocked by insufficient independent groups for 25 classes. The
> direct-RGB ablation is partially consolidated and has no committed final
> results; three RGB-notebook contract tests currently fail.

## Objectives and scope

The project investigates four questions:

1. How do handcrafted HOG and HSV features compare with frozen pretrained CNN
   representations on a large, fine-grained produce taxonomy?
2. Which of six model families gives the best quality, latency, and model-size
   trade-off under a shared workflow?
3. How much are frame-level results affected by related images originating from
   the same rotating-produce capture sequences?
4. For classical models, what changes when HOG+HSV is replaced with direct
   flattened RGB while sample identities, folds, search budgets, and metrics
   remain fixed?

The intended use is reproducible research and an assisted top-3 suggestion
prototype. It is not a completed smart-checkout product.

## Current progress

| Workstream | State | Current evidence |
| --- | --- | --- |
| Dataset audit and preprocessing | Complete | 184,838 original images, 262 classes, zero corrupt source images, case normalization, deterministic manifests, 95,281 Training-only augmented children, and HOG artifacts. |
| V2 six-model experiment | Complete, archived | Three classical and three frozen-backbone CNN models were tuned, validated, serialized, compared, and scored on Test after a selection lock. |
| V2 selection | Complete | Logistic Regression was selected by Validation macro-F1 tolerance, then batch-1 latency and serialized size. |
| Census and source mapping | Complete | All 184,838 processed samples map to the raw snapshot with zero unresolved rows. |
| Relationship investigation | Partially complete | 733,165 candidate pairs, three exact duplicate pairs, and 95,281 augmentation-parent relationships were audited. |
| V3 sequence grouping | Blocked | A provisional 613-group capture-axis rule validates mechanically, but 25 classes have one group and 63 of 64 focused review pairs remain unreviewed. No final groups or splits were published. |
| Direct-RGB ablation | In progress | Shared transformation/search code plus Logistic Regression and Random Forest contributor notebooks exist. The consolidated SVM notebook referenced by tests/docs is absent and no final RGB result is committed. |
| Automated verification | Partially passing | Current local run: 65 passed, 3 failed. Failures are RGB notebook-contract drift. The run used local Python 3.13, outside the declared 3.10-3.12 range. |

V2 artifacts are useful for historical comparison and prototype inference.
They must not be relabeled as V3, group-independent, deployment-ready, or
production models.

## Dataset

The preparation workflow uses only the classification data from the
`fruits-360_100x100` subtree of the team-provided archive. The committed
[dataset metadata](data/features/final_evaluation_v2/dataset_info.json) records
262 matching classes and 184,838 original images. Later raw-archive inventory
identifies the embedded 100 x 100 version as `2026.8.30.0`; the upstream Git
commit and original download date remain unknown.

| Partition | Original images | Purpose |
| --- | ---: | --- |
| Training | 110,913 | Model fitting and cross-validation pools |
| Validation | 27,729 | Model comparison and selection |
| Test | 46,196 | Evaluation after the selection decision was locked |

The Training and Validation partitions originate from 138,642 source Training
images; the 46,196-image source Test partition remains separate. The processed
archive stores RGB images at 224 x 224 x 3 and includes 95,281 offline-augmented
Training files. Resizing the 100 x 100 source images provides a common model
input shape but does not add visual detail.

Large source archives, processed images, feature arrays, embeddings, and
prediction arrays are intentionally excluded from normal Git history. Restore
them from the team's controlled artifact storage before reproducing the full
workflow.

The processed archive SHA-256 is
`17d422ab81d9364d4dbcf16767323ba4ed2ddda187fcc37cc60e7550ae5bc396`.
The later source-mapping work used raw archive SHA-256
`da6071256e10b824faae5ac626a6a7d9ec6bebf4a8207532888c2c97e71bbb26`.

Fruits-360 frames originate from short videos of produce rotating on a motor.
Adjacent frames are correlated observations, not independent physical
objects. This dependence is the central reason V2 results are archived as
frame-level evidence and V3 requires a group-publication gate.

## Methodology

The workflow is organized as follows:

1. Acquire the dataset, validate image integrity, inspect class distributions,
   and create a stratified Validation partition from source Training images.
2. Convert images to RGB, standardize them to 224 x 224, augment Training data
   only, and preserve the locked Test partition.
3. Extract 4,356-dimensional HOG descriptors. The evaluation workflow also
   computes a normalized 512-bin HSV color histogram.
4. Build a shared five-fold, per-class sequence-blocked cross-validation pool
   of original Training images. These folds reduce adjacent-frame leakage but
   do not guarantee separation by physical object.
5. Tune and fit six model families, then evaluate their final configurations on
   Validation.
6. Select a model using Validation macro-F1. Models within 0.005 of the best
   score are tie-broken by batch-1 latency and then serialized model size.
7. Lock the selection record before materializing or scoring Test artifacts,
   then evaluate the fitted models on Test.

The shared classical development subset contains 51,667 original Training
images. Its five-fold diagnostic CV pool contains 26,200 images (100 per
class). `StandardScaler`, randomized PCA, and the estimator are fitted only
on the training portion of every fold. CNN backbones are frozen, ImageNet
embeddings are cached, and only the classification head is trained. Offline
augmentation is excluded from CV and is considered only as a capped CNN
final-training variant.

### Supported models

| Contributor | Model | Input and training pipeline |
| --- | --- | --- |
| IT25100025 | Logistic Regression | HOG + HSV, standardization, randomized PCA, classifier |
| IT25102112 | Linear SVM | HOG + HSV, standardization, randomized PCA, one-vs-rest classifier |
| IT25101896 | Random Forest | HOG + HSV, standardization, randomized PCA, constrained forest |
| IT25101958 | MobileNetV2 | 224 x 224 RGB, ImageNet preprocessing, frozen backbone embeddings, trained head |
| IT25102050 | ResNet50 | 224 x 224 RGB, ImageNet preprocessing, frozen backbone embeddings, trained head |
| IT25100874 | EfficientNet-B0 | 224 x 224 RGB, ImageNet preprocessing, frozen backbone embeddings, trained head |

Reusable implementations for data validation, feature extraction, training,
evaluation, comparison, and top-3 inference live in
[`src/producevision360/`](src/producevision360/).

HOG uses a 100 x 100 grayscale input, 9 orientations, 8 x 8 pixels per cell,
2 x 2 cells per block, and L2-Hys normalization, producing 4,356 values. HSV
uses a normalized 8 x 8 x 8 histogram, producing 512 values. The combined
classical representation therefore has 4,868 values before scaling and PCA.

### V3 leakage-correction methodology

V3 preserves V2 rather than rewriting it. The corrected workflow:

1. Censuses all 184,838 originals and assigns deterministic sample IDs.
2. Audits exact bytes, decoded pixels, filename neighborhoods, dHash scores,
   source partitions, and augmentation lineage.
3. Maps every processed row to the raw archive; all rows are mapped with zero
   unresolved samples.
4. Proposes `capture-axis-sequence-v1`: normalized class plus rotation marker,
   ignoring released partition, with exact duplicates and reviewed must-link
   pairs kept together.
5. Validates completeness, labels, fingerprints, duplicate constraints, and
   per-class group support before allowing grouped folds.

The provisional rule yields 613 mechanically valid capture-axis groups:
25 classes have one group, 131 have two, 98 have three, and 8 have four.
Because no two-fold-or-greater group-disjoint protocol can include all 262
classes, final `groups.parquet` and `04_splits/` artifacts were deliberately
not published. The proxy describes a capture axis, not a verified physical
object.

### Direct-RGB ablation methodology

The ablation compares complete classical representation pipelines:

```text
V2:  image -> HOG(4,356) + HSV(512) -> scaler -> randomized PCA -> classifier
RGB: image -> 100x100x3 flatten(30,000) -> scaler -> randomized PCA -> classifier
```

It preserves V2 sample identities, folds, seeds, candidate budgets, and metric
definitions. Each PCA is fitted inside its fold; completed transformations are
checksummed for Colab recovery; Validation cannot change the CV winner; and
RGB Test remains locked until all three configurations are frozen. This is a
complete-pipeline comparison, not a perfect single-variable ablation, because
the source/resampling route also changes.

## Evaluation results

The following values come from the locked
[selection artifact](results/evaluation/final_evaluation_v2/group_model_comparison/final_selection.json)
and the saved
[Test results](results/evaluation/final_evaluation_v2/group_model_comparison/test_results.csv).
Latency is raw-image batch-1 CPU latency measured by the experiment workflow; it
is not a target-device benchmark.

| Model | CV macro-F1 | Validation macro-F1 | Test macro-F1 | Test accuracy | Test top-3 | Batch-1 latency (ms) | Size (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EfficientNet-B0 | 0.976963 | **0.999973** | 0.994557 | 0.994632 | 0.998723 | 93.39 | 21.08 |
| ResNet50 | **0.978751** | 0.999676 | **0.994575** | **0.995129** | **0.998788** | 333.20 | 101.46 |
| MobileNetV2 | 0.962527 | 0.999469 | 0.989249 | 0.988809 | 0.998658 | 84.19 | 13.65 |
| Logistic Regression | 0.864816 | 0.998169 | 0.959631 | 0.961469 | 0.985150 | **10.82** | **10.38** |
| Linear SVM | 0.833547 | 0.994488 | 0.950706 | 0.953199 | 0.980258 | 66.38 | 10.39 |
| Random Forest | 0.642036 | 0.962449 | 0.843601 | 0.848580 | 0.915555 | 41.61 | 38.82 |

Logistic Regression is the selected model under the predeclared
quality-tolerance, latency, and size policy. Selection used Validation results
only; Test results did not influence that decision. Its saved Test accuracy is
0.961469, Test macro-F1 is 0.959631, and Test top-3 accuracy is 0.985150.

These metrics measure the retained Fruits-360 partitions, not deployment
performance in a checkout environment. See [Limitations](#limitations) before
interpreting the near-perfect Validation scores.

The current ResNet50 and EfficientNet-B0 model summaries contain later values
than the rows frozen in `final_selection.json`. The table deliberately uses
the immutable selection snapshot together with its Test table. Do not combine
later CNN summary values with the old lock without versioning the comparison.
No direct-RGB or valid group-disjoint model result exists yet.

## Technology stack

| Area | Technologies |
| --- | --- |
| Language and runtime | Python 3.10-3.12, Google Colab, Jupyter notebooks |
| Arrays and tabular data | NumPy, pandas, PyArrow |
| Image processing | Pillow, OpenCV, scikit-image |
| Classical machine learning | scikit-learn, joblib |
| Deep learning | TensorFlow/Keras and ImageNet pretrained backbones |
| Visualization | Matplotlib, Seaborn |
| Evidence and recovery | JSON, CSV, Parquet, NPZ, SHA-256 fingerprints, resumable fold checkpoints |
| Quality controls | pytest, Ruff, notebook/path contract tests |

Exact supported dependency ranges are declared in `pyproject.toml`.
Historical outputs were produced in more than one Colab runtime, including
Python/TensorFlow versions outside the current package contract. Exact
reproduction therefore requires the recorded environment as well as the saved
artifacts.

## Repository structure

```text
ProductVision360/
|-- configs/                         Shared project configuration
|-- data/
|   |-- raw/                         External source archives (normally untracked)
|   |-- processed/                   External processed ZIP artifacts
|   |-- metadata/final_evaluation/
|   |   |-- 01_census/               Inventory, fingerprints, duplicates
|   |   |-- 02_relations/            Candidate relationships and review state
|   |   |-- 03_groups/               Source mapping and provisional groups
|   |   `-- 04_splits/               Reserved; absent until the V3 gate passes
|   `-- features/final_evaluation_v2/ Committed feature metadata
|-- decisions/                       Scientific and architecture decision records
|-- docs/                            Structure and reproducibility documentation
|-- models/final_evaluation_v2/      Serialized final model artifacts
|-- notebooks/
|   |-- 00_project_setup/            Environment and repository setup
|   |-- 01_data_preparation/         Acquisition, audit, and EDA
|   |-- 02_baseline_preprocessing/   Cleaning, splitting, resizing, augmentation, and HOG
|   |-- 03_evaluation/
|   |   |-- archive_v2_frame_level/  Historical training and comparison notebooks
|   |   `-- groups/                  V3 census, mapping, and group-validation notebooks
|   `-- rgb_ablation/                Direct-RGB design, notebooks, and helper module
|-- results/
|   |-- eda_visualizations/          Preparation-stage figures
|   |-- experiments/                 Experiment registries and run records
|   |-- logs/                        Execution summaries and CV checkpoints
|   |-- outputs/                     Compact preprocessing-stage outputs
|   `-- evaluation/                  Model summaries, figures, and final comparisons
|-- src/
|   |-- producevision360/            Canonical installable Python package
|   `-- *.py                         Compatibility imports for existing notebooks
|-- tests/                            Package and repository contract tests
|-- pyproject.toml                   Package metadata and tool configuration
|-- requirements.txt                 Runtime and notebook dependencies
`-- requirements-dev.txt             Development and test dependencies
```

Canonical project paths:

| Purpose | Path |
| --- | --- |
| Google Drive repository | `/content/drive/MyDrive/ProduceVision360` |
| Temporary Colab runtime | `/content/ProduceVision360_runtime` |
| Processed image archive | `data/processed/ProduceVision360_group_pipeline_images.zip` |
| HOG archive | `data/processed/IT25102112_hog_feature_engineering.zip` |
| Archived V2 models | `models/final_evaluation_v2/<IT-number_model>/` |
| Archived V2 evaluation | `results/evaluation/final_evaluation_v2/<IT-number_model>/` |
| V3 metadata | `data/metadata/final_evaluation/<phase>/` |
| RGB ablation | `notebooks/rgb_ablation/` |

`src/producevision360/` is the canonical implementation. Python files
directly under `src/` are compatibility shims for archived notebooks and
should not receive new logic.

## Installation

The package supports Python 3.10 through 3.12. Clone the repository and install
the package with notebook and development dependencies:

```bash
git clone https://github.com/gihanchamila/ProductVision360.git
cd ProductVision360
python -m venv .venv
```

Activate the environment (`source .venv/bin/activate` on Linux/macOS or
`.\.venv\Scripts\Activate.ps1` in Windows PowerShell), then run:

```bash
python -m pip install --upgrade pip
python -m pip install -e '.[dev,notebooks]'
python -m pytest
```

For the intended Google Colab workspace, clone the repository at
`/content/drive/MyDrive/ProduceVision360`, mount Google Drive, and install with:

```bash
python -m pip install -r /content/drive/MyDrive/ProduceVision360/requirements.txt
python -m pip install -e /content/drive/MyDrive/ProduceVision360
```

## Usage and reproducibility

The project is notebook-driven and does not expose a command-line training
entry point. Follow the notebooks in this order:

1. Run `notebooks/00_project_setup/01_environment_setup.ipynb`.
2. Run the acquisition and audit notebooks in `notebooks/01_data_preparation/`.
3. Run notebooks `01` through `06` in
   `notebooks/02_baseline_preprocessing/`. The all-in-one
   `notebooks/01_data_preparation/03_data_preparation_pipeline.ipynb` is an
   alternative to those six staged notebooks; do not mix their intermediate
   artifacts in one run.
4. In `notebooks/03_evaluation/archive_v2_frame_level/`, run configuration,
   shared utilities, and data/feature preparation (`00`, `01`, and `02`), then
   the six contributor model notebooks.
5. Run `09_model_comparison.ipynb` for the locked comparison and Test
   evaluation. `10_best_available_model_summary.ipynb` summarizes whatever
   model summaries are present and is not the authoritative final selection.

The reusable package can also be imported directly after installation:

```python
from producevision360 import config, data, features

config.validate_config()
print(config.MODELS.keys())
```

Exact Colab paths, output locations, and artifact-storage expectations are
documented in [Reproducibility](docs/REPRODUCIBILITY.md). Do not rerun
artifact-writing notebook cells against the committed repository unless the
required external inputs are restored and the output namespace is understood.

The archived V2 notebooks and their file-writing cells are historical evidence.
The V3 notebooks under `notebooks/03_evaluation/groups/` currently stop before
model training because the publication gate fails. The RGB workflow is not
ready for a complete run until its notebook/test drift is repaired.

### Top-3 prototype inference

After restoring the configured selection metadata and selected model artifact:

```python
from producevision360.demo import SelectedPredictor

predictor = SelectedPredictor()
prepared_rgb, top3, metadata = predictor.predict('example-produce.jpg')
print(top3)
print(metadata)
```

The helper EXIF-corrects, RGB-converts, and white-letterboxes the input to
224 x 224 before prediction. Its output is a suggestion requiring user
confirmation, not calibrated checkout confidence.

### Dataset census

The census module can inspect a ZIP archive or directory without changing the
input:

```bash
python -m producevision360.census /path/to/processed-images.zip --output-dir census-output
```

Run `python -m producevision360.census --help` for exact options. Outputs are
compact manifest, duplicate, summary, and fingerprint evidence.

## Limitations

- Fruits-360 contains isolated objects on controlled backgrounds and does not
  represent clutter, hands, bags, glare, varied lighting, or local produce.
- Related frames of the same physical object can occur across partitions, so
  Validation and Test scores can overestimate real-world generalization.
- Sequence-blocked cross-validation reduces adjacent-frame leakage but is not
  physical-object-level cross-validation.
- Upscaling from 100 x 100 cannot recover missing texture or defect detail.
- The exact upstream Fruits-360 release or commit for the assigned snapshot was
  not recorded.
- The classifier has no detection, counting, segmentation, calibrated
  unknown-product rejection, or autonomous checkout decision capability.
- Latency was measured in the experiment environment and is not a deployment
  hardware benchmark.
- The provisional capture-axis key is not a physical-object ID; different axes
  can still belong to one object.
- Twenty-five classes have only one provisional group, so an all-class
  group-disjoint evaluation cannot currently be published.
- The immutable selection rows and later ResNet50/EfficientNet summaries are
  different artifact snapshots and must not be mixed silently.
- Model families had different search spaces, and CNNs could use capped
  augmentation; results compare the executed pipelines, not algorithms in the
  abstract.
- V2 has no repeated-seed uncertainty intervals, significance tests,
  probability calibration, energy measurements, or FLOP analysis.
- The RGB ablation has no final committed metrics and its current notebook
  inventory is inconsistent with three contract tests.
- The repository provides notebooks and a Python prototype, not a deployed API,
  scanner integration, desktop application, or checkout workflow.

## Next work

1. Complete the remaining 63 focused sequence-pair reviews and explicitly
   approve or reject `capture-axis-sequence-v1`.
2. Resolve the 25 one-group classes by collecting independent sequences or by
   approving a transparently reduced-class evaluation cohort.
3. Publish final groups and group-disjoint splits only after the evidence gate
   passes.
4. Refit and compare all six models under the shared grouped protocol without
   carrying learned V2 scalers, PCA objects, heads, or weights across the new
   split.
5. Repair RGB notebook/test drift, restore or create the consolidated SVM
   workflow, clear notebook outputs where required, then execute LR/SVM/RF on
   the locked folds before any RGB Test evaluation.
6. Add external retail-style images, unknown-class handling, calibration,
   repeated seeds, statistical intervals, and target-device benchmarks before
   making deployment claims.

## Documentation

- [Project structure](docs/PROJECT_STRUCTURE.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [V2 methodology](docs/v2_methodology.md)
- [V2 comparison profile](docs/v2_comparison.md)
- [V3 Phase 3C readiness report](data/metadata/final_evaluation/V3_PHASE3C_REPORT.md)
- [Notebook workflow](notebooks/README.md)
- [Package responsibilities](src/producevision360/README.md)
- [RGB ablation design and status](notebooks/rgb_ablation/README.md)
- [Evaluation artifacts](results/evaluation/final_evaluation_v2/README.md)
