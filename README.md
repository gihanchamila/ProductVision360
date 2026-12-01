# ProductVision360

ProductVision360 is a multi-class image-classification project for recognizing
fruits and vegetables in smart-retail and assisted-checkout scenarios. It
compares three classical computer-vision pipelines with three ImageNet-pretrained
convolutional neural networks across 262 classes from the team-assigned
Fruits-360 100x100 snapshot.

The repository contains the reusable Python package, ordered Google Colab
notebooks, serialized models, experiment records, and evaluation evidence for
the `final_evaluation_v2` workflow. The system classifies a single isolated
produce image and can return a ranked top-3 prediction list; it does not perform
object detection, counting, or segmentation.

## Dataset

The preparation workflow uses only the classification data from the
`fruits-360_100x100` subtree of the team-provided archive. The committed
[dataset metadata](data/features/final_evaluation_v2/dataset_info.json) records
262 matching classes and 184,838 original images.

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

## Evaluation results

The following values come from the locked
[selection artifact](results/evaluation/final_evaluation_v2/group_model_comparison/final_selection.json)
and the saved
[Test results](results/evaluation/final_evaluation_v2/group_model_comparison/test_results.csv).
Latency is raw-image batch-1 CPU latency measured by the experiment workflow; it
is not a target-device benchmark.

| Model | CV macro-F1 mean | Validation macro-F1 | Test macro-F1 | Batch-1 latency (ms) | Size (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| EfficientNet-B0 | 0.976963 | **0.999973** | 0.994557 | 93.39 | 21.08 |
| ResNet50 | **0.978751** | 0.999676 | **0.994575** | 333.20 | 101.46 |
| MobileNetV2 | 0.962527 | 0.999469 | 0.989249 | 84.19 | 13.65 |
| Logistic Regression | 0.864816 | 0.998169 | 0.959631 | **10.82** | **10.38** |
| Linear SVM | 0.833547 | 0.994488 | 0.950706 | 66.38 | 10.39 |
| Random Forest | 0.642036 | 0.962449 | 0.843601 | 41.61 | 38.82 |

Logistic Regression is the selected model under the predeclared
quality-tolerance, latency, and size policy. Selection used Validation results
only; Test results did not influence that decision. Its saved Test accuracy is
0.961469, Test macro-F1 is 0.959631, and Test top-3 accuracy is 0.985150.

These metrics measure the retained Fruits-360 partitions, not deployment
performance in a checkout environment. See [Limitations](#limitations) before
interpreting the near-perfect Validation scores.

## Repository structure

```text
ProductVision360/
|-- configs/                         Shared project configuration
|-- data/
|   |-- metadata/                    Dataset and split metadata contracts
|   `-- features/final_evaluation_v2/ Committed feature metadata
|-- decisions/                       Scientific and architecture decision records
|-- docs/                            Structure and reproducibility documentation
|-- models/final_evaluation_v2/      Serialized final model artifacts
|-- notebooks/
|   |-- 00_project_setup/            Environment and repository setup
|   |-- 01_data_preparation/         Acquisition, audit, and EDA
|   |-- 02_baseline_preprocessing/   Cleaning, splitting, resizing, augmentation, and HOG
|   `-- 03_evaluation/
|       `-- archive_v2_frame_level/  Training, comparison, Test, and summary notebooks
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

## Documentation

- [Project structure](docs/PROJECT_STRUCTURE.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Notebook workflow](notebooks/README.md)
- [Package responsibilities](src/producevision360/README.md)
- [Evaluation artifacts](results/evaluation/final_evaluation_v2/README.md)
