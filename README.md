# ProductVision360

Image classification research for produce recognition in smart-retail and
assisted-checkout systems.

ProductVision360 compares classical computer-vision models and
ImageNet-pretrained convolutional neural networks across 262 fruit and vegetable
classes from the team-assigned Fruits-360 100x100 classification snapshot.

## Current status

The frame-level `final_evaluation_v2` experiment is complete and retained as
historical, provisional evidence. It includes six trained model families,
Validation comparison, a provisional model selection, and Test evaluation.

| Model | CV macro-F1 mean | Validation macro-F1 | Batch-1 latency (ms) | Size (MB) |
| --- | ---: | ---: | ---: | ---: |
| EfficientNet-B0 | 0.976963 | **0.999973** | 93.39 | 21.08 |
| ResNet50 | **0.978751** | 0.999676 | 333.20 | 101.46 |
| MobileNetV2 | 0.962527 | 0.999469 | 84.19 | 13.65 |
| Logistic Regression | 0.864816 | 0.998169 | **10.82** | **10.38** |
| Linear SVM | 0.833547 | 0.994488 | 66.38 | 10.39 |
| Random Forest | 0.642036 | 0.962449 | 41.61 | 38.82 |

Logistic Regression was the provisional v2 selection under the registered
quality-tolerance, latency, and size policy. Its saved Test macro-F1 is 0.959631.
These results may be optimistic because the historical split can place related
views in different partitions. They are not evidence of performance in real
checkout conditions.

## Dataset

The preparation pipeline uses only the `fruits-360_100x100` classification
subtree from the team-provided archive. The saved experiment contains 262
matching Training/Test classes and 184,838 original images: 138,642 source
Training images and 46,196 source Test images.

Images are converted to RGB and resized or letterboxed to 224 x 224 for model
compatibility. Resizing does not create new visual detail.

## Models

| Contributor | Model | Input |
| --- | --- | --- |
| IT25100025 | Logistic Regression | HOG features |
| IT25102112 | Linear SVM | HOG features |
| IT25101896 | Random Forest | HOG features |
| IT25101958 | MobileNetV2 | RGB images and ImageNet transfer learning |
| IT25102050 | ResNet50 | RGB images and ImageNet transfer learning |
| IT25100874 | EfficientNet-B0 | RGB images and ImageNet transfer learning |

## Repository structure

```text
ProductVision360/
|-- configs/                         Workflow configuration
|-- data/                            Dataset metadata and external data contracts
|-- docs/                            Engineering and reproducibility documentation
|-- models/                          Serialized model artifacts
|-- notebooks/
|   |-- 00_project_setup/            Environment and repository workflow
|   |-- 01_data_preparation/         Acquisition, audit, and EDA
|   |-- 02_baseline_preprocessing/   Cleaning and feature preparation
|   `-- 03_evaluation/
|       `-- archive_v2_frame_level/  Historical frame-level evaluation
|-- results/                         Metrics, logs, figures, and reports
|-- src/producevision360/            Installable Python package
|-- tests/                            Automated checks
`-- pyproject.toml                   Package and tool configuration
```

## Setup

Supported Python versions are 3.10-3.12.

```bash
git clone https://github.com/gihanchamila/ProductVision360.git
cd ProductVision360
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e ".[dev,notebooks]"
python -m pytest
```

Large datasets, processed archives, feature matrices, predictions, checkpoints,
and large models are stored outside normal Git history. Restore them from the
team's controlled artifact storage when reproducing experiments.

## Limitations

- The historical frame-level split can overestimate generalization.
- The controlled, isolated-object images do not represent cluttered checkout scenes.
- The source resolution limits texture and defect information.
- The exact upstream Fruits-360 release or commit was not recorded.
- The classifier does not provide detection, counting, segmentation, or robust
  unknown-product rejection.
- Reported latency is not a target-device benchmark.

## Documentation

- [Project structure](docs/PROJECT_STRUCTURE.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Notebook workflow](notebooks/README.md)
- [Package responsibilities](src/producevision360/README.md)
