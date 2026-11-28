# ProduceVision360

Leakage-aware computer-vision system for recognizing produce items in smart-retail
settings. The repository combines classical image features, transfer learning, grouped
validation, reproducible experiment tracking, and a locked-Test evaluation policy.

## Project status

The grouped-v3 partition has been approved and built. Candidate A is the accepted proxy
grouping rule: images are connected only when their within-class MobileNetV2 embedding
cosine similarity is at least `0.98` **and** their dHash Hamming distance is at most `2`.
Connected components stay intact across splits and cross-validation folds.

The committed manifest validation report records:

| Measure | Value |
| --- | ---: |
| Manifest rows | 184,838 |
| SourceTraining rows | 138,642 |
| Training rows | 110,075 |
| Validation rows | 28,567 |
| Locked Test rows | 46,196 |
| Classes | 262 |
| Proxy groups | 93,023 |
| Training/Validation group overlap | 0 |
| Cross-validation folds | 5 |

Grouped-v3 model training has **not started**. Before training, the shared loaders must
consume the grouped manifest and enforce augmentation lineage. The official Test images
remain locked until model selection is complete.

## Repository structure

```text
ProductVision360/
|-- .github/                    Lightweight continuous-integration checks
|-- configs/                    Version-controlled workflow configuration
|-- data/                       Data contracts, manifests, and feature metadata
|   |-- features/               Workflow-scoped derived-feature metadata
|   `-- metadata/               Split, fold, label, and lineage manifests
|-- decisions/                  Architecture and scientific decision records
|-- docs/                       Engineering and workflow documentation
|-- models/                     Workflow-versioned serialized models
|   `-- final_evaluation_v2/    Archived provisional model artifacts
|-- notebooks/                  Ordered Colab workflows
|   |-- 00_project_setup/
|   |-- 01_data_preparation/
|   |-- 02_baseline_preprocessing/
|   `-- 03_evaluation/
|       |-- archive_v2_frame_level/
|       `-- grouped_v3/
|-- results/                    Audits, experiment records, summaries, and figures
|-- src/
|   |-- producevision360/       Installable reusable Python package
|   `-- *.py                    Temporary archived-notebook compatibility shims
|-- tests/                      Automated package and protocol checks
|-- pyproject.toml              Package, dependency, test, and lint configuration
|-- requirements.txt            Colab/runtime dependencies
`-- requirements-dev.txt        Test and development dependencies
```

Every maintained directory contains a README explaining its ownership and artifact
policy. Generated run/checkpoint leaf directories are documented by their nearest parent
README rather than duplicating documentation into hundreds of generated folders.

See [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) for ownership rules and
[decisions/0002-grouped-proxy-rule.md](decisions/0002-grouped-proxy-rule.md) for the
accepted grouping decision.

For the exact clone location, execution order, required external artifacts, and output
destinations, follow [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Environment setup

TensorFlow support is targeted at Python 3.10-3.12. Python 3.13 is intentionally excluded
until the selected TensorFlow release supports it reliably.

### Local development

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,notebooks]"
pytest
```

### Google Colab

The Drive-backed project root remains:

```text
/content/drive/MyDrive/ProduceVision360
```

Install runtime dependencies and make the package importable:

```bash
pip install -r requirements.txt
pip install -e /content/drive/MyDrive/ProduceVision360
```

New code should use package imports:

```python
from producevision360 import config
from producevision360 import data
from producevision360 import features
```

The root-level files inside `src/` are compatibility shims for archived notebooks. New
training code must not add logic to those files.

## Workflow

### 1. Data preparation

Run notebooks under `notebooks/01_data_preparation/` in filename order, followed by the
required notebooks in `notebooks/02_baseline_preprocessing/`. Raw datasets, processed
images, archives, feature arrays, and generated CSV files stay in Google Drive.

### 2. Grouped protocol

The active grouped tools are available as package commands after installation:

```bash
pv360-grouped-protocol --help
pv360-leakage-gate --help
```

The accepted configuration is `configs/grouped_evaluation_v3.json`. Do not change the
approved thresholds without a new decision record and supporting audit evidence.

### 3. Training and selection

All model families must use the same grouped Training rows and grouped folds. Validation
is used only for the final registered-model comparison. Test is accessed once after the
model and preprocessing configuration are frozen.

The v2 models and results are archived evidence only. Their near-perfect frame-level
Validation results must not be reported as grouped-v3 or final Test performance.

## Quality checks

Run these before committing or starting a training job:

```bash
python -m compileall -q src
pytest
ruff check src tests
```

Required data checks include unique image paths, complete class coverage, zero
Training/Validation group overlap, valid fold IDs, zero cross-fold group overlap, and
augmentation-parent split consistency.

## Artifact policy

- Commit source, configuration, tests, documentation, decision records, compact JSON
  summaries, audit reports, and selected figures.
- Store raw/processed images, archives, feature matrices, embeddings, predictions,
  checkpoints, and production-sized models in Drive or an artifact store.
- Organize every model and result under its workflow ID; unversioned model directories
  are prohibited.
- Record checksums and metadata for externally stored artifacts.
- Never overwrite v2 evidence with grouped-v3 output.
- Never use Test metrics to choose a model or preprocessing configuration.

## Immediate path to grouped-v3 model training

1. Update `config.py` with a grouped-v3 runtime namespace without changing archived v2
   paths.
2. Make `data.py` read `final_evaluation_v3_grouped_manifest.csv`, select `final_split`,
   and expose the committed `fold_id` values.
3. Join every offline augmentation to its source parent and reject inconsistent splits.
4. Add manifest and lineage tests, then run them against the authoritative manifest.
5. Regenerate features and embeddings from grouped Training only.
6. Smoke-train one Logistic Regression fold and one MobileNetV2 head fold.
7. Launch the full registered-model training and grouped cross-validation runs.
8. Compare on grouped Validation, freeze the winner, and only then unlock Test.
