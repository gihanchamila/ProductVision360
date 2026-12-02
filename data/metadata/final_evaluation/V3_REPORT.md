# V3 Dataset Evidence and Phase 1 Decision

This report consolidates repository evidence for corrected V3 evaluation. It does not
present historical output as a newly executed V3 census. Large archives remain in the
existing Google Drive layout.

Evidence labels are **output** (saved notebook output), **metadata** (tracked JSON/log),
**code** (implemented behavior), **inference**, and **real-data check**.

## A. Existing preprocessing pipeline

1. `01_dataset_cleaning_audit.ipynb` extracts `fruits-360_100x100`, verifies every
   source image, records MD5 hashes/properties, fixes `Blackberry 4` to `BlackBerry 4`,
   and exports a cleaned archive. **Output + metadata.**
2. `02_label_encoding_and_split.ipynb` fits a 262-class `LabelEncoder`, then calls
   `train_test_split(..., test_size=0.20, random_state=42, stratify=label)` on individual
   source-Training images. It creates 110,913 Training and 27,729 Validation images;
   source Test remains 46,196. **Output + code.**
3. `03_image_resizing_and_standardization.ipynb` converts originals to RGB and resizes
   100 x 100 images to 224 x 224 with Pillow LANCZOS. **Output + metadata.**
4. `04_training_data_augmentation.ipynb` copies Validation/Test unchanged, balances
   Training classes to 787 images, and creates 95,281 children using flip, rotation,
   zoom, and brightness transforms. Its external `augmentation_manifest.csv` records
   each child and parent path. **Metadata + code.**
5. `05_image_preprocessing.ipynb` applies EXIF transpose and stores RGB uint8. Model
   input normalization is `[0,1]` for the custom CNN and `[-1,1]` for MobileNetV2.
   **Output + metadata.**
6. `06_hog_feature_engineering.ipynb` converts to grayscale 100 x 100 and extracts
   4,356 HOG values with 9 orientations, 8 x 8 pixels/cell, 2 x 2 cells/block, and
   L2-Hys. **Output + metadata.**
7. Archived v2 excludes 95,281 augmented files from CV, reuses stored HOG, adds a
   normalized 8 x 8 x 8 (512-value) HSV histogram, and fits `StandardScaler` and PCA
   inside each classical training fold. **Metadata + code.**

The all-in-one `03_data_preparation_pipeline.ipynb` implements the same logical stages
but has no saved outputs. It is code evidence, not proof of another completed run, and
must not be mixed with staged archives.

## B. Notebook and artifact evidence

- [`01_dataset_acquisition.ipynb`](../../../notebooks/01_data_preparation/01_dataset_acquisition.ipynb),
  cells 3-20: Kaggle source, paths, extraction, 262 classes, and a 7.2 GB ZIP output.
- [`02_dataset_audit_and_eda.ipynb`](../../../notebooks/01_data_preparation/02_dataset_audit_and_eda.ipynb),
  cells 13-32: 184,840 selected ZIP members (including directory entries), 184,838
  images, distributions, sampled properties, and zero corrupt images.
- [`03_data_preparation_pipeline.ipynb`](../../../notebooks/01_data_preparation/03_data_preparation_pipeline.ipynb):
  integrated source only; no saved outputs.
- All six [`02_baseline_preprocessing`](../../../notebooks/02_baseline_preprocessing/)
  notebooks, including source, saved text/DataFrame outputs, and figures.
- Stage summaries in [`results/outputs`](../../../results/outputs/) and completed logs
  in [`results/logs`](../../../results/logs/).
- [`dataset_info.json`](../../features/final_evaluation_v2/dataset_info.json): classes,
  split counts, processed shape, and archive hashes.
- Reusable [`data.py`](../../../src/producevision360/data.py),
  [`features.py`](../../../src/producevision360/features.py),
  [`classical.py`](../../../src/producevision360/classical.py), and
  [`census.py`](../../../src/producevision360/census.py).
- Archived v2 outputs in
  [`results/evaluation/final_evaluation_v2`](../../../results/evaluation/final_evaluation_v2/).

Important inconsistencies:

- Acquisition cells contain mixed runtime/Drive paths and output inconsistent with the
  corresponding expression. The EDA notebook displays output despite referring to an
  undefined `RUNTIME_DATASET_PATH`. These stale/mixed-run outputs are not authoritative.
- The exact upstream Fruits-360 release/commit was never recorded. The archive hash
  identifies the team snapshot, not its upstream version. **Unresolved.**
- The image-preprocessing execution log has an empty `stage_summary`, while notebook
  output and tracked `stage_summary.json` have completed counts. The log is incomplete.

## C. Consolidated dataset summary

| Finding | Value | Classification and source |
| --- | --- | --- |
| Source | Fruits-360, Kaggle `moltean/fruits`; later metadata links official GitHub | Acquisition output + dataset metadata |
| Snapshot version | Unknown | Unresolved; archive SHA-256 `17d422ab81d9364d4dbcf16767323ba4ed2ddda187fcc37cc60e7550ae5bc396` |
| Original images/classes | 184,838 / 262 | Audit output + cleaning metadata |
| Source partitions | Training 138,642; Test 46,196 | Cleaning output + metadata |
| Pipeline partitions | Training 110,913; Validation 27,729; Test 46,196 | Split output + metadata |
| Source dimensions/mode | 100 x 100; all 184,838 RGB | Cleaning metadata |
| Source format | JPEG in a 1,000-image sample | EDA output; full distribution requires real data |
| Processed shape | 224 x 224 x 3 RGB | Resize output + dataset metadata |
| Class-size range | Source Training 144-984; ratio 6.833 | Cleaning/split output + metadata |
| Labels | 262 explicit names and integer IDs | Label mapping + dataset metadata |
| Corrupt images | 0 | Complete cleaning output + metadata |
| Exact duplicates | 6 records; zero groups crossing source Training/Test | Cleaning output + metadata; rows external |
| Missing class folders | None after the case rename | Cleaning metadata |
| Augmentation | 95,281 Training-only children with parent lineage | Augmentation metadata + code |
| HOG | 4,356 values; 9, (8,8), (2,2), L2-Hys | HOG output + metadata |
| HSV | 512 normalized values from 8 x 8 x 8 bins | Package code |

There is no tracked complete near-duplicate count, physical-object/capture-session ID,
or full-archive source-format distribution.

## D. Data leakage and relationship findings

The legacy split is not object/group safe: it randomly stratifies individual source
Training frames. Fruits-360 was created by extracting frames from short videos of produce
rotating on a motor, so adjacent images are related rather than independent. Official
original-size documentation also says images for each object can be divided across
Training, Validation, and Test. Preserving historical Test therefore does not establish
unseen-object evaluation.

The prior audit reported that 78.1% of Test images shared a filename-series candidate
with Validation and, among those, 55.1% had a Validation frame within four indices. Its
example was `Validation/Almonds 1/r0_104_100.jpg` versus
`Test/Almonds 1/r0_103_100.jpg`. These are accepted as prior audit evidence but cannot be
reproduced from committed aggregate files; V3 must save its row-level report.

Archived Logistic Regression sequence-blocked CV is 0.864816 macro-F1 while random-frame
Validation is 0.998169. This supports optimism but does not quantify its exact cause.

There is no evidence that target labels enter model features, Validation/Test are
augmented, offline augmentation enters v2 CV, learned classical preprocessing is fit
outside folds, or Test is used for fitting/selection. The confirmed issue is related-frame
evaluation contamination, not target or fitted-preprocessor leakage. Splitting before
augmentation prevents parent-child leakage but does not prevent source-frame leakage.

## E. Existing functionality reuse

Retain label mapping, RGB conversion, resizing, HOG settings, HSV implementation,
model-specific CNN preprocessing, archive readers, fold-local classical pipelines, and
all v2 outputs as historical evidence. Reuse the augmentation manifest for lineage and
stored HOG after path mapping and spot checks.

Replace random-frame partitions and filename-order “sequence-blocked” folds with
group-disjoint partitions after defensible groups exist. Discover groups before
augmentation, then make children inherit the parent group. Do not regenerate 224 x 224
images or HOG unless mapping/spot checks fail, and do not repeat completed preprocessing
to satisfy a generic checklist.

## F. Census implementation assessment

The census is proportional as a read-only final-archive validator. It inventories only
embedded original-manifest rows (excluding augmentation), verifies readability, records
dimensions/formats/SHA-256, produces deterministic IDs/fingerprint, and reports exact
duplicates and label conflicts. This overlaps historical MD5 work but validates the final
three-partition processed archive rather than source Training/Test.

Its partition field is `pipeline_partition`, not `original_partition`, because Validation
derives from source Training. Rotation prefix, frame index, and size suffix remain
candidate evidence—not group IDs. Near-duplicate grouping is intentionally absent until
calibration. Real data must confirm manifest schema, hash/counts, processed properties,
exact duplicates, missing members, and filename parse coverage.

## G. Remaining real-data validation

1. Run census once against the known image archive and retain its four small outputs under
   `data/metadata/final_evaluation/` or the mirrored Drive path.
2. Export sequence-overlap rows with both paths, class, parsed fields, index distance, and
   rule version.
3. Inspect the six historical duplicate rows and any processed-archive duplicates.
4. Calibrate groups on stratified classes using visual review and similarity distributions.
   Do not choose a threshold from a desired model score.
5. Verify every augmented child maps to one parent and inherits one group.
6. Report class-by-group support, then choose a feasible fold count.

Minimal Colab execution:

```python
from pathlib import Path
from producevision360.census import write_outputs

drive = Path('/content/drive/MyDrive/ProduceVision360')
source = drive / 'data/processed/ProduceVision360_group_pipeline_images.zip'
output = drive / 'data/metadata/final_evaluation'
write_outputs(source, output, overwrite=False)
```

Verify identity first without loading the archive into memory:

```python
import hashlib

digest = hashlib.sha256()
with source.open('rb') as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b''):
        digest.update(chunk)
assert digest.hexdigest() == '17d422ab81d9364d4dbcf16767323ba4ed2ddda187fcc37cc60e7550ae5bc396'
```

## H. Refined proxy group methodology

1. Build one canonical row per original image; exclude `__aug_` children from discovery.
2. Parse class, rotation marker, frame index, and size suffix as candidate neighborhoods.
   Official docs say `r` means rotation and `r2` another axis; neither is an object ID.
3. Join augmentation children to parents from `04_augmentation_manifest.csv`.
4. Calibrate candidate boundaries on real images with visual review plus multiple image
   similarity representations. Record distributions and review the rule.
5. Version the evidence and rule; only then assign final group IDs.
6. Create outer partitions and inner folds with zero group overlap. Use
   `StratifiedGroupKFold` when class support permits; otherwise document a group-aware
   alternative. Select fold count from minimum class-level group support.
7. Assert zero group/accepted-duplicate overlap, complete lineage inheritance, and class
   balance before training.

This follows the [Fruits-360 capture paper](https://real-j.mtak.hu/23042/1/Acta%20Info%202018_10-1.pdf#page=31),
official [filename and object-split documentation](https://github.com/fruits-360/fruits-360-original-size/blob/main/README.md),
scikit-learn [group-aware CV guidance](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data),
and its [data-leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

## I. Updated V3 roadmap

1. Preserve historical evidence; retain corrected census/tests and this evidence map.
2. In one Drive run, verify hash, run census, and export relationship/lineage audits.
3. Review similarity distributions; approve and version a grouping rule.
4. Assign groups, select feasible folds, generate one shared split/fold manifest, and test
   group/duplicate/lineage invariants.
5. Map existing HOG and images to the new manifest; regenerate only failed mappings.
6. Repeat six-model selection under the grouped protocol, lock selection, and compare V3
   with archived v2. Do not train fully until split validation passes.

| Supervisor requirement | Evidence/task |
| --- | --- |
| Explain proxy IDs | Versioned rule plus calibration report |
| Keep related images apart | Group, duplicate, near-duplicate, and lineage assertions |
| Preserve class balance | Group-stratified splitting and per-fold class report |
| Prevent preprocessing/tuning leakage | Fold-local pipelines and grouped protocol |
| Compare old/new evaluation | Immutable v2 artifacts versus grouped V3 metrics |
| Literature support | Capture paper, official dataset docs, sklearn guidance |

## J. Final verdict and next task

Established: scale/labels, source and pipeline counts, integrity/dimensions, case repair,
six-stage preprocessing, augmentation lineage design, feature settings, fold-local
classical preprocessing, and legacy related-frame contamination.

Uncertain: upstream release, six duplicate-row details, complete processed formats,
defensible object/session groups, near-duplicate thresholds, class-level group support,
and final fold count.

Phase 1 is acceptable as a foundation after the census terminology correction, without
claiming completed real-data V3 validation. Group-manifest schema, invariant checks, and
lineage joins can proceed now; grouping rule, folds, and partitions require Drive checks.

**Exact next task:** run census once in Drive, then save the row-level candidate-
relationship and augmentation-parent audit used to calibrate—but not assign—groups.
