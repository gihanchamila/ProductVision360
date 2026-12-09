# Direct RGB Classical-Model Ablation Plan

## Current status and scope

This directory is the home for a controlled **V2 HOG+HSV versus direct-RGB ablation**.
The primary single-notebook execution paths are now
`notebooks/IT25100025_Logistic_Regression.ipynb` and
`notebooks/IT25102112_Linear_SVM.ipynb`. Each runs or recovers leakage-safe
cross-validation, reports the fixed direct-RGB representation and PCA-width tuning
variants, freezes the CV winner, refits the selected transformation and classifier on all
Training rows, evaluates Validation, and writes a complete V2-style model summary. Neither
notebook materializes or evaluates Test.

Notebooks 00-04 remain as verification, shared-transformation, and classifier-specific
audit components. They are retained for provenance and recovery; a user running the
Logistic Regression or Linear SVM experiment should use its contributor-named complete
notebook rather than manually chaining the earlier phase notebooks.

The experiment is deliberately limited to the three V2 classical classifiers:

- Logistic Regression;
- Linear SVM;
- Random Forest.

MobileNetV2, ResNet50, and EfficientNet-B0 are not new experimental targets. Their saved V2 models already accept `224 x 224 x 3` RGB tensors and apply model-specific ImageNet preprocessing before frozen pretrained backbones. Their existing results may be shown as contextual benchmarks, but retraining them would not test removal of HOG and HSV.

V2 is the exclusive methodological reference. V3 code, notebooks, metadata, and reports are outside this experiment and must not be imported, modified, or used to redefine the protocol.

Only an **existing preprocessed image artifact** may supply RGB model inputs. The raw Fruits-360 archive and directly extracted raw files are provenance evidence only: they must not be opened by the RGB training/evaluation workflow, used to reconstruct a missing processed archive, or used as a fallback. No new cleaning, splitting, relabeling, resizing archive, or dataset-preparation pipeline is permitted.

Evidence labels used below:

- **Verified**: supported directly by repository code, executed notebook output, saved metadata, predictions, or serialized models.
- **Recommendation**: proposed design for the new experiment.
- **Approval required**: a decision that must be accepted before implementation.
- **Unresolved**: cannot be proved from the lightweight repository clone alone and must be checked against controlled Google Drive artifacts.

### Phase 1 implementation status

The following files now implement the approved initial phase:

- notebooks/00_verify_feasibility.ipynb mounts Drive, verifies the two eligible
  processed-source routes, reconciles the exact saved V2 subset/folds, verifies a direct-RGB
  fixture, runs the 2,048-row transformation-only benchmark, and optionally runs one full
  fold-0 PCA-512 pilot after review;
- src/rgb_workflow.py provides strict archive/manifest/mapping/fold verification, native
  100 or deterministic LANCZOS fallback loading, uint8 HWC flattening, disk-backed scaling,
  independent randomized-PCA fits, resource records, and checksummed artifact reuse;
- `../../tests/test_rgb_ablation_phase1.py` exercises these contracts with synthetic data and
  does not access the real dataset.

Repository evidence verifies the historical V2 methodology and expected identities. The
Google Drive archives and external train_subset_manifest.csv are not present in this
lightweight workspace, so neither dataset route nor RGB PCA feasibility is marked verified.
Those decisions remain pending execution in Google Colab Free.

The notebook fails closed. It selects staged_100_native only after the preferred archive
passes integrity, all-image RGB/shape, exact class mapping, path/label, and split checks
against the authoritative V2 manifest. Otherwise it selects v2_224_resize only when the
processed V2 archive matches its committed SHA-256. If the authoritative archive or saved
V2 subset/fold manifest is absent, execution stops; Phase 1 does not reconstruct either.

Fixed conditions are V2 samples, labels, partitions, saved folds, seed 42, classifier
families, candidate generation, candidate budgets, macro-F1 selection rule, metrics, and
independently fitted fold-local scaler/PCA boundaries. Future RGB experiments must
independently determine scaler statistics, PCA components, candidate PCA width where V2
tuned it, classifier hyperparameters, fitted weights, and performance. Historical V2
winners are evidence, not RGB defaults.

Calculated array payloads for the 2,048-row benchmark are 58.59 MiB for uint8 RGB and
234.38 MiB for each float32 scaled/working map. A complete 20,960-row fold requires about
599.67 MiB uint8 plus two 2.34-GiB float32 maps; the PCA-512 float32 basis is about
58.59 MiB and its training projection about 40.94 MiB. The two float32 maps are necessary
because sklearn PCA with copy=False may overwrite its input and every PCA width must be
an independent fit. These are calculated storage payloads, not peak-RAM or runtime
measurements. Colab must supply the latter.

### Complete classical-workflow status

The consolidated Logistic Regression and Linear SVM notebooks implement their exact V2
candidate grids, final Training fit, Validation evaluation, serialization, latency
measurement, error analysis, and V2-shaped reporting in one runnable file. Linear SVM uses
decision-function scores for top-3 evaluation. Selection remains based only on Training
CV; Validation does not select or retune either model, and Test access remains prohibited.

The executed Phase 1 notebook saved in this workspace directly verifies:

- native staged 100 x 100 RGB source SHA-256
  `29a8d38284ed39ce201bb86b72fc812dc6dd310a3a70091fe949ea02d20fc29f`;
- all 184,838 images audited as RGB, exact 262-class mapping, and split counts
  110,913 / 27,729 / 46,196;
- exact V2 alignment: 51,667 final rows, 26,200 CV rows, and five 5,240-row folds;
- the 30,000-value uint8 HWC fixture;
- the 2,048-row benchmark: peak process RSS 1.283 GiB and randomized-PCA times
  9.25 / 17.66 / 18.09 seconds at 128 / 256 / 512 components.

That saved notebook's decision output still records the full-fold pilot as incomplete. The
reported later pilot result (approximately 8.09 GiB peak RSS, 391.94 seconds, and 95.80%
PCA-512 explained variance) is therefore not promoted to repository-verified evidence from
the notebook output alone. Notebook 01 verifies the actual Drive pilot report, row manifest,
estimator configuration, and artifact hashes before any reuse. A stale decision flag is
reported but cannot substitute for—or invalidate—valid pilot artifacts.

Implemented Phase 2 files:

- `notebooks/01_shared_pca.ipynb`: verifies Phase 1 evidence, constructs one ordered
  26,200-row uint8 cache, sequentially fits each fold's shared scaler and independent
  PCA-128/256/512 objects, transforms train/held-out rows, and publishes completed
  checksummed fold bundles. A pilot that passes identity/integrity checks but fails the
  production numerical fixture is recorded as rejected and PCA-512 is refitted; the
  tolerance is not weakened to force reuse;
- `notebooks/02_logistic.ipynb`: research-oriented exact four-candidate V2 LR grid,
  fold inventory, formatted results, automatic selection, and CV diagnostics;
- `notebooks/03_svm.ipynb`: exact six-candidate V2 OVR LinearSVC grid;
- `notebooks/04_forest.ipynb`: exact deterministic four-draw V2 RF search at PCA-128;
- `notebooks/IT25100025_Logistic_Regression.ipynb`: complete direct-RGB Logistic
  Regression run and `IT25100025_logistic_regression` artifact namespace;
- `notebooks/IT25102112_Linear_SVM.ipynb`: complete direct-RGB one-vs-rest Linear SVM
  run and `IT25102112_linear_svm` artifact namespace;
- `notebooks/IT25101896_Random_Forest.ipynb`: complete direct-RGB constrained Random
  Forest run and `IT25101896_random_forest` artifact namespace;
- `src/rgb_workflow.py`: Phase 1 verification plus Phase 2 transformation, staging,
  resumable fold checkpoints, metric calculation, and automatic selection logic;
- `../../tests/test_rgb_ablation_phase2.py`: synthetic fold, leakage-boundary,
  transformation, candidate, selection, and notebook-scope tests.

Each classifier notebook integrity-checks Drive artifacts once, stages only its required
projections to ephemeral Colab storage, and then reuses those local arrays. It cannot fit
scalers/PCA or load images. Selection is automatic by maximum mean five-fold macro-F1,
with original candidate order as the deterministic exact-tie rule. Historical V2 winners
are never inserted as RGB winners.

The CV-only snapshot is preserved as cv_model_summary.json. After successful final
execution, model_summary.json contains the Validation metrics, numeric-variant accuracy,
Training time and breakdown, batch-1/batch-64 latency, serialized size/path, preprocessing
details, and explicit leakage controls. The final transformation is disk-backed and
checksummed, but its randomized-PCA fit is still one atomic sklearn operation; Colab Free
resource availability can therefore still cause a run to stop without publishing a
partial final transformer.

## 1. Research background and objective

V2 compares handcrafted HOG+HSV representations with frozen ImageNet representations on a 262-class Fruits-360 snapshot. The proposed experiment isolates a narrower question:

> For each V2 classical classifier, how does a direct flattened RGB-pixel representation perform relative to V2's HOG+HSV representation when labels, original-image samples, cross-validation folds, final-fit samples, classifier family, tuning budget, random seed, and evaluation protocol are held as constant as technically possible?

The experiment does not test a new classifier, a new dataset, new augmentation, learned image features, object detection, segmentation, or real-store deployment. Its contribution is a controlled representation ablation within the historical V2 frame-level protocol.

The intended comparison is:

- **Experiment A (historical V2):** 4,356-dimensional grayscale HOG plus a 512-dimensional HSV histogram, followed by `StandardScaler`, randomized PCA, and one of the three classical classifiers.
- **Experiment B (proposed):** use the staged, cleaned and split 100 x 100 RGB artifact directly if its current availability and exact identity correspondence with V2 are validated; otherwise deterministically resize the authoritative processed 224 x 224 RGB image to 100 x 100 at model input. In either case, flatten to 30,000 row-major HWC values and pass them through the same scaler/PCA/classifier families.

No direction of improvement is assumed.

## 2. V2 codebase investigation findings

### 2.1 Authoritative implementation

The canonical V2 implementation is in:

- `src/producevision360/config.py` — seed, paths, data budgets, HOG/HSV settings, model registry, search spaces, metrics, and selection policy;
- `src/producevision360/data.py` — archive access, manifest validation, deterministic sample selection, and fold construction;
- `src/producevision360/features.py` — HOG recreation, HSV histogram, feature storage, and manifest-aligned materialization;
- `src/producevision360/classical.py` — sklearn pipelines, resumable searches, final fits, serialization, and raw-image latency;
- `src/producevision360/cnn.py` — frozen pretrained backbones, embeddings, head tuning, and exported RGB models;
- `src/producevision360/evaluation.py` — metrics, per-class analysis, timing, plots, experiment records, and JSON utilities;
- `src/producevision360/comparison.py` — validation-only selection, selection lock, Test unlock, and Test evaluation;
- `docs/v2_methodology.md` — evidence-based reconstruction of the implemented V2 workflow.

The archived V2 notebook workflow is in `notebooks/03_evaluation/archive_v2_frame_level/`. The current package modules and namespaced `final_evaluation_v2` artifacts take precedence over older non-namespaced records.

### 2.2 Verified V2 classical pipeline

All three serialized classical models contain this fitted structure:

```text
StandardScaler(with_mean=True, with_std=True)
  -> PCA(svd_solver="randomized", random_state=42)
  -> classifier
```

Direct inspection of the saved joblib files verified an input width of 4,868 for every classical pipeline. Logistic Regression and Linear SVM use 512 fitted PCA components; Random Forest uses 128.

| Model | V2 classifier details | V2 selected setting |
| --- | --- | --- |
| Logistic Regression | `LogisticRegression`, L2, `lbfgs`, no class weights, `max_iter=1000`, seed 42 | `C=0.1`, PCA 512 |
| Linear SVM | `OneVsRestClassifier(LinearSVC)`, squared hinge, L2, no class weights, `max_iter=5000`, `tol=1e-3`, OVR `n_jobs=2`, seed 42 | `C=0.01`, PCA 512 |
| Random Forest | bootstrap forest, `n_jobs=2`, seed 42; constrained for Colab memory | 100 trees, depth 35, leaf 4, `max_features=0.1`, PCA 128; final `max_samples=20,960` |

The serialized models were created with sklearn 1.6.1. Local inspection under sklearn 1.9.1 produced expected version-mismatch warnings; implementation and inference should use the recorded compatible environment rather than silently resaving the artifacts.

### 2.3 Verified V2 feature representation

HOG is generated by opening the stored 224 x 224 RGB image, converting it to grayscale, and internally resizing it to 100 x 100 with Pillow LANCZOS. It then uses 9 orientations, 8 x 8 pixels per cell, 2 x 2 cells per block, and L2-Hys normalization. It produces 4,356 values.

HSV operates on the stored 224 x 224 RGB array without an additional spatial resize. It uses OpenCV RGB-to-HSV conversion and a normalized 8 x 8 x 8 joint histogram with ranges H `[0,180)` and S/V `[0,256)`. It produces 512 values. V2 concatenates HOG followed by HSV for 4,868 total values.

The representations therefore have an inherent, verified resolution difference: the V2 shape descriptor sees grayscale 100 x 100 pixels and the V2 colour histogram summarizes HSV values from 224 x 224 pixels. The proposed direct representation uses 100 x 100 RGB. It matches HOG's spatial size but neither HOG's grayscale transformation nor HSV's spatial size; this must remain explicit in interpretation.

Feature artifacts are stored as float16 and converted to float32 when loaded. The executed data-preparation notebook verified exact image/HOG path and label alignment for all 184,838 original images.

### 2.4 Verified V2 sample and validation protocol

- Global random seed: 42.
- CV pool: exactly 100 original Training images per class, 26,200 rows total.
- CV: five saved folds, each holding out 20 images per class or 5,240 rows.
- Final classical fit: up to 200 original Training images per class, 51,667 rows total.
- Classical augmentation: none in CV and none in final fitting.
- Validation: all 27,729 original Validation images.
- Test: all 46,196 original Test images, opened only after a validation-only selection lock in the V2 comparison workflow.

`data.build_train_subset` first sorts Training rows stably, uses `numpy.random.default_rng(42)` to select up to 200 rows per class, naturally orders the selected filenames, chooses 100 sequence-spread rows, and divides those rows into five blocks. This reduces adjacent-frame leakage relative to random frame CV, but it is not physical-object group CV.

### 2.5 V2 results relevant to this ablation

The following values are supported by current namespaced summaries, saved prediction arrays, and `group_model_comparison/test_results.csv`:

| Model | CV macro-F1 mean +/- SD | Validation macro-F1 | Test macro-F1 | Test weighted F1 | Test top-3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.864816 +/- 0.037707 | 0.998169 | 0.959631 | 0.960251 | 0.985150 |
| Linear SVM | 0.833547 +/- 0.033963 | 0.994488 | 0.950706 | 0.951163 | 0.980258 |
| Random Forest | 0.642036 +/- 0.084335 | 0.962449 | 0.843601 | 0.842960 | 0.915555 |

The very high frame-level Validation scores and substantially lower sequence-spread CV/Test scores must not be treated as interchangeable estimates.

### 2.6 Verified V2 artifact conflict

`results/evaluation/final_evaluation_v2/group_model_comparison/final_selection.json` contains older ResNet50 and EfficientNet-B0 rows than their current model summaries, predictions, and saved Keras heads. The selected Logistic Regression result is unchanged, but the lock is not an exact snapshot of every current CNN artifact. Consequently:

- use current namespaced classical model summaries, CV tables, and saved predictions for this ablation;
- retain the selection lock as provenance for the historical Test gate;
- do not claim its CNN rows are identical to the current CNN artifacts;
- do not use provisional `best_available_model.json`, which omitted Linear SVM.

This conflict does not invalidate the three classical HOG+HSV reference rows used here.

## 3. Existing preprocessed dataset analysis

### 3.1 Location and identity

The V2 configuration expects controlled Google Drive storage under:

```text
/content/drive/MyDrive/ProduceVision360/
```

Two different processed artifacts are relevant:

```text
data/processed/IT25101958_label_encoding.zip
data/processed/ProduceVision360_group_pipeline_images.zip
```

The staged preprocessing notebook defines `IT25101958_label_encoding.zip` as the output of cleaning, class encoding, and the deterministic Training/Validation split. The next staged notebook explicitly consumes that archive as its input to 224 x 224 resizing. The resize stage's executed summary is therefore strong historical evidence that the 100 x 100 archive was created and usable when the staged workflow ran. The lightweight repository does not contain the large ZIP, its checksum, or an execution log proving that it remains in Drive today. Its **current physical availability and digest are unresolved**, not verified facts.

The integrated V2 archive is the checksum-verified fallback and the artifact consumed by the final V2 feature workflow. Its committed SHA-256 is:

```text
17d422ab81d9364d4dbcf16767323ba4ed2ddda187fcc37cc60e7550ae5bc396
```

The new experiment must reject a fallback 224 archive with a different digest unless a separately approved provenance review explains the change. If the staged 100 archive exists, its digest must be computed and frozen before use; there is no committed expected digest to assume.

### 3.2 Evidence-ranked inventory of existing processed artifacts

Available has two meanings here. The repository verifies that an artifact was defined and, where saved downstream output exists, historically produced/consumed. Large ZIPs are excluded from Git, so **current physical availability means presence in controlled Google Drive storage and remains unresolved until the approved pre-fit audit**.

| Existing artifact | Verified contents and operations | Resolution / representation | HOG or HSV already applied? | V2 alignment and model suitability | Current evidence / decision |
| --- | --- | --- | --- | --- | --- |
| `IT25100025_dataset_cleaning_audit.zip` | Integrity audit, corrupt-image check, exact-duplicate audit, and Test-folder case correction; byte-copied images | 100 x 100 RGB images; 138,642 source Training and 46,196 Test | No | Preprocessed, but lacks V2's encoded mapping and 110,913/27,729 Training/Validation partition. Using it would require repeating a dataset split, which is prohibited | Historically produced input to label stage; **not eligible as model input** |
| `IT25101958_label_encoding.zip` | All cleaning-stage operations plus alphabetical IDs and the seeded, stratified 80/20 split; files hard-linked or copied without pixel re-encoding | 100 x 100 RGB images; 110,913 Training, 27,729 Validation, 46,196 Test | No | Best potential match: correct classes, counts, mapping, partitions, and native pixels; suitable for flattened RGB plus scaler/PCA for LR, SVM, and RF if exact identity reconciliation passes | Historically produced/consumed; Drive presence and digest unresolved; **preferred candidate** |
| `IT25102050_image_resizing_standardization.zip` | Label-stage data converted to RGB, resized with Pillow LANCZOS, and JPEG-saved at quality 95/subsampling 0 | 224 x 224 RGB images; same three original splits | No | Strong split/mapping match and no augmentation, but 150,528 values/image. Suitable only with input-time 100 resize or substantially heavier PCA | Historically produced input to augmentation stage; current presence/digest unresolved; secondary evidence, not preferred over the authoritative V2 archive |
| `IT25100874_data_augmentation.zip` | Previous 224 images plus 95,281 seeded Training augmentations; Validation/Test unchanged | 224 x 224 RGB images; 206,194 Training files including augmentation | No | Original rows could be filtered, but the mixed archive creates avoidable sample-selection risk and offers no advantage | Historically produced; **not selected** |
| `IT25101896_image_preprocessing.zip` | EXIF transpose, RGB conversion, and image re-save over the augmented archive; `[0,1]` and MobileNet transforms are demonstrated functions, not stored normalized RGB arrays | 224 x 224 RGB images, including augmented Training | No | Additional re-encoding and mixed augmented rows are unnecessary differences; not the authoritative classical V2 input | Defined as HOG-stage input; **not selected** |
| `IT25102112_hog_feature_engineering.zip` | Grayscale 100 x 100 HOG extraction into sharded 4,356-value vectors | HOG feature arrays, not RGB images | **HOG yes; HSV no** | Incompatible with the direct-RGB research condition | Executed summaries verify creation; **excluded** |
| `ProduceVision360_group_pipeline_images.zip` | Integrated cleaned/split 224 pipeline image archive, including augmented Training files; V2 original-image manifest selects only originals | 224 x 224 RGB uint8 images | No. V2 HOG and HSV are derived later and do not modify these images | Checksum-verified, authoritative V2 image artifact. Exact originals/folds can be selected; suitable for all three classifiers after deterministic input-time 100 resize | Controlled-storage restoration required; **authoritative fallback** |
| V2 HOG/HSV feature caches | 4,356 HOG plus 512 HSV values aligned to V2 manifests | 4,868 handcrafted values | **Both yes** | Historical comparison input only, not a source for the RGB condition | Read-only V2 evidence; **excluded as RGB input** |

The inventory yields no evidence for any other processed 100 x 100 RGB archive with the final V2 mapping and partitions. In particular, the integrated pipeline's temporary 100 x 100 split directory was deleted after 224 resizing and was not exported. Therefore, the label-encoding ZIP is the only eligible native-100 candidate, not merely the lowest-RAM choice.

### 3.3 Verified dataset facts

| Property | Value |
| --- | ---: |
| Classes | 262 |
| Released/source Training images | 138,642 |
| V2 Training originals | 110,913 |
| V2 Validation originals | 27,729 |
| V2 Test originals | 46,196 |
| Original images total | 184,838 |
| Offline-augmented Training files | 95,281 |
| Staged label/split image shape | 100 x 100 x 3 RGB (historically evidenced; current ZIP availability unresolved) |
| Final V2 stored image shape | 224 x 224 x 3 RGB uint8, range 0-255 |
| Source image shape | 100 x 100 RGB |
| Invalid/corrupt images | 0 |
| Exact-duplicate records | 6 records in 3 groups |

The label mapping is alphabetical, integer, non-ordinal, and contiguous from 0 to 261. Its committed copy is `results/outputs/IT25101958_label_encoding/label_mapping.json`; the image archive contains the pipeline mapping and split manifest. The one recorded case correction is source Test folder `Blackberry 4` to `BlackBerry 4`.

### 3.4 Dataset construction

The source Training partition was divided with:

```python
train_test_split(
    source_train,
    test_size=0.20,
    random_state=42,
    stratify=encoded_label,
)
```

The cleaning audit found all 184,838 source images readable, RGB, and exactly 100 x 100. It copied the image tree without re-encoding pixels and corrected the recorded Test-folder case mismatch. The label/split stage sorted the samples, fitted the alphabetical label mapping, applied the seeded stratified split above, and placed files into `Training`, `Validation`, and `Test` using hard links or `shutil.copy2`. It did not resize, normalize, augment, convert colour space, or re-encode the images. Its embedded `encoded_split_manifest.csv` and label mapping are the evidence required for identity comparison.

The following resize stage converted those staged originals to RGB and resized them from 100 x 100 to 224 x 224 using Pillow LANCZOS. JPEGs were saved at quality 95 with subsampling 0. Upscaling standardized the CNN tensor shape but did not create new visual detail.

Offline augmentation balanced every Training class to 787 images using seeded horizontal flip, `RandomRotation(0.10)`, `RandomZoom(0.10)`, and `RandomBrightness(0.15)`. Validation and Test were not augmented. The classical V2 workflow used the original-image manifest and excluded these generated files.

### 3.5 Dataset selection and reuse rule

The preferred source is the existing `IT25101958_label_encoding.zip`, but only if Drive presence, archive integrity, all-image 100 x 100 RGB status, and exact correspondence with V2 are established. Compare its embedded manifest and mapping against the final V2 manifest by image identity/path, class name, encoded label, and split; counts or matching seeds alone are insufficient. If they match, reuse the exact V2 sample selection and fold assignments and load the 100 x 100 images directly. This choice is based first on preprocessing and identity consistency, then on information preservation and computational benefit.

If the staged archive is absent or fails exact reconciliation, use only the checksum-verified `ProduceVision360_group_pipeline_images.zip`, select original rows through the V2 manifest, and apply deterministic Pillow LANCZOS 224 -> 100 resizing at input time. Do not fall back to the raw archive, the pre-split cleaning ZIP, an augmented/canonicalized staged ZIP, or regeneration. Do not permanently store resized images. Both eligible routes produce 30,000 RGB values; the protocol must record which route was used so direct-native and downsampled RGB are never described as identical.

The selection is fail-closed: if neither eligible processed artifact is present and verifiably aligned, implementation stops and reports the missing controlled artifact. Lower RAM use is not permission to select a less comparable dataset.

The selected source route is global for the experiment: Logistic Regression, Linear SVM, and Random Forest must use the same archive, sample identities, row order, and RGB cache. Dataset choice cannot vary by classifier or be revisited after observing feasibility timings or predictive scores. All three accept numeric PCA projections, so dataset suitability differs through shared preprocessing/PCA cost, not classifier-specific image requirements.

## 4. Research questions and hypotheses

### 4.1 Questions

1. For Logistic Regression, does direct RGB change sequence-spread CV macro-F1 relative to V2 HOG+HSV under the matched V2 protocol?
2. Does the same representation change affect Linear SVM and Random Forest similarly?
3. How do representation changes affect class-wise precision, recall, F1, and confusion patterns, especially visually similar color/variety classes?
4. What are the costs in feature preparation time, final-fit time, end-to-end inference latency, peak memory, serialized size, and storage?
5. Do conclusions from sequence-spread CV agree with frame-level Validation and released Test results?

### 4.2 Hypotheses

For each classifier independently:

- **H0:** matched direct-RGB and V2 HOG+HSV performance have no systematic difference.
- **H1:** matched direct-RGB and V2 HOG+HSV performance differ.

The hypotheses are two-sided. No claim that HOG+HSV or direct RGB is superior will be made before results exist.

The primary endpoint is macro-F1 on the shared five-fold CV protocol. Accuracy, macro precision/recall, weighted F1, top-3 accuracy, class-wise results, Validation, and Test are secondary. Resource metrics are engineering outcomes, not substitutes for predictive performance.

## 5. Model selection and feasibility analysis

### 5.1 Included models

The actual V2 registry and serialized artifacts verify the requested corresponding models:

- `logistic_regression`;
- `linear_svm`;
- `random_forest`.

No additional classifier is needed to preserve a six-model count. Adding one would confound the representation ablation.

### 5.2 Verified resolution chain

Repository implementation and executed stage summaries establish the following chain:

| Stage | Resolution/channels | Evidence | Meaning for this study |
| --- | --- | --- | --- |
| Fruits-360 snapshot | 100 x 100 RGB | cleaning summary reports only width/height 100 and RGB for 184,838 images | Native source resolution |
| V2 stored image archive | 224 x 224 RGB uint8 | resize/preprocessing summaries and `dataset_info.json` | Common archive consumed by V2 |
| V2 HOG input | 100 x 100 grayscale | `features.hog_from_rgb`: processed RGB -> grayscale -> LANCZOS resize | Shape branch does not directly consume 224 spatial samples |
| V2 HSV input | 224 x 224 RGB converted to HSV | `features.hsv_histogram` has no resize | Colour branch summarizes the stored resolution |
| V2 classical input | 4,356 HOG + 512 HSV = 4,868 float32 values | configuration, feature loader, saved pipelines | Input to scaler/PCA, not raw pixels |

The staged workflow provides a distinct, scientifically preferable 100 x 100 candidate: `data/processed/IT25101958_label_encoding.zip`. Its construction, intended path, unmodified-pixel copy behavior, embedded manifest, and historical consumption by the completed resize stage are verified from implementation and saved outputs. Its present Drive availability and checksum are not verified from this clone. The integrated pipeline, by contrast, deleted its temporary 100 x 100 split directory after creating the final archive and exported only the 224 images. Therefore, do not assume that the final integrated archive contains retained 100 x 100 originals, and do not mix staged and integrated intermediates without exact identity reconciliation.

### 5.3 Direct-RGB resolution alternatives

| Criterion | Option A: direct 100 x 100 RGB (preferred) | Option B: stored 224 x 224 RGB |
| --- | --- | --- |
| Values/image | 30,000 | 150,528 |
| Preferred source | Load the validated staged 100 x 100 label/split archive directly; if unavailable or non-identical, decode the verified 224 archive and resize once with pinned Pillow LANCZOS | Decode verified 224 archive and flatten HWC |
| V2 spatial relationship | Matches HOG's internal 100 x 100 size, but retains three colour channels | Matches HSV's source resolution |
| Information | Native route preserves the retained audited 100 x 100 pixels; fallback removes interpolated 224 samples but cannot reconstruct native pixels | Retains every stored value, although 224 images were upscaled from 100 and JPEG-saved |
| New operation | None for validated staged images; deterministic input-time resize for fallback; no permanent dataset | None |
| Main validity issue | Staged and integrated pipelines require exact sample/split reconciliation; fallback RGB resize is not identical to either native 100 images or HOG's grayscale-then-resize path | PCA implementation is likely to differ from V2 because of resource limits |
| Colab-Free outlook | Randomized PCA appears plausible with memory mapping; must be benchmarked | Full randomized PCA is not credible under standard free-tier memory; IPCA is bounded-memory but very CPU-heavy |
| Implementation | Moderate and close to V2 | Considerably more batching/checkpoint logic |

The staged 100 x 100 archive is not the unaudited raw ZIP: it follows cleaning, the case correction, label encoding, and the seeded split, and contains the manifest needed for reconciliation. It is the primary recommendation if those identities match V2 exactly. Its pixels precede the 100 -> 224 LANCZOS/JPEG step seen by V2 HOG+HSV, so the comparison intentionally tests direct native-resolution RGB rather than the exact same pixel artifact. The fallback 224 -> 100 route retains the V2 archive as the common artifact but introduces a second resampling. Neither route may be claimed to recover pixel-identical original images from the other.

The fallback resize is scientifically defensible only as a declared representation operation: the verified 224 archive is V2's exact processed image source, the images were themselves upscaled from 100, the new 30,000-value input matches HOG's spatial size, and dimensionality drops by about 5.02 times. It is not scientifically neutral. LANCZOS downsampling can alter RGB values and colour distributions, while V2 HSV summarizes all 224 pixels; conclusions must therefore concern the complete direct-RGB pipeline rather than “removal of HOG/HSV alone.”

Approximate matrices (GiB, excluding copies and SVD workspaces) are:

| Matrix | Rows | 100 RGB uint8 / float32 | 224 RGB uint8 / float32 |
| --- | ---: | ---: | ---: |
| CV pool | 26,200 | 0.732 / 2.928 | 3.673 / 14.692 |
| One CV training fold | 20,960 | 0.586 / 2.342 | 2.938 / 11.754 |
| One held-out fold | 5,240 | 0.146 / 0.586 | 0.735 / 2.938 |
| Final Training subset | 51,667 | 1.444 / 5.774 | 7.243 / 28.973 |
| Validation | 27,729 | 0.775 / 3.099 | 3.887 / 15.549 |
| Test | 46,196 | 1.291 / 5.163 | 6.476 / 25.905 |

A float32 PCA-512 basis is about 0.057 GiB at 100 x 100 versus 0.287 GiB at 224 x 224. The pixel dimension and dominant linear-algebra work fall by a factor of approximately 5.02 with Option A. These are mathematical estimates, not measured Colab consumption.

### 5.4 PCA alternatives and comparability

| PCA strategy | V2 comparability | Feasibility assessment | Decision |
| --- | --- | --- | --- |
| Canonical in-memory randomized PCA, independently fit at 128/256/512 | Exact estimator/fit strategy | 100 RGB may exceed RAM through copies; 224 RGB is infeasible | Benchmark reference only |
| Randomized PCA with a writable float32 memory map, bounded conversion, `copy=False`, seed 42, independently fit at each width | Same scaler/PCA definitions and mathematical target; changed data movement/mutation behavior requires parity testing | Plausible for 100 RGB; final 5.774-GiB map is borderline but far smaller than 224 | **Preferred** |
| IncrementalPCA independently fit at 128/256/512 | Component budgets match, algorithm and batch-order approximation differ | Bounded RAM but repeated SVD cost remains high | Contingency requiring approval and sensitivity study |
| IncrementalPCA-512 with 128/256 prefixes | Algorithm differs and prefixes are not guaranteed to match independent fits | Lowest repeated transform cost | Last resort; not the primary plan |

V2 uses independently fitted `PCA(svd_solver='randomized', random_state=42)` inside every fold. Therefore, a shared PCA-512 prefix is not treated as numerically equivalent to independent PCA-128/256 fits. The preferred design fits each distinct fold/width transformation once and shares that exact result only across classifiers/candidates that have identical training indices and transformer parameters. This removes redundant work without changing the intended PCA fit.

For 100 RGB, scaling remains `StandardScaler(with_mean=True, with_std=True)`. A disposable float32 memory map allows full `fit` and in-place `transform`; `partial_fit` is a contingency, not the default. A representative fixture must establish scaler statistics and transformed-value parity with the canonical V2-style pipeline. Scikit-learn documents `partial_fit` as online mean/std computation for cases where full fitting is infeasible, but its different accumulation order would be disclosed ([StandardScaler 1.6.1](https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.StandardScaler.html)).

Randomized PCA has work approximately proportional to repeated matrix products involving `n x d x k`; exact wall time depends heavily on BLAS and randomized-SVD iterations. Memory mapping reduces resident input memory but does not make PCA incremental. IncrementalPCA has memory on the order of `batch_size * n_features`, but introduces repeated SVDs and an approximation ([IncrementalPCA 1.6.1](https://scikit-learn.org/1.6/modules/generated/sklearn.decomposition.IncrementalPCA.html)). No runtime claim is experimentally validated yet.

### 5.5 Recommendation and Colab-Free feasibility gate

**Recommendation requiring approval:** prefer the existing staged 100 x 100 RGB archive after exact availability and identity validation; otherwise use the checksum-verified 224 archive with deterministic Pillow LANCZOS resizing to **100 x 100 RGB at model input**. Flatten to 30,000 HWC values and retain independently fitted V2 randomized PCA widths. This is a theoretically justified recommendation, not an experimentally validated feasibility decision. It is preferred because 100 x 100 is the native capture size and HOG's internal spatial size, while the 5.02-fold dimensional reduction makes preserving V2's PCA method substantially more credible than the 224/IPCA plan.

The resulting pipeline is:

```text
validated staged RGB uint8 [100,100,3]
  OR verified stored RGB uint8 [224,224,3]
     -> deterministic Pillow LANCZOS resize [100,100,3] at input time
  -> C-contiguous HWC flatten [30000]
  -> float32 writable memory map
  -> StandardScaler
  -> independent randomized PCA at the candidate width, seed 42
  -> unchanged classifier
```

No image archive is created or duplicated. Native 100 images are decoded directly; only the fallback has an input-time resize. Pixels are cached only as an experiment-owned numeric matrix keyed by source archive, manifest, source mode, Pillow/interpolation where applicable, order, and software hashes. No 64 x 64 alternative, handcrafted feature, learned embedding, or new dataset pipeline is proposed.

Google states that free Colab resources and idle/maximum-lifetime limits vary, GPUs are restricted, and free notebooks run for at most 12 hours depending on availability and usage ([Google Colab FAQ](https://research.google.com/colaboratory/faq.html)). Use a standard CPU runtime; sklearn's approved pipeline does not use the GPU. The proposed engineering envelope is 4-8 GiB peak process RAM for a CV transform and 7-11 GiB for the final transform, at least 15 GiB local free disk, and at least 3 GiB Drive headroom beyond source data. These are deliberately labeled engineering estimates pending measurement.

The minimal post-approval feasibility sequence is:

1. Verify whether the staged 100 archive exists in Drive, compute its digest, validate every image, and reconcile its mapping/manifest exactly with V2. Record the selected source route, actual session RAM, local disk, CPU/thread count, and package versions.
2. On 2,048 predetermined fold-0 training rows with all 30,000 features, measure decode/resize, memory-map creation, scaler, randomized PCA-128/256/512, transform time, and peak process RSS. Do not inspect labels or classifier performance.
3. Extrapolate cautiously; success on the subset is not proof of full feasibility.
4. If the subset passes, execute one complete fold-0 PCA-512 transform as the worst CV pilot. Reuse its verified output later; do not fit a classifier. Proceed only if memory is stable and the projected largest non-resumable final PCA fits within a conservative free-session margin.
5. Save completed fold/width artifacts atomically to Drive. Do not build mid-SVD checkpoint machinery because sklearn randomized PCA cannot resume inside one fit; instead, keep each completed transformer/projection as the recovery unit.

The previously proposed 70% capacity and 15-20-minute checkpoint rules had no experimental basis and are removed. During the pilot, exact safe limits and expected CV/final durations must be reported as measured values plus transparent extrapolations. If randomized PCA fails, stop for approval. The smallest fallback validation is to rerun existing HOG+HSV fold projections with randomized PCA versus the proposed alternative at 128/256/512, then compare subspaces/explained variance and fixed V2-selected classifier fold scores. This isolates the PCA change before combining it with RGB; it does not rewrite historical V2 results.

## 6. Pretrained-model exclusion and benchmark role

Direct inspection of the three saved `.keras` archives verified:

| Model | Saved input | Preprocessing | Backbone |
| --- | --- | --- | --- |
| MobileNetV2 | float32 `[None,224,224,3]` named `rgb_image_0_255` | ImageNet rescaling/preprocessing | frozen `mobilenetv2_1.00_224` |
| ResNet50 | float32 `[None,224,224,3]` | ImageNet preprocessing Lambda | frozen `resnet50` |
| EfficientNet-B0 | float32 `[None,224,224,3]` | ImageNet preprocessing Lambda | frozen `efficientnetb0` |

They use `include_top=False`, ImageNet weights, global average pooling, and trained classification heads. They do not use HOG or HSV. Retraining them would repeat an existing direct-RGB condition, not remove HOG/HSV from a corresponding classical pipeline.

Their current V2 CV/Validation/Test metrics may appear in a clearly labeled **context-only benchmark** table. They must not be included in the paired HOG+HSV versus RGB hypothesis tests.

## 7. Proposed experimental methodology

### 7.1 Frozen protocol contract

Before any RGB model fitting, save a protocol JSON containing:

- experiment ID `rgb_ablation` and schema version;
- selected source route (`staged_100_native` or `v2_224_resize`), source-archive path, and SHA-256;
- label-mapping SHA-256;
- source manifest/fold-manifest SHA-256;
- seed 42;
- either validated native 100 x 100 x 3 RGB input or verified 224 x 224 x 3 RGB input with deterministic Pillow LANCZOS resize, followed by HWC row-major flattening to 30,000 values;
- sample budgets 100/class for CV and up to 200/class for final fit;
- exact five fold assignments;
- scaler and PCA settings;
- memory-map dtype/layout, Pillow version, interpolation, scaler/PCA copy policy, feasibility gates, and artifact recovery unit;
- exact per-model candidate lists;
- metric definitions and fixed class order 0-261;
- Test gate and statistical-analysis plan;
- Python/package versions and runtime type.

Changes after fitting starts require a new protocol ID, not an overwrite.

### 7.2 Sample selection

The preferred input is the exact V2 `train_subset_manifest.csv` from controlled Drive storage. It is not committed in this lightweight clone. At implementation time:

1. Restore the V2 manifest from `data/features/final_evaluation_v2/classical/train_subset_manifest.csv` if present.
2. Validate every path, label, `class_rank`, and `fold_id` against the selected archive. For the staged source, first compare its embedded `encoded_split_manifest.csv` and mapping to the authoritative V2 manifest on sample identity, class, encoded label, and split.
3. Save its digest in the new protocol.
4. If absent, regenerate with the unchanged V2 `build_train_subset` implementation and seed 42, then compare row counts, per-class counts, per-fold counts, path ordering, and any available external checksum/checkpoint evidence.
5. Do not train if exact equivalence cannot be established; request approval to classify the result as a reconstructed rather than exact matched comparison.

Augmented filenames containing `__aug_` must be rejected. Validation and Test frames must come from the embedded original-image split manifest in stable label/path order.

### 7.3 Transformation and leakage discipline

For each CV fold, while retaining the exact V2 indices:

1. select training and held-out indices from the frozen fold manifest;
2. decode the exact matched native 100 RGB rows directly, or decode the exact processed 224 RGB fallback rows and resize deterministically to 100 RGB; flatten HWC and materialize the fold's disposable float32 memory map in fixed manifest order;
3. fit the full `StandardScaler` only on fold-training rows and transform the writable training map in place after fixture parity is established;
4. fit independent randomized PCA objects only on scaled fold-training rows for each required width (128, 256, or 512), always with seed 42;
5. transform fold-training and held-out rows with the matching fitted scaler/PCA and persist width-specific projections;
6. fit the classifier only on transformed fold-training rows;
7. score the untouched held-out rows;
8. save fold indices, transformer configuration, projected matrices, fit time, I/O time, peak RSS, scores, and checkpoint digests;
9. copy the completed transformer/projection manifest to Drive, release mappings, and recycle experiment-owned local scratch before the next fold.

For the final models, refit the scaler and each distinct selected randomized-PCA width on all 51,667 selected Training originals. LR and SVM may share a final transformer only when their selected width and every transformer/input identity are identical; RF's independent PCA-128 is never a prefix substitute. Validation is used only after within-model hyperparameters are selected by CV. Test RGB rows must not be materialized or loaded until all three RGB final configurations and the comparison record are locked.

### 7.4 Search and model-selection policy

Mean five-fold macro-F1 selects each model's configuration exactly as V2: candidate rows are sorted only by descending `mean_test_score`, and the first row is selected. Standard deviation and fit time are reported but are not new tuning criteria. Candidate enumeration order must match V2 and any exact score tie must be disclosed rather than resolved with a newly invented performance rule.

If the experiment names one overall “best direct-RGB classical model,” it must also preserve V2's cross-model rule: rank on Validation macro-F1, treat models within 0.005 of the best as tied, then prefer lower batch-1 end-to-end latency and lower serialized size. Test remains excluded from that decision. Pairwise representation conclusions do not depend on which RGB model wins this operational rule.

The approved 100 x 100 representation, exact randomized-PCA execution path, independent-width policy, and search spaces are fixed before model fitting and cannot be changed based on classifier scores, Validation, or Test. The feasibility decision uses only resource and numerical-equivalence evidence.

This experiment compares optimized pipelines under matched V2 search budgets. It does not force the HOG+HSV-selected hyperparameter onto RGB, because representation scale can change the optimal regularization. A secondary fixed-configuration diagnostic may score the V2-selected configuration on RGB, but it must be labeled secondary and must not replace the CV-selected RGB result.

### 7.5 Hyperparameter-candidate provenance

- **Logistic Regression:** `config.py` defines a complete grid PCA `{256,512}` x `C {0.1,1.0}`. All four rows exist in `cv_search_results.csv`; PCA-512/C=0.1 was selected by V2 CV. The grid is inherited, not newly justified as globally optimal for RGB.
- **Linear SVM:** `config.py` defines a complete grid PCA `{256,512}` x `C {0.01,0.1,1.0}`. All six rows exist in the saved CV table; PCA-512/C=0.01 was selected by V2 CV.
- **Random Forest:** `config.py` defines a constrained baseline and a deterministic four-draw `ParameterSampler` (`random_state=42`) over trees/depth/leaf/features while PCA-128 and `max_samples=0.5` stay fixed. The saved CV table verifies the four actual draws and selection of 100 trees/depth 35/leaf 4/`max_features=0.1`. The comments record that the constraint was introduced for free-Colab memory, not derived from an exhaustive search.
- **New RGB experiment:** the same candidates and counts are evaluated again. V2 winners are historical evidence only; no RGB configuration is experimentally validated before these runs.

## 8. V2 versus proposed methodology

### 8.1 V2 comparability checklist

| Component | V2 HOG+HSV | Proposed RGB | Classification and implication |
| --- | --- | --- | --- |
| Dataset/archive identity | Processed 224 archive SHA-256 `17d...b396` | Prefer reconciled staged 100 archive; otherwise same 224 archive/digest | Sample identities must match exactly; native source is a documented artifact difference |
| Dataset version | Team 262-class snapshot | Same | Exactly matched; snapshot date remains imperfectly documented |
| Original resolution | 100 x 100 RGB | Same provenance | Exactly matched fact |
| Preprocessed resolution | 224 x 224 RGB uint8 | Native staged 100 preferred; 224 input only for fallback | Intentionally different artifact for native route; fallback shares V2 archive |
| Internal resolution | HOG: grayscale 100; HSV: 224 | RGB: 100 | Intentionally different representation; matches HOG size, not HSV size |
| Colour channels | HOG luminance + HSV histogram | Raw RGB channels | Intended feature difference |
| Class mapping | IDs 0-261 | Same mapping/order | Exactly matched |
| Training identities | V2 manifest | Exact paths required | Pending external-manifest verification |
| CV identities | 100 originals/class | Exact paths required | Pending external-manifest verification |
| Fold assignments | Five saved sequence-spread folds | Same `fold_id` values | Pending external-manifest verification |
| Final-fit identities | 51,667 originals | Exact same paths | Pending external-manifest verification |
| Validation/Test | 27,729 / 46,196 originals | Exact same ordered paths | Exactly matched from archive manifest; assert before use |
| Augmentation | None for classical CV/final | None | Exactly matched |
| Seed | 42 | 42 | Exactly matched |
| Feature representation | 4,868 HOG+HSV | 30,000 direct RGB values | Intended experimental difference |
| Stored feature dtype | float16 blocks loaded as float32 | local uint8/float32 memory maps | Intentionally different storage; numeric parity tests required downstream |
| Scaling | Full `StandardScaler` inside fold | Same estimator/statistics, disk-backed/in-place | Numerically equivalent target; verify tolerance |
| PCA algorithm | Randomized PCA, seed 42 | Same | Exactly matched estimator target |
| PCA counts | LR/SVM 256/512; RF 128 | Same | Exactly matched |
| PCA fitting | Independent within every pipeline/fold | Independent per fold/width, reused only when inputs/settings identical | Mathematically matched; shared computation is an implementation optimization |
| Classifiers | LR, OVR LinearSVC, RF | Same | Exactly matched |
| Fixed settings | V2 recorded defaults/constraints | Same | Exactly matched |
| Candidate sets | 4 LR, 6 SVM, 4 RF draws + RF baseline | Same candidates/order | Exactly matched |
| Optimization budget | Five folds per candidate | Same | Exactly matched |
| Within-model selection | Highest mean CV macro-F1, first sorted row | Same | Exactly matched |
| Metrics/class order | V2 metric helpers; labels 0-261 | Same | Exactly matched |
| Evaluation order | CV -> final fit -> Validation -> lock -> Test | Same | Exactly matched intent |
| Test policy | Historical Test already evaluated | New RGB Test only after lock | Matched gate; prospective blindness impossible because V2 scores are known |
| Compute environment | Historical Colab, sklearn 1.6.1, GPU none | Colab Free CPU, sklearn 1.6.1 | Package target matched; hardware/timing pending and not exactly reproducible |

This is a comparison of **complete feature-representation pipelines**, not a perfect one-factor ablation: the representation changes from HOG+HSV to raw RGB at 100 x 100, and the RGB spatial resolution aligns with HOG but not HSV. The preferred native route also precedes V2's 100 -> 224 interpolation/JPEG step; the fallback instead adds 224 -> 100 resampling. If randomized PCA parity is demonstrated, these declared representation-construction differences are the principal planned differences. Any fallback PCA would add another methodological factor and weaken causal attribution.

### 8.2 Evidence and decision validation table

| Decision or configuration | Proposed value | Evidence source | Tested in V2 | Tested with RGB | Scientific justification | Validation status | Required verification |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Native/stored resolution | 100 source; 224 processed | `results/outputs/IT25100025_dataset_cleaning_audit/stage_summary.json`; `IT25102050_image_resizing_standardization/stage_summary.json`; preprocessing notebooks | Yes | No | Direct repository evidence | Verified from V2 implementation/output | None |
| HOG/HSV resolution | HOG grayscale 100; HSV from 224 | `src/producevision360/config.py`; `src/producevision360/features.py`; HOG stage summary | Yes | N/A | Direct implementation evidence | Verified from V2 implementation | None |
| Staged 100 archive | `IT25101958_label_encoding.zip` | cleaning/label/resize notebooks and saved stage summaries | Historical production/consumption evidenced | No | Direct cleaned native-resolution input | Construction verified; current Drive presence/digest unresolved | Presence, digest, all-image audit, exact manifest reconciliation |
| RGB resolution | Direct staged 100, with processed-224 input-time resize only as fallback | V2 resolution chain and dimensional analysis | No | No | Preserves V2 randomized PCA more plausibly and matches HOG spatial size | Proposed; theoretically justified; requires approval | Source decision, pixel fixture, feasibility pilot |
| Fallback input resize | Pillow LANCZOS, pinned version | Same interpolation family used in V2 resize/HOG | Yes, in other V2 stages | No | Deterministic non-duplicating fallback | Confirmed implementation precedent, RGB fallback untested | Reproducibility fixture |
| LR candidates | PCA 256/512 x C .1/1 | `src/producevision360/config.py`; LR `cv_search_results.csv` | All 4 | No | Preserve search budget/fairness | Experimentally evaluated in V2 | Re-evaluate all 4 on RGB |
| SVM candidates | PCA 256/512 x C .01/.1/1 | `src/producevision360/config.py`; SVM `cv_search_results.csv` | All 6 | No | Preserve search budget/fairness | Experimentally evaluated in V2 | Re-evaluate all 6 on RGB |
| RF candidates | Exact four seeded draws; PCA 128 | `src/producevision360/config.py`; RF `cv_search_results.csv` | All 4 | No | Preserve constrained V2 search | Experimentally evaluated in V2 | Re-evaluate all 4 on RGB |
| PCA solver | Randomized, seed 42, independent widths | `src/producevision360/config.py`; `src/producevision360/classical.py`; serialized models | Yes | No | Smallest methodological difference | Verified V2; proposed for RGB | Memory/time/parity pilot |
| Memory maps/`copy=False` | Disposable float32 maps | sklearn API plus engineering analysis | No | No | Reduce RAM without changing PCA target | Theoretically justified; experimentally untested | Canonical-pipeline parity fixture |
| Benchmark subset | 2,048 fixed fold-0 rows | Engineering compromise; >=512 rows | No | No | Full width with bounded pilot cost | Engineering estimate | Measure; do not infer full feasibility alone |
| Full-fold pilot | Fold 0, PCA-512, no classifier | Worst CV width; output reusable | No | No | Tests real non-resumable unit | Pending feasibility benchmark | User approval and measured report |
| RAM/disk envelopes | 4-8/7-11 GiB RAM; 15 GiB local; 3 GiB Drive | Matrix calculations plus safety allowance | No | No | Planning capacity only | Engineering estimate | Replace with measured peak/usage |
| Recovery unit | Completed fold/width artifact | Randomized PCA cannot resume mid-fit | V2 checkpointed completed folds | No | Simple interruption recovery | Theoretically justified | Save/reload/checksum test |
| IPCA fallback | Independent widths; prefix only last resort | official sklearn documentation | No | No | Bounded-memory contingency | Proposed but unapproved/untested | HOG+HSV sensitivity study and user approval |

## 9. Dataset reuse strategy

The implementation should reuse:

- `ImageArchive`, `load_class_names`, `load_split_manifest`, `validate_manifest`, `split_frame`, `cv_pool_mask`, and `predefined_folds` from `producevision360.data`;
- metric, reporting, timing, plotting, and JSON helpers from `producevision360.evaluation` where their output namespace can be supplied safely;
- the V2 model specifications as immutable reference values, copied into an experiment-specific configuration rather than editing `producevision360.config`;
- the current V2 classical summaries/CV tables/predictions as read-only comparison inputs.

Do not call `producevision360.features` for RGB construction, because that module intentionally computes HOG/HSV. Implement only the minimal experiment-local RGB decode/flatten/memory-map logic after approval.

Cache identity must include source route, image-archive digest, manifest digest, decoded source resolution, 100 x 100 output, Pillow version and LANCZOS interpolation when resizing applies, RGB/HWC flatten order, dtype, row order, estimator parameters, sklearn/BLAS versions, and implementation version. A cache with any mismatched key is invalid.

## 10. Data-leakage prevention and verification

### 10.1 Known V2 limitations

- The 80/20 Training/Validation split is class-stratified at image level, not physical-object or capture-sequence grouped.
- Fruits-360 filenames are rotation frames; related and near-duplicate images can occur across Training, Validation, and Test.
- V2's sequence-blocked CV is a filename proxy after random per-class subsampling, not verified object-group CV.
- The released Test set does not prove unseen-object or real-retail generalization.
- V2 reported six exact-duplicate records and no exact group crossing the original released Training/Test boundary, but the committed summary alone does not prove whether an exact group crosses the later internal Training/Validation split.

### 10.2 Required pre-fit checks

- assert unique image paths and fixed path-to-label mapping;
- assert Training, Validation, and Test path sets are disjoint;
- assert every class exists in every evaluation partition;
- assert exactly 100 CV rows/class and 20 held-out rows/class/fold;
- assert no augmented filename enters CV, final fit, Validation, or Test;
- recover the detailed duplicate records from the controlled archive and test overlap across the final V2 partitions;
- compute exact decoded-pixel hashes and a documented perceptual/sequence-neighbor audit across partitions as a diagnostic only;
- save, but do not automatically “repair,” all detected relationships;
- verify scaler/PCA training indices never intersect the current held-out fold;
- verify Validation/Test paths never enter scaler, PCA, classifier fitting, or hyperparameter selection;
- prevent Test cache creation before the protocol/final-config lock.

If related images are detected, preserve the V2 split for the primary historical matched comparison and label it accordingly. Diagnostic duplicate/relationship checks must not remove, reassign, reweight, or selectively filter RGB samples. Do not silently substitute a new grouped split. Any future leakage-controlled experiment must rerun **both** HOG+HSV and direct RGB with the same corrected samples, grouping, folds, tuning budget, and evaluation protocol; it requires separate approval and is not part of this directory.

## 11. Model-by-model development plan

### 11.1 Logistic Regression

- Pipeline: validated 100 RGB (native or fallback-resized) -> flatten -> `StandardScaler` -> independently fitted randomized PCA -> `LogisticRegression`.
- Candidate grid: PCA `{256, 512}` x `C {0.1, 1.0}`.
- Fixed settings: L2, `lbfgs`, `max_iter=1000`, no class weights, seed 42.
- Search budget: four unique configurations x five folds.
- Final refit: all 51,667 selected originals using the CV winner.
- Outputs: fold scores, CV table, fitted pipeline, Validation/Test predictions, metrics, per-class report, confusion pairs, timing, peak RSS, and size.

### 11.2 Linear SVM

- Pipeline: validated 100 RGB (native or fallback-resized) -> flatten -> `StandardScaler` -> independently fitted randomized PCA -> `OneVsRestClassifier(LinearSVC)`.
- Candidate grid: PCA `{256, 512}` x `C {0.01, 0.1, 1.0}`.
- Fixed settings: squared hinge, L2, `max_iter=5000`, `tol=1e-3`, no class weights,
  seed 42, and OVR `n_jobs=2`. In Colab, the two OVR workers use joblib's threading
  backend with native thread pools limited to one; this changes execution scheduling,
  not the fitted estimators, candidates, predictions, or selection rule.
- Search budget: six configurations x five folds.
- Use decision-function scores for top-3, exactly as V2; do not add probability calibration.
- Record convergence warnings per fold/configuration rather than suppressing them.

### 11.3 Random Forest

- Pipeline: validated 100 RGB (native or fallback-resized) -> flatten -> `StandardScaler` -> independently fitted randomized PCA-128 -> `RandomForestClassifier`.
- Baseline diagnostic: 50 trees, depth 25, leaf 2, `max_features='sqrt'`, `max_samples=0.5`.
- Use the exact four V2 sampled candidates recorded in `cv_search_results.csv`, not a newly sampled set:
  1. 100 trees, depth 35, leaf 4, `max_features=0.1`;
  2. 50 trees, depth 35, leaf 1, `max_features=0.1`;
  3. 50 trees, depth 35, leaf 2, `max_features='sqrt'`;
  4. 100 trees, depth 25, leaf 1, `max_features='sqrt'`.
- All inherit `max_samples=0.5` during CV, seed 42, and `n_jobs=2`.
- Cap final per-tree bootstrap rows at 20,960 to reproduce V2's CV-training-row ceiling.
- Report both serialized size and estimated in-memory tree-node size.

## 12. Implemented notebook workflow

Notebooks 00-05 are implemented. Notebooks 00-04 retain the staged evidence and
classifier-specific audit trail. Notebook 05 is the consolidated Logistic Regression
workflow and is the recommended file to run for this model.

### notebooks/00_verify_feasibility.ipynb — implemented in Phase 1

- **Purpose:** verify archive/labels/exact manifests, freeze the proposed representation and candidates, record the Colab environment, run the 2,048-row randomized-PCA benchmark, and—only after its results are reviewed—optionally run the fold-0 PCA-512 pilot. No classifier scores, Validation, or Test access.
- **Inputs:** staged 100 archive if available, verified 224 fallback archive, embedded split/label manifests, external V2 train/fold manifest, committed V2 summaries/configuration.
- **Outputs:** protocol/decision JSON, checksums, source-route and exact-identity audit, conditional resize/scaler/PCA parity report, measured resource table, runtime extrapolation, and go/no-go result.
- **Dependencies/reuse:** `producevision360.data`, V2 seed/config values, Pillow, NumPy, sklearn 1.6.1, pandas; minimal process-RSS sampling.

### notebooks/01_shared_pca.ipynb — implemented, pending Colab execution

- **Purpose:** build/reuse the local 100-RGB memory map and sequentially fit each fold-local scaler plus independent randomized PCA-128/256/512 transformations once. Persist width-specific train/held-out projections and completed artifacts to Drive.
- **Inputs:** passing protocol decision, selected source archive/cache, exact fold indices.
- **Outputs:** 15 fold/width projection pairs and transformer manifests, with timings, peak RSS, sizes, and checksums. Fold-0/PCA-512 may reuse the verified pilot output.
- **Dependencies/reuse:** V2 folds, sklearn estimators/settings, experiment-local decode/cache helper with resize enabled only for the fallback route.
- **Validation:** exactly 20,960 fitting rows/fold; held-out rows never enter scaler/PCA; 128/256 are independent fits, not PCA-512 slices.

### notebooks/02_logistic.ipynb — implemented, pending Colab execution

- **Purpose:** verify the locked fold inventory, display the exact matched four-setting
  LR search space, run/recover all 20 classifier fits, and select automatically by mean
  CV macro-F1.
- **Inputs:** locked protocol and PCA-256/512 fold projections from notebook 01.
- **Outputs:** checksummed held-out predictions, per-fold checkpoints, a ranked CV table,
  a V2-shaped CV-only model summary, four V2-shaped run records, the selected setting,
  and three saved/displayed figures. No final fit and no Validation/Test access.
- **Visualizations:** `cv_search_surface.png` shows the mean macro-F1 response to PCA
  width and `C` with fold SD error bars; `cv_fold_stability.png` reveals fold-specific
  variation; `cv_fit_time.png` compares total five-fold classifier fit time.
- **Dependencies/reuse:** experiment-local `rgb_workflow` verification/search/reporting
  helpers, V2 candidate definitions, V2 fold identities, sklearn Logistic Regression,
  pandas, and matplotlib. The shared transformations are reused, never recomputed.
- **Validation:** four exact candidates; fixed labels `0..261`; population fold SD;
  correct held-out row order; automatic complete-search selection; warning capture;
  and explicit artifact-existence checks.
- **Progress reporting:** staging shows fold verification/reuse plus per-file copying;
  optimization shows an outer candidate bar and a nested five-fold bar with active state,
  latest macro-F1, and fit seconds. During an atomic SVM fold fit, a ten-second heartbeat
  reports configuration, fold, PCA width, C, elapsed time, approximate process CPU, and
  current RAM, while joblib reports completed OVR class fits. No misleading fractional
  percentage is invented for an individual `LinearSVC` class fit.

### notebooks/03_svm.ipynb — implemented, pending Colab execution

- **Purpose/inputs:** analogous classifier-only workflow for all six OVR LinearSVC candidates using the same PCA-256/512 projections.
- **Outputs:** SVM classifier checkpoints, CV table, selected setting, and resource log. No final fit and no Validation/Test access.
- **Validation:** convergence status and decision-score shape/order are mandatory.

### notebooks/04_forest.ipynb — implemented, pending Colab execution

- **Purpose/inputs:** analogous classifier-only workflow for the constrained RF baseline and four exact V2 search candidates, using PCA-128 fold projections.
- **Outputs:** RF classifier checkpoints, CV table, selected setting, node-memory estimates, and resource log. No final fit and no Validation/Test access.
- **Validation:** PCA fixed at 128, CV `max_samples=0.5`, final cap 20,960.

### notebooks/IT25100025_Logistic_Regression.ipynb — implemented

- **Purpose:** provide one Run-all Logistic Regression notebook containing verification,
  four-candidate CV, preprocessing-variant reporting, selection lock, full-Training
  scaler/PCA/classifier fit, Validation metrics/error analysis, serialization, latency,
  and complete V2-style reporting.
- **Inputs:** verified Phase 1 records, exact V2 Training/fold manifest, and native-100
  processed archive. Existing PCA-256/PCA-512 CV bundles are reused; missing bundles are
  built inside this notebook.
- **Outputs:** CV and final summaries, selection lock, final transformer/model,
  Validation predictions/reports/figures, candidate and final run records.
- **Validation:** fold-local preprocessing is Training-only; the final preprocessing fit
  is Training-only; Validation is opened after the selection lock; Test is not loaded.
- **Progress:** image decoding, copying, staging, candidate/fold search, float conversion,
  scaling, Validation projection, and latency loops report progress. sklearn PCA and LR
  fits are identified as atomic operations.

For Logistic Regression, run notebook 05 directly after the verified Phase 1 evidence is
available. It builds any missing LR fold transformations and replaces the need to run
notebooks 01 and 02 separately. SVM and Random Forest retain the staged 01 -> 03/04 path.
Recovery reuses only completed checksummed artifacts whose context and hashes pass.

## 13. Proposed future directory structure

The Phase 1 files exist now; the remaining notebooks and result/model directories are future:

```text
notebooks/rgb_ablation/
|-- README.md
|-- notebooks/
|   |-- 00_verify_feasibility.ipynb     # implemented, unexecuted
|   |-- 01_shared_pca.ipynb             # implemented, pending execution
|   |-- 02_logistic.ipynb               # implemented, pending execution
|   |-- 03_svm.ipynb                    # implemented, pending execution
|   |-- 04_forest.ipynb                 # implemented, pending execution
|   `-- IT25100025_Logistic_Regression.ipynb # complete LR workflow
`-- src/
    `-- rgb_workflow.py              # Phase 1/2 verification, search, and reporting

data/features/rgb_ablation/       # manifests/cache metadata; large arrays external to Git
models/rgb_ablation/              # fitted artifacts
results/logs/rgb_ablation/        # protocol, checkpoints, resource logs
results/experiments/rgb_ablation/ # run registry
results/evaluation/rgb_ablation/  # summaries, predictions, tables, figures
```

For Logistic Regression, notebook 05 preserves the CV layout and adds final artifacts:

```text
results/evaluation/rgb_ablation/IT25100025_logistic_regression/
|-- checkpoints/configuration_<1-4>_fold_<0-4>.json
|-- predictions/configuration_<1-4>_fold_<0-4>.npy
|-- figures/
|   |-- cv_search_surface.png
|   |-- cv_fold_stability.png
|   `-- cv_fit_time.png
|-- cv_search_results.csv
|-- selected_configuration.json
|-- cv_selection_lock.json
|-- cv_model_summary.json
|-- validation_predictions.npz
|-- validation_per_class.csv
|-- validation_confused_pairs.csv
`-- model_summary.json

models/rgb_ablation/IT25100025_logistic_regression/
`-- final_model.joblib

data/features/rgb_ablation/IT25100025_logistic_regression/final_transform/
`-- scaler.joblib, pca<width>.joblib, Training projection and manifest

results/experiments/rgb_ablation/runs/
`-- LR-RGB-001.json ... LR-RGB-004.json, LR-RGB-FINAL.json
```

`cv_search_results.csv` retains V2's configuration, parameter JSON, mean/SD,
fold-score JSON, total fit time, and rank fields, and adds readable fold-specific
macro-F1/time columns plus warning counts. `selected_configuration.json` remains the
authoritative CV selection record. `cv_model_summary.json` preserves the CV-only state.
After a successful full run, `model_summary.json` mirrors V2's result fields and contains
the final Validation, latency, size, and model-path values. Candidate and final run JSON
files use a separate RGB namespace, so no V2 history can be overwritten.

### Logistic Regression execution

1. In Google Colab Free, use a runtime compatible with the recorded sklearn 1.6.1
   artifacts and mount the project at `/content/drive/MyDrive/ProduceVision360` (or clone
   the complete repository to `/content/ProduceVision360`).
2. Confirm the verified Phase 1 records, processed archive, and V2 Training/fold manifest
   are available. The notebook builds missing PCA-256/PCA-512 fold bundles itself.
3. Open `notebooks/rgb_ablation/notebooks/IT25100025_Logistic_Regression.ipynb` and choose
   **Runtime -> Run all**.
4. Review the fold inventory, preprocessing variants, and selection lock. Interrupted
   reruns reuse only checkpoints and final transformations whose identity and hashes match.
5. Allow the full-Training PCA and final classifier fit to complete. The PCA fit is atomic
   and may not update until sklearn returns.
6. Confirm the final artifact checklist reports `exists=True` for every row and that
   `model_summary.json` has no null final-result field. Test remains locked.

The experiment directory name is short, lower snake case, and describes the scientific factor without implying a V2/V3 replacement. Existing V2 paths remain read-only.

## 14. Training, validation, and hyperparameter optimization

### 14.1 Reproducibility

- call the V2 seed helper and explicitly seed Python, NumPy, and supported estimators with 42;
- use the recorded V2-compatible sklearn version (1.6.1) for comparable serialization/behavior;
- capture Python, NumPy, pandas, sklearn, Pillow, platform, CPU count, RAM tier, and GPU status;
- store candidate lists explicitly, not only generator code;
- checkpoint every completed fold atomically;
- include protocol/cache/fold hashes in every checkpoint identity;
- fail closed on stale or mismatched artifacts.

### 14.2 Transformer caching

The fitted scaler/PCA depends on representation, exact fold-training rows, component count, estimator settings, and sklearn/BLAS versions, but not on classifier `C` or family. Fit each distinct fold/width transform once and reuse it only when every cache-key field matches. PCA-128, PCA-256, and PCA-512 remain separate fits and separate projections. A classifier notebook cannot create a missing projection; it fails with a concise instruction to run notebook 01.

This reuse is mathematically consistent with deterministic V2 transformer settings and avoids the repeated identical transformations that V2's model-specific cache directories could not share across notebooks. Cache reuse is disabled on any identity, ordering, dtype, sample-count, checksum, or parity failure. Drive stores only completed atomic artifacts and manifests; local storage holds active memory maps. No rolling estimator-state system is needed.

### 14.3 Final fit and Validation

After CV selects settings, fit each distinct selected scaler/randomized-PCA width once on all 51,667 Training rows. LR and SVM may share an identical selected transform; RF uses an independent PCA-128 fit. Validation/Test are decoded, resized, and projected in bounded chunks, so their 3.10/5.16-GiB 100-RGB float32 matrices need not exist in full. Validation cannot alter selected hyperparameters. Any choice made after seeing Validation is post hoc and excluded from the primary result.

## 15. Evaluation and statistical comparison

### 15.1 Metrics

Use the V2 fixed label order `numpy.arange(262)` and `zero_division=0` for:

- accuracy;
- macro precision, recall, and F1;
- weighted precision, recall, and F1;
- top-3 accuracy from LR probabilities, SVM decision scores, or RF probabilities;
- per-class precision, recall, F1, and support;
- complete confusion matrix and top confused pairs;
- Validation-to-Test gaps.

Numeric-suffix-collapsed accuracy may be reproduced only as an explicitly non-primary diagnostic.

### 15.2 Resource metrics

Measure separately:

- image decode/flatten/cache preparation time;
- scaler/PCA fit and transform time;
- classifier fit time;
- total final-fit wall time;
- peak process RSS, measured with an OS-level mechanism rather than Python-only `tracemalloc`;
- cache bytes, final model bytes, and RF in-memory node bytes;
- median raw-image batch-1 and batch-64 latency after 20 warm-ups and the same V2 timed-run counts;
- optional throughput in images/second.

Latency must start from each frozen source artifact and include its complete representation path: decoded 224 RGB plus HOG/HSV for V2; decoded native 100 RGB plus flattening for the preferred route, or decoded 224 RGB plus resize/flattening for the fallback; then scaler/PCA/classifier. Because the preferred route changes the source artifact, report feature-compute and end-to-end timings separately. Historical timing is environment-dependent, so rerun both saved V2 classical models and new RGB models in one controlled environment if a fair latency claim is required. Preserve historical values separately.

### 15.3 Statistical analysis

For each corresponding model pair:

1. report all five paired CV macro-F1 differences, their mean, median, and a 95% interval; with only five overlapping folds, treat inferential results as low-power/descriptive;
2. on Validation and Test, align prediction arrays by exact path and label before comparison;
3. estimate paired macro-F1/accuracy differences with a preregistered stratified paired bootstrap; where filename sequence blocks can be reconstructed reliably, resample sequence blocks rather than individual frames;
4. report an image-level paired correctness test such as exact McNemar only as exploratory because frame dependence violates simple independent-observation assumptions;
5. adjust the three model-wise confirmatory p-values with Holm's method;
6. report effect sizes and intervals even when a thresholded significance decision is given.

If trustworthy object/sequence clusters cannot be reconstructed, do not present narrow image-level confidence intervals as object-generalization evidence. The primary conclusion remains about the retained V2 frame-level protocol.

### 15.4 Reusable versus newly required evidence

Directly reusable V2 evidence:

- classical `model_summary.json` files;
- `cv_search_results.csv` and per-fold scores;
- Validation predictions/per-class/confusion artifacts;
- Test predictions and `test_results.csv`;
- model artifacts for matched latency/size inspection;
- CNN summaries as context-only benchmarks.

New evidence required:

- RGB protocol/cache manifests and checksums;
- RGB fold checkpoints and CV tables;
- RGB final models and Validation/Test predictions;
- peak-memory and feature-preparation timings for both representations;
- aligned paired statistical comparisons.

## 16. Computational-efficiency strategy

- At session start, record actual Colab RAM, local disk, CPU/thread count, package/BLAS versions, and accelerator type. Compare them with the measured pilot report rather than assuming a fixed free-tier machine.
- Copy the immutable archive to local ephemeral storage once per runtime. Decode/resize selected images once per cache build and store 30,000 values/row in a manifest-ordered local uint8 map (1.444 GiB for final Training).
- Create only the active fold/final disposable float32 map (2.342 GiB per fold; 5.774 GiB final). Fit the full scaler and transform in place after parity validation; do not keep redundant float32 copies.
- Fit PCA-128/256/512 sequentially. Reuse completed fold/width projections across all eligible candidates and classifiers; never replace independent widths with prefixes.
- Keep Drive out of the compute loop. Atomically copy only completed transformers, projections, classifier checkpoints, predictions, and small reports; validate hashes on reload.
- Keep folds and model fits sequential. Record/bound BLAS/OpenMP threads and retain the
  V2 classifier `n_jobs=2` setting; use the Colab-safe threading backend for the two
  independent SVM OVR workers rather than joblib child processes.
- Treat a completed fold/width as the recovery unit. An interrupted randomized-PCA call restarts that call; do not add complex unsupported mid-fit checkpointing.
- Treat the Colab VM as disposable. Reconstruct local maps from the protocol-selected, checksummed archive and manifests when necessary.
- Do not create a Test pixel cache or projection until the final-model/analysis lock exists.
- Save compact metadata/checksums to Git; keep memory maps, projections, predictions, and models in controlled artifact storage according to repository conventions.
- Run only the targeted subset and one-fold feasibility sequence before the remaining transforms. It cannot change resolution, samples, candidates, metrics, or settings based on predictive performance.

Efficiency must never permit a transformer fitted on combined folds, Validation, or Test.

## 17. Limitations and threats to validity

### Internal validity

- V2 HOG uses grayscale 100 x 100 while HSV summarizes 224 x 224 colour. Proposed RGB uses colour at 100 x 100. The study changes representation type and does not independently isolate HOG from HSV.
- The preferred staged 100 images precede the 224 resize/JPEG artifact consumed by V2. Although sample identities must match, pixels are not the same artifact; this weakens a strict single-factor interpretation but provides the cleanest direct native-resolution RGB baseline.
- If the staged archive is unavailable, input-time 224 -> 100 RGB resizing becomes a deliberate methodological difference. It matches HOG's spatial size but not its grayscale-before-resize operation and does not preserve all stored HSV-source pixels.
- The processed 224 images were created from 100 originals and JPEG-saved. Downsampling them is not guaranteed to reproduce the retained staged 100 files pixel-for-pixel; the two source routes must not be pooled.
- The staged archive's construction and historical use are verified, but its current Drive presence and digest remain unresolved until the pre-fit source audit.
- Randomized PCA is preserved in the primary recommendation, but memory mapping and in-place mutation differ from the canonical V2 pipeline implementation and must pass numeric parity tests.
- If IPCA becomes necessary, PCA algorithm effects would be confounded with representation effects. The fallback sensitivity study reduces but cannot eliminate that limitation.
- Colab Free resources, idle limits, VM lifetime, and accelerator availability fluctuate. Completed-artifact recovery limits lost work but cannot guarantee stable hardware or uninterrupted completion.
- Search spaces are matched to V2, but a search optimal for HOG+HSV may not span the best RGB regularization.
- Numerical differences across CPU/BLAS/sklearn versions remain possible even with fixed seeds and batch order.
- Current V2 Test outcomes are already visible, so a genuinely blind prospective Test is impossible. Locking still prevents additional tuning to those outcomes.
- The original V2 fold manifest is external to the lightweight clone and must be restored or equivalently reconstructed.

### Construct validity

- Macro-F1 over 262 fine-grained class labels measures this label taxonomy, not produce-family recognition.
- Numeric suffix removal is not a validated superclass metric.
- Feature preparation, model latency, and memory depend on the runtime and are not deployment hardware benchmarks.

### External validity

- Images are isolated objects on controlled backgrounds.
- Frames are not independent physical objects.
- There is no local-produce, clutter, hands, bags, glare, occlusion, unknown class, camera-domain, or store evaluation.
- Upscaled 224 images contain no more source detail than the original 100 x 100 captures.

### Statistical conclusion validity

- Five CV folds provide limited power and share overlapping training sets.
- Frame dependence can make image-level confidence intervals and tests anti-conservative.
- Three model comparisons require multiplicity control.
- Validation/Test partition difficulty differs materially from the sequence-spread CV diagnostic.

## 18. Step-by-step implementation roadmap

1. Restore the staged 100 archive if present, the checksum-verified 224 fallback archive, and external V2 classical manifest artifacts from controlled Drive storage.
2. Compute/freeze the staged archive digest, audit all images as 100 x 100 RGB, and compare its mapping and split manifest exactly with V2. If any gate fails, select the verified 224 fallback rather than reconstructing or duplicating data.
3. After approval, freeze the chosen native-100 or 224-resize source route, candidate lists, randomized-PCA settings, cache policy, and feasibility gates before fitting.
4. Run the same path, augmentation, partition, and fold checks used to reproduce V2; record additional relationship diagnostics without changing the primary split.
5. Implement only the minimal experiment-local RGB decode/flatten/memory-map and completed-artifact helpers; enable 224 -> 100 resizing only for the fallback route and do not edit V2.
6. Run source-shape, pixel order, dtype, conditional-resize, scaler/PCA parity, cache reload, and cleanup tests.
7. Run notebook 00's 2,048-row benchmark and then the fold-0 PCA-512 pilot if safe. Stop for approval if randomized PCA is impractical.
8. Materialize the 51,667-row 100-RGB uint8 local cache and metadata when the runtime has headroom. Stream Validation later; do not materialize Test early.
9. Sequentially fit independent fold-local StandardScaler/randomized-PCA-128/256/512 transformations and save width-specific projections.
10. Execute LR, SVM, and RF searches independently on the locked projections with unchanged V2 budgets.
11. Lock each selected hyperparameter set from CV.
12. Fit each distinct selected final scaler/randomized-PCA width on the matched 51,667 originals; fit all classifiers and evaluate Validation without changing selections.
13. Create an immutable three-model final-model/comparison/statistical-analysis lock.
14. Stream and transform Test RGB once after the lock; evaluate the three locked models once and durably save predictions.
15. Align new and V2 predictions by path; compute metrics, resource comparisons, intervals, and tests.
16. Write the conclusion with explicit complete-pipeline, frame-level, resolution, PCA, and Colab-resource qualifications.
17. Run repository tests and artifact-contract/recovery checks; archive environment, thread settings, resource observations, and checksums.
18. Request separate approval for any further PCA change or leakage-controlled follow-up rather than changing this protocol.

## 19. Testing and acceptance criteria

### Data and protocol

- The RGB workflow accepts only the two protocol routes `staged_100_native` and `v2_224_resize`; raw, cleaning-only, augmented, canonicalized-augmented, HOG, and HOG+HSV artifacts are rejected as model inputs.
- No dataset archive is generated, repaired, relabeled, repartitioned, or permanently resized by this experiment.
- The selected archive has a frozen SHA-256; the fallback must equal the committed V2 value, while the staged archive uses the newly recorded digest after integrity validation.
- If the staged source is selected, every image is 100 x 100 RGB and its mapping/sample/class/split manifest matches V2 exactly before fold reuse.
- Exactly 262 ordered class names equal the V2 mapping.
- Original split counts equal 110,913 / 27,729 / 46,196.
- CV has 26,200 unique original paths, 100/class, with 5,240 rows/fold and 20/class/fold.
- Final fit has exactly the V2 51,667 selected original paths.
- No path containing `__aug_` is accepted.
- Test artifacts do not exist before the new lock.

### RGB representation

- Every row is derived from the protocol-selected archive and has exactly 30,000 finite values: native 100 is decoded directly; fallback 224 is deterministically resized.
- A fixture verifies selected source shape, RGB channel order, 100 x 100 output, HWC row-major flattening, and cache round trip; for fallback it also verifies decoded 224 shape and pinned LANCZOS behavior.
- Cache keys change with any archive/manifest/path order/Pillow/interpolation/resolution/dtype/software change.
- Disk-backed full `StandardScaler` statistics/transforms match a canonical in-memory sklearn 1.6.1 fixture within a preregistered tolerance.
- Randomized PCA uses seed 42 and is independently fitted at each required width; representative projections agree with a canonical V2-style pipeline within tolerance up to sign-equivalent components/predictions.
- Every transform reports exact training-sample count and finite correctly shaped outputs.
- The benchmark reports measured peak RSS/disk/time and a clearly labeled extrapolation; subset success alone is not recorded as full feasibility.
- Completed fold/width artifacts reload with matching hashes and reproduce projection/prediction fixtures.

### Leakage controls

- Fold train/held-out indices are disjoint.
- Fitted scaler/PCA sample counts equal fold-training counts, never full CV counts.
- Validation/Test paths are absent from fitting and search logs.
- Detailed duplicate/near-neighbor diagnostics are saved and interpreted without silently changing the V2 partition.

### Models and search

- Candidate counts are LR 4, SVM 6, and RF 4 plus its separate baseline diagnostic.
- Fixed settings and seeds equal this plan.
- Saved/reloaded models reproduce a held-out prediction fixture.
- SVM score columns and all probability columns correspond to class IDs 0-261.
- RF final `max_samples` equals 20,960.

### Evaluation and reporting

- Metrics recomputed from saved predictions match summaries within `1e-12` where deterministic arithmetic permits.
- New and V2 prediction arrays have identical path and true-label order before paired analysis.
- Per-class reports cover all 262 classes.
- End-to-end latency includes representation preparation.
- Peak RSS, feature time, fit time, latency, and model/cache sizes are present or explicitly marked unavailable with cause.
- Final conclusions do not claim unseen-object or retail generalization.

## 20. Outstanding questions and required approvals

Google Colab Free and the retrospective V2 methodology are confirmed. Phase 1 is ready for
Colab verification; full model development waits for the resulting evidence and approval:

1. **External fold artifact:** confirm that `data/features/final_evaluation_v2/classical/train_subset_manifest.csv` is available in controlled Google Drive storage. Phase 1 stops if it is absent; reconstruction is outside the approved workflow.
2. **Resolution/source hierarchy:** approve direct use of `IT25101958_label_encoding.zip` when it passes the documented availability, integrity, all-image, and exact-identity gates; otherwise approve deterministic input-time 100 x 100 RGB from the verified processed 224 archive. Neither route is experimentally validated for PCA feasibility yet.
3. **Staged archive availability:** confirm whether `data/processed/IT25101958_label_encoding.zip` still exists in controlled Drive storage. If absent or non-identical, the plan automatically uses the documented 224 fallback and does not recreate the archive.
4. **PCA:** approve independent randomized PCA widths with disk-backed/in-place execution. If the pilot fails, no IPCA substitution occurs without a separate sensitivity study and approval.
5. **Test policy:** approve one post-lock RGB Test evaluation despite known historical V2 Test scores.
6. **Statistical clustering:** any optional corrected leakage study must rerun both feature representations identically and requires separate approval.
7. **Feasibility stop rule:** if the pilot projects an unsafe/non-completable non-resumable PCA fit on standard Colab Free, stop and report infeasibility. Do not silently change resolution, samples, component budget, or estimator.

The raw Fruits-360 archive is not an approval option for this experiment. If both eligible processed sources are unavailable, the required decision is to restore a controlled processed artifact or stop, not to train from raw data.

Until the Phase 1 Colab evidence is reviewed and approved, do not create the future
classifier notebooks, run classifier searches, train final models, access Test for the new
experiment, or substitute a different computational method.

## Evidence reviewed

The investigation reviewed the root/notebook/source/result documentation; all staged preprocessing notebooks and the combined preprocessing pipeline; V2 configuration, utilities, data/feature preparation, all six model notebooks, comparison, and summary notebooks; canonical package modules; preprocessing stage summaries and logs; dataset metadata and class mapping; classical CV tables/checkpoints; six model summaries; Validation/Test prediction artifacts and comparison tables; the selection lock/unlock/conclusion records; all three serialized classical pipelines; and all three saved Keras model configurations.

Key paths include:

- `README.md`, `docs/v2_methodology.md`, `docs/REPRODUCIBILITY.md`;
- `notebooks/01_data_preparation/01_dataset_acquisition.ipynb` through `03_data_preparation_pipeline.ipynb`;
- `notebooks/02_baseline_preprocessing/01_dataset_cleaning_audit.ipynb` through `06_hog_feature_engineering.ipynb`;
- `notebooks/03_evaluation/archive_v2_frame_level/00_evaluation_configuration.ipynb` through `10_best_available_model_summary.ipynb`, including all six contributor model notebooks;
- `data/features/final_evaluation_v2/dataset_info.json`;
- `results/outputs/*/stage_summary.json` and label/preprocessing configuration JSON;
- `results/logs/final_evaluation_v2/group_data_features/stage_summary.json` and fold checkpoints;
- `results/evaluation/final_evaluation_v2/*/model_summary.json`, `cv_search_results.csv`, Validation predictions/reports, and `group_model_comparison/*`;
- `models/final_evaluation_v2/*/final_model.*` and CNN heads.

No V3 notebook, report, metadata file, or implementation was used to design this experiment.
