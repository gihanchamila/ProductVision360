# ProduceVision360 V2: Implemented Research Methodology and Experimental Evidence

## 1. Purpose, scope, and evidence standard

This document reconstructs the implemented ProduceVision360 V2 methodology from repository source,
executed notebooks, saved outputs, prediction arrays, and serialized models. It is an evidence report,
not a proposal. V3 grouping work is cited only where it establishes provenance or a limitation of the
same source archive; V3 grouping and splitting are **not** part of V2.

The strongest evidence is, in descending order: serialized estimators and saved predictions; compact
model/evaluation artifacts; executed notebook source and outputs; canonical source modules; and
descriptive documentation. Where these disagree, the disagreement is reported rather than silently
resolved. Repository-relative evidence links are collected in Section 17.

## 2. Research overview and design

| Item | Implemented V2 design |
| --- | --- |
| Research problem | Fine-grained, single-label classification of an isolated produce image into one of 262 Fruits-360 classes. |
| Motivation/application | Compare candidate classifiers for produce recognition and a checkout-style top-3 suggestion workflow. No checkout deployment was evaluated. |
| Input | One centered RGB image, stored at 224x224 for V2 modeling; the source images were 100x100. |
| Output | One of 262 non-ordinal class IDs; score vectors also support top-3 ranking. |
| Unit of observation | An image frame, not a physical fruit, capture sequence, customer basket, or store transaction. |
| Study type | Comparative experimental benchmark and feature/transfer-learning investigation, with an engineering integration contribution. |
| Compared families | Three classical classifiers on HOG+HSV and three frozen ImageNet backbones with learned linear/nonlinear heads. |
| Primary model-selection metric | Validation macro-F1, with models within 0.005 treated as tied, then lower batch-1 latency and model size used as tie-breakers. |
| Novelty status | No novel learning algorithm or neural architecture is implemented. Novelty, if any, must be established by literature comparison. |

V2 is not object detection, localization, segmentation, counting, multi-object recognition, quality
grading, weight estimation, or a real-world deployment study. Its defensible claim is comparative
classification performance on a controlled, image-frame-level Fruits-360 workflow. The repository
does not support a claim of generalization to unseen physical objects or stores.

## 3. Dataset methodology

### 3.1 Identity and provenance

The source is the Fruits-360 `100x100` branch. The acquisition notebook configured Kaggle dataset
`moltean/fruits`, but its saved execution found `data/raw/fruits.zip` and skipped downloading it.
Consequently, the notebook proves the archive used, not the date on which it was fetched. A later
read-only inventory of that same raw archive captured its embedded README as version
**2026.8.30.0**, with 184,838 images, 262 classes, 138,642 released Training images, and 46,196
released Test images. The processed V2 image archive is
`ProduceVision360_group_pipeline_images.zip`, SHA-256
`17d422ab81d9364d4dbcf16767323ba4ed2ddda187fcc37cc60e7550ae5bc396`.

The final-evaluation metadata still calls this a “team-assigned snapshot” and says to record the
version if known. Thus, 2026.8.30.0 is supported by the embedded upstream README discovered during
the later provenance audit, not by V2's original `dataset_info.json` field.

### 3.2 Verified dataset facts

| Property | Verified value | Evidence/qualification |
| --- | ---: | --- |
| Original images | 184,838 | V2 audit and later census agree. |
| Classes | 262 | Alphabetically encoded IDs 0-261; the complete mapping is in `results/outputs/IT25101958_label_encoding/label_mapping.json`. |
| Released Training | 138,642 | Before V2's internal split. |
| Released Test | 46,196 | Preserved as the final held-out Test partition. |
| V2 Training | 110,913 | Stratified 80% portion of released Training. |
| V2 Validation | 27,729 | Stratified 20% portion of released Training. |
| V2 Test | 46,196 | Original released Test. |
| Source dimensions/mode | 100x100, RGB | All 184,838 audited originals. |
| Source/processed format | JPEG | Later census found 184,838 JPEG files; no unexpected extensions. |
| Model image shape | 224x224x3, RGB uint8 | Pillow LANCZOS resize followed by RGB/EXIF canonicalization. |
| Exact duplicates | 6 records in 3 groups | MD5 V2 audit; no exact-duplicate group crossed released Training/Test. Later SHA-256 census agrees. |
| Invalid/corrupt images | 0 | `PIL.Image.verify` audit and later census. |
| Generated augmentations | 95,281 | Training only; total stored Training became 206,194. |

Across all original partitions, per-class support ranges from 191 images (`Cabbage white 1` and
`Zucchini Green 1`) to 1,312 (`Grape Blue 1`), mean 705.49. The post-split Training imbalance ratio
was 6.833; the smallest Training class had 115 originals and the largest 787. The complete 262-class
distribution is machine-readable in the later census and the ordered class list in V2 dataset metadata.

### 3.3 Collection characteristics and limitations

The embedded source README describes produce mounted on a 3 rpm motor, filmed for about 20 seconds
with a Logitech C920 against a white-paper background, followed by background extraction. Filenames
represent rotation frames (`r_`, `r2_`, and numeric indices). Many observations are therefore adjacent
or related frames of the same physical object. This makes image count much larger than the number of
independent objects and creates a risk of optimistic frame-level validation and Test results.

The images are isolated, centered, single-object views on controlled backgrounds. They do not represent
clutter, hands, bags, glare, occlusion, shelf scenes, mixed produce, variable cameras, local varieties,
or naturally occurring retail class priors.

## 4. Data preparation

### 4.1 Executed stages

| Stage | Actual operation and parameters | Output/evidence | Scientific role and limitation |
| --- | --- | --- | --- |
| Acquisition | Configured Kaggle `moltean/fruits`; execution reused an existing `fruits.zip`, extracted/detected the `fruits-360_100x100/fruits-360` root. | Acquisition notebook outputs. | Reproducible location logic, but fetch date and the original download event are not recorded by the executed path. |
| Integrity and cleaning | Enumerated Training/Test; accepted `.jpg/.jpeg/.png`; `PIL.Image.verify`; recorded size/mode; MD5 per file; exact-duplicate groups. | 184,838 valid, 0 corrupt, 6 duplicate records, 0 cross-released-split exact groups. | Detects byte-identical duplication, not near-duplicate video frames. Duplicate records were reported, not removed. |
| Label correction | Renamed Test folder `Blackberry 4` to `BlackBerry 4`; verified no class existed in only one released split. | Cleaning summary. | A single case-only correction; no semantic relabeling is evidenced. |
| Label encoding | `sklearn.preprocessing.LabelEncoder`, fit to sorted Training class names. IDs are non-ordinal. | 262 contiguous IDs and saved bidirectional mapping. | Stable label order shared by all models. |
| Internal split | `train_test_split(test_size=0.20, random_state=42, stratify=encoded_label)` on released Training. Released Test was retained. | 110,913/27,729/46,196. | Class-stratified but frame-level; no physical-object grouping. |
| Resize/standardize | `PIL.Image.convert('RGB')`; resize every original to `(224,224)` using `Image.Resampling.LANCZOS`; JPEG quality 95, subsampling 0. | 184,838 resized images. | Gives a common tensor size, but upsamples 100x100 images and adds no new spatial information. |
| Offline augmentation | Keras `RandomFlip('horizontal')`, `RandomRotation(0.10, fill_mode='reflect')`, `RandomZoom(0.10, fill_mode='reflect')`, and `RandomBrightness(0.15, value_range=(0,255))`, seeded from 42. Each Training class was balanced to 787. | 95,281 generated JPEGs; Validation/Test unchanged. | Training-only class balancing. `RandomRotation(0.10)` is a fraction of a full turn (approximately +/-36 degrees), not +/-10 degrees. |
| RGB/EXIF canonicalization | `ImageOps.exif_transpose(image).convert('RGB')`; stored as uint8 [0,255]. Numeric normalization deferred to model input. | 280,119 stored images including augmentation. | Corrects EXIF orientation and mode; no global mean/std image normalization was stored. |
| HOG generation | Open as grayscale (`convert('L')`), resize to 100x100 LANCZOS, then scikit-image HOG. Sharded NPZ storage. | 206,194 Training, 27,729 Validation, 46,196 Test vectors in the historical HOG archive. | HOG was computed for augmented Training too, but V2 final classical CV/fits used the original-image manifest and excluded augmentation. |

No source record was excluded for corruption or exact duplication. The six exact-duplicate records
remain part of the dataset. The Validation split was made before augmentation, preventing generated
versions of a Training image from being intentionally placed into Validation; this does not solve
related-frame leakage among different original files.

### 4.2 Model-specific pixel preprocessing

The stored representation is RGB uint8 [0,255]. For the transfer models, each Keras application's
own `preprocess_input` is applied immediately before the frozen backbone. MobileNetV2 maps inputs to
approximately [-1,1]; ResNet50 uses its Keras ImageNet preprocessing; EfficientNet-B0 uses the Keras
EfficientNet preprocessing embedded in the exported model. A historical preprocessing summary also
defines `/255` for a proposed custom CNN, but no custom CNN is among the six evaluated V2 models.

## 5. V2 partitions and validation workflow

### 5.1 Observation eligibility

| Stage | Eligible observations |
| --- | --- |
| Hyperparameter CV, all six models | 26,200 original V2 Training frames: exactly 100 per class; no offline augmentation. |
| Classical final fit | 51,667 original V2 Training frames, up to 200 per class. |
| CNN original-only diagnostic | The same 51,667 original Training embeddings. |
| CNN augmented final fit | 51,667 original embeddings plus 25,542 sampled offline-augmented embeddings (up to 100 per class), total 77,209. |
| Validation | All 27,729 V2 Validation originals. Used for reported diagnostics and cross-model selection. |
| Test | All 46,196 released Test originals; materialized after a selection lock was written. |

An older non-namespaced `results/logs/group_data_features/stage_summary.json` reports a 74,712-row,
300-per-class subset. That belongs to an earlier run. The authoritative namespaced
`results/logs/final_evaluation_v2/group_data_features/stage_summary.json` and executed model output
show the final V2 fit used 51,667 rows.

### 5.2 Fold construction

`build_train_subset` operates separately per encoded class with seed 42:

1. Randomly permute the class's V2 Training rows and retain up to 200.
2. Assign `class_rank`; initialize `fold_id=-1`.
3. Naturally order those retained rows by filename/rotation prefix (`plain`, `r_`, `r2_`) and numeric index.
4. Select 100 positions spread with `numpy.linspace` over that ordered retained subset.
5. Split the 100 selected rows into five 20-row blocks and assign fold IDs 0-4.

All six models use these saved fold IDs. Each outer fold therefore has 20 held-out frames per class
(5,240 rows) and 80 training frames per class (20,960 rows). This is a deterministic,
per-class sequence-spread/blocked diagnostic, not `StratifiedKFold`, random frame CV, or group CV.
Because the first step randomly subsamples frames and no reliable physical-object ID is used, it cannot
establish object independence.

For CNN head CV, each outer-training portion is further split 90/10 with stratification and seed
`42 + fold_id`; this inner split controls early stopping. The outer held-out fold is not used to select
epochs. Classical scaling and PCA are fitted inside each outer fold through an sklearn `Pipeline`.

### 5.3 Selection and Test gate

CV macro-F1 selected each model's feature/head hyperparameters. The full Validation partition was then
used to compare final fitted models. The declared selection rule treated models within 0.005 of the
highest Validation macro-F1 as tied, breaking ties by lower batch-1 latency and then smaller model.
The locked artifact selected Logistic Regression and recorded that Test had not yet been materialized.
A separate SHA-256 unlock record preceded Test scoring.

All six Test scores were subsequently saved for reporting. There is no evidence that Test values were
used to choose the originally locked winner. However, the locked comparison rows are not identical to
the current ResNet50 and EfficientNet artifacts (Section 15.2). Therefore, the repository proves a
gate for the state captured by the lock, but it does not prove that every currently saved model and
summary was immutable after unlocking Test.

## 6. Handcrafted feature engineering

### 6.1 HOG

HOG is generated with `skimage.feature.hog` on a Pillow grayscale 100x100 image:

| Parameter | Value |
| --- | --- |
| Orientations | 9 |
| Pixels per cell | 8x8 |
| Cells per block | 2x2 |
| Block normalization | L2-Hys |
| Feature vector | 4,356 float values |

The final-evaluation feature builder reused stored HOG vectors and spot-checked 20 recomputed images
with tolerance `1e-3`; the saved stage summary reports maximum difference 0.0. Feature blocks were
stored as float16 and converted to float32 on load.

### 6.2 HSV histogram

The canonical implementation uses OpenCV `cvtColor(..., COLOR_RGB2HSV)` and `calcHist` across channels
[H,S,V], with bins `(8,8,8)` and ranges H [0,180), S/V [0,256). The 3-D histogram is flattened and
divided by its sum, producing 512 values. Concatenating HOG followed by HSV yields **4,868 features**.

### 6.3 Classical feature preprocessing

Every classical estimator is one sklearn pipeline:

`StandardScaler -> PCA(svd_solver='randomized', random_state=42) -> classifier`

Scaler and PCA are fitted only on the training portion of each CV fold and refitted on the final
Training subset. The serialized artifacts confirm this structure. Logistic Regression and Linear SVM
use 512 PCA components; Random Forest uses the fixed baseline of 128 components. No independent
feature selector is implemented.

## 7. Classical model methodology

| Model | Estimator and role | Baseline | Search and selected final configuration |
| --- | --- | --- | --- |
| Logistic Regression | `sklearn.linear_model.LogisticRegression`; multinomial linear probabilistic baseline under sklearn's fitted multiclass behavior. | PCA 256; C=1; `max_iter=1000`; seed 42. | Grid: PCA {256,512} x C {0.1,1}. Selected PCA 512, C=0.1. Serialized model confirms `max_iter=1000`, no class weights. |
| Linear SVM | `OneVsRestClassifier(LinearSVC)`; one linear margin classifier per class. | PCA 256; C=1; `max_iter=5000`; `tol=1e-3`; seed 42; OVR `n_jobs=2`. | Grid: PCA {256,512} x C {0.01,0.1,1}. Selected PCA 512, C=0.01. Decision scores, not calibrated probabilities, are used for ranking/top-3. |
| Random Forest | `RandomForestClassifier`; nonlinear tree ensemble baseline. | PCA 128; 50 trees; depth 25; leaf >=2; `max_features='sqrt'`; `max_samples=0.5`; seed 42; `n_jobs=2`. | Deterministic 4-draw `ParameterSampler` over trees {50,100}, depth {15,25,35}, leaf {1,2,4}, features {sqrt,0.1}. Selected 100 trees, depth 35, leaf 4, features 0.1. PCA stayed 128. Final artifact caps each tree at 20,960 bootstrap rows. |

The classical notebooks also ran a HOG-only versus HOG+HSV ablation before the tuned search. HOG+HSV
was used for all three final models and materially improved mean CV macro-F1 in the saved summaries.
No offline augmented images were used by classical CV or final fit.

## 8. Deep transfer-learning methodology

### 8.1 Shared strategy

The three CNN-labelled experiments are **frozen-backbone transfer learning with cached feature
extraction**, not end-to-end CNN training. Keras Applications are constructed with
`include_top=False`, `weights='imagenet'`, `pooling='avg'`, input `(224,224,3)`, and
`trainable=False`. Cached embeddings feed a small Keras Sequential head. Exported models combine
model-specific preprocessing, the frozen backbone, and the head.

Heads use Adam, sparse categorical cross-entropy, batch size 64, maximum 15 epochs, and 262-way
softmax. During outer CV, early stopping monitors inner `val_loss`, patience 3, and restores best
weights. The median completed epochs across folds becomes a fixed final-fit epoch count; all selected
runs used 15. The final refit has no early stopping, ReduceLROnPlateau, or checkpoint callback.
The configured fine-tuning block (last 30 layers, learning rate 1e-5, 3 epochs) was not executed for
the reported final models; saved backbones are frozen.

### 8.2 Per-model specifications

| Model | Keras constructor / pooled embedding | Manual candidates | Selected saved head |
| --- | --- | --- | --- |
| MobileNetV2 | `tf.keras.applications.mobilenet_v2.MobileNetV2`; global average pooling; 1,280 dims. | (lr 1e-3, dropout .2, hidden 0), (1e-3,.5,0), (3e-4,.2,0), (3e-4,.5,256). | Dropout .2 -> Dense(262, softmax); Adam 1e-3. |
| ResNet50 | `tf.keras.applications.resnet50.ResNet50`; global average pooling; 2,048 dims. | (1e-3,.2,0), (3e-4,.5,0), (3e-4,.5,256). | Dense(256, ReLU) -> Dropout .5 -> Dense(262, softmax); Adam 3e-4. |
| EfficientNet-B0 | `tf.keras.applications.efficientnet.EfficientNetB0`; global average pooling; 1,280 dims. | (1e-3,.2,0), (3e-4,.5,0), (3e-4,.5,256). | Dropout .2 -> Dense(262, softmax); Adam 1e-3. |

Direct inspection of the `.keras` archives confirms the backbone names, frozen state, head layers,
optimizer, learning rate, and loss shown above. Every final CNN head was fitted to 51,667 original
embeddings plus 25,542 sampled augmentations. Original-only and augmented variants were both evaluated
on the same Validation set; the augmented variant is the saved final model even where the original-only
diagnostic scored slightly higher (notably MobileNetV2).

## 9. Hyperparameter optimization and model selection

| Model | Search budget | CV-selected setting | CV selection metric |
| --- | ---: | --- | --- |
| Logistic Regression | 4 grid settings x 5 folds, plus 2 feature ablations | C=.1, PCA=512 | Mean macro-F1 |
| Linear SVM | 6 grid settings x 5 folds, plus 2 feature ablations | C=.01, PCA=512 | Mean macro-F1 |
| Random Forest | 4 sampled settings x 5 folds, plus 2 feature ablations | 100 trees, depth 35, leaf 4, max_features=.1; PCA=128 fixed | Mean macro-F1 |
| MobileNetV2 | 4 heads x 5 outer folds, then 2 final preprocessing variants | lr=.001, dropout=.2, no hidden layer; 15 epochs | Mean outer-fold macro-F1 |
| ResNet50 | 3 heads x 5 outer folds, then 2 final preprocessing variants | lr=.0003, dropout=.5, 256 hidden units; 15 epochs | Mean outer-fold macro-F1 |
| EfficientNet-B0 | 3 heads x 5 outer folds, then 2 final preprocessing variants | lr=.001, dropout=.2, no hidden layer; 15 epochs | Mean outer-fold macro-F1 |

Candidate counts in model summaries include the two ablation/preprocessing variants: 6, 8, 6, 6,
5, and 5 respectively. The search budgets are not computationally equal across model families, and
no statistical significance test was run. Validation was used for cross-model selection after CV-based
within-model tuning. Test was intended only for post-lock reporting.

## 10. Evaluation methodology

`evaluation.compute_metrics` fixes the label order to `numpy.arange(262)` and uses sklearn:

- accuracy: fraction of exactly correct class IDs;
- macro precision, recall, and F1: unweighted mean across all 262 classes;
- weighted precision, recall, and F1: class-support-weighted mean;
- top-3 accuracy: `top_k_accuracy_score(..., k=3, labels=0..261)` using probabilities or SVM decision scores;
- per-class precision, recall, F1, and support with the same fixed order;
- confusion analysis from count matrices and the highest off-diagonal pairs.

`zero_division=0` is used for precision/recall/F1, so an absent or never-predicted class contributes
zero rather than NaN. All classes are present in Validation and Test. A “numeric variant accuracy” that
collapses numeric suffixes was also recorded, but it is not a scientifically defined produce-superclass
metric and should not be used as the primary result.

Training duration is wall-clock final-fit time where recorded. Latency is median end-to-end milliseconds
per image after 20 warm-ups and 200 timed batch-1 runs (batch 64 uses 20 timed runs); classical timing
includes HOG/HSV extraction. Model size is serialized bytes divided by 1e6. These timings came from
CPU/no-GPU Colab environments and are not hardware-normalized. MobileNetV2 final-fit time and batch-64
latency are absent from its current summary.

## 11. Methodology workflow

```mermaid
flowchart TD
    A[Existing Fruits-360 100x100 archive\n138,642 Training + 46,196 Test] --> B[Audit and case-only label correction\n0 corrupt; 6 exact-duplicate records]
    B --> C[LabelEncoder + stratified 80/20 split of released Training\nseed 42]
    C --> D[110,913 Training]
    C --> E[27,729 Validation]
    A --> F[46,196 released Test retained]
    D --> G[Resize 224x224 RGB + EXIF canonicalization]
    E --> G
    F --> G
    D --> H[Training-only offline augmentation\n95,281 generated]
    G --> I[Original-only shared subset\n51,667 final-fit; 26,200 CV]
    I --> J[HOG 4,356 + HSV 512]
    J --> K[Scaler -> PCA -> LR / Linear SVM / RF]
    I --> L[Model-specific ImageNet preprocessing\nfrozen pooled embeddings]
    H --> L
    L --> M[MobileNetV2 / ResNet50 / EfficientNet-B0 heads]
    K --> N[5 shared sequence-spread folds\nCV macro-F1 tuning]
    M --> N
    N --> O[Final fit + Validation diagnostics]
    O --> P[Lock selection by macro-F1 tie rule\nLogistic Regression selected]
    P --> Q[Unlock and score released Test\nall six results saved]
```

## 12. Verified experimental results

All percentages below are fractions on [0,1]. CV is mean +/- population standard deviation across the
five shared outer folds. Validation and Test values were recomputed from the saved prediction arrays
and match the repository tables exactly.

| Model | CV macro-F1 | Validation accuracy | Validation macro-F1 | Validation macro P/R | Test accuracy | Test macro-F1 | Test macro P/R | Test top-3 | Final fit seconds | Size MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | .864816 +/- .037707 | .997908 | .998169 | .998189 / .998174 | .961469 | .959631 | .964625 / .960451 | .985150 | 209.18 | 10.384 |
| Linear SVM | .833547 +/- .033963 | .993617 | .994488 | .994470 / .994617 | .953199 | .950706 | .955112 / .952369 | .980258 | 1280.50 | 10.392 |
| Random Forest | .642036 +/- .084335 | .957878 | .962449 | .961646 / .965242 | .848580 | .843601 | .854212 / .852665 | .915555 | 331.53 | 38.823 |
| MobileNetV2 | .962527 +/- .015563 | .999387 | .999469 | .999515 / .999440 | .988809 | .989249 | .990480 / .989294 | .998658 | Not reported | 13.654 |
| ResNet50 | .978466 +/- .009819 | 1.000000 | 1.000000 | 1.000000 / 1.000000 | **.995129** | **.994575** | .995059 / .994773 | **.998788** | 55.69 | 102.123 |
| EfficientNet-B0 | .976633 +/- .012090 | 1.000000 | 1.000000 | 1.000000 / 1.000000 | .994632 | .994557 | .995231 / .994487 | .998723 | 55.07 | 21.078 |

Weighted Test F1 values are .960251, .951163, .842960, .988715, .995019, and .994523 in the same
row order. The highest current Validation macro-F1 is a tie between ResNet50 and EfficientNet-B0;
ResNet50 has the highest Test macro-F1. The predeclared operational selection nevertheless chose
Logistic Regression because it was within 0.005 of the then-best Validation score and was fastest and
smallest among tied candidates. Test results must not be used retrospectively to redefine that selection.

## 13. Computational evidence and artifacts

| Model | Batch-1 latency ms | Batch-64 ms/image | Artifact |
| --- | ---: | ---: | --- |
| Logistic Regression | 10.822 | 5.923 | `models/final_evaluation_v2/IT25100025_logistic_regression/final_model.joblib` |
| Linear SVM | 66.383 | 6.539 | `models/final_evaluation_v2/IT25102112_linear_svm/final_model.joblib` |
| Random Forest | 41.615 | 10.198 | `models/final_evaluation_v2/IT25101896_random_forest/final_model.joblib` |
| MobileNetV2 | 84.186 | Not reported | `models/final_evaluation_v2/IT25101958_mobilenetv2/final_model.keras` |
| ResNet50 | 87.840 | 3.362 | `models/final_evaluation_v2/IT25102050_resnet50/final_model.keras` |
| EfficientNet-B0 | 79.450 | 2.005 | `models/final_evaluation_v2/IT25100874_efficientnet_b0/final_model.keras` |

Latency and fit time are available measurements, but memory consumption, energy, FLOPs, and peak RAM
were not systematically measured. The Random Forest code estimates in-memory node-array size, but no
such value is part of the consolidated final summary.

## 14. Reproducibility

Strengths include saved seeds, ordered labels, archive SHA-256 values, a shared fold manifest, fold-level
checkpoints, complete search tables, per-model summaries, serialized estimators, prediction arrays,
per-class reports, confusion pairs, a selection lock/unlock digest, and environment capture. The
prediction arrays allow metric reproduction without retraining.

Important constraints:

- Large source images, derived features, and embeddings are external to a normal clone.
- V2 executed mainly in Google Colab using absolute Drive paths.
- Namespaced feature metadata records Python 3.13.16, sklearn 1.6.1, TensorFlow 2.21.0, and no GPU;
  Test reporting records Python 3.13.18 and TensorFlow 2.21.0.
- Current `pyproject.toml` requires Python `<3.13` and TensorFlow `<2.20`; `requirements.txt` also caps
  TensorFlow below 2.20. These declarations do not reproduce the recorded V2 environment.
- Loading joblib artifacts locally under sklearn 1.9.1 emits version-mismatch warnings because they
  were serialized under 1.6.1. Configuration inspection succeeded, but inference should use the
  recorded compatible version.

## 15. Scientific limitations and consistency review

### 15.1 Confirmed limitations

1. **Non-independent frames.** V2 folds and released partitions contain related rotation-video frames;
   no validated physical-object group ID was used.
2. **Sequence proxy is not group CV.** The five-fold construction spreads and blocks selected filenames,
   but cannot guarantee unseen objects and begins with a random per-class subsample.
3. **Controlled-domain evaluation.** Results concern isolated, segmented produce against controlled
   backgrounds; no real-store or external-camera validation exists.
4. **Validation/CV discrepancy.** Near-perfect frame-level Validation scores coexist with materially
   lower sequence-spread CV and Test scores, consistent with partition difficulty and related-frame
   effects. These metrics are not interchangeable.
5. **Unequal model budgets.** Search spaces, representation dimensions, pretrained information, and
   training costs differ across families. This is a practical comparison, not a controlled test of one
   factor at a time.
6. **Augmentation asymmetry.** Classical finals use originals only; CNN finals add capped augmentation.
   This is documented model-specific methodology, but it prevents attributing performance differences
   solely to classifier architecture.
7. **No external/generalization test.** The released Test folder does not establish new physical objects,
   new collection conditions, or retail deployment performance.

### 15.2 Confirmed artifact conflicts

- `final_selection.json` contains older EfficientNet-B0 and ResNet50 rows. Its ResNet50 entry specifies
  lr=.001, dropout=.2, no hidden layer, whereas the current model summary, CV table, notebook output,
  and saved head all specify lr=.0003, dropout=.5, Dense(256). Its EfficientNet and ResNet metrics and
  latency values also differ from current summaries.
- The current saved Validation predictions reproduce the current summaries, and the saved Keras
  structures reproduce their current head specifications. These are used for the results table.
- The discrepancy means the lock's exact comparison snapshot should not be represented as identical
  to the current six saved artifacts. The selected model (Logistic Regression) is unchanged and remains
  within the current 0.005 quality-tie set.
- `best_available_model.json` is an earlier provisional five-model snapshot missing Linear SVM; it is
  not the final six-model result.
- Older non-namespaced feature/training summaries report different row budgets and Logistic Regression
  results. The `final_evaluation_v2` namespace and current serialized artifacts take precedence.

### 15.3 What remains technically sound

Within the frame-level scope, the preprocessing is deterministic and traceable; class labels and splits
are consistent; scaler/PCA fitting is fold-local; all models share the same outer CV rows and folds;
augmentation is excluded from CV; fixed-class metrics are correctly implemented; predictions reproduce
reported results; and Test access is explicitly gated. These properties support an internally useful
comparison of methods on the retained V2 protocol. They do not repair its independence or domain-shift
limitations.

## 16. Defensible interpretation

V2 demonstrates that, on this 262-class controlled snapshot and its frame-level partitions, frozen
ImageNet features with small heads substantially outperform HOG+HSV classical models on the
sequence-spread diagnostic and released Test. It also demonstrates that HSV adds useful information
to HOG for all three classical methods. The result does not prove novel algorithms, object-independent
recognition, retail readiness, or superiority over published studies that use different Fruits-360
versions, splits, class counts, independence units, augmentation, or pretrained models.

## 17. Source and artifact references

### Core V2 implementation

- `src/producevision360/config.py` — seeds, data budgets, feature settings, model registry, search spaces,
  metrics, latency, and selection policy.
- `src/producevision360/data.py` — archive validation, manifests, deterministic subset and fold construction.
- `src/producevision360/features.py` — HOG verification, HSV histogram, concatenation, and NPZ storage.
- `src/producevision360/classical.py` — sklearn pipelines, searches, final fits, and image-to-prediction latency.
- `src/producevision360/cnn.py` — frozen backbones, embeddings, nested head CV, final heads, and augmentation sampling.
- `src/producevision360/evaluation.py` — metric, per-class, timing, size, plotting, and experiment-log functions.
- `src/producevision360/comparison.py` — selection lock, Test unlock, and final evaluation functions.

### Executed notebooks

- `notebooks/01_data_preparation/01_dataset_acquisition.ipynb`
- `notebooks/01_data_preparation/02_dataset_audit_and_eda.ipynb`
- `notebooks/01_data_preparation/03_data_preparation_pipeline.ipynb`
- `notebooks/02_baseline_preprocessing/01_dataset_cleaning_audit.ipynb` through
  `06_hog_feature_engineering.ipynb`
- `notebooks/03_evaluation/archive_v2_frame_level/00_evaluation_configuration.ipynb`
- `notebooks/03_evaluation/archive_v2_frame_level/01_evaluation_utilities.ipynb`
- `notebooks/03_evaluation/archive_v2_frame_level/02_data_and_feature_preparation.ipynb`
- Six `IT...` model notebooks and `09_model_comparison.ipynb` /
  `10_best_available_model_summary.ipynb` in the same archive.

### Compact evidence

- `results/outputs/*/stage_summary.json` and preprocessing/label configuration JSON files.
- `data/features/final_evaluation_v2/dataset_info.json`.
- `results/logs/final_evaluation_v2/group_data_features/stage_summary.json`.
- `results/evaluation/final_evaluation_v2/*/model_summary.json` and `cv_search_results.csv`.
- `results/evaluation/final_evaluation_v2/*/validation_predictions.npz`.
- `results/evaluation/final_evaluation_v2/group_model_comparison/test_results.csv` and
  `test_predictions/*.npz`.
- `results/evaluation/final_evaluation_v2/group_model_comparison/final_selection.json`,
  `test_unlocked.json`, and `final_conclusion.json`.
- `models/final_evaluation_v2/*/final_model.*` and CNN `final_head.keras` artifacts.

### Later provenance/limitation evidence for the same archive (not V2 methodology)

- `data/metadata/final_evaluation/01_census/census.json` and `fingerprint.json`.
- `data/metadata/final_evaluation/03_groups/source_inventory.json` — embedded upstream README/version.
- `data/metadata/final_evaluation/03_groups/grouping_decision.json` — confirms that later group-aware
  publication remained blocked; its provisional groups are not used here.
