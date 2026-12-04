# ProduceVision360 V2: Literature-Comparison Profile

## 1. How to use this profile

This document is a compact, paper-comparison-ready profile of the implemented V2 study. It should be
used to screen Fruits-360 publications for methodological equivalence before comparing headline
accuracy. The detailed evidence trail and caveats are in `docs/v2_methodology.md`.

V2 is a six-model comparison on controlled, isolated, single-produce image classification. It is not
object detection, segmentation, counting, multi-fruit recognition, quality grading, or verified
physical-object-independent evaluation.

## 2. Consolidated methodology comparison table

| Dimension | ProduceVision360 V2 |
| --- | --- |
| Research objective | Compare handcrafted-feature classical classifiers with frozen-backbone transfer learning for 262-class isolated produce classification; select a practical model using quality, latency, and size. |
| Dataset | Fruits-360 `100x100`, embedded upstream version 2026.8.30.0; processed archive SHA-256 `17d422...bc396`. |
| Source | Existing Kaggle archive (`moltean/fruits`) reused by the executed acquisition notebook; GitHub URL also recorded in final metadata. |
| Original scale | 184,838 JPEG RGB images; 262 classes; released Training 138,642 and Test 46,196. |
| Data collection | Rotation-video frames of produce on a motor, controlled white background, background extraction; many related frames per physical item. |
| V2 split | Released Training split stratified 80/20 with seed 42 -> 110,913 Training, 27,729 Validation; released Test retained at 46,196. |
| Independent unit | Image frame. Physical-object IDs were unavailable and not used. |
| Cleaning | `PIL.Image.verify`; dimensions/mode audit; MD5 exact-duplicate audit; one case-only Test label correction. Zero corrupt; six duplicate records; duplicates retained. |
| Image preparation | RGB conversion; Pillow LANCZOS 100x100 -> 224x224; later EXIF transpose and RGB uint8 canonicalization. |
| Augmentation | Training only: horizontal flip, Keras rotation factor .10, zoom .10, brightness .15; 95,281 files generated to balance stored Training classes to 787. |
| Augmentation in evaluation | Excluded from all CV. Excluded from classical final fits. CNN final heads used up to 100 augmentations/class (25,542) plus 51,667 originals. |
| HOG | 100x100 grayscale; 9 orientations; 8x8 pixels/cell; 2x2 cells/block; L2-Hys; 4,356 dims. |
| HSV | OpenCV RGB->HSV; joint 8x8x8 histogram; H [0,180), S/V [0,256); sum-normalized; 512 dims. |
| Combined feature | HOG followed by HSV: 4,868 dims, float32 at training time. |
| Classical preprocessing | `StandardScaler` -> randomized PCA -> classifier, fitted within every fold. PCA 512 for LR/SVM, 128 for RF. |
| Classical models | Logistic Regression; one-vs-rest LinearSVC; Random Forest. |
| Learned representation | ImageNet-pretrained MobileNetV2, ResNet50, EfficientNet-B0; `include_top=False`, global average pooling, frozen backbones, cached embeddings. |
| CNN heads | 262-way softmax; optional Dense(256, ReLU); dropout; Adam; sparse categorical cross-entropy. |
| CV | Shared 5-fold, per-class filename-sequence-spread/blocked proxy on 26,200 originals (100/class); not object-group CV. |
| CNN early stopping | Inner stratified 10% split of each outer-training fold; `val_loss`, patience 3, restore best weights. Final epoch count = median CV epochs (15). |
| Hyperparameter optimization | LR/SVM grid; RF four deterministic random samples; CNN manual head grids. Primary within-model metric: mean CV macro-F1. |
| Final fitting | Classical: 51,667 originals, up to 200/class. CNN: 51,667 originals + 25,542 offline augmentations. |
| Cross-model selection | Validation macro-F1; within .005 is a tie; then lower batch-1 latency and model size. Logistic Regression was locked as operational selection. |
| Test protocol | Selection lock and digest written before Test materialization; all six later scored on released Test. Current artifact set has a documented post-lock consistency conflict. |
| Metrics | Accuracy; macro/weighted precision, recall, F1; top-3; per-class report; confusion pairs; numeric-suffix diagnostic; fit time; CPU latency; serialized size. |
| Unmeasured | Peak memory, energy, FLOPs, hardware-normalized throughput, calibration, confidence intervals, statistical significance. |
| Real-world validation | None. |
| Contribution type supported | Comparative experimental framework, feature-combination investigation, high-class-count benchmark, and reproducible engineering integration. No new algorithm/architecture. |

## 3. Six-model specification table

| Model | Representation | Estimator/head | Search | Verified selected configuration | Final training data |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | HOG+HSV -> scaler -> PCA | sklearn `LogisticRegression` | PCA {256,512}; C {.1,1} | PCA 512; C=.1; max_iter=1000; no class weights | 51,667 originals |
| Linear SVM | HOG+HSV -> scaler -> PCA | `OneVsRestClassifier(LinearSVC)` | PCA {256,512}; C {.01,.1,1} | PCA 512; C=.01; max_iter=5000; tol=.001 | 51,667 originals |
| Random Forest | HOG+HSV -> scaler -> PCA | `RandomForestClassifier` | 4 sampled combinations of trees/depth/leaf/features | PCA 128; 100 trees; depth 35; leaf 4; max_features=.1; max_samples=20,960 | 51,667 originals |
| MobileNetV2 | Frozen ImageNet MobileNetV2, GAP, 1,280-d embedding | Dropout -> Dense(262, softmax) | 4 manual heads | Adam .001; dropout .2; no hidden layer; batch 64; 15 epochs | 51,667 originals + 25,542 aug. |
| ResNet50 | Frozen ImageNet ResNet50, GAP, 2,048-d embedding | Dense(256, ReLU) -> Dropout -> Dense(262, softmax) | 3 manual heads | Adam .0003; dropout .5; hidden 256; batch 64; 15 epochs | 51,667 originals + 25,542 aug. |
| EfficientNet-B0 | Frozen ImageNet EfficientNetB0, GAP, 1,280-d embedding | Dropout -> Dense(262, softmax) | 3 manual heads | Adam .001; dropout .2; no hidden layer; batch 64; 15 epochs | 51,667 originals + 25,542 aug. |

All CNN backbones are frozen. V2 did not perform end-to-end fine-tuning. The ResNet50 saved model and
head directly confirm the 256-unit selected head despite an older conflicting row in the selection lock.

## 4. Verified results

### 4.1 Primary consolidated table

| Model | CV macro-F1 mean +/- SD | Val acc. | Val macro-F1 | Test acc. | Test macro-F1 | Test macro precision | Test macro recall | Test weighted F1 | Test top-3 | Fit s | Size MB | Batch-1 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | .864816 +/- .037707 | .997908 | .998169 | .961469 | .959631 | .964625 | .960451 | .960251 | .985150 | 209.18 | 10.384 | 10.822 |
| Linear SVM | .833547 +/- .033963 | .993617 | .994488 | .953199 | .950706 | .955112 | .952369 | .951163 | .980258 | 1280.50 | 10.392 | 66.383 |
| Random Forest | .642036 +/- .084335 | .957878 | .962449 | .848580 | .843601 | .854212 | .852665 | .842960 | .915555 | 331.53 | 38.823 | 41.615 |
| MobileNetV2 | .962527 +/- .015563 | .999387 | .999469 | .988809 | .989249 | .990480 | .989294 | .988715 | .998658 | Not reported | 13.654 | 84.186 |
| ResNet50 | **.978466 +/- .009819** | 1.000000 | 1.000000 | **.995129** | **.994575** | .995059 | **.994773** | **.995019** | **.998788** | 55.69 | 102.123 | 87.840 |
| EfficientNet-B0 | .976633 +/- .012090 | 1.000000 | 1.000000 | .994632 | .994557 | **.995231** | .994487 | .994523 | .998723 | 55.07 | 21.078 | 79.450 |

CV values are five-fold means on the 26,200-row sequence-spread pool. Validation values use 27,729
frames. Test values use 46,196 released Test frames. Saved predictions reproduce every displayed
Validation/Test value. These three result types are not interchangeable.

### 4.2 Interpretation

- ResNet50 has the highest current sequence-spread CV mean and released-Test macro-F1.
- ResNet50 and EfficientNet-B0 tie at 1.0 current Validation macro-F1.
- Logistic Regression was the **predeclared operational selection**, not the highest Test model: it was
  within the .005 Validation tie band and had the lowest measured latency and size among tied models.
- HOG+HSV ablation CV macro-F1 exceeded HOG-only for LR (.844833 vs .686557), SVM (.792059 vs
  .569652), and RF (.565199 vs .501165). The tuned results above use HOG+HSV.
- Near-perfect frame-level Validation performance must not be interpreted as real-store or unseen-object
  performance.

## 5. Methodological strengths

1. Large, fine-grained 262-class comparison with complete label ordering and all classes present in every
   reported partition.
2. Explicit comparison of handcrafted shape+color features with three pretrained learned representations.
3. Shared outer rows/folds across all six models; augmented images excluded from tuning CV.
4. Fold-local scaler/PCA fitting prevents conventional preprocessing leakage.
5. Nested inner split for CNN early stopping keeps outer-fold labels out of epoch selection.
6. Validation-based selection is separated from an explicit Test unlock step.
7. Saved folds, checkpoints, search tables, summaries, models, predictions, per-class reports, and archive
   hashes create an unusually inspectable evidence trail.
8. Performance, latency, and size were all measured, supporting a practical quality/efficiency decision.

## 6. Methodological limitations

| Severity/type | Limitation | Consequence for comparison |
| --- | --- | --- |
| Confirmed | Image frames, not physical objects, are the observation unit. | Do not compare directly with object-independent or subject/group-held-out studies. |
| Confirmed | Released and internal partitions can contain related frames. | Accuracy may be optimistic for unseen objects. |
| Confirmed | Sequence-spread folds are a filename proxy, not validated group CV. | Treat CV as a stricter diagnostic, not proof of independence. |
| Confirmed | Controlled single-object white-background images only. | No evidence for store scenes, clutter, bags, hands, glare, or multiple items. |
| Confirmed | CNNs receive capped augmentation; classical finals do not. | Family differences combine representation, pretraining, and data treatment. |
| Confirmed | Search budgets differ by model. | “Best algorithm” claims must be limited to the executed budgets. |
| Confirmed | No external dataset or locally collected retail images. | Domain generalization is untested. |
| Confirmed | Current dependency declarations conflict with recorded Python/TensorFlow versions. | Exact reruns require reconstructing the recorded environment. |
| Artifact conflict | Locked selection rows contain older ResNet50/EfficientNet results than current artifacts. | Cite current saved predictions/models for results and separately disclose the lock snapshot. |
| Missing | No confidence intervals, repeated seeds, significance tests, calibration, peak RAM, energy, or FLOPs. | Papers reporting these have broader evidence than V2. |

The related-frame issue does not make every V2 result meaningless. The results remain descriptive of the
specific retained frame-level protocol and useful for within-repository method comparison. They do not
support object-independent or retail-generalization claims.

## 7. Candidate contribution assessment

| Candidate | Classification | Literature-review treatment |
| --- | --- | --- |
| HOG, HSV histograms, scaler/PCA, LR/SVM/RF | Established existing methodology | Background/baseline; do not claim novelty. |
| ImageNet-frozen MobileNetV2, ResNet50, EfficientNet-B0 | Established existing methodology | Compare exact backbone, preprocessing, frozen/fine-tuned status, and head. |
| Joint HOG+HSV 4,868-d representation on 262 classes | Potential research contribution requiring literature verification | Search whether this exact feature combination, dimensionality, and dataset scale were studied. |
| Six-model classical-vs-transfer comparison on one 262-class snapshot | Potential experimental contribution | Verify whether an equivalent model set and controlled protocol already exists. |
| 262-class / 184,838-image evaluated scale | Potential experimental contribution | Compare only with papers using the same version/class count; scale alone is not novelty. |
| Shared fold manifest and prediction-level evidence | Potential engineering contribution | Evaluate reproducibility relative to published artifact availability. |
| Test lock plus quality/latency/size selection rule | Potential engineering/experimental contribution | Check whether comparable studies predeclare selection and measure deployment-oriented cost. |
| Object-independent validation | Unsupported novelty claim | V2 did not implement or verify it. |
| Novel classifier or architecture | Unsupported novelty claim | All algorithms and architectures are established. |
| Real-world smart-checkout validation | Unsupported novelty claim | No real-world evaluation was performed. |

No candidate above is novel merely because it exists in V2. Literature evidence is required.

## 8. Research-gap investigation questions

The literature review should answer the following, recording exact page/table/section evidence for every
included paper:

1. Which Fruits-360 branch, archive date/version, class count, and image count was used?
2. Did the paper use the released Training/Test split, create its own Validation split, or merge/resplit
   frames? What seeds and ratios were reported?
3. What was the independent unit: frame, video sequence, physical object, variety, subject, or collection
   session? Were related frames kept together?
4. Did the authors acknowledge that classic Fruits-360 partitions can contain frames of the same object?
5. Did they evaluate unseen physical objects, new varieties, external cameras, or real retail scenes?
6. Were corrupt files, exact duplicates, near-duplicates, or label inconsistencies audited and removed?
7. Were source 100x100 images resized? To what size, interpolation, color order, and normalization?
8. Was augmentation training-only? Which transformations, ranges, seeds, balance policy, and generated
   sample counts were used?
9. Did any paper use HOG with the same 9/8x8/2x2/L2-Hys configuration and 4,356 dimensions?
10. Did any paper use a joint 8x8x8 HSV histogram (512 dims), normalize it to unit sum, or concatenate it
    with HOG to 4,868 dimensions?
11. Were StandardScaler and PCA used, with what component counts, and were they fitted inside CV folds?
12. Were Logistic Regression, Linear SVM/LinearSVC, and Random Forest compared on identical features and
    partitions? Were SVM scores calibrated?
13. Were MobileNetV2, ResNet50, or EfficientNet-B0 used? Record exact variants, libraries, weights,
    input sizes, pooling, head layers, and trainable layers.
14. Was transfer learning frozen feature extraction, cached embeddings, partial fine-tuning, or end-to-end
    training? Do not group these strategies together.
15. Did the study compare classical handcrafted features and deep transfer learning in the same protocol?
16. What CV splitter was used, how many folds, and were hyperparameters selected inside or outside CV?
17. Was a separate Validation set used for model selection, and was Test untouched until selection?
18. Which optimization metric and search budget were used per model? Were budgets comparable?
19. Are macro-F1, weighted F1, precision, recall, top-k, per-class results, and confusion matrices reported,
    or only accuracy?
20. Were latency, throughput, model size, memory, FLOPs, energy, and hardware measured with a reproducible
    protocol?
21. Are predictions, split manifests, seeds, code, environment versions, and trained artifacts available?
22. Are the paper's results directly comparable to V2's 26,200-row sequence-spread CV, 27,729-frame
    Validation, or 46,196-frame released Test—or to none of them?
23. Does the paper's contribution overlap V2's exact six-model set, HOG+HSV ablation, 262-class scale,
    or quality/latency/size selection?
24. After controlling for dataset version, split independence, augmentation, pretraining, and metrics,
    what genuine methodological difference remains that could form a defensible research gap?

## 9. Criteria for selecting comparable studies

### Include as primary comparators

Prefer peer-reviewed or otherwise methodologically complete studies that:

- use the classic Fruits-360 single-object classification task;
- state dataset version/date or enough counts/classes to identify the snapshot;
- report exact partitions and model methodology;
- evaluate at least one V2 model, representation, or directly comparable family;
- report held-out accuracy and preferably macro-F1/per-class results;
- provide enough detail to distinguish frozen features from fine-tuning.

### Include as secondary/contextual comparators

Studies with older class counts, custom subsets, detection/segmentation tasks, multi-fruit images,
external data, custom architectures, or object-independent splits may be valuable for context, but their
headline scores should not be placed in a direct ranking against V2.

### Exclude from quantitative comparison

Exclude studies that do not identify the dataset subset, train/test protocol, class count, or evaluation
partition; that report training accuracy only; or that conflate the classic 100x100 branch with
original-size, multi-fruit, 3-body-problem, or another Fruits-360 branch.

## 10. Criteria for methodological equivalence

A paper is strongly equivalent only if all of the following match or are explicitly normalized:

1. Dataset branch/version, 262 labels, and 184,838 original images.
2. Released Test membership and the V2 internal stratified 80/20 split.
3. Frame-level independent unit and treatment of related sequences.
4. 224x224 RGB preparation and the relevant model-specific preprocessing.
5. Same feature extraction and PCA pipeline for classical models.
6. Same pretrained weights, frozen backbone, global average pooling, and head for transfer models.
7. Same augmentation eligibility and final-training sample budget.
8. Same hyperparameter search candidates, five shared folds, and selection metric.
9. Same fixed 262-class macro/weighted metric calculation and top-3 definition.
10. Same evaluation partition for the value being compared.

If one or more conditions differ, report the difference explicitly and classify the comparison as
partial, contextual, or non-comparable rather than adjusting results informally.

## 11. Conditions for fair performance comparison

- Compare V2 Test only with results on the same released 46,196 Test frames.
- Compare V2 CV only with group/sequence construction of similar strictness and the same sample budget;
  do not compare it with random image-fold CV as if identical.
- Do not compare V2 Validation values to another paper's Test values without labeling both partitions.
- Match class count and class definitions; a 60-, 90-, 131-, or 262-class problem has different difficulty.
- Record whether ImageNet pretraining and offline augmentation were used.
- Prefer macro-F1 for class-balanced comparison; accuracy alone can hide class-specific failures.
- Treat hardware timing as comparable only when preprocessing boundary, batch size, device, warm-up, and
  timing statistic match.
- Do not infer object independence merely from a folder named Test.
- Do not rank papers by headline score until version, split, independent unit, and preprocessing are known.

## 12. Missing or conflicting evidence requiring follow-up

1. The exact timestamp at which the raw Kaggle archive was originally downloaded is not recorded.
2. V2 metadata itself did not record version 2026.8.30.0; this comes from the embedded README later
   inventoried from the same raw archive.
3. Reliable physical-object IDs are unavailable; later V3 proxy grouping was provisional and blocked,
   and is not part of V2.
4. The locked selection rows conflict with current ResNet50/EfficientNet summaries and saved models.
   A future archival repair may preserve both snapshots explicitly, but this report does not alter them.
5. MobileNetV2 final fit duration and batch-64 latency are absent from its current summary.
6. No repeated-seed uncertainty, confidence intervals, or significance tests were generated.
7. No external/real-store dataset, peak memory, energy, FLOPs, or calibrated confidence evaluation exists.
8. Dependency declarations do not match the recorded V2 Python/TensorFlow environment.

## 13. Evidence references

Use these repository paths when checking a paper comparison:

- Full methodology: `docs/v2_methodology.md`
- Dataset facts: `data/features/final_evaluation_v2/dataset_info.json`
- Cleaning/split/augmentation/HOG outputs: `results/outputs/*/stage_summary.json`
- Shared V2 subset/folds: `results/logs/final_evaluation_v2/group_data_features/stage_summary.json`
- Exact configuration: `src/producevision360/config.py`
- Feature/model/metric code: `src/producevision360/{features,classical,cnn,evaluation,comparison}.py`
- Per-model searches and summaries: `results/evaluation/final_evaluation_v2/<model>/`
- Validation predictions: `results/evaluation/final_evaluation_v2/<model>/validation_predictions.npz`
- Test table/predictions: `results/evaluation/final_evaluation_v2/group_model_comparison/`
- Serialized models: `models/final_evaluation_v2/<model>/`
- Dataset census/provenance only: `data/metadata/final_evaluation/01_census/` and
  `data/metadata/final_evaluation/03_groups/source_inventory.json`

The V3 group reports and notebooks must not be described as executed V2 methodology.
