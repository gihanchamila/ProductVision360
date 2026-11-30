# ProduceVision360 pre-training audit

**Audit date:** 2026-11-30  
**Repository state:** working tree at commit `4041b07228715e91afc86cb97630bb1c05c08924`, including the uncommitted changes listed in the audit limitations below  
**Scope:** static inspection, metadata reconstruction, digest checks, repository tests, and bounded analytical calculations only  
**Official Test handling:** no Test image was listed, opened, decoded, embedded, predicted, or evaluated by this audit

## 1. Executive decision

**FULL TRAINING IS NOT AUTHORIZED.**

The grouped-v3 direction is materially stronger than the archived frame-level experiment. The current metadata establishes unique development image rows, proxy-group-disjoint Training/Validation partitions, proxy-group-disjoint five-fold CV, complete 262-class coverage, and consistent active identifiers. The feature and model code also contains several good controls: fold-local sklearn preprocessing, checksum gates, atomic writes, immutable READY markers, explicit Test-path guards, convergence gates, probability-column checks, and Validation locking until within-family selection is frozen.

Those controls are not sufficient for a defensible full run yet. The principal blocking findings are:

1. **The proxy graph does not implement the stated all-pairs threshold rule.** It considers only five cosine-nearest candidates per image before applying the combined cosine/dHash rule. A qualifying pair outside that shortlist is never tested. No neighbour-count sensitivity or recall analysis demonstrates that five is sufficient.
2. **The repository's own leakage evidence remains `REVIEW_REQUIRED`.** Under accepted Candidate A, 60.45% of Validation images have a Training filename-family frame within index distance 1 and 75.53% within distance 2. This is not proof of specimen leakage, but it is strong residual sequence-dependence evidence. The three-line decision record does not explain why the remaining risk is accepted.
3. **CNN cache identity can be asserted rather than proved.** Legacy object-typed `row_id` fields are replaced with expected row IDs without reading the stored identities. Compatibility-hash overrides also deliberately reuse a prior run namespace after support-code changes, while shard markers do not bind backbone weight bytes, preprocessing implementation, TensorFlow/Keras version, mixed-precision policy, or producer code.
4. **CNN final epoch selection is wrong for its stated purpose.** The code records executed epochs, including patience epochs after the best `val_loss`, then uses their median for the final all-Training fit. It does not record the restored best epoch. Moreover, CV head fits use only three folds, while the final fit uses all five; the same epoch count therefore produces substantially more optimizer updates.
5. **The comparison/freeze producer-consumer contract is broken.** Five model READY markers omit `store_id` and `protocol_id`, but Notebook 15 requires those fields from whichever model wins. The freeze can therefore succeed only if Logistic Regression is the leader. Notebook 14 also does not recompute metrics from aligned predictions.
6. **The final ranking policy is not the documented preregistration.** README/config history names latency then size as tie-breakers (with a historical `0.005` tolerance), whereas Notebook 14 ranks by exact macro-F1, group-weighted macro-F1, accuracy, size, then model name. Runtime is excluded. This must be decided before Validation comparison, not after scores are visible.
7. **The generated environment is outside the declared environment.** Readiness evidence records Python 3.13.18, TensorFlow 2.21.0, and OpenCV 5.0.0, while `pyproject.toml` requires Python `<3.13`, TensorFlow `<2.20`, and OpenCV `<5`. The runtime check nevertheless passes. The local audit likewise ran under unsupported Python 3.13.
8. **The declared READY feature payload is unavailable in this checkout.** The feature index, 68 NPZ payloads, Training/Validation Parquet indexes, and image/HOG archives referenced by reports are absent. Their reports and sidecars can be inspected, but their numerical contents and hashes cannot be independently reverified here.

Until these are corrected and the bounded verification suite is rerun in a supported clean environment, spending the compute for six full models risks producing results that cannot support the intended claims.

## 2. Evidence status and audit limitations

### 2.1 Working-tree state

The audit target was the current working tree, not only `HEAD`. At audit start, 12 grouped-v3 notebooks/support modules were modified, and `.runtime/` plus `tests/test_grouped_npz_string_safety.py` were untracked. No existing change was modified by the audit. The README statement that active files still contain merge conflicts is stale: no conflict marker was found.

### 2.2 Checks performed

- Read `README.md` completely; no `AGENTS.md` exists in the repository.
- Inspected all grouped-v3 notebooks 01–15, all six support modules, applicable package modules, configs, decision records, tests, CI, current reports, compact metadata, and recent Git history.
- Parsed and validated notebook structures without executing training cells.
- Ran `python -m compileall` on `src`, `tests`, and grouped support modules.
- Ran the repository tests with `PYTHONPATH=src`: **30 passed, 2 warnings**. The warnings are missing notebook cell IDs that will become a future nbformat hard error.
- Ruff was **not verified** because Ruff is not installed. No dependency was installed.
- Recomputed manifest aggregates and the approved protocol group map from repository metadata.
- Did not execute full notebooks, extract features, open the image archive, inspect Test paths, or load absent large artifacts.

### 2.3 Evidence vocabulary

- **Verified:** independently reproduced from locally available code/metadata.
- **Report-verified:** a saved report is internally readable and consistent, but its unavailable large inputs were not independently reopened.
- **Not verified:** required dependency, payload, or permitted evidence was unavailable.
- **Contradicted:** repository evidence directly conflicts with the claim.

## 3. Repository inventory and dependency map

| Component | Role and inputs | Outputs/consumers | Status |
|---|---|---|---|
| `notebooks/03_evaluation/archive_v2_frame_level/` | Historical frame-level six-model workflow | Archived v2 reports/models | Historical; not valid grouped evidence |
| Notebooks 01–04 + `grouped_protocol.py` / `grouped_leakage_gate.py` | Similarity audit, candidate grouping, sequence feasibility | grouped manifest and audit reports | Executed evidence exists; scientific review incomplete |
| Notebook 05 + `training_readiness.py` | Manifest/fold/archive/augmentation operational gate | `TRAINING_READY.json` | Report says READY; environment improperly non-gating |
| Notebook 06 + `grouped_index.py` | Canonical Training/Validation indexes and augmentation lineage | Parquet indexes, index marker | Reports exist; Parquet payloads absent locally |
| Notebook 06A | Compare canonical and heuristic grouped folds | CV quality audit | `AUDIT_COMPLETE_REVIEW_REQUIRED` |
| Notebook 06B | Freeze alternative five-fold mapping | protocol manifest/config/marker | Active protocol is READY; map independently reconstructed |
| Notebook 07 | HOG/HSV universal originals store | feature index, 68 shards, marker/report | Report-verified only; payload absent locally |
| Notebooks 08–10 + support modules | LR, Linear SVM, RF grouped searches | READY runs for Notebook 14 | Unexecuted; code inspected |
| Notebooks 11–13 + support modules | frozen ImageNet embeddings + trained heads | READY runs and raw-image Keras models | Unexecuted; code inspected |
| Notebook 14 | verify six runs and rank on common Validation | comparison package | Unexecuted; contract/method defects found |
| Notebook 15 | fingerprint and freeze one winner | one-time Test authorization marker | Unexecuted; incompatible with 5/6 READY schemas |
| `src/producevision360/` | Shared preparation/evaluation/inference modules | notebooks and prototype | Mixed generations: grouped preparation plus v2-centric inference/config |
| `tests/`, CI | package, path, schema, grouped guards | quality signal | 30 local passes; no end-to-end model-contract test |

Actual grouped execution order is 01 → 02 → 03 → 04 → 05 → 06 → 06A → 06B → 07 → independent 08–13 → 14 → 15. Notebook numbering alone obscures that 06B replaces the canonical `fold_id` with `cv_fold_id` for experiments. The approved protocol map changes 59,709 of 74,323 Training group assignments relative to the canonical folds.

## 4. Dataset and lineage findings

### 4.1 Verified local metadata facts

The grouped manifest SHA-256 is `2733ff192493b19f385ecb1cfeef073a313f0161b6e2a51a15d3c923e8f43a8c`. It contains:

- 184,838 unique image-relative paths and 262 contiguous labels;
- 138,642 `SourceTraining` rows and 46,196 locked official-Test metadata rows;
- 110,075 Training and 28,567 Validation originals;
- 74,323 Training proxy groups and 18,700 Validation proxy groups;
- zero mixed-label proxy groups, zero proxy-group overlap across Training/Validation, and zero Training group overlap across canonical folds;
- canonical fold image counts of 22,839 / 21,990 / 21,804 / 21,749 / 21,693, with all 262 classes in each.

The 138,642 originals-only development population is therefore independently confirmed from the local manifest. The locally available Test evidence is metadata only; Test independence is not assessed.

### 4.2 Provenance and licensing

The exact upstream Fruits-360 release/commit and original archive acquisition date are not recorded. Consequently, counts and the saved archive hash identify the team snapshot, but another researcher cannot retrieve the same upstream bytes from a citation alone. The current official Fruits-360 project states that images were extracted from the author's own recorded videos and currently uses CC BY-SA 4.0, with attribution and ShareAlike obligations. That current statement does not prove the license attached to this unversioned historical snapshot. Record the acquisition source, date, archive hash, applicable license text, author attribution, and whether redistributed derivatives trigger ShareAlike before publication.

Current upstream also has more classes/images than this snapshot. The project must consistently call the data the **team-assigned 262-class Fruits-360 100×100 snapshot**, not “the full current Fruits-360 dataset.”

### 4.3 Missing independent checks

Corruption, byte-exact duplicates, original archive membership, RGB dimensions, and all feature payloads are not independently verified because the relevant archives/payloads are absent. Saved reports describe a 3,781,403,320-byte image archive with SHA-256 `17d422…396`, but this audit could not rehash it. dHash equality is not a substitute for byte identity: 119,874 development rows participate in repeated dHash values, and 414 dHash values cross classes.

Legacy/augmented contamination is controlled in the canonical index design: only 110,075 originals enter the universal store, 75,357 Training augmentations are separately eligible, 19,924 augmentations linked to Validation parents are rejected, and model notebooks consume originals. This is good. The missing payloads prevent confirming that the published store actually embodies that index.

### 4.4 Representativeness

The dataset is controlled, single-object, centred, low-resolution imagery derived from turntable-style video. It is suitable for a closed-set controlled classification study, not direct evidence for real checkout performance. Likely shortcuts include background, framing, acquisition sequence, lighting, camera pipeline, and class-specific capture conditions. Resizing 100×100 images to 224×224 does not restore texture. Claims must exclude clutter, hands/bags, multiple objects, occlusion, packaging, local varieties, damage, ripeness extremes, novel classes, and different cameras until separately tested.

## 5. Grouping, leakage, and independence

### 5.1 What the original evidence establishes

For old Validation rows, the saved audit reports a median same-class nearest-Training MobileNetV2 cosine similarity of 0.9781, p95 0.9914, and median dHash distance 1. This strongly supports **potential frame/sequence leakage** in the old split. It does not prove that any pair is the same physical specimen.

Candidate A (`cosine >= 0.98` and `dHash <= 2`) removes overlap according to its own constructed proxy IDs. Yet its own summary is `REVIEW_REQUIRED`, and its nearest residual evidence remains substantial. Historical v2 performance may be optimistic, but a v2→v3 score drop would still be confounded by changed populations, folds, feature stores, searches, fit budgets, and implementations. It cannot by itself quantify leakage inflation.

### 5.2 Proxy-construction defects and uncertainty

`similarity_groups()` uses a cosine KNN shortlist of at most five neighbours per image and then checks dHash. The declared rule reads like an all-pairs rule; the implementation is an approximate candidate graph. This creates a false-negative pathway. It also uses float16 embeddings near a hard cosine threshold and provides no threshold/k/precision sensitivity. Connected components create the opposite risk: transitive chains may merge endpoints that do not directly meet either threshold, a false-positive grouping pathway.

The grouping is within-class, so same specimen/sequence imagery carrying inconsistent labels cannot be linked. Conversely, group IDs are class-qualified, eliminating ID collisions but also preventing cross-class duplicate detection from controlling the split. No authoritative specimen/session identifier exists.

Filename analysis finds 613 class/rotation families, 611 spanning Training/Validation, 17,270 Validation images within frame distance 1 of a Training image, and 21,576 within distance 2. A family-disjoint five-fold/holdout design is infeasible for all 262 classes under the available filename metadata. A buffered frame-index sensitivity experiment is feasible but would exclude 5,066 rows at buffer 10. This is valuable sensitivity evidence, not a replacement specimen truth.

### 5.3 Defensible independence claims

| Claim | Status |
|---|---|
| Unique row / image-path separation | Established for manifest metadata |
| Training–Validation image separation | Established for manifest metadata |
| Accepted proxy-group separation | Established by metadata |
| Five-fold proxy-group separation | Established by approved protocol map |
| Filename-family/source-sequence separation | **Not established**; 611 families cross partitions |
| Physical specimen independence | **Not established and must not be claimed** |
| Official Test specimen independence | Not assessed |

The defensible research wording is: “Performance under a deterministic similarity-derived proxy-group protocol that reduces, but does not eliminate or quantify, dependence among related source frames.”

## 6. Grouped CV protocol

The active identifiers are confirmed:

- workflow `final_evaluation_v3_grouped`;
- feature store `universal_originals_v1__bc3a80fcee634bdc60e4ef2a`;
- protocol `alternative_5_full__20261129T040729-24a9a592`.

The approved protocol Parquet has one row per Training group: 74,323 unique groups, all 262 classes in every fold, no missing fields, and group counts 14,862 / 14,870 / 14,866 / 14,862 / 14,863. Saved fold image counts are 22,009–22,020. The allocation was metadata-only, so it did not use model outcomes. This is methodologically preferable to the canonical mapping for group balance, though one class (`Cherry Wax 2`) has only five Training groups—one held out per fold—so its fold result is dominated by one proxy group.

Predefined grouped folds are appropriate here. Ordinary `GroupKFold` would not guarantee class balance; `StratifiedGroupKFold` is a reasonable alternative but not automatically superior to the audited fixed mapping. Fully nested grouped CV would reduce selected-candidate optimism but multiply an already large compute budget. A minimum defensible design is: tune within Training using the fixed folds; clearly label selected-candidate CV as selection-biased; use the common Validation only for six-family selection under a policy fixed in advance; freeze once; use locked Test once as the final estimate. Because Validation has historical exposure, it is a development selection set, not an untouched performance estimate.

## 7. Classical features and models

### 7.1 Features

HOG is grayscale 100×100, 9 orientations, 8×8 cells, 2×2 blocks, L2-Hys, yielding 4,356 values. HSV uses correct RGB→HSV conversion, an 8×8×8 3-D histogram over OpenCV ranges H `[0,180)`, S/V `[0,256)`, normalized to sum one, yielding 512 values. Combined dimension is 4,868. These representations are sensible classical baselines for shape/texture and colour, though grayscale HOG loses chromatic structure and the coarse global HSV histogram loses spatial colour layout.

Per-image extraction is deterministic and may be precomputed over development images without statistical leakage, provided no learned transform uses held-out rows. Scaling/PCA are inside sklearn pipelines and therefore fold-local. The universal store is float16 and materialized to float32. Quantization is unlikely to be catastrophic, but only 40 deterministic HOG samples were compared (maximum MAE threshold `1e-3`); there is no all-row or downstream prediction sensitivity analysis.

### 7.2 Logistic Regression

The seven candidates cover HSV-only, HOG-PCA, combined-PCA, `C`, and balanced/unbalanced variants. `lbfgs` multiclass probabilities, class ordering, fold-local StandardScaler/PCA, `refit=False`, explicit convergence checks, stable top-k ties, and final serialization round-trip are well handled. `max_iter=1000` may be insufficient, but nonconverged candidates and final fits are rejected rather than silently accepted.

The main feasibility risk is repeated randomized PCA over ~88k×4,868 held-in matrices and retention of a complete fitted pipeline checkpoint for every converged candidate/fold. That is 35 expensive search fits plus five dummy fits and one final fit, with potentially large checkpoint storage. The design is scientifically valid but may be impractical on a free Colab CPU without measured successful dry-run evidence.

### 7.3 Linear SVM

The custom wrapper is cloneable and exposes `classes_`, `n_features_in_`, `predict`, and `decision_function`; nonconvergence becomes ineligible. Seven candidates × five folds plus five selected-candidate OOF refits and one final fit are planned. Margins are correctly described as uncalibrated.

Top-k accuracy can validly be computed as ranking accuracy from decision scores when columns follow `classes_`; it must not be called probability top-k. The current implementation saves only `max_decision`, not the full decision matrix or top-k labels, so SVM top-3/top-5 cannot be independently recomputed from its published predictions. It also appropriately omits log loss.

### 7.4 Random Forest

Eight randomized candidates (2 HSV, 2 HOG, 4 combined) produce 40 CV fits, then five selected-candidate OOF fits and one final fit. Search-level parallelism is 1 and estimator parallelism is capped at 2, so obvious nested oversubscription is avoided. Row bootstrap means larger proxy groups contribute more correlated frames and hence more expected bootstrap weight; group-aware metrics diagnose but do not change training.

The critical design mismatch is `CV_TREES=200` versus `FINAL_TREES=500`. The exact final estimator is not the one whose fold performance selected the configuration. Increasing trees generally reduces Monte Carlo variance, but it can still change predictions and invalidates a strict claim that CV estimated the final configuration. Use the same tree count, or predeclare and justify a convergence/stability experiment that establishes 200→500 equivalence without using Validation.

High-dimensional HOG forests are computationally risky: combined candidates expose 4,868 features, and `max_features=0.20` considers roughly 974 features per split. No observed full-run resource evidence exists.

## 8. CNN transfer learning

All three are **frozen ImageNet feature extractors with trainable classifier heads**, not backbone fine-tuning. EfficientNetB0 and MobileNetV2 yield 1,280-dimensional embeddings; ResNet50 yields 2,048. The backbones are `trainable=False` and are called with `training=False` in exported image models. Fine-tuning is optional and outside the current implemented research comparison; it is not required to answer which frozen pretrained pipeline is most useful.

Preprocessing matches current Keras semantics: MobileNetV2 maps `[0,255]` to `[-1,1]`; ResNet50 converts RGB to BGR and subtracts ImageNet channel means; EfficientNetB0 receives `[0,255]` float input because preprocessing is included in the application model. Exported models reproduce those transformations in standard layers. However, no code compares predictions from cached float16 embeddings against the exported raw-image model, so end-to-end equivalence is not verified.

Each family searches four heads over five outer folds (20 fits), with one other fold for early stopping and three for fitting. Fit/early/score proxy groups are pairwise disjoint. Class weights are computed only on fit rows. Heads use AdamW; nonlinear candidates also use L2 kernel regularization. Applying decoupled weight decay and L2 simultaneously is not necessarily wrong, but the double regularization is undocumented and should be justified.

The code calls this “nested,” but it is not fully nested hyperparameter CV: candidates are compared on the same five outer fold scores later reported for the selected candidate, while only early stopping has an internal fold. Selected-candidate CV is optimistically biased.

The early-stopping defect is blocking. Keras restores best weights, but the saved `epochs` is `len(history['loss'])`, which includes patience epochs. Best epoch and optimizer steps are not recorded. The median executed epoch is then used on all 110,075 Training embeddings, whereas each CV head fit used only about three-fifths of Training. A defensible approach should record `argmin(val_loss)+1` and either (a) refit each outer model on all four outer-training folds for an update budget derived from the inner run, or (b) convert best epoch to optimizer steps/examples seen and scale the final run transparently. This must be fixed before training.

CNN fold standard deviations are inconsistent: EfficientNet uses population SD (`ddof=0`), MobileNetV2 and ResNet50 use pandas sample SD (`ddof=1`), while their plot labels say population SD. LR/SVM/RF use population SD.

The three CNN modules' legacy `safe_row_ids()` fallback does not verify row identity. Shape, range, label, checksum, and expected ordering reduce risk but do not prove that the stored object array contains those rows. The correct response is to migrate legacy shards into a safe Unicode format using a one-time trusted conversion with an independently registered old checksum, or reject and recompute them. Substituting expected IDs is not evidence.

## 9. Fairness, metrics, and statistical validity

Common outer scoring folds and Validation rows support a useful comparison of **complete practical pipelines**, not an isolation of classifier architecture. CNNs include external ImageNet knowledge and learned representations; classical models do not. That asymmetry is legitimate if stated as the research question.

CNN CV heads fit three folds while classical estimators fit four. This creates a systematic CNN data-budget disadvantage in outer-fold scores and also makes CV fit sizes incomparable. A matched-budget sensitivity analysis on a predeclared subset of candidates would quantify the effect. At minimum, report it prominently; preferably refit the CNN outer model on all four outer-training folds after selecting the epoch budget without touching the outer scoring fold.

Accuracy, macro-F1, weighted-F1, per-class metrics, top-k, log loss, and group-weighted macro-F1 are generally implemented correctly with contiguous labels and zero-division handling. CV means and pooled OOF metrics are kept separate. Mean fold macro-F1 is a defensible selection metric for class balance, but the five folds are not independent replications and their SD is not a confidence interval.

Group-weighted macro-F1 gives each proxy group total weight one, reducing dominance by long frame sequences. It does not create specimen-level ground truth. Useful post-training inference—without Test access—would include paired proxy-group bootstrap intervals, per-group aggregation sensitivity, class/group support tables, and paired model differences using identical rows/groups. Saved LR/RF/CNN probabilities support this; SVM needs full margins/top-k output. Resampling must occur at proxy-group level, with the proxy limitation stated.

LR probabilities, RF vote fractions, and CNN softmax outputs are not automatically calibrated. SVM margins are not probabilities. Log-loss comparisons should exclude SVM and be described as model-family-specific confidence quality, not a universally fair score. If deployment confidence matters, calibration/reliability/ECE/Brier analysis should use a fitting population disjoint from its evaluation population; calibration must not consume locked Test.

## 10. Validation and Test protection

Numerical Test access is well blocked in active model indexes and image readers. Validation is held until within-family selection/final Training fit, which is appropriate. Nonetheless, historical project exposure means Validation is a model/family selection set.

Claims that Test was “never listed” are **contradicted** by code. `validate_archive_members()`, `load_manifest_from_archive()`, and every CNN `_archive_members()` call enumerate the complete ZIP directory; the readiness report records 280,924 ZIP members. This is metadata/member-name access, not image decoding or numerical evaluation, but documentation and verification flags must say exactly that. The current audit did not repeat that enumeration.

Test protection is mostly procedural plus path checks. Notebook cells can be run out of order, and boolean fields such as `test_images_accessed=False` are self-asserted; verification reports often hard-code success flags rather than derive them from an auditable access log. The eventual Test runner should accept only the frozen artifact hash, use a separate one-shot output namespace, log every accessed member, prohibit rerun/overwrite, and publish the exact prediction population.

## 11. Compute and storage feasibility

Analytical lower bounds (payload only, excluding pandas/sklearn/TensorFlow copies and model state):

| Allocation | Size |
|---|---:|
| Training 110,075×4,868 float32 classical matrix | 1.996 GiB |
| Validation 28,567×4,868 float32 matrix | 0.518 GiB |
| All classical float16 feature values | 1.257 GiB raw |
| MobileNet/EfficientNet Training embeddings float16 | 0.262 GiB each |
| ResNet Training embeddings float16 | 0.420 GiB |
| 110,075×262 OOF probabilities float32 | 0.107 GiB |

| Model | Search fits | Extra OOF fits | Final fits | Main bottleneck |
|---|---:|---:|---:|---|
| Logistic Regression | 35 | 0 (predictions produced during search) | 1 | repeated full PCA + large checkpoint pipelines |
| Linear SVM | 35 | 5 | 1 | repeated PCA and convergence time |
| Random Forest | 40 | 5 | 1 | 200-tree high-dimensional forests; 500-tree final |
| Each CNN | 20 | 0 | 1 | archive I/O + one full embedding pass + head fits |

The CNN embedding cache is a scientifically acceptable optimization because the backbone is frozen and preprocessing is deterministic; its identity must be repaired. Classical deterministic feature reuse is likewise valid. OOF refits for SVM/RF are expensive but necessary under the current artifact plan. Observed training times are unknown and must not be invented. A bounded preflight should measure one complete fold/candidate with the real Training dimensions but stop before broad search; memory/disk forecasts should be checked against the intended Colab tier.

## 12. Reproducibility, engineering, and MLOps

Strengths include workflow namespaces, stable IDs, source/config hashes, atomic JSON/tables, no-pickle NPZ loading, path traversal guards in newer code, READY immutability, explicit model ownership, and a useful test suite.

Essential gaps:

- dependency ranges are broad and no lockfile/environment image is supplied;
- generated feature evidence used unsupported Python/TensorFlow/OpenCV versions;
- byte digests of text artifacts are line-ending-sensitive: locally checked CRLF hashes differ from reviewed LF hashes, so all model initializers fail on this Windows checkout even though LF-normalized hashes match;
- CNN/RF compatibility overrides weaken content-addressed run identity;
- checkpoint markers omit complete producer identity;
- verification reports include hard-coded booleans rather than replayed checks;
- model READY schemas are inconsistent;
- Notebook 01 has many stored outputs but only one executed code count, indicating stale/out-of-order notebook state; 06A also has an unexecuted code cell;
- the model notebooks are clean/unexecuted, so there is no execution evidence;
- generated binaries are loaded with joblib/Keras and must be treated as trusted artifacts only;
- current grouped models/results are stored below `results/evaluation/.../models`, contrary to documented `models/<workflow>` ownership;
- `src/producevision360/demo.py` and central `config.py` still target v2 paths and selection contracts, so there is no maintained grouped-v3 inference entry point.

Completion markers are published only after expected artifacts in most model flows, but they do not prove raw-image/export consistency, complete dependency identity, or Test non-access. Concurrent writers are warned against, not locked.

## 13. Comparison and candidate freeze

Notebook 14 expects exactly one READY run per family, checks four compact hashes, and enforces common workflow/store/protocol/count fields from summaries. It does **not** verify validation prediction row IDs, labels, class-score columns, probability normalization, metric recomputation, identical group IDs, or hashes for the per-class files it consumes. A malicious or accidental internally consistent summary could pass.

All model finalizers publish per-class files compatible with Notebook 14. SVM intentionally lacks probability metrics. However, only the LR READY marker includes `store_id` and `protocol_id`; SVM, RF, EfficientNet, MobileNet, and ResNet markers omit both. Notebook 15 requires them directly. This is a deterministic contract failure.

Before any Validation results exist, define one candidate-freeze policy. Predictive quality should remain primary; group-aware performance and per-class failure should be mandatory diagnostics. Runtime, memory, and size may be constraints or registered tie-breakers only after a uniform raw-image benchmark. Deployment suitability is currently not comparable and should not be improvised post hoc.

The final freeze is immutable by output tag and binds the selected model hash, which is good. It does not itself enforce that future Test code runs only once; that stage remains missing.

## 14. Real-world and deployment readiness

The project has plausible value as assisted lookup/top-k decision support in controlled settings. It is not ready for autonomous checkout, agricultural field recognition, or production mobile recognition. It lacks detection/multiple-item handling, unknown/OOD rejection, representative field data, calibrated abstention, target-hardware benchmarks, drift monitoring, and a grouped-v3 inference package.

The CNN exports accept raw 224×224 RGB arrays with embedded preprocessing. Classical exports require HOG/HSV code and an external label mapping. None of the grouped model artifacts embeds a complete signed label/preprocessing package. Reported classical latency excludes feature extraction; CNN latency is embedding-to-head only. These must not be compared as end-to-end latency.

Required deployment evidence after research training—not before—is: a stable grouped-v3 loader, artifact/label/preprocessing manifest, raw-image parity tests, single/batch API tests, representative external checkout images, OOD/abstention behavior, calibration, and uniform target-device end-to-end latency/memory/size measurements.

## 15. Required corrections before training

In priority order:

1. **Rebuild/validate proxy construction.** Either implement exact all-pairs/radius candidate discovery for the accepted threshold or prove KNN candidate recall with increasing `k`, float32 embeddings, and threshold sensitivity. Record false-negative/false-positive review evidence and expand the decision record.
2. **Resolve the residual sequence-risk decision.** Predeclare a buffered frame-index sensitivity experiment or explicitly constrain the paper's claim. Do not mark the scientific leakage gate PASS merely because group IDs are disjoint.
3. **Repair cache identity.** Remove expected-row substitution; safely migrate or recompute legacy NPZs. Bind every shard to ordered row digest, labels, backbone architecture, actual weight identity, preprocessing, image size/interpolation, mixed precision, package versions, and producer source hash. Remove compatibility overrides unless equivalence is proven by a migration record.
4. **Fix CNN epoch/update selection.** Save best epoch/val loss and optimizer-step evidence; derive a transparent final-fit budget. Address the three-fold-versus-four-fold CV fit disadvantage.
5. **Unify model READY schemas and add contract tests.** All six markers must carry workflow, store, protocol, counts, model key/member, source hash, and artifact hashes. Execute Notebook 14/15 schema smoke tests using synthetic READY packages for every possible winner.
6. **Freeze the ranking policy.** Reconcile README/config/Notebook 14; define tolerance and tie-breakers before Validation. Do not use incomparable latency.
7. **Align and lock the environment.** Use supported Python/TensorFlow/OpenCV, produce a lockfile or immutable environment manifest, and make incompatible runtime a failing preflight. Define line-ending-safe canonical hashing or enforce LF via `.gitattributes`.
8. **Make RF CV and final estimator comparable.** Use 200 trees consistently or predeclare a Training-only stability rule for 500.
9. **Add prediction-derived verification.** Notebook 14 must hash/load aligned row IDs and labels, recompute metrics, validate score semantics, and confirm identical Validation population/group mapping. Save full SVM decision scores/top-k rankings if top-k is reported.
10. **Add CNN raw-image parity tests.** Compare cached-embedding and exported-model outputs on a small permitted development sample within declared float16/mixed-precision tolerances.
11. **Restore portable artifacts locally or in controlled storage.** Rehash the feature index/shards and canonical indexes before training; do not rely on reports alone.
12. **Correct documentation.** Remove stale conflict claims, distinguish ZIP listing from decoding, document exact snapshot/license provenance, and state that grouped readiness is operational rather than specimen-independent.

After these changes, rerun compile, notebook validation, tests, lint, source/artifact digests, the readiness gate, a synthetic producer-consumer suite, and one bounded real-shape preflight. Only then reconsider training authorization.

## 16. Work safely deferred until after training

These are important but need not block research training once the items above pass:

- calibration and reliability diagrams fitted/evaluated with independent development partitions;
- proxy-group bootstrap confidence intervals and paired model comparisons;
- external checkout/field dataset collection and domain-shift evaluation;
- OOD detection and abstention thresholds;
- target-device TFLite/ONNX benchmarking;
- production UI/POS integration, monitoring, drift detection, and governance;
- optional backbone fine-tuning as a separately registered experiment;
- enterprise experiment tracking, provided current immutable lineage is repaired.

## 17. Final research interpretation

If corrected, the minimum academically defensible study is a comparison of six complete pipelines on a fixed 262-class controlled snapshot using similarity-derived proxy-group CV, followed by family selection on historically exposed grouped Validation and one locked-Test evaluation. It may support conclusions about relative performance under that protocol. It cannot establish physical-specimen independence, real-store generalization, calibrated confidence, or production readiness.

### External references consulted

- [Official Fruits-360 project, provenance, citation, current counts, and CC BY-SA 4.0 terms](https://github.com/fruits-360)
- [Keras MobileNetV2 preprocessing contract](https://keras.io/api/applications/mobilenet/mobilenet_models/)
- [Keras EfficientNet application documentation](https://keras.io/api/applications/efficientnet/)
- [Keras ResNet application documentation](https://keras.io/api/applications/resnet/)

