# V3 Phase 3C - Relationship Validation and Grouped Evaluation Gate

## A. Executive Summary

The returned Phase 3B mapping is valid and was reused. All 184,838 rows map exactly,
with zero unresolved rows and fingerprint
`ef1b21dfc6d077cb3ee04ce97b422c9eca70afd2a80b37d2322c5b32178e57f3`.
The five Onion Red 3 filename collisions remain ten distinct, uniquely mapped records.

The strongest automatic grouping unit supported by the available evidence is a
filename-defined capture-axis sequence: normalized class plus rotation marker, ignoring
the released partition. This is not a verified physical-object identity. It produces
613 provisional groups. Twenty-five classes have only one such group, so no
group-independent evaluation covering all 262 classes is currently possible.

No final `groups.parquet` or `04_splits` artifact was published. The remaining work
is one 64-pair validation pilot, explicit scientific approval of the limited
sequence-level claim, and a decision about the 25 unsupported classes.

## B. Existing Artifact Verification

- Dataset fingerprint:
  `ae7de682a4d95198c983e341fc3ebadb149b69a1ad9a908df6de79d6c65e9453`.
- Manifest: 184,838 unique samples, 262 classes.
- Source mapping: 184,838 mapped, zero unresolved, 138,642 source Training and
  46,196 source Test rows.
- Raw archive SHA-256:
  `da6071256e10b824faae5ac626a6a7d9ec6bebf4a8207532888c2c97e71bbb26`.
- Candidate relationships: 733,165; cross-partition: 320,659; participating images:
  184,838.
- Exact duplicates: three pairs/six records.
- Augmentation lineage: 95,281 children, no missing or conflicting parents.
- Saved review: 524 rows, 64 classes, zero annotations.

The mapping summary's 524 coverage groups mean 262 classes multiplied by two source
partitions. They are not object or capture-session groups.

## C. Implementation Corrections

`variant_evidence.json` now reads the source inventory's actual
`raw_archive_sha256` field. The recovered checksum matches the mapping summary and was
corrected without rerunning inventory.

The fixed publication blocker was replaced with a gate that evaluates source mapping,
relationship validation, rule approval, group validity, must-link constraints, and
per-class support. Immutable source evidence is read-only; annotations and decisions
are evolving atomic outputs; final groups and splits have separate conditional paths.

## D. Relationship and Calibration Results

All saved candidate pairs are same-rotation and almost all lie within frame distance
one to four. Thus candidate participation is complete, but retrieval coverage for
physical-object relationships is not. Different rotation markers were not retrieved.

The new focused pilot selects 64 deterministic hard pairs: at most one same-rotation
pair per sampled class, prioritizing cross-partition and high-dHash cases. It validates
the documented sequence interpretation; it does not select a visual threshold.
Existing annotations are restored by pair ID and every new answer is saved immediately.
Any `different_object` or `uncertain` result blocks approval and triggers targeted
expansion rather than automatic threshold adjustment.

## E. Final Grouping Methodology

Proposed rule `capture-axis-sequence-v1`:

1. The independent proxy is one class/rotation-marker capture-axis sequence.
2. Released Training/Test membership is excluded from the key.
3. All frames in the key remain together, including filename gaps.
4. Exact duplicates and reviewed related pairs are deterministic must-link edges.
5. Must-link edges may merge sequence buckets but may never cross labels.
6. No dHash, cosine, embedding, or classifier-performance threshold is used.
7. Ambiguous relationships remain unresolved and block approval.
8. IDs are SHA-256-derived and regeneration is fingerprinted.

Fruits-360 was created by extracting frames while objects rotated on a motor
([Muresan and Oltean, 2018](https://doi.org/10.2478/ausi-2018-0002)). The embedded
official README defines rotation-marker semantics, while the official original-size
documentation shows that images of each object are distributed across released
partitions ([Fruits-360 original-size README](https://github.com/fruits-360/fruits-360-original-size/blob/main/README.md)).
Blocking dependent observations is consistent with structured-data validation
([Roberts et al., 2017](https://doi.org/10.1111/ecog.02881)). Duplicate contamination
can materially inflate image-classification estimates
([Barz and Denzler, 2020](https://doi.org/10.3390/jimaging6060041)), and leakage in
scientific ML requires explicit dependence-aware controls
([Kapoor and Narayanan, 2023](https://doi.org/10.1016/j.patter.2023.100804)).

Limitation: rotation markers can be different axes of the same physical object.
Therefore this rule can support, at most, capture-axis sequence separation. It cannot
support a claim of generalization to unseen physical objects.

## F. Group Construction and Validation

The provisional diagnostic covers all 184,838 samples:

| Measure | Result |
| --- | ---: |
| Groups | 613 |
| Smallest / median / largest group | 50 / 314 / 656 |
| Mixed-label groups | 0 |
| Exact duplicate violations | 0 of 3 pairs |
| Missing or extra samples | 0 |
| Group fingerprint | `653aa32f30965f5a6382fd939324dd4c032c974c0eb2cc807820ecf43509fe01` |

Class support is 25 classes with one group, 131 with two, 98 with three, and 8 with
four. No class has five. These are provisional diagnostics, not published final groups.

The 25 one-group classes are Almonds 1, Banana 3, Banana 4, Bean pod 1, Blackberry 2,
Cabbage red 1, Cabbage white 1, Caju seed 1, Carrot 1, Celery 1, Cherry Wax 2,
Cucumber 1, Cucumber 11, Eggplant long 1, Nut 1, Nut 2, Nut 3, Nut 4, Nut 5,
Peanut shell 1x 1, Pear 3, Pepper Red 2, Raspberry 5, Zucchini 1, and
Zucchini Green 1.

## G. Grouped Evaluation Protocol

The simplest supported implementation is deterministic `StratifiedGroupKFold`, which
keeps groups non-overlapping while attempting class stratification
([scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)).
The fold count is derived from actual minimum class support and capped at five.

Current verdict: no fold count of two or greater covers all 262 classes. Publishing a
split would either split a known sequence or omit classes, neither of which is
authorized. `04_splits` therefore remains absent.

Acceptable next scientific choices are:

- obtain additional independent objects/sequences for the 25 affected classes; or
- explicitly approve a reduced-class sequence-level evaluation and report exclusions.

## H. Six-Model Readiness

The Logistic Regression, Linear SVM, Random Forest, MobileNetV2, ResNet50, and
EfficientNet-B0 implementations remain reusable. HOG/HSV logic, frozen-backbone
embedding code, metric definitions, and resumable training utilities are available.

Existing learned scalers, PCA, selectors, calibration, heads, and model weights must
not cross the new partitions. Feature or embedding caches may be reused only after
sample-path ordering, source fingerprint, preprocessing configuration, and backbone
version match. Official training remains blocked until final groups and splits exist.
Model selection must stay inside the assessment layer
([Varma and Simon, 2006](https://doi.org/10.1186/1471-2105-7-91)).

## I. Modified Files and Tests

Main changes:

- `groups.py`: deterministic sequence proxies, must-link merging, fingerprints,
  validation, evidence gate, and conditional stratified grouped folds.
- `relations.py`: deterministic resumable 64-pair pilot selection.
- `config.py`: canonical group and split artifact paths.
- `04_group_validation.ipynb`: standalone Phase 3C execution workflow.
- focused tests plus rule, calibration, report, decision, and checksum evidence.

Executed:

    $env:PYTHONPATH='src'; pytest -q tests/test_groups.py tests/test_relations.py --basetemp=.pytest_tmp_phase3c
    $env:PYTHONPATH='src'; pytest -q --basetemp=.pytest_tmp_phase3c_all
    ruff check src/producevision360/groups.py src/producevision360/relations.py tests/test_groups.py tests/test_relations.py

Results: 28 focused tests passed; all 42 repository tests passed; Ruff passed.

The local interpreter is Python 3.13.2 with pandas 3.0.5, outside the declared training
contract (Python >=3.10,<3.13 and pandas <3). Metadata tests passed, but official
experiments must use the declared environment. The Colab notebook fails clearly when
mandatory versions are incompatible and installs nothing automatically.

## J. Google Colab Execution

Notebook:
`notebooks/03_evaluation/groups/04_group_validation.ipynb`.

1. Copy the updated repository files to Drive.
2. Run Sections 1-3.
3. Review all 64 rows using Sections 4's display/save cells. Resume at any time.
4. Rerun Sections 5-7.
5. Only after explicit approval, set the exact approval token shown in Section 5.

Return:

- `02_relations/focused_review.csv`
- `03_groups/group_rule.json`
- `03_groups/group_report.json`
- `03_groups/grouping_decision.json`
- `03_groups/sequence_groups.parquet`
- `03_groups/groups.parquet` only if created
- `04_splits/*` only if created

Do not return census, inventory, mapping, or candidate artifacts again.

## K. Supervisor Requirements

| Requirement | Implementation evidence | Current status |
| --- | --- | --- |
| Explain proxy IDs | Versioned class/rotation key and SHA-256 ID | Implemented; approval pending |
| Keep related images together | Full sequence keys plus must-link merging | Implemented; pilot pending |
| Maintain class balance | Actual support gate and grouped splitter | Blocked for 25 classes |
| Prevent pipeline leakage | Group-only folds; fold-local learned steps required | Implemented in design |
| Compare frame/group results | Historical V2 preserved; split-only comparison defined | Awaiting valid splits |
| Literature support | Dataset, structured CV, duplicate, leakage, selection-bias sources | Complete |

## L. Final Readiness Decision

1. Existing source mapping: **valid**.
2. Relationship calibration: **not resolved; 64-pair pilot remains**.
3. Grouping rule: **scientifically defensible only as a proposed capture-axis proxy**.
4. Supported independence: **capture-axis sequence, not physical object**.
5. Final proxy groups: **not published**; provisional construction validates cleanly.
6. All 262 classes: **not supported**; 25 have one proxy group.
7. Shared grouped splits: **not generated**.
8. Six-model phase: **engineering-ready but not scientifically ready for official runs**.
9. Exact remaining action: complete the pilot, obtain explicit rule approval, then
   resolve the 25 unsupported classes by new independent data or an approved,
   transparently reduced evaluation cohort.
