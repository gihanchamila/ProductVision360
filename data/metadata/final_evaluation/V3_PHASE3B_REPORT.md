# V3 Phase 3B - Source Mapping and Grouping Gate

## A. Executive Summary

Phase 3B organized the local V3 metadata, implemented exact source mapping and guarded
grouping utilities, resolved the five normalized-key collisions, and consolidated the
remaining Drive work into the standalone `03_phase3b.ipynb` notebook.

Official grouped evaluation is not ready. The raw archive is not local,
`source_inventory.json` was not copied into the repository, and all 524 saved review
pairs remain unannotated. Filename correspondence does not establish object or session
identity. No final `groups.parquet`, `04_splits` directory, or split manifest was created.

## B. Latest Source Mapping Evidence

The returned `source_mapping_probe.json` was read locally:

- 184,838 processed rows and 184,833 normalized keys.
- 199,153 raw keys across 339,242 raw images.
- 184,833 processed keys found across all variants: 100%.
- 92,425 keys found under original-size named roots: 50.0046%.
- Zero unmatched keys in that broad set probe.

The executed Phase 3A inventory reports raw archive SHA-256
`da6071256e10b824faae5ac626a6a7d9ec6bebf4a8207532888c2c97e71bbb26`
and Fruits-360 100x100 version `2026.8.30.0` with 138,642 Training and
46,196 Test images. These counts equal the 184,838-row manifest. The exact upstream Git
commit is not verified. The inventory file itself is missing locally, so the embedded
README must be returned with the Phase 3B outputs.

The historical preprocessing notebook proves that only
`fruits-360_100x100/fruits-360` was extracted, case-only Test class differences were
corrected, original Training was split 80/20 with stratification and seed 42, original
Test stayed Test, and filenames were preserved. Therefore pipeline Training/Validation
map to source Training, pipeline Test maps to source Test, class matching may be
case-insensitive, and filename matching remains exact. No fuzzy matching is used.

`source_mapping_plan.parquet` gives every row an explicit
`awaiting_raw_archive_validation` disposition. The standalone Phase 3B notebook
performs authoritative member verification without requiring Phase 3A kernel state.

## C. Mapping Collision Investigation

All five collisions are in `Onion Red 3` at stems 180, 182, 195, 198, and 199. Each
stem occurs once in source Training and once in source Test, giving ten rows. Every
Training/Test pair has different processed SHA-256 values. These are distinct
observations sharing filenames across released partitions, not duplicate records.
Partition-aware mapping disambiguates them without discarding or merging any row.
`03_groups/mapping_collisions.csv` records the evidence.

## D. Phase-Based Organization

Implemented:

    data/metadata/final_evaluation/
      01_census/
      02_relations/
      03_groups/
      artifact_migration.json
      V3_PHASE3B_REPORT.md

`04_splits` is deliberately absent. Reports remain at the namespace root; historical
V2 paths are unchanged.

| Old root artifacts | New directory |
| --- | --- |
| manifest, fingerprint, census, duplicates | 01_census |
| pairs, relations, review, lineage | 02_relations |
| source mapping probe | 03_groups |

Checksums before and after the local moves are unchanged.
`artifact_migration.json` records all ten paths and SHA-256 values. Both grouping
notebooks and central configuration now use the numbered paths.

For Drive, run `03_phase3b.ipynb` from top to bottom. It rejects different-content
collisions, verifies checksums around moves, and records the result. It moves the
already generated inventory into `03_groups`. Identical legacy copies are reported and
retained.

## E. Final Grouping Methodology

Status: blocked, with reusable machinery implemented.

Priority remains verified physical object, then verified session/sequence, then a
calibrated hybrid. The implemented constructor requires complete exact source mapping
and edges explicitly marked `accepted`. It reuses the existing deterministic component
logic, emits visibly `provisional-` IDs, and records accepted-component versus singleton
dispositions. Ambiguous mappings block construction.

Exact duplicates must share a group after approval. Augmentation children inherit the
parent group and never become independent evaluation observations. Near-duplicate and
cross-rotation edges require source evidence or calibrated review. Classes, rotation
markers, filename series, and arbitrary blocks are not object identifiers.

The acquisition evidence shows dependent rotating frames
([Muresan and Oltean](https://doi.org/10.2478/ausi-2018-0002)); blocked evaluation is
appropriate for dependent observations
([Roberts et al.](https://doi.org/10.1111/ecog.02881)); and model selection must remain
inside an assessment layer
([Varma and Simon](https://doi.org/10.1186/1471-2105-7-91)). Near-duplicate image
contamination also justifies explicit duplicate and similarity checks
([Barz and Denzler](https://doi.org/10.3390/jimaging6060041)).

## F. Group Validation Results

No final group statistics are claimed. Verified inputs are:

- 184,838 unique manifest samples across 262 classes.
- Three exact-duplicate groups involving six Training rows.
- 95,281 lineage children with all parents found and no conflicts.
- 733,165 internally consistent candidate pairs.
- 524 review rows and zero annotations.
- 184,838 local source-plan rows awaiting raw-member validation.
- Five normalized collision keys involving ten distinct rows.

The code validates deterministic transitive components, complete coverage, class
support, lineage inheritance, unresolved-mapping rejection, and split overlap. Actual
group counts, mixed-label checks, class support, and fold feasibility await an approved
rule.

## G. Evaluation Protocol

No fold count is selected. After final groups exist, measure the minimum groups per
class inside every development partition. Use `StratifiedGroupKFold` only when actual
support permits the chosen fold count. Its official contract preserves class
proportions as far as possible while keeping each group in one fold
([scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)).
Otherwise use the simplest defensible group holdout plus grouped development validation.

Scaling, PCA, feature selection, calibration, augmentation, and hyperparameter search
must be fitted inside training folds. All six models must share partitions. Final Test
stays locked.

## H. Six-Model Readiness

| Model | Reusable work | Remaining correction |
| --- | --- | --- |
| Logistic Regression | HOG+HSV pipeline/grid | Approved groups; fold-local scaling/PCA |
| Linear SVM | HOG+HSV pipeline/grid | Same group gate; fold-local calibration if used |
| Random Forest | RAM-bounded implementation | Shared groups and splits |
| MobileNetV2 | Frozen embeddings and head | Fingerprinted, split-aligned cache |
| ResNet50 | Frozen embeddings and head | Fingerprinted, split-aligned cache |
| EfficientNet-B0 | Frozen embeddings and head | Fingerprinted, split-aligned cache |

All six implementations are reusable. Full training remains blocked by groups/splits.

## I. Modified Files and Tests

Main changes:

- `src/producevision360/groups.py`: mapping, collisions, guarded components, support,
  lineage inheritance, and split validation.
- `src/producevision360/config.py`: numbered phase paths.
- `tests/test_groups.py`: focused edge cases.
- `01_groups.ipynb`: migrated paths.
- `02_source_mapping.ipynb`: preserved Phase 3A execution record.
- `03_phase3b.ipynb`: independent Phase 3B Drive workflow.
- phase READMEs, migration record, collision report, mapping plan, decision, and report.

Executed:

    $env:PYTHONPATH='src'; pytest -q tests/test_groups.py tests/test_relations.py --basetemp=.pytest_tmp_phase3b
    $env:PYTHONPATH='src'; pytest -q --basetemp=.pytest_tmp_phase3b_all
    ruff check src/producevision360/groups.py tests/test_groups.py

Result: 23 focused tests passed, then all 37 repository tests passed; Ruff passed.
The initial test command without
`PYTHONPATH=src` failed import collection and was corrected; it is not counted as a
pass. Raw member mapping and content comparison were not run locally.

## J. Remaining Real-Data Execution

Use only `notebooks/03_evaluation/groups/03_phase3b.ipynb`. In Colab, run every cell
from top to bottom. It mounts Drive and loads all inputs itself. Do not rerun the broad
inventory.

Return:

- `artifact_migration_colab.json`
- `03_groups/source_inventory.json`
- `03_groups/source_mapping.parquet`
- `03_groups/mapping_collisions.csv`
- `03_groups/mapping_summary.json`
- `03_groups/variant_evidence.json`
- `03_groups/grouping_decision_colab.json`

No manual annotations are requested before inspecting these results. If no authoritative
object/session identifier is recovered, the next task is one focused boundary and
hard-negative review, not all 524 pairs.

## K. Supervisor Requirements

| Requirement | Status | Acceptance criterion |
| --- | --- | --- |
| Explain proxy IDs | Deterministic provisional code; rule unapproved | Versioned accepted-edge rule |
| Keep related images together | Evidence collected; validation pending | Zero group overlap |
| Maintain class balance | Class counts known; groups pending | Per-class fold report |
| Prevent pipeline leakage | Fold-local design prepared | All learned steps train-only |
| Compare frame/group results | V2 preserved; contract prepared | Controlled split-only comparison |
| Literature support | Dataset, blocked CV, selection bias, API cited | Tie claims to final evidence |

## L. Final Verdict

1. Authoritative source mapping is not complete; exact code is ready and all rows have
   a pending local disposition.
2. Grouping priorities and guardrails are defensible, but no concrete rule is validated.
3. Final proxy groups were not generated.
4. Complete 262-class group-aware support is unknown.
5. Final shared splits are not ready and were intentionally not generated.
6. Six-model engineering is ready for reuse; official development remains gated.
7. Run all cells of `03_phase3b.ipynb` and return the seven files. No census,
   preprocessing, Phase 3A, or broad inventory rerun is needed.
