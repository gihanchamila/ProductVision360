# Phase 1D test results

Date: 2026-11-30

Local environment: Windows, Python 3.13.2, NumPy 2.5.2, pandas 3.0.5, Pillow 12.3.0; scikit-learn absent. This is a verification environment, not the production/training contract. The Colab notebook writes its own `ENVIRONMENT.json` and full test transcript.

## Local execution

| Check | Result |
|---|---|
| Python compile of `src` and `tests` | PASS |
| Notebook JSON parse | PASS |
| Full pytest suite | 57 passed, 1 skipped |
| New integrity/review tests | 17 passed |
| Real frozen selection dry run | PASS: 138 unique pairs |
| Ruff | NOT RUN: executable absent locally |

The single skip is `test_actual_legacy_fixed_k_call_misses_an_exact_edge` because scikit-learn is not installed in the local Python 3.13 environment. It is not reported as a pass. The Phase 1D Colab notebook requires this exact test to emit `1 passed`; a skip fails its assertion.

Two pre-existing notebook-validation warnings report missing cell IDs in older notebooks. The new Phase 1D notebook supplies IDs for every cell.

## Covered regressions

- final preregistration hash matches the terminal marker;
- post-terminal mutation is detected;
- incomplete or extra artifact inventories are rejected;
- missing or stale source/config identities are rejected;
- legacy schema-v1 embedding identity is rejected unless reconciliation mode is explicit;
- review selection is deterministic, deduplicated, and rejects official-Test paths;
- reviewer-facing files exclude coordinator metadata;
- an unlisted `Test/` archive member is never selected or exposed;
- existing output directories are rejected;
- incomplete, fractional, invalid, package-mismatched, or non-independent reviewer forms are rejected;
- agreement outputs do not claim threshold approval and leave adjudication fields blank.

## Pending Colab evidence

The following remain pending until the supplied notebook transcript and artifacts are returned:

- full development-manifest hash and exact sample re-selection;
- image-archive hash;
- actual scikit-learn production regression execution;
- archive-backed rendering of the 138-pair package;
- immutable package completion hashes.

Human ratings, agreement results, adjudication, threshold approval, a full graph, and model training are not test substitutes and remain pending or unauthorized as stated in the implementation report.
