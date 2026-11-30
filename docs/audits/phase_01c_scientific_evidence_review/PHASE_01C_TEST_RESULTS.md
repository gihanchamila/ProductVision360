# Phase 1C test and recalculation results

## Evidence environments

The synchronized Phase 1B evidence records Colab CPU execution under Python 3.13.18,
TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.4.6, Pillow 11.3.0, OpenCV 5.0.0.93, and
scikit-learn 1.6.1. No GPU was available. This is accepted only by the isolated bounded
audit envelope; it is outside the production `pyproject.toml` ranges.

No full Colab `pytest -q -ra` transcript was synchronized. Notebook 01B contains six
executed code cells and stored numerical displays, but no test cell.

## Local commands and outcomes

Executed on the current repository without installing dependencies:

```text
PYTHONPATH=src python -m compileall -q src tests
PYTHONPATH=src python -m pytest -q -ra
```

- Compilation: PASS.
- Pytest: 47 passed, 1 skipped.
- Skip: the regression that imports sklearn and calls actual legacy
  `similarity_groups()`; sklearn is unavailable locally.
- Warnings: two existing notebook `MissingIDFieldWarning` messages.
- Ruff: unavailable and not installed.

The Colab real-data runner did invoke production `similarity_groups()` for `k=5` under
sklearn 1.6.1 and recorded a 69-component-set difference, but that does not substitute
for a retained unit-test transcript.

## Independent artifact validation

- Rehashed every file in the synchronized run.
- Reproduced raw config SHA-256 `90017ac6...edd808` and canonical config SHA-256
  `c4fb3410...bc3fa` using the actual implementations. Their difference is explained by
  byte hashing versus canonical parsed-object hashing.
- Eleven of twelve completion-marker hashes match. `PREREGISTRATION.json` does not:
  recorded `e7f13b0c...e5aa3`, actual `17e9c58d...55444a`.
- Source review establishes the cause: the runner builds the completion hash map and
  then changes preregistration status to `EXECUTED` and rewrites it.
- Safely loaded the NPZ with `allow_pickle=False`; all five arrays match the marker,
  selected rows, paths, labels, and dHashes. Embeddings are finite float32 with shape
  `(16482, 1280)` and norms from 0.9999999885 to 1.0000000100.
- The embedding producer source hash and ordered-row identity reproduce exactly.
- The source development manifest and image archive are absent locally, so their
  recorded digests could not be independently rehashed.

## Full bounded oracle replay

A local independent replay evaluated all 3,310,651 same-label pairs:

| Measure | Result |
| --- | ---: |
| Oracle dHash candidates | 153,679 |
| Optimized dHash candidates | 153,679 |
| Oracle accepted edges | 27,977 |
| Optimized accepted edges | 27,977 |
| Missing edge identities | 0 |
| Unexpected edge identities | 0 |
| Duplicate optimized identities | 0 |
| Component-set differences | 0 |
| Local optimized replay | 2.79 s |
| Local independent oracle | 5.87 s |

Local timings are not comparable to Colab's tracemalloc-instrumented 28.13 s optimized
and 248.21 s oracle measurements.

## Additional bounded recalculations

- Replayed all nine threshold combinations; every candidate, edge, group, bridge, and
  duplicate count matches saved evidence.
- All registered monotonicity constraints pass.
- Calculated co-assignment Jaccard against `0.980/2`; alternatives range from 0.0458 to
  0.6120.
- Recomputed float16 round-trip sensitivity across 153,679 pairs: mean absolute error
  `4.034794e-6`, median `3.036531e-6`, q90 `8.872013e-6`, q95 `1.124384e-5`, q99
  `1.661315e-5`, maximum `3.681638e-5`, 40 pairs within `1e-5` of threshold, three
  float32-only edges, and zero component-set differences.
- Computed exact unweighted graph diameters for all 197 primary components larger than
  ten rows: median 8, p90 16, p95 21, p99 37.32, maximum 54.
- Enhanced the sequence replay with corrected exact group IDs. These derived values are
  review evidence only and do not alter Phase 1B artifacts.

## Unavailable or incomplete checks

- Colab test transcript and direct confirmation of the sklearn-dependent unit test.
- Independent archive and 138,642-row development-manifest digests.
- Regeneration of MobileNetV2 weights/embeddings in the local environment; TensorFlow
  is not installed locally.
- Cross-device/batch-size numerical invariance and TensorFlow reproducibility.
- Legacy accepted-edge identities, bridge differences, and component differences for
  `k=10,20,50,100`; Phase 1B saved only aggregate counts and the `k=5` production
  component comparison.
- Full-population graph and 262-class partition feasibility, which were prohibited.
- Human review, which remains pending.

