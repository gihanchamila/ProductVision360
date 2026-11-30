# Phase 1B test results

## Local commands executed

```text
python -m compileall -q src tests
PYTHONPATH=src python -m pytest -q
```

## Actual outcome

- Syntax compilation: PASS.
- Pytest: **47 passed, 1 skipped**.
- Two warnings: existing grouped notebooks contain missing cell IDs that nbformat warns
  will become an error in a future version.
- Skipped: actual fixed-k production regression because scikit-learn is absent from the
  local Python 3.13 environment.

The local Python version is outside the wider project's declared `<3.13` production
range. Phase 1B now has a separately recorded, bounded-audit-only envelope that accepts
the observed unmodified free Colab runtime. That exception is not production approval.

## Categories covered

Hamming correctness; exact enumeration; repeated hashes; radii 0–4; uint64 highest bit;
self/duplicate prevention; randomized brute-force properties; cosine boundary; invalid
embeddings; float16 disagreement; chaining; singleton/one-row/identical embeddings;
cross-label separation; duplicate rows; order determinism; overflow guard; independent
edge/component oracle; artifact identity; stale/corrupt/object artifact rejection; and
official Test path rejection. Runtime-gate tests also cover the exact reported free
Colab stack and rejection beyond the bounded envelope.

## Colab commands required

Run repository checks in the supported environment before the bounded notebook:

```text
PYTHONPATH=src python -m compileall -q src tests notebooks/03_evaluation/grouped_v3
PYTHONPATH=src python -m pytest -q -ra
```

Then run Notebook `01B_exact_proxy_grouping_bounded_validation.ipynb` in two stages.

## Pending or blocked validation

- actual legacy sklearn regression: pending Colab;
- Ruff: not run locally because Ruff is unavailable;
- bounded real-data oracle/precision/grid/sequence: pending Colab;
- cross-label numerical experiment: implemented but pending Colab;
- manual-review sampling: implemented; reviewer decisions pending;
- exact diameter: pending; bounded endpoint diagnostics are implemented;
- batch-size numerical invariance across TensorFlow devices: pending Colab;
- partial-write fault injection and interrupted-run resume: not implemented; atomic
  temporary-file cleanup is implemented and interrupted immutable runs require a fresh
  run ID;
- missing-artifact and complete producer-identity rejection are implemented, but a
  dedicated partial-shard resume system is intentionally absent because Phase 1B writes
  one bounded immutable artifact;
- full-data feasibility: prohibited in this phase;
- full graph, replacement manifest, READY publication, and model training: not executed.

No unavailable or unexecuted check is reported as passed.
