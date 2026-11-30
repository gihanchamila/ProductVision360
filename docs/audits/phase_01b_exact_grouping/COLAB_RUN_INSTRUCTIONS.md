# Phase 1B Colab run instructions

## Files to upload

Upload/synchronize the repository with these Phase 1B additions intact. The orchestrator
imports source modules and configuration by repository-relative path, so uploading only
the notebook is insufficient.

Primary notebook:

`notebooks/03_evaluation/grouped_v3/01B_exact_proxy_grouping_bounded_validation.ipynb`

Required development inputs already expected on Drive:

- `data/processed/ProduceVision360_group_pipeline_images.zip`
- `results/evaluation/final_evaluation_v3_grouped/partition_audit/leakage_gate/candidate_A_0980_h2/assigned_source_training.csv`

The CSV must contain only the 138,642 SourceTraining development rows with Training or
Validation paths. If it is absent, preflight will stop as BLOCKED. Do not substitute the
full manifest because it contains official Test metadata.

## 1. Run repository validation

In a Colab cell from the project root:

```python
import os, subprocess, sys
from pathlib import Path

project = Path('/content/drive/MyDrive/ProduceVision360')
environment = os.environ.copy()
environment['PYTHONPATH'] = str(project / 'src')

subprocess.run(
    [sys.executable, '-m', 'compileall', '-q',
     str(project / 'src'), str(project / 'tests'),
     str(project / 'notebooks/03_evaluation/grouped_v3')],
    check=True,
    env=environment,
)
subprocess.run(
    [sys.executable, '-m', 'pytest', '-q', '-ra', str(project / 'tests')],
    check=True,
    cwd=project,
    env=environment,
)
```

Do not install or upgrade packages to force this to pass. Phase 1B has an isolated
bounded-audit compatibility envelope that accepts the observed unmodified free Colab
runtime (Python 3.13.18, TensorFlow 2.21.0, and OpenCV 5.0.0.93). This does not alter or
approve the wider project's production/training environment contract. If a future
runtime is outside the envelope recorded in the draft configuration, return the
preflight output as BLOCKED.

## 2. Run Notebook 01B through the preregistration gate

1. Choose a fresh `RUN_ID`.
2. Run through the `--prepare` cell.
3. Inspect `PREFLIGHT.json`, `PREREGISTRATION.json`, and
   `selected_development_rows.csv`.
4. Confirm the input paths, environment, selected class/row counts, same-label oracle
   pair count, disk space, and development-only path prefixes.
5. If any bound or rule must change, stop. Do not execute; revise the draft under a new
   configuration/run identity.
6. If accepted, set `EXECUTE_BOUNDED_AUDIT = True` and continue.

The execute stage hashes the archive, generates embeddings only for the frozen sample,
and may take time. It never lists archive members and refuses existing output files.

## 3. Return these outputs

Return the complete immutable run directory, especially:

- `PREFLIGHT.json`
- `PREREGISTRATION.json`
- `PHASE_01B_AUDIT_COMPLETE.json`
- `EXACT_EDGE_VALIDATION.json`
- `GROUPING_SENSITIVITY_RESULTS.csv`
- `THRESHOLD_GRAPH_STABILITY.json`
- `CROSS_LABEL_DIAGNOSTICS.json`
- `COMPONENT_ENDPOINT_DIAGNOSTICS.json`
- `SEQUENCE_BUFFER_SENSITIVITY.json`
- `MANUAL_REVIEW_TEMPLATE.csv`
- bounded embedding marker JSON (the large NPZ is needed only if a discrepancy requires
  replay; do not paste it as text)
- the full `pytest -q -ra` output

Do not interpret `BOUNDED_AUDIT_COMPLETE_NOT_SCIENTIFICALLY_APPROVED` as a READY marker.
Manual review and team approval remain separate gates.
