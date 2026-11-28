# Project Structure and Ownership

ProduceVision360 follows an installable `src` layout and separates maintained code from
generated research artifacts.

## Maintained directories

| Directory | Owner and purpose | Git policy |
| --- | --- | --- |
| `configs/` | Reviewed workflow configuration | Commit; no secrets |
| `data/` | Dataset contracts, manifests, feature metadata | Commit metadata; externalize heavy data |
| `decisions/` | Scientific and architecture decision records | Commit and preserve history |
| `docs/` | Engineering documentation | Commit |
| `models/` | Workflow-versioned trained artifacts | Prefer artifact storage for large binaries |
| `notebooks/` | Ordered Colab orchestration and analysis | Commit; keep reusable logic in package |
| `results/` | Audit evidence, metrics, logs, and selected figures | Commit compact evidence only |
| `src/producevision360/` | Installable production/research code | Commit and test |
| `tests/` | Automated repository and protocol checks | Commit and run before training |

## Source-code rule

`src/producevision360/` is the canonical code location. The Python files directly under
`src/` contain compatibility imports for archived notebooks and must not receive new
logic. Once archived notebooks are migrated to package imports, these shims may be
removed in a dedicated change.

## Notebook workflows

1. `00_project_setup/` prepares Colab, Drive, and repository access.
2. `01_data_preparation/` acquires and audits source data.
3. `02_baseline_preprocessing/` creates cleaned images, labels, augmentations, and base
   features.
4. `03_evaluation/archive_v2_frame_level/` preserves provisional frame-level evidence.
5. `03_evaluation/grouped_v3/` is the active leakage-aware workflow.

Notebooks may orchestrate jobs and display results, but data validation, feature
generation, training, evaluation, and artifact writing belong in package modules.

## Workflow isolation

All generated paths must include a workflow ID. The archived namespace is
`final_evaluation_v2`; the active namespace is `final_evaluation_v3_grouped`. Models,
features, experiment records, logs, and evaluation results must never cross namespaces.

## Generated directories

Training creates many run, checkpoint, stage, and contributor directories below
`results/`. These leaves inherit the contract in `results/README.md` and do not each need
a README. Their names and machine-readable metadata must identify the workflow, model,
run, and creation context.

## Rename and compatibility policy

When moving a maintained file:

1. search source, notebooks, configurations, and documentation for the old path;
2. update package imports and CLI entry points;
3. retain a temporary shim if an archived notebook depends on the old import;
4. compile all source files and run tests;
5. execute `--help` for affected commands before deleting the shim.

The current notebook reorganization retains notebook contents while providing the staged
directory layout. The source-package move retains root-level compatibility shims, so old
`sys.path` plus `import config` cells continue to work.
