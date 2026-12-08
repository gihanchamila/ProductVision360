# Notebooks

Human-facing exploration and orchestration notebooks are ordered by workflow stage.
Reusable logic belongs in `src/producevision360/`; notebooks should call that package
instead of duplicating business logic.

The controlled direct-RGB classical-model ablation is located in
`notebooks/rgb_ablation/`. Its executable notebooks remain grouped in the nested
`notebooks/rgb_ablation/notebooks/` directory, with experiment-local utilities in
`notebooks/rgb_ablation/src/`.
