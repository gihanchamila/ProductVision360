# Grouping Evaluation

Contains V3 notebooks for relationship investigation, proxy-group calibration, and
later group-aware evaluation preparation. These notebooks must not assign final group
IDs or create evaluation partitions until the relationship rule is approved.

- `01_groups.ipynb`: relationship investigation and proxy-group calibration work.
- `02_source_mapping.ipynb`: preserved V3 Phase 3A inventory and probe evidence.
- `03_phase3b.ipynb`: standalone Colab workflow for safe artifact migration,
  authoritative row mapping, variant evidence, and the grouping publication gate. It
  does not depend on any earlier notebook state and does not publish groups or splits.
