# Final Evaluation Metadata

V3 metadata is organized by scientific responsibility:

- `01_census/`: canonical manifest, fingerprint, census, and exact duplicates.
- `02_relations/`: candidate pairs, calibration review, and augmentation lineage.
- `03_groups/`: source evidence, row mapping, collisions, and group decisions.
- `04_splits/`: reserved for approved group-disjoint splits; not created yet.

Phase reports remain at this level. `artifact_migration.json` records every moved
artifact and its verified SHA-256. Historical V2 paths are unchanged.
