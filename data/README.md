# Data

This directory defines the interfaces to datasets and derived features. Large raw and
processed assets stay in Google Drive and are excluded from Git.

- `metadata/` contains manifests and lineage metadata.
- `features/` contains workflow-specific feature metadata; heavy arrays are ignored.
- `raw/` and `processed/` are local/Drive-only inputs when present.

Never manually alter the locked Test partition.
