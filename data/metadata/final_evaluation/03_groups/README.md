# Groups

Source mapping and grouping-decision artifacts.

- `source_mapping_probe.json`: Phase 3A set-level correspondence probe.
- `source_mapping_plan.parquet`: all 184,838 rows with explicit
  `awaiting_raw_archive_validation` dispositions.
- `mapping_collisions.csv`: ten rows forming five normalized-key collisions.
- `grouping_decision.json`: publication gate; currently blocked.

The Drive workflow will add `source_inventory.json`, `source_mapping.parquet`,
`mapping_summary.json`, and `variant_evidence.json`. No final `groups.parquet` exists.
