# Groups

Source mapping and grouping-decision artifacts.

- `source_mapping_probe.json`: Phase 3A set-level correspondence probe.
- `source_mapping.parquet`: verified one-to-one source mapping for all 184,838 rows.
- `source_mapping_plan.parquet`: historical pre-verification mapping plan.
- `mapping_collisions.csv`: ten rows forming five normalized-key collisions.
- `group_rule.json`: proposed capture-axis sequence rule and limitations.
- `group_report.json`: provisional 613-group diagnostic and class support.
- `grouping_decision.json`: evidence-driven publication gate; currently blocked.

`sequence_groups.parquet` is produced by the Phase 3C notebook as a provisional
diagnostic. No final `groups.parquet` exists until review and approval pass.
