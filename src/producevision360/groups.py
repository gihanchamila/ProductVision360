"""Exact source mapping and guarded proxy-group utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import PurePosixPath
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from producevision360.relations import provisional_components

AUTHORITATIVE_ROOT = PurePosixPath("fruits-360_100x100/fruits-360")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAPPING_COLUMNS = (
    "sample_id", "processed_path", "raw_path", "source_partition",
    "pipeline_partition", "source_class", "class_label", "source_filename",
    "normalized_filename", "mapping_method", "mapping_status",
    "mapping_confidence", "candidate_count", "candidate_paths", "source_key",
    "source_evidence",
)


def _path(value: object) -> PurePosixPath:
    return PurePosixPath(str(value).replace("\\", "/"))


def normalize_class_label(value: object) -> str:
    """Normalize only case and whitespace; do not guess class aliases."""
    return " ".join(str(value).split()).casefold()


def normalized_filename(value: object) -> str:
    """Return the diagnostic filename stem, removing only a trailing _100."""
    stem = _path(value).stem.casefold()
    return stem[:-4] if stem.endswith("_100") else stem


def original_partition(pipeline_partition: object) -> str:
    """Map the historical pipeline split to the released source partition."""
    value = str(pipeline_partition)
    if value == "Test":
        return "Test"
    if value in {"Training", "Validation"}:
        return "Training"
    raise ValueError(f"Unknown pipeline partition: {value!r}")


def authoritative_members(
    members: Iterable[str],
    *,
    root: PurePosixPath = AUTHORITATIVE_ROOT,
) -> pd.DataFrame:
    """Keep images directly below authoritative Training and Test only."""
    root_parts = root.parts
    records = []
    for value in members:
        path = _path(value)
        parts = path.parts
        if path.suffix.casefold() not in IMAGE_SUFFIXES:
            continue
        if parts[: len(root_parts)] != root_parts or len(parts) != len(root_parts) + 3:
            continue
        partition, class_name, filename = parts[-3:]
        if partition not in {"Training", "Test"}:
            continue
        records.append({
            "raw_path": path.as_posix(),
            "source_partition": partition,
            "source_class": class_name,
            "source_filename": filename,
            "_class_key": normalize_class_label(class_name),
            "_filename_key": filename.casefold(),
        })
    columns = [
        "raw_path", "source_partition", "source_class", "source_filename",
        "_class_key", "_filename_key",
    ]
    return pd.DataFrame(records, columns=columns)


def map_manifest_to_source(
    manifest: pd.DataFrame,
    members: Iterable[str],
    *,
    root: PurePosixPath = AUTHORITATIVE_ROOT,
) -> pd.DataFrame:
    """Map every processed original using exact partition, class, and filename."""
    required = {
        "sample_id", "source_relative_path", "pipeline_partition",
        "class_label", "filename",
    }
    if missing := required - set(manifest.columns):
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if manifest["sample_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate sample IDs")

    raw = authoritative_members(members, root=root)
    index: dict[tuple[str, str, str], list[dict]] = {}
    for row in raw.to_dict("records"):
        key = (row["source_partition"], row["_class_key"], row["_filename_key"])
        index.setdefault(key, []).append(row)

    records = []
    for row in manifest.sort_values("sample_id", kind="stable").itertuples(index=False):
        partition = original_partition(row.pipeline_partition)
        key = (
            partition,
            normalize_class_label(row.class_label),
            str(row.filename).casefold(),
        )
        candidates = sorted(index.get(key, []), key=lambda item: item["raw_path"])
        count = len(candidates)
        chosen = candidates[0] if count == 1 else None
        status = "mapped" if count == 1 else ("unmatched" if count == 0 else "ambiguous")
        source_key = (
            f"{partition}/{normalize_class_label(row.class_label)}/"
            f"{normalized_filename(row.filename)}"
        )
        records.append({
            "sample_id": str(row.sample_id),
            "processed_path": str(row.source_relative_path).replace("\\", "/"),
            "raw_path": None if chosen is None else chosen["raw_path"],
            "source_partition": partition,
            "pipeline_partition": str(row.pipeline_partition),
            "source_class": None if chosen is None else chosen["source_class"],
            "class_label": str(row.class_label),
            "source_filename": None if chosen is None else chosen["source_filename"],
            "normalized_filename": normalized_filename(row.filename),
            "mapping_method": "partition_class_filename_exact",
            "mapping_status": status,
            "mapping_confidence": "exact" if count == 1 else "unresolved",
            "candidate_count": count,
            "candidate_paths": json.dumps(
                [candidate["raw_path"] for candidate in candidates],
                ensure_ascii=False,
            ),
            "source_key": source_key,
            "source_evidence": (
                "Test maps to source Test; Training/Validation map to source Training; "
                "class is case-insensitive; filename is exact"
            ),
        })
    return pd.DataFrame(records, columns=MAPPING_COLUMNS)


def mapping_summary(mapping: pd.DataFrame) -> dict:
    """Summarize explicit mapping dispositions."""
    required = {"sample_id", "mapping_status", "source_partition", "class_label"}
    if missing := required - set(mapping.columns):
        raise ValueError(f"Mapping is missing columns: {sorted(missing)}")
    counts = mapping["mapping_status"].value_counts()
    coverage = (
        mapping.assign(mapped=mapping["mapping_status"].eq("mapped"))
        .groupby(["source_partition", "class_label"], sort=True)["mapped"]
        .agg(["count", "sum"])
        .reset_index()
    )
    return {
        "schema_version": 1,
        "rows": int(len(mapping)),
        "unique_sample_ids": int(mapping["sample_id"].nunique()),
        "status_counts": {str(key): int(value) for key, value in counts.items()},
        "mapped_rate": float(mapping["mapping_status"].eq("mapped").mean()),
        "classes": int(mapping["class_label"].nunique()),
        "partition_rows": {
            str(key): int(value)
            for key, value in mapping["source_partition"].value_counts().items()
        },
        "coverage_groups": int(len(coverage)),
        "incomplete_coverage_groups": int((coverage["count"] != coverage["sum"]).sum()),
    }


def normalized_key_collisions(
    manifest: pd.DataFrame,
    mapping: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return every processed row in a normalized class/filename collision."""
    columns = [
        "sample_id", "source_relative_path", "pipeline_partition",
        "class_label", "filename", "sha256",
    ]
    if missing := set(columns) - set(manifest.columns):
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    frame = manifest[columns].copy()
    frame["normalized_key"] = [
        f"{normalize_class_label(label)}/{normalized_filename(filename)}"
        for label, filename in zip(frame["class_label"], frame["filename"])
    ]
    frame["collision_size"] = frame.groupby("normalized_key")["sample_id"].transform("size")
    frame = frame[frame["collision_size"] > 1].copy()
    frame["distinct_hashes"] = frame.groupby("normalized_key")["sha256"].transform("nunique")
    frame["collision_disposition"] = frame.apply(
        lambda row: (
            "distinct_observations_across_partitions"
            if row["distinct_hashes"] == row["collision_size"]
            else "contains_matching_hashes"
        ),
        axis=1,
    )
    if mapping is not None:
        mapping_columns = ["sample_id", "raw_path", "candidate_count", "mapping_status"]
        frame = frame.merge(
            mapping[mapping_columns], on="sample_id", how="left", validate="one_to_one"
        )
    return frame.sort_values(
        ["normalized_key", "pipeline_partition", "sample_id"], kind="stable"
    ).reset_index(drop=True)


def provisional_proxy_groups(
    manifest: pd.DataFrame,
    mapping: pd.DataFrame,
    relationships: pd.DataFrame,
    *,
    rule_name: str,
) -> pd.DataFrame:
    """Build deterministic provisional components from explicitly accepted edges."""
    if not rule_name.strip():
        raise ValueError("rule_name is required")
    if set(mapping["sample_id"]) != set(manifest["sample_id"]):
        raise ValueError("Source mapping must cover exactly the manifest samples")
    if not mapping["mapping_status"].eq("mapped").all():
        raise ValueError("Unresolved source mappings prevent group construction")
    required = {"sample_id_a", "sample_id_b", "relationship_status"}
    if missing := required - set(relationships.columns):
        raise ValueError(f"Relationships are missing columns: {sorted(missing)}")
    accepted = relationships["relationship_status"].eq("accepted")
    pairs = relationships[["sample_id_a", "sample_id_b"]]
    selected = pairs.loc[accepted]
    known = set(manifest["sample_id"].astype(str))
    endpoints = set(selected["sample_id_a"].astype(str)) | set(
        selected["sample_id_b"].astype(str)
    )
    if missing_endpoints := endpoints - known:
        raise ValueError(
            f"Accepted relationships reference {len(missing_endpoints)} missing samples"
        )
    labels = manifest.set_index("sample_id")["class_label"].astype(str)
    cross_label = [
        (sample_a, sample_b)
        for sample_a, sample_b in selected.itertuples(index=False, name=None)
        if labels.loc[sample_a] != labels.loc[sample_b]
    ]
    if cross_label:
        raise ValueError("Accepted relationships cross class labels")
    components = provisional_components(
        manifest, pairs, accepted, rule_name=rule_name
    )
    result = components.merge(
        mapping[["sample_id", "source_key", "mapping_confidence"]],
        on="sample_id",
        validate="one_to_one",
    )
    result = result.rename(columns={"mapping_confidence": "group_confidence"})
    result["group_method"] = rule_name
    result["review_status"] = "provisional"
    result["group_disposition"] = result["component_size"].map(
        lambda size: "accepted_component" if size > 1 else "unlinked_singleton"
    )
    return result[
        [
            "sample_id", "provisional_group_id", "group_method", "group_confidence",
            "source_key", "review_status", "group_disposition", "component_size",
        ]
    ]


def class_group_support(
    manifest: pd.DataFrame,
    groups: pd.DataFrame,
    *,
    group_column: str = "provisional_group_id",
) -> pd.DataFrame:
    """Measure per-class group support and group-size imbalance."""
    required = {"sample_id", group_column}
    if missing := required - set(groups.columns):
        raise ValueError(f"Groups are missing columns: {sorted(missing)}")
    merged = manifest[["sample_id", "class_label"]].merge(
        groups[["sample_id", group_column]],
        on="sample_id",
        how="left",
        validate="one_to_one",
    )
    if merged[group_column].isna().any():
        raise ValueError("Groups do not cover every manifest sample")
    sizes = merged.groupby(["class_label", group_column], sort=True).size()
    result = pd.DataFrame({
        "images": merged.groupby("class_label", sort=True).size(),
        "groups": sizes.groupby(level=0).size(),
        "min_group_size": sizes.groupby(level=0).min(),
        "median_group_size": sizes.groupby(level=0).median(),
        "max_group_size": sizes.groupby(level=0).max(),
    }).reset_index()
    result["group_size_ratio"] = result["max_group_size"] / result["min_group_size"]
    return result


def inherit_augmentation_groups(
    lineage: pd.DataFrame,
    groups: pd.DataFrame,
    *,
    group_column: str = "provisional_group_id",
) -> pd.DataFrame:
    """Assign each augmentation child exactly its canonical parent's group."""
    required = {"child_path", "parent_sample_id", "parent_found", "conflicting_parent"}
    if missing := required - set(lineage.columns):
        raise ValueError(f"Lineage is missing columns: {sorted(missing)}")
    if (~lineage["parent_found"]).any() or lineage["conflicting_parent"].any():
        raise ValueError("Lineage contains missing or conflicting parents")
    parent_groups = groups[["sample_id", group_column]].rename(
        columns={"sample_id": "parent_sample_id"}
    )
    inherited = lineage.merge(
        parent_groups, on="parent_sample_id", how="left", validate="many_to_one"
    )
    if inherited[group_column].isna().any():
        raise ValueError("Some augmentation parents have no group")
    return inherited[["child_path", "parent_sample_id", group_column]]


def validate_split_groups(
    splits: pd.DataFrame,
    *,
    group_column: str = "group_id",
    split_column: str = "split",
) -> dict:
    """Report whether any group crosses split boundaries."""
    required = {"sample_id", group_column, split_column}
    if missing := required - set(splits.columns):
        raise ValueError(f"Splits are missing columns: {sorted(missing)}")
    if splits["sample_id"].duplicated().any():
        raise ValueError("Split manifest contains duplicate sample IDs")
    overlap = splits.groupby(group_column)[split_column].nunique()
    leaking = overlap[overlap > 1]
    return {
        "rows": int(len(splits)),
        "groups": int(splits[group_column].nunique()),
        "overlapping_groups": int(len(leaking)),
        "valid": len(leaking) == 0,
    }


def mapping_fingerprint(mapping: pd.DataFrame) -> str:
    """Hash stable row-level mapping fields for reproducible regeneration."""
    required = {"sample_id", "raw_path", "mapping_status"}
    if missing := required - set(mapping.columns):
        raise ValueError(f"Mapping is missing columns: {sorted(missing)}")
    digest = hashlib.sha256()
    for row in mapping.sort_values("sample_id", kind="stable").itertuples(index=False):
        digest.update(
            f"{row.sample_id}\0{row.raw_path}\0{row.mapping_status}\n".encode("utf-8")
        )
    return digest.hexdigest()


def capture_sequence_groups(
    manifest: pd.DataFrame,
    mapping: pd.DataFrame,
    *,
    rule_name: str = "capture-axis-sequence-v1",
    must_link_pairs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Construct deterministic filename-defined capture-axis sequence proxies.

    Fruits-360 documents the rotation prefix as the axis around which the object was
    rotated. This supports a capture-sequence proxy, not a physical-object identity.
    Released Training/Test membership is deliberately excluded from the key because
    the same filmed sequence is distributed across those folders.
    """
    required = {"sample_id", "class_label", "candidate_rotation_prefix"}
    if missing := required - set(manifest.columns):
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if not rule_name.strip():
        raise ValueError("rule_name is required")
    if manifest["sample_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate sample IDs")
    if set(mapping["sample_id"].astype(str)) != set(manifest["sample_id"].astype(str)):
        raise ValueError("Source mapping must cover exactly the manifest samples")
    if not mapping["mapping_status"].eq("mapped").all():
        raise ValueError("Unresolved source mappings prevent sequence construction")

    frame = manifest[["sample_id", "class_label", "candidate_rotation_prefix"]].copy()
    rotation = frame["candidate_rotation_prefix"].fillna("").astype(str).str.strip()
    rotation = rotation.mask(rotation.eq(""), "__unmarked__")
    frame["sequence_key"] = [
        f"{normalize_class_label(label)}/{marker.casefold()}"
        for label, marker in zip(frame["class_label"], rotation)
    ]
    canonical_key = {key: key for key in frame["sequence_key"].unique()}
    if must_link_pairs is not None and not must_link_pairs.empty:
        pair_required = {"sample_id_a", "sample_id_b"}
        if missing := pair_required - set(must_link_pairs.columns):
            raise ValueError(f"Must-link pairs are missing columns: {sorted(missing)}")
        sample_keys = frame.set_index("sample_id")["sequence_key"]
        missing_endpoints = (
            set(must_link_pairs["sample_id_a"].astype(str))
            | set(must_link_pairs["sample_id_b"].astype(str))
        ) - set(sample_keys.index.astype(str))
        if missing_endpoints:
            raise ValueError(
                f"Must-link pairs reference {len(missing_endpoints)} missing samples"
            )

        def root(key: str) -> str:
            while canonical_key[key] != key:
                canonical_key[key] = canonical_key[canonical_key[key]]
                key = canonical_key[key]
            return key

        for left, right in must_link_pairs[
            ["sample_id_a", "sample_id_b"]
        ].itertuples(index=False, name=None):
            left_key = root(str(sample_keys.loc[str(left)]))
            right_key = root(str(sample_keys.loc[str(right)]))
            if left_key.split("/", 1)[0] != right_key.split("/", 1)[0]:
                raise ValueError("Must-link relationships cross class labels")
            if left_key != right_key:
                first, second = sorted((left_key, right_key))
                canonical_key[root(second)] = root(first)
        frame["component_key"] = frame["sequence_key"].map(lambda key: root(key))
    else:
        frame["component_key"] = frame["sequence_key"]

    frame["group_id"] = frame["component_key"].map(
        lambda key: "sequence-" + hashlib.sha256(
            f"producevision360-sequence-v1\0{rule_name}\0{key}".encode("utf-8")
        ).hexdigest()[:20]
    )
    frame["group_method"] = rule_name
    frame["group_disposition"] = "filename_defined_capture_axis_sequence"
    frame["group_confidence"] = "documented_proxy_not_physical_object"
    frame["group_size"] = frame.groupby("group_id")["sample_id"].transform("size")
    return frame[
        [
            "sample_id", "group_id", "group_method", "group_disposition",
            "group_confidence", "sequence_key", "component_key", "group_size",
        ]
    ].sort_values("sample_id", kind="stable").reset_index(drop=True)


def group_fingerprint(groups: pd.DataFrame) -> str:
    """Hash stable sample/group assignments for reproducible regeneration."""
    required = {"sample_id", "group_id"}
    if missing := required - set(groups.columns):
        raise ValueError(f"Groups are missing columns: {sorted(missing)}")
    if groups["sample_id"].duplicated().any():
        raise ValueError("Groups contain duplicate sample IDs")
    digest = hashlib.sha256()
    for row in groups.sort_values("sample_id", kind="stable").itertuples(index=False):
        digest.update(f"{row.sample_id}\0{row.group_id}\n".encode("utf-8"))
    return digest.hexdigest()


def validate_group_assignments(
    manifest: pd.DataFrame,
    groups: pd.DataFrame,
    *,
    constrained_pairs: pd.DataFrame | None = None,
) -> dict:
    """Validate coverage, labels, sizes, and known must-link pair constraints."""
    required = {"sample_id", "group_id"}
    if missing := required - set(groups.columns):
        raise ValueError(f"Groups are missing columns: {sorted(missing)}")
    if groups["sample_id"].duplicated().any():
        raise ValueError("Groups contain duplicate sample IDs")
    manifest_ids = set(manifest["sample_id"].astype(str))
    group_ids = set(groups["sample_id"].astype(str))
    missing_samples = manifest_ids - group_ids
    extra_samples = group_ids - manifest_ids
    merged = manifest[["sample_id", "class_label"]].merge(
        groups[["sample_id", "group_id"]],
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )
    label_counts = merged.groupby("group_id")["class_label"].nunique()
    sizes = merged.groupby("group_id").size()

    constraint_violations = 0
    constrained_rows = 0
    if constrained_pairs is not None:
        pair_required = {"sample_id_a", "sample_id_b"}
        if missing := pair_required - set(constrained_pairs.columns):
            raise ValueError(f"Constrained pairs are missing columns: {sorted(missing)}")
        assignments = groups.set_index("sample_id")["group_id"]
        endpoints = (
            set(constrained_pairs["sample_id_a"].astype(str))
            | set(constrained_pairs["sample_id_b"].astype(str))
        )
        if missing_endpoints := endpoints - group_ids:
            raise ValueError(
                f"Constrained pairs reference {len(missing_endpoints)} unassigned samples"
            )
        constrained_rows = int(len(constrained_pairs))
        constraint_violations = int(sum(
            assignments.loc[str(left)] != assignments.loc[str(right)]
            for left, right in constrained_pairs[
                ["sample_id_a", "sample_id_b"]
            ].itertuples(index=False, name=None)
        ))

    complete = not missing_samples and not extra_samples
    return {
        "rows": int(len(groups)),
        "groups": int(groups["group_id"].nunique()),
        "complete": complete,
        "missing_samples": int(len(missing_samples)),
        "extra_samples": int(len(extra_samples)),
        "mixed_label_groups": int((label_counts > 1).sum()),
        "constrained_pairs": constrained_rows,
        "constraint_violations": constraint_violations,
        "singleton_groups": int((sizes == 1).sum()),
        "smallest_group": int(sizes.min()) if len(sizes) else 0,
        "median_group_size": float(sizes.median()) if len(sizes) else 0.0,
        "largest_group": int(sizes.max()) if len(sizes) else 0,
        "fingerprint": group_fingerprint(groups),
        "valid": complete
        and not (label_counts > 1).any()
        and constraint_violations == 0,
    }


def grouping_publication_gate(
    manifest: pd.DataFrame,
    mapping: pd.DataFrame,
    review: pd.DataFrame,
    rule: dict,
    *,
    groups: pd.DataFrame | None = None,
    constrained_pairs: pd.DataFrame | None = None,
    minimum_groups_per_class: int = 2,
) -> dict:
    """Evaluate evidence required before final groups or splits may be published."""
    required_rule = {
        "rule_id", "independent_unit", "approval_status",
        "relationship_validation_complete", "limitations",
    }
    if missing := required_rule - set(rule):
        raise ValueError(f"Grouping rule is missing fields: {sorted(missing)}")
    if minimum_groups_per_class < 2:
        raise ValueError("minimum_groups_per_class must be at least 2")

    from producevision360.relations import validate_annotations

    review_summary = validate_annotations(review)
    mapping_valid = (
        len(mapping) == len(manifest)
        and mapping["sample_id"].nunique() == len(manifest)
        and mapping["mapping_status"].eq("mapped").all()
    )
    group_validation = None
    support = None
    if groups is not None:
        group_validation = validate_group_assignments(
            manifest, groups, constrained_pairs=constrained_pairs
        )
        support = class_group_support(manifest, groups, group_column="group_id")

    conditions = {
        "source_mapping_valid": bool(mapping_valid),
        "relationship_validation_complete": bool(
            rule["relationship_validation_complete"]
        ),
        "scientific_approval_recorded": rule["approval_status"] == "approved",
        "groups_constructed_and_valid": bool(
            group_validation and group_validation["valid"]
        ),
        "all_classes_meet_minimum_group_support": bool(
            support is not None
            and support["groups"].ge(minimum_groups_per_class).all()
        ),
    }
    groups_ready = all([
        conditions["source_mapping_valid"],
        conditions["relationship_validation_complete"],
        conditions["scientific_approval_recorded"],
        conditions["groups_constructed_and_valid"],
    ])
    splits_ready = groups_ready and conditions[
        "all_classes_meet_minimum_group_support"
    ]
    blockers = [name for name, passed in conditions.items() if not passed]
    return {
        "schema_version": 1,
        "rule_id": rule["rule_id"],
        "independent_unit": rule["independent_unit"],
        "conditions": conditions,
        "review": review_summary,
        "group_validation": group_validation,
        "classes": int(manifest["class_label"].nunique()),
        "classes_below_minimum_group_support": (
            int(support["groups"].lt(minimum_groups_per_class).sum())
            if support is not None
            else int(manifest["class_label"].nunique())
        ),
        "minimum_groups_per_class": minimum_groups_per_class,
        "final_groups_published": False,
        "final_splits_published": False,
        "groups_ready_for_publication": groups_ready,
        "splits_ready_for_publication": splits_ready,
        "status": "ready_for_conditional_publication" if splits_ready else "blocked",
        "blockers": blockers,
    }


def build_grouped_folds(
    manifest: pd.DataFrame,
    groups: pd.DataFrame,
    *,
    n_splits: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """Build deterministic stratified folds only when every class has support."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    validation = validate_group_assignments(manifest, groups)
    if not validation["valid"]:
        raise ValueError("Invalid group assignments prevent split construction")
    support = class_group_support(manifest, groups, group_column="group_id")
    insufficient = support[support["groups"] < n_splits]
    if not insufficient.empty:
        raise ValueError(
            f"{len(insufficient)} classes have fewer than {n_splits} groups"
        )
    frame = manifest[["sample_id", "class_label"]].merge(
        groups[["sample_id", "group_id"]],
        on="sample_id",
        validate="one_to_one",
    )
    fold = np.full(len(frame), -1, dtype=np.int64)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    for fold_id, (_, test_index) in enumerate(
        splitter.split(frame, frame["class_label"], groups=frame["group_id"])
    ):
        fold[test_index] = fold_id
    if (fold < 0).any():
        raise RuntimeError("Some samples were not assigned to a fold")
    frame["fold"] = fold
    overlap = frame.groupby("group_id")["fold"].nunique()
    if overlap.gt(1).any():
        raise RuntimeError("Generated folds contain group overlap")
    coverage = frame.groupby("fold")["class_label"].nunique()
    if not coverage.eq(manifest["class_label"].nunique()).all():
        raise ValueError("Generated folds do not contain every class")
    return frame.sort_values("sample_id", kind="stable").reset_index(drop=True)
