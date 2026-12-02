"""Exact source mapping and guarded proxy-group utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import PurePosixPath
from typing import Iterable

import pandas as pd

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
