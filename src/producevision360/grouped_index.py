"""Canonical grouped-v3 Training and Validation index construction.

The builder consumes the approved original-image manifest and augmentation metadata.
It never decodes image bytes and never writes official Test rows to an output index.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from producevision360.grouped_protocol import normalise_zip_path, stable_id
from producevision360.training_readiness import (
    DEFAULT_AUGMENTATION_MEMBER,
    DEFAULT_IMAGES_ARCHIVE,
    WORKFLOW_ID,
    atomic_write_json,
    read_augmentation_manifest,
    sha256_file,
    validate_augmentation_lineage,
    validate_manifest,
)


INDEX_COLUMNS = [
    "row_id",
    "image_relative_path",
    "source_relative_path",
    "augmentation_parent",
    "row_type",
    "is_augmented",
    "class_name",
    "encoded_label",
    "source_split",
    "final_split",
    "group_id",
    "group_method",
    "sequence_id",
    "frame_number",
    "fold_id",
]

StageCallback = Callable[[str], None]
HashCallback = Callable[[Path, int, int], None]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(handle)
    temporary_path = Path(temporary_name)
    try:
        frame.to_csv(temporary_path, index=False)
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return path


def _atomic_write_parquet(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".parquet", dir=path.parent
    )
    os.close(handle)
    temporary_path = Path(temporary_name)
    try:
        frame.to_parquet(
            temporary_path,
            index=False,
            engine="pyarrow",
            compression="zstd",
        )
        temporary_path.replace(path)
    except ImportError as error:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Parquet support requires pyarrow. Install the project requirements first."
        ) from error
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return path


def _stable_row_id(image_relative_path: str) -> str:
    return stable_id(WORKFLOW_ID, normalise_zip_path(image_relative_path), length=24)


def verify_readiness(project_root: Path, manifest_path: Path) -> dict[str, Any]:
    """Verify that the current manifest is the one approved by Notebook 05."""
    readiness_dir = (
        project_root
        / "results/evaluation"
        / WORKFLOW_ID
        / "training_readiness"
    )
    marker_path = readiness_dir / "TRAINING_READY.json"
    report_path = readiness_dir / "training_readiness_report.json"
    if not marker_path.is_file() or not report_path.is_file():
        raise FileNotFoundError(
            "Training-readiness evidence is missing. Execute Notebook 05 successfully first."
        )
    marker = _read_json(marker_path)
    report = _read_json(report_path)
    if marker.get("workflow_id") != WORKFLOW_ID or marker.get("status") != "READY":
        raise ValueError("TRAINING_READY.json does not authorize grouped-v3 processing")
    if report.get("status") != "READY" or report.get("test_images_decoded") is not False:
        raise ValueError("The readiness report is not a valid Test-locked READY report")
    manifest_digest = sha256_file(manifest_path)
    if marker.get("manifest_sha256") != manifest_digest:
        raise ValueError("The grouped manifest changed after Notebook 05 approval")
    return {
        "marker": str(marker_path),
        "report": str(report_path),
        "manifest_sha256": manifest_digest,
        "readiness_generated_at_utc": marker.get("generated_at_utc"),
    }


def build_grouped_indexes(
    manifest: pd.DataFrame,
    augmentation: pd.DataFrame,
    n_folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build deterministic grouped Training and Validation indexes."""
    validate_manifest(
        manifest,
        expected_classes=int(manifest["encoded_label"].nunique()),
        n_folds=n_folds,
    )
    lineage_summary, joined = validate_augmentation_lineage(augmentation, manifest)

    original_columns = [
        "image_relative_path",
        "class_name",
        "encoded_label",
        "source_split",
        "final_split",
        "group_id",
        "group_method",
        "sequence_id",
        "frame_number",
        "fold_id",
    ]
    training_originals = manifest.loc[
        manifest["final_split"] == "Training", original_columns
    ].copy()
    validation = manifest.loc[
        manifest["final_split"] == "Validation", original_columns
    ].copy()

    for frame in (training_originals, validation):
        frame["image_relative_path"] = frame["image_relative_path"].map(
            normalise_zip_path
        )
        frame["source_relative_path"] = frame["image_relative_path"]
        frame["augmentation_parent"] = pd.NA
        frame["row_type"] = "original"
        frame["is_augmented"] = False

    eligible = joined[joined["final_split"] == "Training"].copy()
    augmented = pd.DataFrame(
        {
            "image_relative_path": eligible["augmented_relative_path"].map(
                normalise_zip_path
            ),
            "source_relative_path": eligible["source_relative_path"].map(
                normalise_zip_path
            ),
            "augmentation_parent": eligible["source_relative_path"].map(
                normalise_zip_path
            ),
            "row_type": "augmentation",
            "is_augmented": True,
            "class_name": eligible["parent_class_name"],
            "encoded_label": eligible["encoded_label"],
            "source_split": "SourceTraining",
            "final_split": "Training",
            "group_id": eligible["group_id"],
            "group_method": eligible["group_method"],
            "sequence_id": eligible["sequence_id"],
            "frame_number": eligible["frame_number"],
            "fold_id": eligible["fold_id"],
        }
    )

    training = pd.concat([training_originals, augmented], ignore_index=True)
    for frame in (training, validation):
        frame["row_id"] = frame["image_relative_path"].map(_stable_row_id)
        frame["encoded_label"] = frame["encoded_label"].astype("int16")
        frame["fold_id"] = frame["fold_id"].astype("int8")
        frame["is_augmented"] = frame["is_augmented"].astype(bool)
        frame["frame_number"] = pd.array(frame["frame_number"], dtype="Int64")

    training = training.loc[:, INDEX_COLUMNS].sort_values(
        ["encoded_label", "fold_id", "group_id", "is_augmented", "image_relative_path"],
        kind="mergesort",
    ).reset_index(drop=True)
    validation = validation.loc[:, INDEX_COLUMNS].sort_values(
        ["encoded_label", "group_id", "image_relative_path"],
        kind="mergesort",
    ).reset_index(drop=True)

    summary = {
        **lineage_summary,
        "training_original_rows": int((training["row_type"] == "original").sum()),
        "training_augmentation_rows": int(
            (training["row_type"] == "augmentation").sum()
        ),
        "training_total_rows": int(len(training)),
        "validation_original_rows": int(len(validation)),
        "validation_augmentation_rows": int(validation["is_augmented"].sum()),
    }
    return training, validation, summary


def validate_grouped_indexes(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    n_folds: int,
    expected_classes: int,
) -> dict[str, Any]:
    """Validate isolation, lineage, and schema of materialized indexes."""
    for name, frame in (("Training", training), ("Validation", validation)):
        missing = set(INDEX_COLUMNS) - set(frame.columns)
        if missing:
            raise ValueError(f"{name} index is missing columns: {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{name} index is empty")
        if frame["row_id"].duplicated().any():
            raise ValueError(f"{name} index contains duplicate row IDs")
        if frame["image_relative_path"].duplicated().any():
            raise ValueError(f"{name} index contains duplicate image paths")
        if frame["encoded_label"].nunique() != expected_classes:
            raise ValueError(f"{name} index does not contain all classes")

    if not training["final_split"].eq("Training").all():
        raise ValueError("Training index contains non-Training rows")
    if set(training["fold_id"].astype(int)) != set(range(n_folds)):
        raise ValueError("Training index has invalid fold IDs")
    if not validation["final_split"].eq("Validation").all():
        raise ValueError("Validation index contains non-Validation rows")
    if not validation["fold_id"].eq(-1).all():
        raise ValueError("Validation index has non-locked fold IDs")
    if validation["is_augmented"].any():
        raise ValueError("Validation index contains augmented rows")
    if training["image_relative_path"].str.startswith("Test/").any():
        raise ValueError("Training index contains official Test paths")
    if validation["image_relative_path"].str.startswith("Test/").any():
        raise ValueError("Validation index contains official Test paths")

    path_overlap = set(training["image_relative_path"]) & set(
        validation["image_relative_path"]
    )
    group_overlap = set(training["group_id"]) & set(validation["group_id"])
    if path_overlap:
        raise ValueError(f"{len(path_overlap)} image paths cross Training and Validation")
    if group_overlap:
        raise ValueError(f"{len(group_overlap)} groups cross Training and Validation")

    originals = training[~training["is_augmented"]].set_index("image_relative_path")
    augmented = training[training["is_augmented"]]
    if augmented["augmentation_parent"].isna().any():
        raise ValueError("An augmented row is missing its parent")
    missing_parents = set(augmented["augmentation_parent"]) - set(originals.index)
    if missing_parents:
        raise ValueError(f"{len(missing_parents)} augmentation parents are absent")
    parent_groups = augmented["augmentation_parent"].map(originals["group_id"])
    parent_folds = augmented["augmentation_parent"].map(originals["fold_id"])
    if not parent_groups.eq(augmented["group_id"]).all():
        raise ValueError("An augmentation does not inherit its parent group")
    if not parent_folds.astype(int).eq(augmented["fold_id"].astype(int)).all():
        raise ValueError("An augmentation does not inherit its parent fold")

    fold_summary = training.groupby("fold_id").agg(
        rows=("row_id", "size"),
        classes=("encoded_label", "nunique"),
        groups=("group_id", "nunique"),
        augmentations=("is_augmented", "sum"),
    )
    if not fold_summary["classes"].eq(expected_classes).all():
        raise ValueError("At least one materialized Training fold is missing classes")

    return {
        "schema_valid": True,
        "training_validation_path_overlap": 0,
        "training_validation_group_overlap": 0,
        "augmentation_parent_missing": 0,
        "augmentation_group_mismatch": 0,
        "augmentation_fold_mismatch": 0,
        "test_rows_in_indexes": 0,
        "folds": {
            str(int(index)): {
                key: int(value) for key, value in row.items()
            }
            for index, row in fold_summary.iterrows()
        },
    }


def _distribution_table(
    training: pd.DataFrame,
    validation: pd.DataFrame,
) -> pd.DataFrame:
    grouped = (
        training.groupby(["encoded_label", "class_name", "fold_id", "row_type"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for column in ("original", "augmentation"):
        if column not in grouped:
            grouped[column] = 0
    grouped = grouped.rename(
        columns={"original": "original_rows", "augmentation": "augmentation_rows"}
    )
    grouped["total_rows"] = grouped["original_rows"] + grouped["augmentation_rows"]
    validation_counts = (
        validation.groupby(["encoded_label", "class_name"])
        .size()
        .rename("validation_original_rows")
        .reset_index()
    )
    return grouped.merge(
        validation_counts,
        on=["encoded_label", "class_name"],
        how="left",
        validate="many_to_one",
    ).sort_values(["encoded_label", "fold_id"])


def run_grouped_index_build(
    project_root: Path,
    images_zip: Path | None = None,
    stage_callback: StageCallback | None = None,
    hash_callback: HashCallback | None = None,
) -> dict[str, Any]:
    """Build, persist, reload, and verify canonical grouped-v3 indexes."""
    project_root = Path(project_root).resolve()
    settings = _read_json(project_root / "configs/grouped_evaluation_v3.json")
    n_folds = int(settings["n_cv_folds"])
    manifest_path = project_root / settings["paths"]["manifest"]
    archive_path = Path(images_zip) if images_zip else (
        project_root / "data/processed" / DEFAULT_IMAGES_ARCHIVE
    )
    archive_path = archive_path.resolve()
    output_root = project_root / "results/evaluation" / WORKFLOW_ID / "training_index"
    training_path = (
        project_root
        / "data/metadata/final_evaluation_v3_grouped_training_index.parquet"
    )
    validation_path = (
        project_root
        / "data/metadata/final_evaluation_v3_grouped_validation_index.parquet"
    )

    def complete(label: str) -> None:
        if stage_callback:
            stage_callback(label)

    readiness = verify_readiness(project_root, manifest_path)
    complete("Readiness evidence verified")

    manifest = pd.read_csv(manifest_path)
    expected_classes = int(manifest["encoded_label"].nunique())
    augmentation = read_augmentation_manifest(
        archive_path, DEFAULT_AUGMENTATION_MEMBER
    )
    complete("Source metadata loaded")

    training, validation, index_summary = build_grouped_indexes(
        manifest, augmentation, n_folds
    )
    readiness_lineage = _read_json(
        project_root
        / "results/evaluation"
        / WORKFLOW_ID
        / "training_readiness/augmentation_lineage_summary.json"
    )
    expected_counts = {
        "training_original_rows": 110075,
        "validation_original_rows": 28567,
        "eligible_training_augmentations": readiness_lineage[
            "eligible_training_augmentations"
        ],
        "rejected_nontraining_augmentations": readiness_lineage[
            "rejected_nontraining_augmentations"
        ],
    }
    for key, expected in expected_counts.items():
        if index_summary[key] != expected:
            raise ValueError(
                f"Index {key}={index_summary[key]} does not match approved value {expected}"
            )
    complete("Canonical indexes built")

    validation_summary = validate_grouped_indexes(
        training, validation, n_folds, expected_classes
    )
    complete("In-memory indexes validated")

    _atomic_write_parquet(training, training_path)
    _atomic_write_parquet(validation, validation_path)
    distribution = _distribution_table(training, validation)
    _atomic_write_csv(distribution, output_root / "class_fold_distribution.csv")
    inclusion = pd.DataFrame(
        [
            {
                "category": "eligible_training_augmentations",
                "rows": index_summary["eligible_training_augmentations"],
                "policy": "included",
            },
            {
                "category": "validation_parent_augmentations",
                "rows": index_summary["rejected_nontraining_augmentations"],
                "policy": "excluded",
            },
        ]
    )
    _atomic_write_csv(
        inclusion, output_root / "augmentation_inclusion_summary.csv"
    )
    complete("Indexes and summaries saved")

    reloaded_training = pd.read_parquet(training_path, engine="pyarrow")
    reloaded_validation = pd.read_parquet(validation_path, engine="pyarrow")
    reload_validation = validate_grouped_indexes(
        reloaded_training, reloaded_validation, n_folds, expected_classes
    )
    if len(reloaded_training) != len(training) or len(reloaded_validation) != len(validation):
        raise ValueError("Reloaded index row counts differ from in-memory indexes")
    complete("Saved indexes reloaded and verified")

    training_digest = sha256_file(training_path, hash_callback)
    validation_digest = sha256_file(validation_path, hash_callback)
    output_summary = {
        "schema_version": 1,
        "workflow_id": WORKFLOW_ID,
        "generated_at_utc": _utc_now(),
        "status": "READY",
        "manifest_sha256": readiness["manifest_sha256"],
        "training_index": {
            "path": str(training_path),
            "rows": int(len(training)),
            "sha256": training_digest,
        },
        "validation_index": {
            "path": str(validation_path),
            "rows": int(len(validation)),
            "sha256": validation_digest,
        },
        "counts": index_summary,
        "validation": validation_summary,
        "reload_validation": reload_validation,
        "test_rows_written": 0,
        "test_images_decoded": False,
    }
    atomic_write_json(output_summary, output_root / "training_index_summary.json")
    atomic_write_json(validation_summary, output_root / "training_index_validation.json")
    marker = {
        "schema_version": 1,
        "workflow_id": WORKFLOW_ID,
        "generated_at_utc": output_summary["generated_at_utc"],
        "status": "READY",
        "manifest_sha256": readiness["manifest_sha256"],
        "training_index_sha256": training_digest,
        "validation_index_sha256": validation_digest,
        "training_rows": int(len(training)),
        "validation_rows": int(len(validation)),
        "test_rows_written": 0,
    }
    atomic_write_json(marker, output_root / "TRAINING_INDEX_READY.json")
    complete("Completion records written")
    return output_summary
