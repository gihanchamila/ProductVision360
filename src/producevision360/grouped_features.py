"""Leakage-safe classical feature preparation for the grouped-v3 workflow.

This module verifies Notebook 06's immutable indexes, selects deterministic,
group-diverse classical-model budgets, and materializes resumable HOG/HSV shards.
Official Test rows are rejected by every public entry point.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from producevision360.training_readiness import atomic_write_json, sha256_file


WORKFLOW_ID = "final_evaluation_v3_grouped"
HOG_DIM = 4356
HSV_DIM = 512
DEFAULT_FINAL_IMAGES_PER_CLASS = 200
DEFAULT_CV_IMAGES_PER_CLASS = 100
DEFAULT_SHARD_SIZE = 2048


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _digest_frame(frame: pd.DataFrame) -> str:
    columns = [
        "row_id",
        "image_relative_path",
        "encoded_label",
        "fold_id",
        "group_id",
    ]
    payload = frame.loc[:, columns].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_training_index_gate(
    project_root: Path,
    training_index: Path,
    validation_index: Path,
) -> dict[str, Any]:
    """Verify Notebook 06's marker, checksums, row counts, and Test lock."""
    project_root = Path(project_root)
    marker_path = (
        project_root
        / "results/evaluation"
        / WORKFLOW_ID
        / "training_index/TRAINING_INDEX_READY.json"
    )
    if not marker_path.is_file():
        raise FileNotFoundError("Run Notebook 06 first: TRAINING_INDEX_READY.json is missing")
    marker = _read_json(marker_path)
    if marker.get("status") != "READY" or marker.get("workflow_id") != WORKFLOW_ID:
        raise ValueError("Notebook 06 did not authorize grouped-v3 feature generation")
    if int(marker.get("test_rows_written", -1)) != 0:
        raise ValueError("Training-index marker does not preserve the Test lock")

    paths = {
        "training": Path(training_index),
        "validation": Path(validation_index),
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} index: {path}")
        expected = marker[f"{name}_index_sha256"]
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"{name.title()} index changed after Notebook 06 approval")

    training = pd.read_parquet(paths["training"])
    validation = pd.read_parquet(paths["validation"])
    if len(training) != int(marker["training_rows"]):
        raise ValueError("Training index row count does not match its READY marker")
    if len(validation) != int(marker["validation_rows"]):
        raise ValueError("Validation index row count does not match its READY marker")
    combined_splits = set(training["final_split"]) | set(validation["final_split"])
    if "Test" in combined_splits:
        raise ValueError("Official Test rows are forbidden during feature preparation")
    if not training["final_split"].eq("Training").all():
        raise ValueError("Training index contains non-Training rows")
    if not validation["final_split"].eq("Validation").all():
        raise ValueError("Validation index contains non-Validation rows")
    return {
        "marker_path": str(marker_path),
        "marker": marker,
        "training": training,
        "validation": validation,
    }


def _group_round_robin(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Prefer one row per group before taking a second row from any group."""
    ranked = frame.sort_values(
        ["group_id", "frame_number", "image_relative_path"],
        kind="mergesort",
        na_position="last",
    ).copy()
    ranked["_within_group"] = ranked.groupby("group_id", sort=True).cumcount()
    ranked = ranked.sort_values(
        ["_within_group", "group_id", "frame_number", "image_relative_path"],
        kind="mergesort",
        na_position="last",
    )
    return ranked.head(limit).drop(columns="_within_group")


def select_grouped_originals(
    training: pd.DataFrame,
    images_per_class: int,
    n_folds: int = 5,
) -> pd.DataFrame:
    """Select an exactly balanced, fold-balanced, group-diverse original subset."""
    if images_per_class <= 0 or images_per_class % n_folds:
        raise ValueError("images_per_class must be positive and divisible by n_folds")
    originals = training.loc[~training["is_augmented"].astype(bool)].copy()
    if originals.empty or not originals["row_type"].eq("original").all():
        raise ValueError("No valid original Training rows are available")
    expected_folds = set(range(n_folds))
    if set(originals["fold_id"].astype(int)) != expected_folds:
        raise ValueError("Training originals do not cover every configured fold")

    per_fold = images_per_class // n_folds
    selected: list[pd.DataFrame] = []
    for (_, _), block in originals.groupby(["encoded_label", "fold_id"], sort=True):
        if len(block) < per_fold:
            raise ValueError(
                f"A class/fold block has {len(block)} rows; {per_fold} are required"
            )
        selected.append(_group_round_robin(block, per_fold))
    result = pd.concat(selected, ignore_index=True)
    result = result.sort_values(
        ["encoded_label", "fold_id", "group_id", "image_relative_path"],
        kind="mergesort",
    ).reset_index(drop=True)

    counts = result.groupby("encoded_label").size()
    if not counts.eq(images_per_class).all():
        raise ValueError("Balanced classical selection failed")
    return result


def build_classical_manifests(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    final_images_per_class: int = DEFAULT_FINAL_IMAGES_PER_CLASS,
    cv_images_per_class: int = DEFAULT_CV_IMAGES_PER_CLASS,
    n_folds: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Create the final-fit manifest and mark its nested CV pool."""
    if cv_images_per_class > final_images_per_class:
        raise ValueError("CV budget cannot exceed the final-fit budget")
    final_fit = select_grouped_originals(training, final_images_per_class, n_folds)
    cv_pool = select_grouped_originals(training, cv_images_per_class, n_folds)
    cv_ids = set(cv_pool["row_id"].astype(str))
    if not cv_ids.issubset(set(final_fit["row_id"].astype(str))):
        raise ValueError("The CV pool must be a subset of the final-fit manifest")

    final_fit = final_fit.copy()
    final_fit["in_cv_pool"] = final_fit["row_id"].astype(str).isin(cv_ids)
    validation = validation.copy().reset_index(drop=True)
    validation["in_cv_pool"] = False
    report = validate_classical_manifests(
        final_fit, validation, final_images_per_class, cv_images_per_class, n_folds
    )
    report["final_fit_manifest_sha256"] = _digest_frame(final_fit)
    report["validation_manifest_sha256"] = _digest_frame(validation)
    return final_fit, validation, report


def validate_classical_manifests(
    final_fit: pd.DataFrame,
    validation: pd.DataFrame,
    final_images_per_class: int,
    cv_images_per_class: int,
    n_folds: int,
) -> dict[str, Any]:
    """Enforce balance, split isolation, fold coverage, and the Test lock."""
    for name, frame in (("final_fit", final_fit), ("validation", validation)):
        if frame.empty:
            raise ValueError(f"{name} manifest is empty")
        if frame["row_id"].duplicated().any() or frame["image_relative_path"].duplicated().any():
            raise ValueError(f"{name} manifest has duplicate identifiers")
        if frame["final_split"].eq("Test").any():
            raise ValueError(f"{name} manifest contains official Test rows")
    if final_fit["is_augmented"].astype(bool).any():
        raise ValueError("Classical final-fit rows must be originals")
    if not final_fit["final_split"].eq("Training").all():
        raise ValueError("Final-fit manifest contains non-Training rows")
    if not validation["final_split"].eq("Validation").all():
        raise ValueError("Validation manifest contains non-Validation rows")
    if set(final_fit["group_id"]) & set(validation["group_id"]):
        raise ValueError("Training and Validation groups overlap")
    if set(final_fit["image_relative_path"]) & set(validation["image_relative_path"]):
        raise ValueError("Training and Validation paths overlap")

    class_counts = final_fit.groupby("encoded_label").size()
    cv = final_fit.loc[final_fit["in_cv_pool"].astype(bool)]
    cv_counts = cv.groupby("encoded_label").size()
    fold_counts = cv.groupby(["encoded_label", "fold_id"]).size()
    if not class_counts.eq(final_images_per_class).all():
        raise ValueError("Final-fit class balance is invalid")
    if not cv_counts.eq(cv_images_per_class).all():
        raise ValueError("CV class balance is invalid")
    if not fold_counts.eq(cv_images_per_class // n_folds).all():
        raise ValueError("CV class/fold balance is invalid")
    return {
        "status": "VALID",
        "test_rows": 0,
        "final_fit_rows": int(len(final_fit)),
        "cv_rows": int(len(cv)),
        "validation_rows": int(len(validation)),
        "classes": int(final_fit["encoded_label"].nunique()),
        "folds": sorted(int(value) for value in final_fit["fold_id"].unique()),
        "final_images_per_class": final_images_per_class,
        "cv_images_per_class": cv_images_per_class,
        "training_validation_group_overlap": 0,
        "training_validation_path_overlap": 0,
    }


def _existing_shard_matches(path: Path, wanted_ids: np.ndarray) -> bool:
    try:
        with np.load(path, allow_pickle=False) as saved:
            return (
                saved["hog"].shape == (len(wanted_ids), HOG_DIM)
                and saved["hsv"].shape == (len(wanted_ids), HSV_DIM)
                and np.array_equal(saved["row_id"].astype(str), wanted_ids.astype(str))
                and np.isfinite(saved["hog"]).all()
                and np.isfinite(saved["hsv"]).all()
            )
    except (OSError, KeyError, ValueError):
        return False


def materialize_feature_shards(
    frame: pd.DataFrame,
    split_name: str,
    output_dir: Path,
    image_archive: Any,
    hog_index: pd.DataFrame,
    hog_dir: Path,
    shard_size: int = DEFAULT_SHARD_SIZE,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Write resumable float16 HOG/HSV shards and return their row index."""
    if frame["final_split"].eq("Test").any():
        raise ValueError("Official Test features cannot be generated at this stage")
    if shard_size <= 0:
        raise ValueError("shard_size must be positive")
    from tqdm.auto import tqdm

    from producevision360.data import gather_hog
    from producevision360.features import build_image_features, save_feature_file

    destination = Path(output_dir) / split_name
    destination.mkdir(parents=True, exist_ok=True)
    relative_root = Path(output_dir).name
    index_rows: list[pd.DataFrame] = []
    shard_reports: list[dict[str, Any]] = []
    starts = range(0, len(frame), shard_size)
    progress = tqdm(
        starts,
        total=(len(frame) + shard_size - 1) // shard_size,
        desc=f"{split_name} feature shards",
        unit="shard",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )
    for shard_number, start in enumerate(progress):
        block = frame.iloc[start : start + shard_size].reset_index(drop=True)
        shard_path = destination / f"shard_{shard_number:05d}.npz"
        row_ids = block["row_id"].astype(str).to_numpy()
        reused = shard_path.is_file() and not overwrite and _existing_shard_matches(
            shard_path, row_ids
        )
        if not reused:
            paths = block["image_relative_path"].astype(str).tolist()
            hog_matrix = gather_hog(paths, hog_index, hog_dir=hog_dir)
            _, hsv_matrix = build_image_features(
                image_archive, paths, include_hog=False, progress=False
            )
            save_feature_file(
                shard_path,
                hog_matrix,
                hsv_matrix,
                block["encoded_label"].to_numpy(),
                paths,
                row_id=row_ids,
                fold_id=block["fold_id"].to_numpy(),
                group_id=block["group_id"].astype(str).to_numpy(),
                in_cv_pool=block["in_cv_pool"].astype(bool).to_numpy(),
            )
        offsets = np.arange(len(block), dtype=np.int32)
        indexed = block.loc[
            :, ["row_id", "image_relative_path", "encoded_label", "fold_id", "group_id", "in_cv_pool"]
        ].copy()
        indexed["feature_split"] = split_name
        relative_shard = Path(relative_root) / split_name / shard_path.name
        indexed["shard"] = relative_shard.as_posix()
        indexed["offset"] = offsets
        index_rows.append(indexed)
        shard_reports.append(
            {
                "shard": relative_shard.as_posix(),
                "rows": int(len(block)),
                "sha256": sha256_file(shard_path),
                "reused": reused,
            }
        )
    return pd.concat(index_rows, ignore_index=True), shard_reports


def atomic_write_parquet(frame: pd.DataFrame, path: Path) -> Path:
    """Atomically write a zstd-compressed Parquet artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".parquet", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        frame.to_parquet(temporary, index=False, compression="zstd")
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return path


def finalize_feature_stage(
    project_root: Path,
    feature_dir: Path,
    manifest_report: dict[str, Any],
    source_marker: dict[str, Any],
    feature_index: pd.DataFrame,
    shard_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate materialized shards and write reports plus the READY marker."""
    if feature_index["row_id"].duplicated().any():
        raise ValueError("Feature index contains duplicate row IDs")
    if len(feature_index) != manifest_report["final_fit_rows"] + manifest_report["validation_rows"]:
        raise ValueError("Feature index row count is incomplete")
    if not shard_reports or sum(item["rows"] for item in shard_reports) != len(feature_index):
        raise ValueError("Feature shard row totals are incomplete")

    feature_dir = Path(feature_dir)
    index_path = atomic_write_parquet(feature_index, feature_dir / "feature_index.parquet")
    now = datetime.now(timezone.utc).isoformat()
    report = {
        "schema_version": 1,
        "workflow_id": WORKFLOW_ID,
        "status": "READY",
        "generated_at_utc": now,
        "test_images_decoded": False,
        "hog_dimensions": HOG_DIM,
        "hsv_dimensions": HSV_DIM,
        "combined_dimensions": HOG_DIM + HSV_DIM,
        "storage_dtype": "float16",
        "feature_index": str(index_path),
        "feature_index_sha256": sha256_file(index_path),
        "source_training_index_sha256": source_marker["training_index_sha256"],
        "source_validation_index_sha256": source_marker["validation_index_sha256"],
        "selection": manifest_report,
        "shards": shard_reports,
    }
    results_dir = (
        Path(project_root) / "results/evaluation" / WORKFLOW_ID / "classical_features"
    )
    atomic_write_json(report, results_dir / "classical_feature_report.json")
    marker = {
        key: report[key]
        for key in (
            "schema_version",
            "workflow_id",
            "status",
            "generated_at_utc",
            "test_images_decoded",
            "feature_index_sha256",
            "source_training_index_sha256",
            "source_validation_index_sha256",
        )
    }
    marker.update(
        {
            "final_fit_rows": manifest_report["final_fit_rows"],
            "cv_rows": manifest_report["cv_rows"],
            "validation_rows": manifest_report["validation_rows"],
            "shard_count": len(shard_reports),
        }
    )
    atomic_write_json(marker, results_dir / "CLASSICAL_FEATURES_READY.json")
    return report
