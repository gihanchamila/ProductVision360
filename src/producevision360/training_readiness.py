"""Grouped-v3 training-readiness validation.

This module validates metadata and ZIP central-directory membership only. It never
decodes an official Test image, generates features, or trains a model.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import zipfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from producevision360.grouped_protocol import normalise_zip_path


WORKFLOW_ID = "final_evaluation_v3_grouped"
DEFAULT_IMAGES_ARCHIVE = "ProduceVision360_group_pipeline_images.zip"
DEFAULT_SPLIT_MEMBER = (
    "_pipeline/ProduceVision360_group_pipeline/02_encoded_split_manifest.csv"
)
DEFAULT_AUGMENTATION_MEMBER = (
    "_pipeline/ProduceVision360_group_pipeline/04_augmentation_manifest.csv"
)
REQUIRED_MANIFEST_COLUMNS = {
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
    "dhash",
    "augmentation_parent",
}
REQUIRED_FOLD_COLUMNS = {"image_relative_path", "encoded_label", "group_id", "fold_id"}

StageCallback = Callable[[str], None]
HashCallback = Callable[[Path, int, int], None]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write_json(value: dict[str, Any], path: Path) -> Path:
    """Write JSON atomically so interrupted Colab sessions cannot leave partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return path


def sha256_file(
    path: Path,
    callback: HashCallback | None = None,
    chunk_size: int = 8 * 1024 * 1024,
) -> str:
    """Return a streaming SHA-256 digest with optional byte-level progress."""
    total = path.stat().st_size
    completed = 0
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
            completed += len(chunk)
            if callback:
                callback(path, completed, total)
    return digest.hexdigest()


def validate_manifest(
    manifest: pd.DataFrame,
    expected_classes: int,
    n_folds: int,
) -> dict[str, Any]:
    """Validate the authoritative grouped manifest without opening image bytes."""
    missing = REQUIRED_MANIFEST_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError(f"Grouped manifest is missing columns: {sorted(missing)}")
    if manifest.empty:
        raise ValueError("Grouped manifest is empty")
    if manifest["image_relative_path"].isna().any():
        raise ValueError("Grouped manifest contains null image paths")
    if manifest["image_relative_path"].duplicated().any():
        raise ValueError("Grouped manifest contains duplicate image paths")

    frame = manifest.copy()
    frame["image_relative_path"] = frame["image_relative_path"].map(normalise_zip_path)
    frame["encoded_label"] = pd.to_numeric(frame["encoded_label"], errors="raise").astype(int)
    frame["fold_id"] = pd.to_numeric(frame["fold_id"], errors="raise").astype(int)

    expected_splits = {"Training", "Validation", "Test"}
    actual_splits = set(frame["final_split"].dropna().astype(str))
    if actual_splits != expected_splits:
        raise ValueError(
            f"Final splits are {sorted(actual_splits)}, expected {sorted(expected_splits)}"
        )

    training = frame[frame["final_split"] == "Training"].copy()
    validation = frame[frame["final_split"] == "Validation"].copy()
    test = frame[frame["final_split"] == "Test"].copy()
    development = frame[frame["final_split"].isin(["Training", "Validation"])].copy()

    if not development["source_split"].eq("SourceTraining").all():
        raise ValueError("Training or Validation rows have an invalid source_split")
    if not test["source_split"].eq("LockedOfficialTest").all():
        raise ValueError("Test rows are not marked LockedOfficialTest")

    labels = set(range(expected_classes))
    for name, subset in (("Training", training), ("Validation", validation), ("Test", test)):
        actual_labels = set(subset["encoded_label"])
        if actual_labels != labels:
            raise ValueError(f"{name} does not contain exactly {expected_classes} encoded labels")

    allowed_folds = set(range(n_folds))
    actual_folds = set(training["fold_id"])
    if actual_folds != allowed_folds:
        raise ValueError(
            f"Training folds are {sorted(actual_folds)}, expected {sorted(allowed_folds)}"
        )
    if not frame.loc[frame["final_split"] != "Training", "fold_id"].eq(-1).all():
        raise ValueError("Validation or Test rows have non-locked fold IDs")

    split_overlap = int((development.groupby("group_id")["final_split"].nunique() > 1).sum())
    fold_overlap = int((training.groupby("group_id")["fold_id"].nunique() > 1).sum())
    if split_overlap:
        raise ValueError(f"{split_overlap} proxy groups cross Training and Validation")
    if fold_overlap:
        raise ValueError(f"{fold_overlap} proxy groups cross Training folds")

    fold_class_counts = training.groupby("fold_id")["encoded_label"].nunique().sort_index()
    if not fold_class_counts.eq(expected_classes).all():
        raise ValueError("At least one Training fold is missing classes")

    if development["dhash"].isna().any():
        raise ValueError("At least one development row is missing its dHash")
    if not test["dhash"].isna().all():
        raise ValueError("Locked-Test rows unexpectedly contain dHash values")
    if frame["augmentation_parent"].notna().any():
        raise ValueError("The original-image manifest unexpectedly contains augmentation parents")

    return {
        "rows": int(len(frame)),
        "classes": int(frame["encoded_label"].nunique()),
        "groups": int(development["group_id"].nunique()),
        "source_training_rows": int((frame["source_split"] == "SourceTraining").sum()),
        "training_rows": int(len(training)),
        "validation_rows": int(len(validation)),
        "locked_test_rows": int(len(test)),
        "fold_rows": {
            str(int(key)): int(value)
            for key, value in training.groupby("fold_id").size().items()
        },
        "fold_class_counts": {
            str(int(key)): int(value) for key, value in fold_class_counts.items()
        },
        "train_validation_group_overlap": split_overlap,
        "cross_fold_group_overlap": fold_overlap,
        "test_images_decoded": False,
    }


def validate_fold_manifest(manifest: pd.DataFrame, folds: pd.DataFrame) -> dict[str, Any]:
    """Require the compact fold file to exactly match grouped Training rows."""
    missing = REQUIRED_FOLD_COLUMNS - set(folds.columns)
    if missing:
        raise ValueError(f"Fold manifest is missing columns: {sorted(missing)}")
    columns = ["image_relative_path", "encoded_label", "group_id", "fold_id"]
    expected = manifest.loc[manifest["final_split"] == "Training", columns].copy()
    observed = folds.loc[:, columns].copy()
    for frame in (expected, observed):
        frame["image_relative_path"] = frame["image_relative_path"].map(normalise_zip_path)
        frame["encoded_label"] = pd.to_numeric(frame["encoded_label"], errors="raise").astype(int)
        frame["fold_id"] = pd.to_numeric(frame["fold_id"], errors="raise").astype(int)
    expected = expected.sort_values(columns).reset_index(drop=True)
    observed = observed.sort_values(columns).reset_index(drop=True)
    if not observed.equals(expected):
        raise ValueError("Fold manifest does not exactly match grouped Training rows")
    return {"rows": int(len(observed)), "exact_training_match": True}


def read_augmentation_manifest(images_zip: Path, member: str) -> pd.DataFrame:
    """Read augmentation metadata without decoding image members."""
    member = normalise_zip_path(member)
    with zipfile.ZipFile(images_zip) as archive:
        lookup = {normalise_zip_path(name): name for name in archive.namelist()}
        if member not in lookup:
            raise FileNotFoundError(f"Augmentation manifest is missing from archive: {member}")
        with archive.open(lookup[member]) as stream:
            frame = pd.read_csv(stream)
    aliases = {"source_path": "source_relative_path", "augmented_path": "augmented_relative_path"}
    frame = frame.rename(columns={old: new for old, new in aliases.items() if old in frame})
    required = {"source_relative_path", "augmented_relative_path"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Augmentation manifest is missing columns: {sorted(missing)}")
    for column in required:
        frame[column] = frame[column].map(normalise_zip_path)
    return frame


def validate_augmentation_lineage(
    augmentation: pd.DataFrame,
    manifest: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Join augmentations to grouped parents and identify rows unsafe for Training."""
    if augmentation["augmented_relative_path"].duplicated().any():
        raise ValueError("Augmentation manifest contains duplicate output paths")
    parents = manifest[
        [
            "image_relative_path",
            "class_name",
            "encoded_label",
            "source_split",
            "group_id",
            "group_method",
            "sequence_id",
            "frame_number",
            "final_split",
            "fold_id",
        ]
    ].rename(
        columns={
            "image_relative_path": "source_relative_path",
            "class_name": "parent_class_name",
        }
    )
    joined = augmentation.merge(
        parents,
        on="source_relative_path",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    missing = int(joined["_merge"].ne("both").sum())
    if missing:
        raise ValueError(f"{missing} augmentation rows have no grouped-manifest parent")
    joined = joined.drop(columns="_merge")
    if "class_name" in joined and joined["class_name"].notna().any():
        mismatch = joined["class_name"].astype(str).ne(joined["parent_class_name"].astype(str))
        if mismatch.any():
            raise ValueError(
                f"{int(mismatch.sum())} augmentation class labels disagree with parents"
            )
    eligible = joined[joined["final_split"] == "Training"].copy()
    rejected = joined[joined["final_split"] != "Training"].copy()
    if not eligible["fold_id"].isin(range(5)).all():
        raise ValueError("Eligible augmentation parents contain invalid fold IDs")
    summary = {
        "augmentation_rows": int(len(joined)),
        "unique_augmentation_parents": int(joined["source_relative_path"].nunique()),
        "eligible_training_augmentations": int(len(eligible)),
        "rejected_nontraining_augmentations": int(len(rejected)),
        "unique_rejected_parents": int(rejected["source_relative_path"].nunique()),
        "lineage_join_complete": True,
        "policy": (
            "Only augmentations whose parent final_split is Training are eligible; "
            "children inherit parent group_id and fold_id."
        ),
    }
    return summary, joined


def validate_archive_members(
    images_zip: Path,
    manifest: pd.DataFrame,
    augmentation: pd.DataFrame,
    required_members: tuple[str, ...],
) -> dict[str, Any]:
    """Validate archive membership from the ZIP directory without opening image bytes."""
    with zipfile.ZipFile(images_zip) as archive:
        names = {normalise_zip_path(name) for name in archive.namelist()}
        missing_metadata = [
            member for member in required_members if normalise_zip_path(member) not in names
        ]
        if missing_metadata:
            raise FileNotFoundError(f"Archive metadata members are missing: {missing_metadata}")
        missing_originals = set(manifest["image_relative_path"].map(normalise_zip_path)) - names
        missing_augmented = set(augmentation["augmented_relative_path"]) - names
    if missing_originals:
        raise FileNotFoundError(
            f"{len(missing_originals)} manifest images are absent from the archive"
        )
    if missing_augmented:
        raise FileNotFoundError(
            f"{len(missing_augmented)} augmented images are absent from the archive"
        )
    return {
        "zip_members": int(len(names)),
        "manifest_images_present": int(len(manifest)),
        "augmented_images_present": int(len(augmentation)),
        "image_bytes_decoded": False,
    }


def validate_decision(settings: dict[str, Any], decision_text: str) -> dict[str, Any]:
    """Require the reviewed configuration to match the approved decision record."""
    proxy = settings.get("proxy_groups", {})
    if settings.get("workflow_id") != WORKFLOW_ID:
        raise ValueError(f"Configuration workflow_id must be {WORKFLOW_ID}")
    if not proxy.get("reviewed"):
        raise ValueError("Proxy grouping has not been marked reviewed")
    cosine = float(proxy["cosine_similarity_min"])
    hamming = int(proxy["dhash_hamming_max"])
    normalized = " ".join(decision_text.split())
    if "Status Approved" not in normalized:
        raise ValueError("Grouped proxy decision is not Approved")
    if not re.search(r"Cosine Similarity\s*>=\s*0\.980", normalized, flags=re.I):
        raise ValueError("Decision record does not approve cosine similarity >= 0.980")
    if not re.search(r"dHash Hamming Distance\s*<=\s*2", normalized, flags=re.I):
        raise ValueError("Decision record does not approve dHash Hamming distance <= 2")
    if cosine != 0.98 or hamming != 2 or proxy.get("edge_rule") != "both":
        raise ValueError("Configuration does not match the approved Candidate A rule")
    return {
        "workflow_id": WORKFLOW_ID,
        "proxy_groups_reviewed": True,
        "cosine_similarity_min": cosine,
        "dhash_hamming_max": hamming,
        "edge_rule": proxy["edge_rule"],
        "decision_status": "Approved",
    }


def environment_summary(project_root: Path) -> dict[str, Any]:
    """Collect runtime facts without making hardware availability a data-contract gate."""
    packages = {}
    for name in ("numpy", "pandas", "Pillow", "scikit-learn", "tensorflow", "tqdm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu_devices: list[str] = []
    try:
        import tensorflow as tf

        gpu_devices = [device.name for device in tf.config.list_physical_devices("GPU")]
    except Exception:
        pass
    disk = shutil.disk_usage(project_root)
    return {
        "captured_at_utc": _utc_now(),
        "python": sys.version.split()[0],
        "python_supported": (3, 10) <= sys.version_info[:2] < (3, 13),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": packages,
        "gpu_devices": gpu_devices,
        "gpu_available": bool(gpu_devices),
        "project_disk_free_gib": round(disk.free / 1024**3, 2),
        "note": (
            "GPU availability is required for efficient CNN work but is not part of "
            "the immutable dataset readiness decision."
        ),
    }


def run_training_readiness(
    project_root: Path,
    images_zip: Path | None = None,
    stage_callback: StageCallback | None = None,
    hash_callback: HashCallback | None = None,
) -> dict[str, Any]:
    """Run every grouped-v3 readiness gate and atomically persist the result."""
    project_root = Path(project_root).resolve()
    output_dir = project_root / "results/evaluation" / WORKFLOW_ID / "training_readiness"
    output_dir.mkdir(parents=True, exist_ok=True)
    settings_path = project_root / "configs/grouped_evaluation_v3.json"
    decision_path = project_root / "decisions/0002-grouped-proxy-rule.md"
    validation_path = (
        project_root
        / "results/evaluation"
        / WORKFLOW_ID
        / "partition_audit/manifest_validation_report.json"
    )
    candidate_path = (
        project_root
        / "results/evaluation"
        / WORKFLOW_ID
        / "partition_audit/leakage_gate/candidate_A_0980_h2/candidate_leakage_summary.json"
    )

    checks: list[dict[str, Any]] = []

    def stage(label: str) -> None:
        if stage_callback:
            stage_callback(label)

    def passed(name: str, details: dict[str, Any]) -> None:
        checks.append({"name": name, "status": "PASS", "details": details})

    def failed(name: str, error: Exception) -> None:
        checks.append({"name": name, "status": "FAIL", "error": f"{type(error).__name__}: {error}"})

    settings: dict[str, Any] = {}
    manifest = augmentation = None
    validation_report: dict[str, Any] = {}

    stage("Configuration and approved decision")
    try:
        settings = read_json(settings_path)
        decision = validate_decision(settings, decision_path.read_text(encoding="utf-8"))
        passed("approved_grouping_decision", decision)
    except Exception as error:
        failed("approved_grouping_decision", error)

    stage("Manifest integrity")
    try:
        validation_report = read_json(validation_path)
        manifest_path = project_root / settings["paths"]["manifest"]
        manifest_digest = sha256_file(manifest_path, hash_callback)
        if manifest_digest != validation_report["manifest_sha256"]:
            raise ValueError("Grouped manifest SHA-256 does not match its validation report")
        manifest = pd.read_csv(manifest_path)
        summary = validate_manifest(
            manifest,
            int(validation_report["classes"]),
            int(settings["n_cv_folds"]),
        )
        expected_values = {
            "rows": validation_report["rows"],
            "classes": validation_report["classes"],
            "groups": validation_report["groups"],
            "training_rows": validation_report["training_rows"],
            "validation_rows": validation_report["validation_rows"],
            "locked_test_rows": validation_report["locked_test_rows"],
            "fold_rows": validation_report["fold_rows"],
            "train_validation_group_overlap": validation_report[
                "train_validation_group_overlap"
            ],
        }
        for key, expected in expected_values.items():
            if summary[key] != expected:
                raise ValueError(
                    f"Manifest {key}={summary[key]!r} does not match "
                    f"validation report value {expected!r}"
                )
        summary.update({"path": str(manifest_path), "sha256": manifest_digest})
        passed("grouped_manifest", summary)
        atomic_write_json(summary, output_dir / "manifest_integrity_summary.json")
    except Exception as error:
        failed("grouped_manifest", error)

    stage("Fold manifest integrity")
    try:
        if manifest is None:
            raise RuntimeError("Grouped manifest validation did not pass")
        fold_path = project_root / settings["paths"]["fold_manifest"]
        fold_frame = pd.read_csv(fold_path)
        summary = validate_fold_manifest(manifest, fold_frame)
        summary.update({"path": str(fold_path), "sha256": sha256_file(fold_path, hash_callback)})
        passed("fold_manifest", summary)
    except Exception as error:
        failed("fold_manifest", error)

    stage("Image archive checksum and metadata")
    try:
        archive_path = (
            Path(images_zip)
            if images_zip
            else project_root / "data/processed" / DEFAULT_IMAGES_ARCHIVE
        )
        archive_path = archive_path.resolve()
        if not archive_path.is_file():
            raise FileNotFoundError(f"Image archive not found: {archive_path}")
        audit_summary = read_json(
            project_root
            / "results/evaluation"
            / WORKFLOW_ID
            / "partition_audit/audit_summary.json"
        )
        archive_digest = sha256_file(archive_path, hash_callback)
        if archive_digest != audit_summary["images_zip_sha256"]:
            raise ValueError("Image archive SHA-256 does not match the partition audit")
        passed(
            "image_archive_checksum",
            {
                "path": str(archive_path),
                "sha256": archive_digest,
                "bytes": archive_path.stat().st_size,
            },
        )
    except Exception as error:
        archive_path = None
        failed("image_archive_checksum", error)

    stage("Augmentation lineage")
    try:
        if manifest is None or archive_path is None:
            raise RuntimeError("Manifest and image archive checks must pass first")
        augmentation = read_augmentation_manifest(archive_path, DEFAULT_AUGMENTATION_MEMBER)
        summary, _ = validate_augmentation_lineage(augmentation, manifest)
        candidate = read_json(candidate_path)
        expected_training = int(candidate["augmentation_rows_with_new_training_parent"])
        expected_rejected = int(candidate["augmentation_rows_with_new_validation_parent"])
        if summary["eligible_training_augmentations"] != expected_training:
            raise ValueError(
                "Eligible augmentation count differs from the accepted Candidate A audit"
            )
        if summary["rejected_nontraining_augmentations"] != expected_rejected:
            raise ValueError(
                "Rejected augmentation count differs from the accepted Candidate A audit"
            )
        passed("augmentation_lineage", summary)
        atomic_write_json(summary, output_dir / "augmentation_lineage_summary.json")
    except Exception as error:
        failed("augmentation_lineage", error)

    stage("Archive member coverage")
    try:
        if manifest is None or augmentation is None or archive_path is None:
            raise RuntimeError("Manifest, archive, and augmentation checks must pass first")
        summary = validate_archive_members(
            archive_path,
            manifest,
            augmentation,
            (DEFAULT_SPLIT_MEMBER, DEFAULT_AUGMENTATION_MEMBER),
        )
        passed("archive_member_coverage", summary)
    except Exception as error:
        failed("archive_member_coverage", error)

    stage("Runtime environment")
    try:
        environment = environment_summary(project_root)
        passed("runtime_environment", environment)
        atomic_write_json(environment, output_dir / "environment_summary.json")
    except Exception as error:
        failed("runtime_environment", error)

    failures = [check for check in checks if check["status"] == "FAIL"]
    report = {
        "schema_version": 1,
        "workflow_id": WORKFLOW_ID,
        "generated_at_utc": _utc_now(),
        "status": "READY" if not failures else "NOT_READY",
        "mandatory_checks_passed": len(checks) - len(failures),
        "mandatory_checks_total": len(checks),
        "test_images_decoded": False,
        "models_trained": False,
        "checks": checks,
        "historical_marker_note": (
            "Earlier audit completion files correctly describe their stage-time state. "
            "This report is the current-state authority for training readiness."
        ),
    }
    report_path = atomic_write_json(report, output_dir / "training_readiness_report.json")
    if report["status"] == "READY":
        marker = {
            "schema_version": 1,
            "workflow_id": WORKFLOW_ID,
            "status": "READY",
            "generated_at_utc": report["generated_at_utc"],
            "readiness_report": str(report_path.relative_to(project_root)).replace("\\", "/"),
            "manifest_sha256": next(
                check["details"]["sha256"]
                for check in checks
                if check["name"] == "grouped_manifest"
            ),
            "test_images_decoded": False,
        }
        atomic_write_json(marker, output_dir / "TRAINING_READY.json")
    return report
