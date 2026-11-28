"""Tests for grouped-v3 training-readiness contracts."""

from pathlib import Path

import pandas as pd

from producevision360.training_readiness import (
    atomic_write_json,
    validate_augmentation_lineage,
    validate_fold_manifest,
    validate_manifest,
)


def _manifest() -> pd.DataFrame:
    rows = []
    for label in range(2):
        for fold in range(2):
            rows.append({
                "image_relative_path": f"Training/class-{label}/train-{fold}.jpg",
                "class_name": f"class-{label}",
                "encoded_label": label,
                "source_split": "SourceTraining",
                "final_split": "Training",
                "group_id": f"train-{label}-{fold}",
                "group_method": "reviewed_proxy_similarity_cluster",
                "sequence_id": f"sequence-{label}",
                "frame_number": fold,
                "fold_id": fold,
                "dhash": "0000000000000000",
                "augmentation_parent": None,
            })
        rows.append({
            "image_relative_path": f"Validation/class-{label}/validation.jpg",
            "class_name": f"class-{label}",
            "encoded_label": label,
            "source_split": "SourceTraining",
            "final_split": "Validation",
            "group_id": f"validation-{label}",
            "group_method": "reviewed_proxy_similarity_cluster",
            "sequence_id": f"sequence-{label}",
            "frame_number": 10,
            "fold_id": -1,
            "dhash": "1111111111111111",
            "augmentation_parent": None,
        })
        rows.append({
            "image_relative_path": f"Test/class-{label}/test.jpg",
            "class_name": f"class-{label}",
            "encoded_label": label,
            "source_split": "LockedOfficialTest",
            "final_split": "Test",
            "group_id": f"test-{label}",
            "group_method": "locked_official_split_not_audited",
            "sequence_id": f"test-sequence-{label}",
            "frame_number": 20,
            "fold_id": -1,
            "dhash": None,
            "augmentation_parent": None,
        })
    return pd.DataFrame(rows)


def test_grouped_manifest_and_fold_contracts() -> None:
    manifest = _manifest()
    summary = validate_manifest(manifest, expected_classes=2, n_folds=2)
    assert summary["train_validation_group_overlap"] == 0
    assert summary["cross_fold_group_overlap"] == 0
    columns = ["image_relative_path", "encoded_label", "group_id", "fold_id"]
    folds = manifest.loc[manifest["final_split"] == "Training", columns]
    assert validate_fold_manifest(manifest, folds)["exact_training_match"]


def test_augmentation_lineage_rejects_validation_parent() -> None:
    manifest = _manifest()
    augmentation = pd.DataFrame([
        {
            "source_relative_path": "Training/class-0/train-0.jpg",
            "augmented_relative_path": "Training/class-0/train-0__aug_0.jpg",
            "class_name": "class-0",
        },
        {
            "source_relative_path": "Validation/class-0/validation.jpg",
            "augmented_relative_path": "Validation/class-0/validation__aug_0.jpg",
            "class_name": "class-0",
        },
    ])
    summary, joined = validate_augmentation_lineage(augmentation, manifest)
    assert len(joined) == 2
    assert summary["eligible_training_augmentations"] == 1
    assert summary["rejected_nontraining_augmentations"] == 1


def test_atomic_json_write(tmp_path: Path) -> None:
    destination = tmp_path / "nested" / "report.json"
    atomic_write_json({"status": "READY"}, destination)
    assert destination.read_text(encoding="utf-8").strip().endswith("}")
