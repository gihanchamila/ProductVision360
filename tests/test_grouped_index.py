"""Tests for canonical grouped-v3 Training and Validation indexes."""

import pandas as pd
import pytest

from producevision360.grouped_index import (
    build_grouped_indexes,
    validate_grouped_indexes,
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
            "sequence_id": f"validation-sequence-{label}",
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


def _augmentations() -> pd.DataFrame:
    return pd.DataFrame([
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


def test_build_indexes_inherits_parent_lineage_and_excludes_unsafe_rows() -> None:
    training, validation, summary = build_grouped_indexes(
        _manifest(), _augmentations(), n_folds=2
    )
    augmented = training[training["is_augmented"]].iloc[0]
    parent = training[
        training["image_relative_path"] == augmented["augmentation_parent"]
    ].iloc[0]
    assert augmented["group_id"] == parent["group_id"]
    assert augmented["fold_id"] == parent["fold_id"]
    assert summary["eligible_training_augmentations"] == 1
    assert summary["rejected_nontraining_augmentations"] == 1
    assert len(validation) == 2
    assert not validation["is_augmented"].any()


def test_materialized_indexes_pass_isolation_contract() -> None:
    training, validation, _ = build_grouped_indexes(
        _manifest(), _augmentations(), n_folds=2
    )
    report = validate_grouped_indexes(
        training, validation, n_folds=2, expected_classes=2
    )
    assert report["test_rows_in_indexes"] == 0
    assert report["training_validation_group_overlap"] == 0
    assert report["augmentation_fold_mismatch"] == 0


def test_parquet_round_trip_preserves_index_contract(tmp_path) -> None:
    pytest.importorskip("pyarrow")
    training, validation, _ = build_grouped_indexes(
        _manifest(), _augmentations(), n_folds=2
    )
    training_path = tmp_path / "training.parquet"
    validation_path = tmp_path / "validation.parquet"
    training.to_parquet(training_path, index=False, compression="zstd")
    validation.to_parquet(validation_path, index=False, compression="zstd")

    reloaded_training = pd.read_parquet(training_path)
    reloaded_validation = pd.read_parquet(validation_path)
    report = validate_grouped_indexes(
        reloaded_training,
        reloaded_validation,
        n_folds=2,
        expected_classes=2,
    )
    assert report["schema_valid"]
