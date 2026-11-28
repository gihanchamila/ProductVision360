"""Tests for grouped-v3 classical feature preparation contracts."""

from pathlib import Path

import pandas as pd
import pytest

from producevision360.grouped_features import (
    build_classical_manifests,
    select_grouped_originals,
    verify_training_index_gate,
)
from producevision360.training_readiness import atomic_write_json, sha256_file


def _indexes() -> tuple[pd.DataFrame, pd.DataFrame]:
    training_rows = []
    validation_rows = []
    for label in range(2):
        for fold in range(2):
            for index in range(4):
                path = f"Training/class-{label}/f{fold}-{index}.jpg"
                training_rows.append(
                    {
                        "row_id": f"train-{label}-{fold}-{index}",
                        "image_relative_path": path,
                        "row_type": "original",
                        "is_augmented": False,
                        "encoded_label": label,
                        "final_split": "Training",
                        "group_id": f"group-{label}-{fold}-{index // 2}",
                        "frame_number": index,
                        "fold_id": fold,
                    }
                )
        validation_rows.append(
            {
                "row_id": f"validation-{label}",
                "image_relative_path": f"Validation/class-{label}/image.jpg",
                "row_type": "original",
                "is_augmented": False,
                "encoded_label": label,
                "final_split": "Validation",
                "group_id": f"validation-group-{label}",
                "frame_number": 0,
                "fold_id": -1,
            }
        )
    return pd.DataFrame(training_rows), pd.DataFrame(validation_rows)


def test_selection_is_balanced_deterministic_and_group_diverse() -> None:
    training, _ = _indexes()
    first = select_grouped_originals(training, images_per_class=4, n_folds=2)
    second = select_grouped_originals(
        training.sample(frac=1, random_state=9), images_per_class=4, n_folds=2
    )
    assert first["row_id"].tolist() == second["row_id"].tolist()
    assert first.groupby(["encoded_label", "fold_id"]).size().eq(2).all()
    assert first.groupby(["encoded_label", "fold_id"])["group_id"].nunique().eq(2).all()


def test_classical_manifests_are_nested_and_test_locked() -> None:
    training, validation = _indexes()
    final_fit, selected_validation, report = build_classical_manifests(
        training,
        validation,
        final_images_per_class=4,
        cv_images_per_class=2,
        n_folds=2,
    )
    assert len(final_fit) == 8
    assert final_fit["in_cv_pool"].sum() == 4
    assert len(selected_validation) == 2
    assert report["test_rows"] == 0
    assert report["training_validation_group_overlap"] == 0


def test_classical_manifest_rejects_test_rows() -> None:
    training, validation = _indexes()
    validation.loc[0, "final_split"] = "Test"
    with pytest.raises(ValueError, match="Test"):
        build_classical_manifests(
            training,
            validation,
            final_images_per_class=4,
            cv_images_per_class=2,
            n_folds=2,
        )


def test_ready_gate_verifies_parquet_digests(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    training, validation = _indexes()
    training_path = tmp_path / "training.parquet"
    validation_path = tmp_path / "validation.parquet"
    training.to_parquet(training_path, index=False)
    validation.to_parquet(validation_path, index=False)
    marker_dir = (
        tmp_path
        / "results/evaluation/final_evaluation_v3_grouped/training_index"
    )
    atomic_write_json(
        {
            "status": "READY",
            "workflow_id": "final_evaluation_v3_grouped",
            "test_rows_written": 0,
            "training_rows": len(training),
            "validation_rows": len(validation),
            "training_index_sha256": sha256_file(training_path),
            "validation_index_sha256": sha256_file(validation_path),
        },
        marker_dir / "TRAINING_INDEX_READY.json",
    )
    result = verify_training_index_gate(tmp_path, training_path, validation_path)
    assert len(result["training"]) == len(training)
    assert len(result["validation"]) == len(validation)
