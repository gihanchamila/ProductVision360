"""Security and identity tests for bounded Phase 1B embedding artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from producevision360.grouping_audit_embeddings import (
    DevelopmentSample,
    sha256_file,
    supported_environment,
    validate_embedding_artifact,
)


def _write_valid_artifact(root: Path, sample: DevelopmentSample):
    artifact = root / "bounded.npz"
    marker_path = root / "bounded.json"
    matrix = np.ones((len(sample.row_ids), 1280), dtype=np.float32)
    np.savez_compressed(
        artifact,
        row_id=np.asarray(sample.row_ids, dtype=str),
        image_relative_path=np.asarray(sample.image_paths, dtype=str),
        encoded_label=np.asarray(sample.encoded_labels, dtype=np.int32),
        dhash=np.asarray(["0000000000000000"] * len(sample.row_ids), dtype="U16"),
        embedding=matrix,
    )
    marker = {
        "status": "BOUNDED_AUDIT_EMBEDDINGS_READY",
        "production_ready": False,
        "official_test_images_accessed": False,
        "artifact_sha256": sha256_file(artifact),
        "dataset_id": "synthetic",
        "dataset_manifest_sha256": "a" * 64,
        "archive_sha256": "b" * 64,
        "ordered_rows_sha256": "c" * 64,
        "producer_source_sha256": "d" * 64,
        "configuration_sha256": "e" * 64,
    }
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    return artifact, marker_path, marker


def test_artifact_identity_is_read_not_substituted(tmp_path: Path) -> None:
    sample = DevelopmentSample(("a", "b"), ("Training/C/a.jpg", "Validation/C/b.jpg"), (0, 0))
    artifact, marker_path, marker = _write_valid_artifact(tmp_path, sample)
    assert validate_embedding_artifact(
        artifact, marker_path, sample, marker, allow_legacy_identity=True
    ) == marker
    wrong = DevelopmentSample(("a", "wrong"), sample.image_paths, sample.encoded_labels)
    with pytest.raises(ValueError, match="row identities"):
        validate_embedding_artifact(
            artifact, marker_path, wrong, marker, allow_legacy_identity=True
        )


def test_stale_corrupted_and_unsafe_artifacts_are_rejected(tmp_path: Path) -> None:
    sample = DevelopmentSample(("a",), ("Training/C/a.jpg",), (0,))
    artifact, marker_path, marker = _write_valid_artifact(tmp_path, sample)
    stale = dict(marker)
    stale["configuration_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="configuration_sha256"):
        validate_embedding_artifact(
            artifact, marker_path, sample, stale, allow_legacy_identity=True
        )
    artifact.write_bytes(artifact.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="digest"):
        validate_embedding_artifact(
            artifact, marker_path, sample, marker, allow_legacy_identity=True
        )


def test_object_arrays_and_test_paths_are_forbidden(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Non-development"):
        DevelopmentSample(("a",), ("Test/C/a.jpg",), (0,))
    sample = DevelopmentSample(("a",), ("Training/C/a.jpg",), (0,))
    artifact = tmp_path / "unsafe.npz"
    np.savez_compressed(
        artifact,
        row_id=np.asarray(["a"], dtype=object),
        image_relative_path=np.asarray(sample.image_paths, dtype=str),
        encoded_label=np.asarray([0], dtype=np.int32),
        dhash=np.asarray(["0"], dtype="U16"),
        embedding=np.ones((1, 1280), dtype=np.float32),
    )
    marker = {
        "status": "BOUNDED_AUDIT_EMBEDDINGS_READY",
        "production_ready": False,
        "official_test_images_accessed": False,
        "artifact_sha256": sha256_file(artifact),
    }
    marker_path = tmp_path / "unsafe.json"
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        validate_embedding_artifact(
            artifact, marker_path, sample, allow_legacy_identity=True
        )


def test_legacy_identity_is_rejected_without_explicit_reconciliation(tmp_path: Path) -> None:
    sample = DevelopmentSample(("a",), ("Training/C/a.jpg",), (0,))
    artifact, marker_path, _ = _write_valid_artifact(tmp_path, sample)
    with pytest.raises(ValueError, match="Legacy embedding identity"):
        validate_embedding_artifact(artifact, marker_path, sample)


def test_reported_unmodified_colab_free_runtime_is_supported() -> None:
    facts = {
        "python": "3.13.18",
        "packages": {
            "tensorflow": "2.21.0",
            "opencv-python": "5.0.0.93",
        },
    }
    assert supported_environment(facts) == (True, [])


@pytest.mark.parametrize(
    ("python", "tensorflow", "opencv"),
    [
        ("3.9.20", "2.21.0", "5.0.0.93"),
        ("3.13.18", "2.22.0", "5.0.0.93"),
        ("3.13.18", "2.21.0", "6.0.0"),
    ],
)
def test_bounded_audit_runtime_still_rejects_outside_versions(
    python: str,
    tensorflow: str,
    opencv: str,
) -> None:
    supported, failures = supported_environment(
        {
            "python": python,
            "packages": {
                "tensorflow": tensorflow,
                "opencv-python": opencv,
            },
        }
    )
    assert not supported
    assert failures
