"""Regression tests for Phase 1B terminal publication and provenance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from producevision360.phase1b_integrity import (
    atomic_write_json,
    build_computational_identity,
    finalize_and_publish_completion,
    sha256_file,
    validate_computational_identity,
    verify_terminal_package,
)


SOURCE_ROLES = (
    "embedding_producer",
    "exact_grouping",
    "independent_oracle",
    "audit_runner",
    "orchestration_notebook",
)


def _sources(root: Path) -> dict[str, Path]:
    output = {}
    for role in SOURCE_ROLES:
        path = root / f"{role}.txt"
        path.write_text(f"source:{role}\n", encoding="utf-8")
        output[role] = path
    return output


def _identity(root: Path):
    return build_computational_identity(
        source_paths=_sources(root),
        configuration_file_sha256="a" * 64,
        configuration_canonical_sha256="b" * 64,
        development_manifest_sha256="c" * 64,
        image_archive_sha256="d" * 64,
        ordered_rows_sha256="e" * 64,
        model_weight_sha256="f" * 64,
        environment={"python": "3.12.0", "packages": {"numpy": "2.0.0"}},
    )


def test_complete_identity_detects_source_and_configuration_changes(tmp_path: Path) -> None:
    sources = _sources(tmp_path)
    identity = build_computational_identity(
        source_paths=sources,
        configuration_file_sha256="a" * 64,
        configuration_canonical_sha256="b" * 64,
        development_manifest_sha256="c" * 64,
        image_archive_sha256="d" * 64,
        ordered_rows_sha256="e" * 64,
        model_weight_sha256="f" * 64,
        environment={"python": "3.12.0"},
    )
    validate_computational_identity(
        identity,
        expected_source_paths=sources,
        expected_configuration_file_sha256="a" * 64,
        expected_configuration_canonical_sha256="b" * 64,
    )
    sources["exact_grouping"].write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Computational source changed"):
        validate_computational_identity(identity, expected_source_paths=sources)
    with pytest.raises(ValueError, match="Configuration file identity changed"):
        validate_computational_identity(
            identity, expected_configuration_file_sha256="0" * 64
        )


def test_missing_source_identity_is_rejected(tmp_path: Path) -> None:
    identity = _identity(tmp_path)
    del identity["sources"]["independent_oracle"]
    with pytest.raises(ValueError, match="source roles"):
        validate_computational_identity(identity)


def _preterminal_package(root: Path) -> list[str]:
    root.mkdir()
    atomic_write_json(
        root / "PREREGISTRATION.json",
        {"status": "PREREGISTERED_NOT_EXECUTED", "run_id": "synthetic"},
    )
    (root / "payload.bin").write_bytes(b"numerical payload")
    return ["PREREGISTRATION.json", "payload.bin"]


def test_terminal_hashes_final_preregistration_bytes(tmp_path: Path) -> None:
    root = tmp_path / "run"
    required = _preterminal_package(root)
    completion = finalize_and_publish_completion(
        root,
        {"status": "BOUNDED_AUDIT_COMPLETE_NOT_SCIENTIFICALLY_APPROVED"},
        required_artifacts=required,
    )
    preregistration = json.loads(
        (root / "PREREGISTRATION.json").read_text(encoding="utf-8")
    )
    assert preregistration["status"] == "EXECUTED"
    assert completion["output_hashes"]["PREREGISTRATION.json"] == sha256_file(
        root / "PREREGISTRATION.json"
    )
    assert verify_terminal_package(root) == completion


def test_terminal_package_is_immutable_and_tampering_is_detected(tmp_path: Path) -> None:
    root = tmp_path / "run"
    required = _preterminal_package(root)
    finalize_and_publish_completion(root, {"status": "COMPLETE"}, required_artifacts=required)
    with pytest.raises(FileExistsError, match="immutable"):
        finalize_and_publish_completion(
            root, {"status": "COMPLETE"}, required_artifacts=required
        )
    (root / "payload.bin").write_bytes(b"changed after terminal publication")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_terminal_package(root)


def test_incomplete_or_unreferenced_preterminal_package_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "run"
    required = _preterminal_package(root)
    with pytest.raises(ValueError, match="required inventory"):
        finalize_and_publish_completion(
            root,
            {"status": "COMPLETE"},
            required_artifacts=required + ["missing.json"],
        )
