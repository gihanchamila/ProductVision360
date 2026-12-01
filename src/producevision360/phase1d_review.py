"""Phase 1D input verification, blinded-package generation, and agreement CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .grouping_audit_embeddings import (
    DevelopmentSample,
    canonical_json_sha256,
    ordered_rows_sha256,
    validate_embedding_artifact,
)
from .grouping_review import generate_review_package, select_review_cases
from .phase1b_grouping_audit import load_development_manifest, select_preregistered_sample
from .phase1b_integrity import atomic_write_json, sha256_file
from .review_agreement import analyze_reviewer_agreement


def _json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require_mandatory_boolean_checks(
    checks: dict[str, Any], required: set[str]
) -> bool:
    """Fail closed unless every named verification result is a literal Boolean true."""

    missing = required - set(checks)
    invalid = {key: checks.get(key) for key in required if type(checks.get(key)) is not bool}
    if missing or invalid:
        raise ValueError(
            "Mandatory verification results are incomplete or non-Boolean: "
            f"missing={sorted(missing)}, invalid={invalid}"
        )
    return all(checks[key] is True for key in required)


def _load_bounded(run_root: Path) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    npz_path = run_root / "bounded_float32_mobilenetv2_embeddings.npz"
    marker_path = run_root / "bounded_float32_mobilenetv2_embeddings.json"
    with np.load(npz_path, allow_pickle=False) as artifact:
        artifact_metadata = pd.DataFrame(
            {
                "row_id": artifact["row_id"].astype(str),
                "image_relative_path": artifact["image_relative_path"].astype(str),
                "encoded_label": artifact["encoded_label"].astype(np.int64),
                "dhash": artifact["dhash"].astype(str),
            }
        )
        embeddings = artifact["embedding"].astype(np.float32, copy=True)
    registered = pd.read_csv(run_root / "selected_development_rows.csv")
    identity_columns = ("row_id", "image_relative_path", "encoded_label")
    for column in identity_columns:
        expected = registered[column]
        observed = artifact_metadata[column]
        if column in {"row_id", "image_relative_path"}:
            expected = expected.astype(str)
            observed = observed.astype(str)
        else:
            expected = pd.to_numeric(expected, errors="raise").astype(np.int64)
            observed = observed.astype(np.int64)
        if not expected.reset_index(drop=True).equals(observed.reset_index(drop=True)):
            raise ValueError(
                f"Registered selected-row {column} values differ from the bounded artifact"
            )
    metadata = registered.copy()
    metadata["row_id"] = artifact_metadata["row_id"]
    metadata["image_relative_path"] = artifact_metadata["image_relative_path"]
    metadata["encoded_label"] = artifact_metadata["encoded_label"]
    metadata["dhash"] = artifact_metadata["dhash"]
    sample = DevelopmentSample(
        row_ids=tuple(artifact_metadata["row_id"]),
        image_paths=tuple(artifact_metadata["image_relative_path"]),
        encoded_labels=tuple(int(value) for value in artifact_metadata["encoded_label"]),
    )
    marker = validate_embedding_artifact(
        npz_path, marker_path, sample, allow_legacy_identity=True
    )
    return metadata, embeddings, marker


def verify_registered_inputs(
    project_root: str | Path,
    run_root: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Recompute registered input and sample identities without opening image members."""

    project, run, output = Path(project_root), Path(run_root), Path(output_path)
    if output.exists():
        raise FileExistsError("Verification output is immutable; choose a fresh path")
    preregistration = _json(run / "PREREGISTRATION.json")
    config_path = project / "configs/grouped_evaluation_v3_exact_phase1b_draft.json"
    config = _json(config_path)
    manifest = project / config["input"]["development_manifest_relative_path"]
    archive = project / config["input"]["images_archive_relative_path"]
    marker = _json(run / "bounded_float32_mobilenetv2_embeddings.json")
    completion = _json(run / "PHASE_01B_AUDIT_COMPLETE.json")
    artifact_path = run / "bounded_float32_mobilenetv2_embeddings.npz"
    marker_path = run / "bounded_float32_mobilenetv2_embeddings.json"
    selected_path = run / "selected_development_rows.csv"
    checks: dict[str, Any] = {
        "configuration_file_sha256": sha256_file(config_path),
        "configuration_canonical_sha256": canonical_json_sha256(config),
        "development_manifest_sha256": sha256_file(manifest),
        "image_archive_sha256": sha256_file(archive),
    }
    checks["configuration_matches_preregistration"] = (
        checks["configuration_canonical_sha256"]
        == preregistration["configuration_sha256"]
    )
    checks["development_manifest_matches_preregistration"] = (
        checks["development_manifest_sha256"]
        == preregistration["development_manifest_sha256"]
    )
    checks["image_archive_matches_embedding_marker"] = (
        checks["image_archive_sha256"] == marker["archive_sha256"]
    )
    checks["manifest_identity_matches_embedding_marker"] = (
        checks["development_manifest_sha256"] == marker["dataset_manifest_sha256"]
    )
    checks["embedding_artifact_matches_marker"] = (
        sha256_file(artifact_path) == marker["artifact_sha256"]
    )
    checks["embedding_artifact_matches_completion"] = (
        sha256_file(artifact_path)
        == completion["output_hashes"]["bounded_float32_mobilenetv2_embeddings.npz"]
    )
    checks["embedding_marker_matches_completion"] = (
        sha256_file(marker_path)
        == completion["output_hashes"]["bounded_float32_mobilenetv2_embeddings.json"]
    )
    development = load_development_manifest(manifest, config)
    selected = select_preregistered_sample(development, config)
    registered = pd.read_csv(selected_path, dtype={"row_id": str})
    columns = ["row_id", "image_relative_path", "encoded_label"]
    checks["sample_rows_exactly_match"] = selected[columns].reset_index(drop=True).equals(
        registered[columns].reset_index(drop=True)
    )
    checks["selected_rows_file_sha256"] = sha256_file(selected_path)
    checks["selected_rows_file_matches_preregistration"] = (
        checks["selected_rows_file_sha256"] == preregistration["selected_rows_sha256"]
    )
    checks["selected_rows_file_matches_completion"] = (
        checks["selected_rows_file_sha256"]
        == completion["output_hashes"]["selected_development_rows.csv"]
    )
    with np.load(artifact_path, allow_pickle=False) as artifact:
        checks["stored_row_ids_exactly_match"] = np.array_equal(
            artifact["row_id"].astype(str), selected["row_id"].astype(str).to_numpy()
        )
        checks["stored_paths_exactly_match"] = np.array_equal(
            artifact["image_relative_path"].astype(str),
            selected["image_relative_path"].astype(str).to_numpy(),
        )
        checks["stored_labels_exactly_match"] = np.array_equal(
            artifact["encoded_label"].astype(np.int64),
            selected["encoded_label"].astype(np.int64).to_numpy(),
        )
    checks["ordered_rows_identity_matches_marker"] = (
        ordered_rows_sha256(
            tuple(selected["row_id"].astype(str)),
            tuple(selected["image_relative_path"].astype(str)),
            tuple(int(value) for value in selected["encoded_label"]),
        )
        == marker["ordered_rows_sha256"]
    )
    required_boolean_checks = {
        "configuration_matches_preregistration",
        "development_manifest_matches_preregistration",
        "image_archive_matches_embedding_marker",
        "sample_rows_exactly_match",
        "selected_rows_file_matches_preregistration",
        "selected_rows_file_matches_completion",
        "manifest_identity_matches_embedding_marker",
        "embedding_artifact_matches_marker",
        "embedding_artifact_matches_completion",
        "embedding_marker_matches_completion",
        "stored_row_ids_exactly_match",
        "stored_paths_exactly_match",
        "stored_labels_exactly_match",
        "ordered_rows_identity_matches_marker",
    }
    passed = require_mandatory_boolean_checks(checks, required_boolean_checks)
    record = {
        "schema_version": 1,
        "status": "VERIFIED" if passed else "FAILED",
        "checks": checks,
        "selection_summary": selected.attrs["selection_summary"],
        "official_test_images_accessed": False,
        "note": "Archive bytes were hashed; no archive image member was opened.",
    }
    if not passed:
        raise ValueError(f"Registered input verification failed: {checks}")
    atomic_write_json(output, record)
    return record


def prepare_review_package(
    run_root: str | Path,
    archive_path: str | Path,
    output_root: str | Path,
) -> dict[str, Any]:
    run = Path(run_root)
    metadata, embeddings, marker = _load_bounded(run)
    cross_label = _json(run / "CROSS_LABEL_DIAGNOSTICS.json")
    cases, summary = select_review_cases(
        metadata,
        embeddings,
        _json(run / "COMPONENT_ENDPOINT_DIAGNOSTICS.json"),
        cross_label["high_cosine_cases"],
    )
    source_hashes = {
        "embedding_npz": marker["artifact_sha256"],
        "embedding_marker": sha256_file(run / "bounded_float32_mobilenetv2_embeddings.json"),
        "component_endpoint_diagnostics": sha256_file(
            run / "COMPONENT_ENDPOINT_DIAGNOSTICS.json"
        ),
        "cross_label_diagnostics": sha256_file(run / "CROSS_LABEL_DIAGNOSTICS.json"),
        "selected_development_rows": sha256_file(run / "selected_development_rows.csv"),
    }
    return generate_review_package(
        cases,
        summary,
        archive_path=archive_path,
        output_root=output_root,
        source_artifact_hashes=source_hashes,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify-inputs")
    verify.add_argument("--project-root", required=True)
    verify.add_argument("--run-root", required=True)
    verify.add_argument("--output", required=True)
    prepare = commands.add_parser("prepare-review")
    prepare.add_argument("--run-root", required=True)
    prepare.add_argument("--archive", required=True)
    prepare.add_argument("--output-root", required=True)
    analyze = commands.add_parser("analyze")
    analyze.add_argument("--reviewer-1", required=True)
    analyze.add_argument("--reviewer-2", required=True)
    analyze.add_argument("--coordinator-key", required=True)
    analyze.add_argument("--output-root", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "verify-inputs":
        result = verify_registered_inputs(args.project_root, args.run_root, args.output)
    elif args.command == "prepare-review":
        result = prepare_review_package(args.run_root, args.archive, args.output_root)
    else:
        result = analyze_reviewer_agreement(
            args.reviewer_1,
            args.reviewer_2,
            args.coordinator_key,
            args.output_root,
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
