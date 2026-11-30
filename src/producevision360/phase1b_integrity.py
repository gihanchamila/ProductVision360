"""Versioned provenance and terminal publication for bounded grouping audits.

The helpers in this module are deliberately small and independent of TensorFlow.  They
bind future Phase 1B-style runs to their computational sources and ensure the terminal
completion marker hashes final persisted bytes, including the finalized preregistration.
Historical artifacts are never rewritten by these helpers.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence


IDENTITY_SCHEMA_VERSION = 2
COMPLETION_SCHEMA_VERSION = 2
REQUIRED_SOURCE_ROLES = {
    "embedding_producer",
    "exact_grouping",
    "independent_oracle",
    "audit_runner",
    "orchestration_notebook",
}


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_write_json(path: str | Path, value: object) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def _require_digest(name: str, value: object) -> str:
    text = str(value)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{name} is not a lowercase SHA-256 digest")
    return text


def build_computational_identity(
    *,
    source_paths: Mapping[str, str | Path],
    configuration_file_sha256: str,
    configuration_canonical_sha256: str,
    development_manifest_sha256: str,
    image_archive_sha256: str,
    ordered_rows_sha256: str,
    model_weight_sha256: str,
    environment: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the complete future-run identity from already verified inputs."""

    roles = set(source_paths)
    if roles != REQUIRED_SOURCE_ROLES:
        missing = sorted(REQUIRED_SOURCE_ROLES - roles)
        unexpected = sorted(roles - REQUIRED_SOURCE_ROLES)
        raise ValueError(
            f"Source identity roles differ; missing={missing}, unexpected={unexpected}"
        )
    sources = {
        role: {
            "path": Path(path).as_posix(),
            "sha256": sha256_file(path),
        }
        for role, path in sorted(source_paths.items())
    }
    identity: dict[str, Any] = {
        "schema_version": IDENTITY_SCHEMA_VERSION,
        "sources": sources,
        "configuration": {
            "file_sha256": _require_digest(
                "configuration_file_sha256", configuration_file_sha256
            ),
            "canonical_sha256": _require_digest(
                "configuration_canonical_sha256", configuration_canonical_sha256
            ),
        },
        "inputs": {
            "development_manifest_sha256": _require_digest(
                "development_manifest_sha256", development_manifest_sha256
            ),
            "image_archive_sha256": _require_digest(
                "image_archive_sha256", image_archive_sha256
            ),
            "ordered_rows_sha256": _require_digest(
                "ordered_rows_sha256", ordered_rows_sha256
            ),
        },
        "model": {
            "weight_fingerprint_sha256": _require_digest(
                "model_weight_sha256", model_weight_sha256
            )
        },
        "environment": dict(environment),
        "environment_sha256": canonical_json_sha256(dict(environment)),
    }
    identity["identity_sha256"] = canonical_json_sha256(identity)
    return identity


def validate_computational_identity(
    identity: Mapping[str, Any],
    *,
    expected_source_paths: Mapping[str, str | Path] | None = None,
    expected_configuration_file_sha256: str | None = None,
    expected_configuration_canonical_sha256: str | None = None,
) -> None:
    """Reject incomplete or stale version-2 computational identities."""

    if identity.get("schema_version") != IDENTITY_SCHEMA_VERSION:
        raise ValueError("Computational identity schema is missing or unsupported")
    sources = identity.get("sources")
    if not isinstance(sources, Mapping) or set(sources) != REQUIRED_SOURCE_ROLES:
        raise ValueError("Computational identity has missing or unexpected source roles")
    for role, record in sources.items():
        if not isinstance(record, Mapping):
            raise ValueError(f"Invalid source identity record: {role}")
        _require_digest(f"sources.{role}.sha256", record.get("sha256"))
    configuration = identity.get("configuration")
    inputs = identity.get("inputs")
    model = identity.get("model")
    if not isinstance(configuration, Mapping):
        raise ValueError("Computational identity is missing configuration identity")
    if not isinstance(inputs, Mapping):
        raise ValueError("Computational identity is missing input identity")
    if not isinstance(model, Mapping):
        raise ValueError("Computational identity is missing model identity")
    _require_digest("configuration.file_sha256", configuration.get("file_sha256"))
    _require_digest("configuration.canonical_sha256", configuration.get("canonical_sha256"))
    for field in (
        "development_manifest_sha256",
        "image_archive_sha256",
        "ordered_rows_sha256",
    ):
        _require_digest(f"inputs.{field}", inputs.get(field))
    _require_digest(
        "model.weight_fingerprint_sha256", model.get("weight_fingerprint_sha256")
    )
    environment = identity.get("environment")
    if not isinstance(environment, Mapping) or not environment:
        raise ValueError("Computational identity is missing environment facts")
    if canonical_json_sha256(dict(environment)) != identity.get("environment_sha256"):
        raise ValueError("Computational environment identity is stale")
    payload = {key: value for key, value in identity.items() if key != "identity_sha256"}
    if canonical_json_sha256(payload) != identity.get("identity_sha256"):
        raise ValueError("Computational identity digest is stale")
    if expected_source_paths is not None:
        if set(expected_source_paths) != REQUIRED_SOURCE_ROLES:
            raise ValueError("Expected source roles are incomplete")
        for role, path in expected_source_paths.items():
            if sha256_file(path) != sources[role]["sha256"]:
                raise ValueError(f"Computational source changed: {role}")
    if (
        expected_configuration_file_sha256 is not None
        and configuration["file_sha256"] != expected_configuration_file_sha256
    ):
        raise ValueError("Configuration file identity changed")
    if (
        expected_configuration_canonical_sha256 is not None
        and configuration["canonical_sha256"] != expected_configuration_canonical_sha256
    ):
        raise ValueError("Canonical configuration identity changed")


def verify_terminal_package(output_root: str | Path) -> dict[str, Any]:
    """Verify every terminally referenced file and reject unreferenced package files."""

    root = Path(output_root)
    completion_path = root / "PHASE_01B_AUDIT_COMPLETE.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    if completion.get("schema_version") != COMPLETION_SCHEMA_VERSION:
        raise ValueError("Terminal completion schema is missing or unsupported")
    hashes = completion.get("output_hashes")
    required = completion.get("required_artifacts")
    if not isinstance(hashes, Mapping) or not isinstance(required, list):
        raise ValueError("Terminal completion lacks its artifact inventory")
    if sorted(hashes) != sorted(required) or len(required) != len(set(required)):
        raise ValueError("Terminal completion artifact inventory is inconsistent")
    actual_names = sorted(
        path.name
        for path in root.iterdir()
        if path.is_file() and path.name != completion_path.name
    )
    if actual_names != sorted(required):
        raise ValueError("Terminal package has missing or unreferenced files")
    for name in required:
        expected = _require_digest(f"output_hashes.{name}", hashes.get(name))
        if sha256_file(root / name) != expected:
            raise ValueError(f"Terminal artifact digest mismatch: {name}")
    return completion


def finalize_and_publish_completion(
    output_root: str | Path,
    completion_fields: Mapping[str, Any],
    *,
    required_artifacts: Sequence[str],
) -> dict[str, Any]:
    """Finalize preregistration first, then atomically publish terminal hashes.

    The terminal marker must not exist.  After publication callers may only verify and
    return; any later mutation is detected by :func:`verify_terminal_package`.
    """

    root = Path(output_root)
    completion_path = root / "PHASE_01B_AUDIT_COMPLETE.json"
    if completion_path.exists():
        raise FileExistsError("Terminal completion already exists; package is immutable")
    preregistration_path = root / "PREREGISTRATION.json"
    preregistration = json.loads(preregistration_path.read_text(encoding="utf-8"))
    if preregistration.get("status") != "PREREGISTERED_NOT_EXECUTED":
        raise ValueError("Preregistration is not in the executable pre-terminal state")
    preregistration["status"] = "EXECUTED"
    preregistration["completion_marker"] = str(completion_path)
    atomic_write_json(preregistration_path, preregistration)

    required = sorted(set(str(value) for value in required_artifacts))
    if "PREREGISTRATION.json" not in required:
        raise ValueError("Terminal inventory must include finalized PREREGISTRATION.json")
    actual_names = sorted(path.name for path in root.iterdir() if path.is_file())
    if actual_names != required:
        raise ValueError(
            f"Pre-terminal package differs from required inventory: {actual_names} != {required}"
        )
    completion = dict(completion_fields)
    completion["schema_version"] = COMPLETION_SCHEMA_VERSION
    completion["required_artifacts"] = required
    completion["output_hashes"] = {
        name: sha256_file(root / name) for name in required
    }
    atomic_write_json(completion_path, completion)
    return verify_terminal_package(root)
