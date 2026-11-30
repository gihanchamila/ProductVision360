"""Bounded float32 MobileNetV2 audit-embedding producer for Phase 1B.

The producer opens only explicitly selected development image members.  It never calls
``ZipFile.namelist`` and rejects paths outside historical Training/Validation prefixes.
It is not a full-development embedding command and cannot publish production markers.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from .phase1b_integrity import (
    build_computational_identity,
    validate_computational_identity,
)


ALLOWED_DEVELOPMENT_PREFIXES = ("Training/", "Validation/")


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def ordered_rows_sha256(
    row_ids: Sequence[str], paths: Sequence[str], labels: Sequence[int]
) -> str:
    digest = hashlib.sha256()
    for row_id, path, label in zip(row_ids, paths, labels):
        digest.update(str(row_id).encode("utf-8"))
        digest.update(b"\x1f")
        digest.update(str(path).encode("utf-8"))
        digest.update(b"\x1f")
        digest.update(str(int(label)).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _normalise_member(path: object) -> str:
    value = str(path).replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    if value.startswith("/") or ".." in Path(value).parts:
        raise ValueError(f"Unsafe archive member path: {path!r}")
    if not value.startswith(ALLOWED_DEVELOPMENT_PREFIXES):
        raise ValueError(f"Non-development image path is forbidden: {path!r}")
    return value


def dhash64_hex(image: Image.Image) -> str:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_facts() -> dict[str, Any]:
    facts: dict[str, Any] = {
        "python": platform.python_version(),
        "python_supported": (3, 10) <= sys.version_info[:2] < (3, 14),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": {
            name: package_version(name)
            for name in (
                "numpy",
                "Pillow",
                "tensorflow",
                "keras",
                "scikit-learn",
                "opencv-python",
            )
        },
    }
    try:
        import psutil  # type: ignore[import-not-found]

        facts["ram_total_bytes"] = int(psutil.virtual_memory().total)
    except (ImportError, AttributeError):
        facts["ram_total_bytes"] = None
    try:
        import tensorflow as tf

        devices = [device.name for device in tf.config.list_physical_devices("GPU")]
    except Exception:
        devices = []
    facts["gpu_devices"] = devices
    facts["gpu_available"] = bool(devices)
    return facts


def supported_environment(facts: dict[str, Any]) -> tuple[bool, list[str]]:
    """Check the bounded audit's runtime envelope.

    This envelope deliberately follows the unmodified Colab runtime used for the
    Phase 1B audit.  It is isolated from the production/training environment contract:
    accepting a runtime here does not declare the wider project production-ready.
    """

    def major_minor(value: object) -> tuple[int, int] | None:
        match = re.match(r"^(\d+)\.(\d+)(?:\.|$)", str(value))
        if match is None:
            return None
        return int(match.group(1)), int(match.group(2))

    failures: list[str] = []
    python = major_minor(facts.get("python"))
    if python is None or not (3, 10) <= python < (3, 14):
        failures.append("Python must be >=3.10 and <3.14 for this bounded audit")
    packages = facts.get("packages", {})
    tensorflow = packages.get("tensorflow")
    if tensorflow is None:
        failures.append("TensorFlow is unavailable")
    elif (version := major_minor(tensorflow)) is None or not (2, 17) <= version < (2, 22):
        failures.append(
            f"TensorFlow {tensorflow} is outside >=2.17,<2.22 for this bounded audit"
        )
    opencv = packages.get("opencv-python")
    if opencv:
        opencv_version = major_minor(opencv)
        if opencv_version is None or not (4, 0) <= opencv_version < (6, 0):
            failures.append(
                f"OpenCV {opencv} is outside >=4,<6 for this bounded audit"
            )
    return not failures, failures


@dataclass(frozen=True)
class DevelopmentSample:
    row_ids: tuple[str, ...]
    image_paths: tuple[str, ...]
    encoded_labels: tuple[int, ...]

    def __post_init__(self) -> None:
        count = len(self.row_ids)
        if len(self.image_paths) != count or len(self.encoded_labels) != count:
            raise ValueError("Development sample columns have inconsistent lengths")
        if count < 1:
            raise ValueError("Development sample is empty")
        if len(set(self.row_ids)) != count or len(set(self.image_paths)) != count:
            raise ValueError("Development sample identities and paths must be unique")
        for path in self.image_paths:
            _normalise_member(path)


def _source_digest() -> str:
    return sha256_file(Path(__file__))


def _model_weight_fingerprint(model: Any) -> str:
    digest = hashlib.sha256()
    for variable in model.weights:
        array = np.asarray(variable.numpy())
        digest.update(str(variable.name).encode("utf-8"))
        digest.update(str(tuple(array.shape)).encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def build_float32_mobilenetv2() -> tuple[Any, Any, dict[str, Any]]:
    """Build the exact audit backbone under an explicit float32 policy."""

    import tensorflow as tf

    tf.keras.mixed_precision.set_global_policy("float32")
    model = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        pooling="avg",
        input_shape=(224, 224, 3),
    )
    model.trainable = False
    if model.output_shape[-1] != 1280:
        raise ValueError(f"Unexpected MobileNetV2 embedding dimension: {model.output_shape}")
    weight_dtypes = {
        getattr(variable.dtype, "name", str(variable.dtype)) for variable in model.weights
    }
    non_float32 = sorted(dtype for dtype in weight_dtypes if dtype != "float32")
    if non_float32:
        raise RuntimeError(f"Backbone contains non-float32 weights: {non_float32}")
    identity = {
        "architecture": "tf.keras.applications.MobileNetV2",
        "include_top": False,
        "weights_argument": "imagenet",
        "weights_sha256": _model_weight_fingerprint(model),
        "pooling": "avg",
        "input_shape": [224, 224, 3],
        "embedding_dimensions": 1280,
        "backbone_trainable": False,
        "inference_mode": True,
        "computation_policy": str(tf.keras.mixed_precision.global_policy()),
        "preprocessing": "tf.keras.applications.mobilenet_v2.preprocess_input",
        "preprocessing_input_range": "RGB float32 [0,255] mapped to [-1,1]",
        "embedding_storage_dtype": "float32",
        "normalization": "L2 using float64 norms, persisted float32",
    }
    return tf, model, identity


def _read_batch(
    archive: zipfile.ZipFile,
    paths: Sequence[str],
    image_size: tuple[int, int],
) -> tuple[np.ndarray, list[str]]:
    images: list[np.ndarray] = []
    hashes: list[str] = []
    for raw_path in paths:
        path = _normalise_member(raw_path)
        try:
            stream = archive.open(path)
        except KeyError as error:
            raise FileNotFoundError(f"Selected development image is absent: {path}") from error
        with stream, Image.open(stream) as image:
            rgb = image.convert("RGB")
            hashes.append(dhash64_hex(rgb))
            resized = rgb.resize(image_size, Image.Resampling.BILINEAR)
            images.append(np.asarray(resized, dtype=np.float32))
    return np.stack(images), hashes


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def generate_bounded_embedding_artifact(
    archive_path: str | Path,
    sample: DevelopmentSample,
    output_npz: str | Path,
    output_marker: str | Path,
    *,
    dataset_id: str,
    dataset_manifest_sha256: str,
    experiment_config: dict[str, Any],
    configuration_path: str | Path,
    orchestration_path: str | Path,
    batch_size: int = 64,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Generate one immutable, bounded, development-only float32 artifact."""

    archive_path = Path(archive_path).resolve()
    output_npz = Path(output_npz).resolve()
    output_marker = Path(output_marker).resolve()
    if output_npz.exists() or output_marker.exists():
        raise FileExistsError("Bounded embedding outputs are immutable; choose a new run directory")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    facts = environment_facts()
    supported, failures = supported_environment(facts)
    if not supported:
        raise RuntimeError("Unsupported numerical environment: " + "; ".join(failures))
    if progress:
        progress("Hashing the source archive")
    archive_digest = sha256_file(archive_path)
    tf, model, model_identity = build_float32_mobilenetv2()
    embeddings: list[np.ndarray] = []
    hashes: list[str] = []
    with zipfile.ZipFile(archive_path) as archive:
        for start in range(0, len(sample.row_ids), batch_size):
            stop = min(start + batch_size, len(sample.row_ids))
            if progress:
                progress(f"Embedding bounded development rows {start:,}:{stop:,}")
            images, batch_hashes = _read_batch(
                archive, sample.image_paths[start:stop], (224, 224)
            )
            processed = tf.keras.applications.mobilenet_v2.preprocess_input(images)
            output = np.asarray(model(processed, training=False).numpy(), dtype=np.float32)
            if output.shape != (stop - start, 1280) or not np.isfinite(output).all():
                raise ValueError("Backbone returned invalid bounded embeddings")
            norms = np.linalg.norm(output.astype(np.float64), axis=1)
            if np.any(norms <= 0.0) or not np.isfinite(norms).all():
                raise ValueError("Backbone returned zero-norm embeddings")
            normalized = (output.astype(np.float64) / norms[:, None]).astype(np.float32)
            embeddings.append(normalized)
            hashes.extend(batch_hashes)
    matrix = np.concatenate(embeddings)
    arrays = {
        "row_id": np.asarray(sample.row_ids, dtype=str),
        "image_relative_path": np.asarray(sample.image_paths, dtype=str),
        "encoded_label": np.asarray(sample.encoded_labels, dtype=np.int32),
        "dhash": np.asarray(hashes, dtype="U16"),
        "embedding": matrix.astype(np.float32, copy=False),
    }
    _atomic_npz(output_npz, arrays)
    ordered_digest = ordered_rows_sha256(
        sample.row_ids, sample.image_paths, sample.encoded_labels
    )
    package_directory = Path(__file__).resolve().parent
    source_paths = {
        "embedding_producer": Path(__file__).resolve(),
        "exact_grouping": package_directory / "exact_grouping.py",
        "independent_oracle": package_directory / "exact_grouping_oracle.py",
        "audit_runner": package_directory / "phase1b_grouping_audit.py",
        "orchestration_notebook": Path(orchestration_path).resolve(),
    }
    computational_identity = build_computational_identity(
        source_paths=source_paths,
        configuration_file_sha256=sha256_file(configuration_path),
        configuration_canonical_sha256=canonical_json_sha256(experiment_config),
        development_manifest_sha256=dataset_manifest_sha256,
        image_archive_sha256=archive_digest,
        ordered_rows_sha256=ordered_digest,
        model_weight_sha256=model_identity["weights_sha256"],
        environment=facts,
    )
    marker: dict[str, Any] = {
        "schema_version": 2,
        "status": "BOUNDED_AUDIT_EMBEDDINGS_READY",
        "production_ready": False,
        "official_test_images_accessed": False,
        "scope": "preregistered bounded SourceTraining development sample only",
        "dataset_id": dataset_id,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "archive_sha256": archive_digest,
        "rows": len(sample.row_ids),
        "ordered_rows_sha256": ordered_digest,
        "artifact_path": str(output_npz),
        "artifact_sha256": sha256_file(output_npz),
        "artifact_arrays": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in arrays.items()
        },
        "model": model_identity,
        "image_processing": {
            "rgb_conversion": "Pillow Image.convert('RGB')",
            "embedding_resize": "Pillow BILINEAR 224x224",
            "dhash": "64-bit grayscale difference hash; Pillow LANCZOS 9x8",
            "pillow_version": package_version("Pillow"),
        },
        "environment": facts,
        "producer_source_sha256": _source_digest(),
        "configuration_sha256": canonical_json_sha256(experiment_config),
        "computational_identity": computational_identity,
    }
    marker["artifact_identity"] = canonical_json_sha256(
        {key: value for key, value in marker.items() if key not in {"artifact_path"}}
    )
    _atomic_json(output_marker, marker)
    validate_embedding_artifact(output_npz, output_marker, sample, marker)
    return marker


def validate_embedding_artifact(
    artifact_path: str | Path,
    marker_path: str | Path,
    expected_sample: DevelopmentSample,
    expected_identity: dict[str, Any] | None = None,
    *,
    allow_legacy_identity: bool = False,
) -> dict[str, Any]:
    """Reject stale, unsafe, incomplete, or identity-substituted artifacts."""

    artifact_path, marker_path = Path(artifact_path), Path(marker_path)
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("status") != "BOUNDED_AUDIT_EMBEDDINGS_READY":
        raise ValueError("Embedding marker has an invalid status")
    if marker.get("production_ready") is not False:
        raise ValueError("Phase 1B artifact must not claim production readiness")
    if marker.get("official_test_images_accessed") is not False:
        raise ValueError("Embedding marker violates the official Test guard")
    if marker.get("schema_version") == 2:
        identity = marker.get("computational_identity")
        if not isinstance(identity, dict):
            raise ValueError("Embedding marker is missing computational identity")
        validate_computational_identity(identity)
    elif not allow_legacy_identity:
        raise ValueError("Legacy embedding identity requires explicit reconciliation mode")
    if sha256_file(artifact_path) != marker.get("artifact_sha256"):
        raise ValueError("Embedding artifact digest mismatch")
    if expected_identity is not None:
        fields = (
            "dataset_id",
            "dataset_manifest_sha256",
            "archive_sha256",
            "ordered_rows_sha256",
            "producer_source_sha256",
            "configuration_sha256",
        )
        for field in fields:
            if marker.get(field) != expected_identity.get(field):
                raise ValueError(f"Embedding producer identity mismatch: {field}")
    with np.load(artifact_path, allow_pickle=False) as saved:
        required = {"row_id", "image_relative_path", "encoded_label", "dhash", "embedding"}
        if set(saved.files) != required:
            raise ValueError(f"Embedding arrays differ from the exact schema: {saved.files}")
        if any(saved[name].dtype.kind == "O" for name in saved.files):
            raise ValueError("Object arrays are forbidden in grouping audit artifacts")
        row_ids = saved["row_id"].astype(str)
        paths = saved["image_relative_path"].astype(str)
        labels = saved["encoded_label"].astype(np.int64)
        hashes = saved["dhash"]
        embedding = saved["embedding"]
        if row_ids.tolist() != list(expected_sample.row_ids):
            raise ValueError("Stored row identities do not match the registered sample")
        if paths.tolist() != list(expected_sample.image_paths):
            raise ValueError("Stored image paths do not match the registered sample")
        if labels.tolist() != list(expected_sample.encoded_labels):
            raise ValueError("Stored labels do not match the registered sample")
        if hashes.dtype.kind != "U" or hashes.shape != (len(expected_sample.row_ids),):
            raise ValueError("Stored dHashes have an unsafe or invalid representation")
        if embedding.dtype != np.float32 or embedding.shape != (
            len(expected_sample.row_ids),
            1280,
        ):
            raise ValueError("Stored embeddings are not float32 MobileNetV2 vectors")
        if not np.isfinite(embedding).all():
            raise ValueError("Stored embeddings contain nonfinite values")
    return marker
