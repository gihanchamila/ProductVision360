"""Shared utilities for the direct-RGB retrospective ablation.

Phase 1 verifies existing processed artifacts and benchmarks the shared
RGB -> StandardScaler -> randomized-PCA transformation. Phase 2 materializes
fold-local projections and runs classifier-only CV searches. There is
deliberately no Validation or Test loading/evaluation entry point.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import shutil
import threading
import time
import warnings
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - Colab/project installs include tqdm.
    class _PlainProgress:
        """Iterable-compatible fallback when optional progress rendering is unavailable."""

        def __init__(self, iterable=None, *, total=None, **_):
            self.iterable = iterable if iterable is not None else range(total or 0)

        def __iter__(self):
            return iter(self.iterable)

        def set_postfix(self, **_):
            return None

        def set_postfix_str(self, *_):
            return None

        def update(self, *_):
            return None

        def close(self):
            return None

    def tqdm(iterable=None, **kwargs):
        return _PlainProgress(iterable, **kwargs)

try:  # Unix/Colab only; local Windows tests still import the module.
    import resource
except ImportError:  # pragma: no cover - platform dependent
    resource = None


SEED = 42
RGB_SHAPE = (100, 100, 3)
RGB_WIDTH = 30_000
EXPECTED_SPLITS = {"Training": 110_913, "Validation": 27_729, "Test": 46_196}
EXPECTED_CLASSES = 262
EXPECTED_FINAL_ROWS = 51_667
EXPECTED_CV_ROWS = 26_200
EXPECTED_FOLDS = 5
EXPECTED_FOLD_ROWS = 5_240
FALLBACK_SHA256 = "17d422ab81d9364d4dbcf16767323ba4ed2ddda187fcc37cc60e7550ae5bc396"
PREFERRED_ROUTE = "staged_100_native"
FALLBACK_ROUTE = "v2_224_resize"
PCA_COMPONENTS = (128, 256, 512)
MODEL_KEYS = ("logistic_regression", "linear_svm", "random_forest")
SVM_CV_BACKEND = "threading"


@dataclass(frozen=True)
class ArchiveLayout:
    route: str
    manifest_member: str
    mapping_member: str
    image_shape: tuple[int, int, int]
    expected_sha256: str | None = None
    summary_member: str | None = None


PREFERRED_LAYOUT = ArchiveLayout(
    PREFERRED_ROUTE,
    "_pipeline/IT25101958_label_encoding/encoded_split_manifest.csv",
    "_pipeline/IT25101958_label_encoding/label_mapping.json",
    RGB_SHAPE,
    summary_member="_pipeline/IT25101958_label_encoding/stage_summary.json",
)
FALLBACK_LAYOUT = ArchiveLayout(
    FALLBACK_ROUTE,
    "_pipeline/ProduceVision360_group_pipeline/02_encoded_split_manifest.csv",
    "_pipeline/ProduceVision360_group_pipeline/02_label_mapping.json",
    (224, 224, 3),
    FALLBACK_SHA256,
)


def normalise_path(value: str) -> str:
    """Return a stable relative POSIX path and reject traversal."""
    path = PurePosixPath(str(value).replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe archive-relative path: {value!r}")
    return path.as_posix().lstrip("./")


def sha256_file(path: str | Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json_atomic(payload: dict, path: str | Path) -> Path:
    """Write a recovery artifact without exposing a partial JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, target)
    return target


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def artifact_manifest(paths: Iterable[str | Path], *, context: dict) -> dict:
    """Create a checksum record that binds completed artifacts to experiment identity."""
    records = []
    for value in paths:
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append(
            {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        )
    return {"context": context, "artifacts": records}


def verify_artifact_manifest(folder: str | Path, manifest: dict, *, context: dict) -> bool:
    """Refuse recovery reuse if context, size, or checksum has changed."""
    if manifest.get("context") != context:
        raise ValueError("artifact context does not match the requested transformation")
    folder = Path(folder)
    for record in manifest.get("artifacts", []):
        path = folder / record["name"]
        if not path.is_file() or path.stat().st_size != int(record["bytes"]):
            raise ValueError(f"artifact missing or wrong size: {path}")
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"artifact checksum mismatch: {path}")
    return True


def _mapping_dict(raw: dict) -> dict[str, int]:
    mapping = raw.get("class_to_index", raw)
    return {str(name): int(index) for name, index in mapping.items()}


def load_archive_metadata(
    archive_path: str | Path, layout: ArchiveLayout
) -> tuple[pd.DataFrame, dict[str, int]]:
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open(layout.manifest_member) as stream:
            manifest = pd.read_csv(stream)
        with archive.open(layout.mapping_member) as stream:
            mapping = _mapping_dict(json.load(stream))
    manifest = manifest.copy()
    manifest["image_relative_path"] = manifest["image_relative_path"].map(normalise_path)
    return manifest, mapping


def _image_member(manifest_path: str, archive_names: set[str]) -> str:
    path = normalise_path(manifest_path)
    if path in archive_names:
        return path
    suffixes = [name for name in archive_names if name.endswith("/" + path)]
    if len(suffixes) != 1:
        raise ValueError(f"image path has {len(suffixes)} archive matches: {path}")
    return suffixes[0]


def verify_processed_archive(
    archive_path: str | Path,
    layout: ArchiveLayout,
    *,
    expected_splits: dict[str, int] = EXPECTED_SPLITS,
    expected_classes: int = EXPECTED_CLASSES,
    audit_all_images: bool = True,
) -> dict:
    """Validate integrity, metadata, original-only membership, mode, and dimensions."""
    archive_path = Path(archive_path)
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    digest = sha256_file(archive_path)
    if layout.expected_sha256 and digest != layout.expected_sha256:
        raise ValueError(f"checksum mismatch for {archive_path.name}: {digest}")

    manifest, mapping = load_archive_metadata(archive_path, layout)
    required = {"image_relative_path", "pipeline_split", "encoded_label"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"manifest is missing columns: {sorted(missing)}")
    split_counts = manifest["pipeline_split"].value_counts().to_dict()
    if split_counts != expected_splits:
        raise ValueError(f"unexpected split counts: {split_counts}")
    if len(mapping) != expected_classes or set(mapping.values()) != set(range(expected_classes)):
        raise ValueError("class mapping is not contiguous or has the wrong class count")
    if manifest["image_relative_path"].duplicated().any():
        raise ValueError("duplicate image paths in manifest")
    augmented = manifest["image_relative_path"].str.contains("_aug_", case=False, regex=False)
    if augmented.any():
        raise ValueError("processed source manifest contains augmented images")

    audited = 0
    stage_summary = None
    with zipfile.ZipFile(archive_path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"archive CRC failure: {bad_member}")
        names = set(archive.namelist())
        if layout.summary_member:
            if layout.summary_member not in names:
                raise ValueError(f"missing provenance summary: {layout.summary_member}")
            with archive.open(layout.summary_member) as stream:
                stage_summary = json.load(stream)
            expected_summary = {
                "stage_key": "IT25101958_label_encoding",
                "previous_stage": "IT25100025_dataset_cleaning_audit",
                "number_of_classes": expected_classes,
                "training_images": expected_splits["Training"],
                "validation_images": expected_splits["Validation"],
                "test_images": expected_splits["Test"],
                "random_state": SEED,
            }
            mismatch = {
                key: {"expected": value, "observed": stage_summary.get(key)}
                for key, value in expected_summary.items()
                if stage_summary.get(key) != value
            }
            if mismatch:
                raise ValueError(f"preprocessing provenance summary mismatch: {mismatch}")
        rows = (
            manifest.itertuples(index=False)
            if audit_all_images
            else manifest.head(1).itertuples(index=False)
        )
        for row in rows:
            member = _image_member(row.image_relative_path, names)
            with archive.open(member) as stream, Image.open(stream) as image:
                image.load()
                observed = (image.height, image.width, len(image.getbands()))
                if image.mode != "RGB" or observed != layout.image_shape:
                    raise ValueError(
                        f"{row.image_relative_path}: expected RGB {layout.image_shape}, "
                        f"observed {image.mode} {observed}"
                    )
            audited += 1
    return {
        "archive": str(archive_path),
        "route": layout.route,
        "sha256": digest,
        "rows": int(len(manifest)),
        "classes": len(mapping),
        "split_counts": {str(k): int(v) for k, v in split_counts.items()},
        "images_audited": audited,
        "all_images_audited": audit_all_images,
        "image_shape": list(layout.image_shape),
        "preprocessing_stage_summary": stage_summary,
        "status": "verified",
    }


def compare_mappings(candidate: dict[str, int], reference: dict[str, int]) -> dict:
    """Require exactly the same class names and encoded labels."""
    candidate = {str(k): int(v) for k, v in candidate.items()}
    reference = {str(k): int(v) for k, v in reference.items()}
    missing = sorted(set(reference) - set(candidate))
    extra = sorted(set(candidate) - set(reference))
    wrong = sorted(
        name for name in set(candidate) & set(reference) if candidate[name] != reference[name]
    )
    report = {"matches": not (missing or extra or wrong), "missing": missing, "extra": extra,
              "label_mismatches": wrong}
    if not report["matches"]:
        raise ValueError(f"class mappings differ: {report}")
    return report


def compare_manifests(candidate: pd.DataFrame, reference: pd.DataFrame) -> dict:
    """Require identical path, label, split, and any shared class-name fields."""
    keys = ["image_relative_path", "pipeline_split", "encoded_label"]
    optional = [column for column in ("class_name", "source_class")
                if column in candidate.columns and column in reference.columns]
    columns = keys + optional
    for frame in (candidate, reference):
        missing = set(keys).difference(frame.columns)
        if missing:
            raise ValueError(f"manifest is missing columns: {sorted(missing)}")
    left = candidate[columns].copy()
    right = reference[columns].copy()
    for frame in (left, right):
        frame["image_relative_path"] = frame["image_relative_path"].map(normalise_path)
    left = left.sort_values("image_relative_path").reset_index(drop=True)
    right = right.sort_values("image_relative_path").reset_index(drop=True)
    if len(left) != len(right) or not left.equals(right):
        joined = left.merge(right, on="image_relative_path", how="outer", indicator=True,
                            suffixes=("_candidate", "_reference"))
        only_candidate = int((joined["_merge"] == "left_only").sum())
        only_reference = int((joined["_merge"] == "right_only").sum())
        shared = joined[joined["_merge"] == "both"]
        mismatch = np.zeros(len(shared), dtype=bool)
        for column in columns[1:]:
            mismatch |= shared[f"{column}_candidate"].to_numpy() != shared[
                f"{column}_reference"
            ].to_numpy()
        raise ValueError(
            "manifests differ: "
            f"candidate-only={only_candidate}, reference-only={only_reference}, "
            f"metadata-mismatches={int(mismatch.sum())}"
        )
    return {"matches": True, "rows": int(len(left)), "columns_compared": columns}


def verify_train_subset(
    subset: pd.DataFrame,
    authoritative_manifest: pd.DataFrame,
    *,
    expected_final_rows: int = EXPECTED_FINAL_ROWS,
    expected_cv_rows: int = EXPECTED_CV_ROWS,
    expected_folds: int = EXPECTED_FOLDS,
    expected_fold_rows: int = EXPECTED_FOLD_ROWS,
    expected_classes: int = EXPECTED_CLASSES,
) -> dict:
    """Verify the saved V2 final subset and sequence-blocked fold assignments."""
    required = {"image_relative_path", "encoded_label", "fold_id"}
    missing = required.difference(subset.columns)
    if missing:
        raise ValueError(f"subset manifest is missing columns: {sorted(missing)}")
    frame = subset.copy()
    frame["image_relative_path"] = frame["image_relative_path"].map(normalise_path)
    if len(frame) != expected_final_rows or frame["image_relative_path"].duplicated().any():
        raise ValueError("unexpected V2 final subset row count or duplicate paths")
    if frame["image_relative_path"].str.contains("_aug_", case=False, regex=False).any():
        raise ValueError("V2 classical subset contains augmented images")

    reference = authoritative_manifest.copy()
    reference["image_relative_path"] = reference["image_relative_path"].map(normalise_path)
    reference = reference[reference["pipeline_split"] == "Training"]
    merged = frame.merge(reference[["image_relative_path", "encoded_label"]],
                         on="image_relative_path", how="left", suffixes=("", "_reference"),
                         validate="one_to_one")
    absent = int(merged["encoded_label_reference"].isna().sum())
    wrong_label = int((merged["encoded_label"] != merged["encoded_label_reference"]).sum())
    if absent or wrong_label:
        raise ValueError(f"subset/reference disagreement: absent={absent}, labels={wrong_label}")

    cv = frame[frame["fold_id"] >= 0]
    fold_counts = cv["fold_id"].value_counts().sort_index().to_dict()
    expected_counts = {fold: expected_fold_rows for fold in range(expected_folds)}
    if len(cv) != expected_cv_rows or fold_counts != expected_counts:
        raise ValueError(f"unexpected CV/fold counts: total={len(cv)}, folds={fold_counts}")
    if cv["encoded_label"].nunique() != expected_classes:
        raise ValueError("CV pool has the wrong number of classes")
    expected_per_class_fold = expected_fold_rows // expected_classes
    per_class_fold = cv.groupby(["encoded_label", "fold_id"]).size()
    if not (per_class_fold == expected_per_class_fold).all():
        raise ValueError("CV folds are not class balanced as expected")
    return {
        "matches": True, "final_rows": int(len(frame)), "cv_rows": int(len(cv)),
        "fold_counts": {str(k): int(v) for k, v in fold_counts.items()},
        "classes": int(cv["encoded_label"].nunique()),
    }


def choose_dataset_route(preferred_report: dict | None, fallback_report: dict | None) -> str:
    """Choose only a fully verified source; fail closed when neither qualifies."""
    if preferred_report and preferred_report.get("status") == "verified" and preferred_report.get(
        "identity_matches_v2"
    ) is True:
        return PREFERRED_ROUTE
    if fallback_report and fallback_report.get("status") == "verified":
        return FALLBACK_ROUTE
    raise RuntimeError("no processed RGB source passed the mandatory verification gates")


def flatten_rgb(array: np.ndarray) -> np.ndarray:
    """Flatten one 100x100 RGB image in row-major interleaved HWC order."""
    values = np.asarray(array)
    if values.shape != RGB_SHAPE or values.dtype != np.uint8:
        raise ValueError(f"expected uint8 {RGB_SHAPE}, received {values.dtype} {values.shape}")
    return np.ascontiguousarray(values).reshape(RGB_WIDTH, order="C")


def read_rgb_row(
    archive: zipfile.ZipFile,
    archive_names: set[str],
    image_relative_path: str,
    route: str,
) -> np.ndarray:
    """Decode an existing processed image and apply the declared source route."""
    member = _image_member(image_relative_path, archive_names)
    with archive.open(member) as stream, Image.open(stream) as image:
        image.load()
        if image.mode != "RGB":
            raise ValueError(f"{image_relative_path} is {image.mode}, not RGB")
        if route == PREFERRED_ROUTE:
            if image.size != (100, 100):
                raise ValueError("preferred source is not native 100x100")
        elif route == FALLBACK_ROUTE:
            if image.size != (224, 224):
                raise ValueError("fallback source is not 224x224")
            image = image.resize((100, 100), Image.Resampling.LANCZOS)
        else:
            raise ValueError(f"unknown source route: {route}")
        return flatten_rgb(np.asarray(image, dtype=np.uint8))


def build_rgb_memmap(
    archive_path: str | Path,
    rows: pd.DataFrame,
    route: str,
    output_path: str | Path,
    *,
    show_progress: bool = False,
) -> np.memmap:
    """Create a disposable numeric cache, never a replacement image dataset."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.memmap(output, mode="w+", dtype=np.uint8, shape=(len(rows), RGB_WIDTH))
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        paths = tqdm(
            rows["image_relative_path"],
            total=len(rows),
            desc="Decode RGB images",
            unit="image",
            disable=not show_progress,
        )
        for offset, path in enumerate(paths):
            matrix[offset] = read_rgb_row(archive, names, str(path), route)
    matrix.flush()
    return matrix


def deterministic_benchmark_rows(
    subset: pd.DataFrame, *, fold: int = 0, count: int = 2_048
) -> pd.DataFrame:
    """Choose sequence-spread rows from one fold's training partition without labels."""
    eligible = subset[(subset["fold_id"] >= 0) & (subset["fold_id"] != fold)].reset_index(drop=True)
    if len(eligible) < count:
        raise ValueError(f"benchmark needs {count} rows; only {len(eligible)} are eligible")
    positions = np.linspace(0, len(eligible) - 1, count, dtype=int)
    if len(np.unique(positions)) != count:
        raise ValueError("could not select unique benchmark rows")
    return eligible.iloc[positions].reset_index(drop=True)


def environment_snapshot() -> dict:
    """Record enough runtime information to interpret a Colab feasibility result."""
    try:
        import sklearn
    except ImportError:  # pragma: no cover
        sklearn = None
    disk = shutil.disk_usage("/")
    memory_total = None
    memory_available = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        values = {}
        for line in meminfo.read_text().splitlines():
            key, raw = line.split(":", 1)
            values[key] = int(raw.strip().split()[0]) * 1024
        memory_total = values.get("MemTotal")
        memory_available = values.get("MemAvailable")
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pillow": Image.__version__,
        "scikit_learn": getattr(sklearn, "__version__", None),
        "cpu_count": os.cpu_count(),
        "memory_total_bytes": memory_total,
        "memory_available_bytes": memory_available,
        "root_disk_total_bytes": disk.total,
        "root_disk_free_bytes": disk.free,
        "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"),
        "gpu_required": False,
    }


def peak_rss_bytes() -> int | None:
    """Return process peak RSS where available (Linux reports KiB, macOS bytes)."""
    if resource is None:
        return None
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if platform.system() == "Darwin" else value * 1024


def current_rss_bytes() -> int | None:
    """Return current process RSS on Linux, falling back to recorded peak RSS."""
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return peak_rss_bytes()


def _long_fit_heartbeat(
    stop: threading.Event,
    *,
    description: str,
    class_count: int,
    interval_seconds: float = 10.0,
) -> None:
    """Refresh an honest indeterminate progress line while an atomic fit runs."""
    bar = tqdm(total=None, desc=description, unit="heartbeat", leave=False)
    previous_wall = time.perf_counter()
    previous_cpu = time.process_time()
    bar.set_postfix_str(f"starting {class_count} one-vs-rest class fits")
    try:
        while not stop.wait(interval_seconds):
            wall = time.perf_counter()
            cpu = time.process_time()
            elapsed = max(wall - previous_wall, 1e-9)
            cpu_percent = 100.0 * max(cpu - previous_cpu, 0.0) / elapsed
            rss = current_rss_bytes()
            memory = "unknown" if rss is None else f"{rss / (1024**3):.2f} GiB"
            bar.update(1)
            bar.set_postfix_str(
                f"still fitting {class_count} OVR classes; "
                f"CPU~{cpu_percent:.0f}%; RAM={memory}"
            )
            previous_wall, previous_cpu = wall, cpu
    finally:
        bar.close()


def fit_fold_transformers(
    X: np.ndarray,
    train_indices: Sequence[int],
    component_counts: Iterable[int],
    *,
    random_state: int = SEED,
) -> tuple[StandardScaler, dict[int, PCA]]:
    """Fit only on explicit fold-training rows; useful for leakage-boundary tests."""
    indices = np.asarray(train_indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("train_indices must be a non-empty one-dimensional sequence")
    X_train = np.asarray(X[indices], dtype=np.float32)
    scaler = StandardScaler().fit(X_train)
    scaled = scaler.transform(X_train).astype(np.float32, copy=False)
    models = {}
    for components in component_counts:
        models[int(components)] = PCA(
            n_components=int(components), svd_solver="randomized", random_state=random_state
        ).fit(scaled)
    return scaler, models


def randomized_pca_parity(
    X: np.ndarray, *, components: int, random_state: int = SEED
) -> dict:
    """Compare canonical copy=True and writable copy=False executions up to component sign."""
    canonical_input = np.asarray(X, dtype=np.float32)
    scaler = StandardScaler().fit(canonical_input)
    scaled = scaler.transform(canonical_input).astype(np.float32, copy=False)
    canonical = PCA(components, svd_solver="randomized", random_state=random_state, copy=True)
    expected = canonical.fit_transform(scaled)
    writable = scaled.copy()
    efficient = PCA(components, svd_solver="randomized", random_state=random_state, copy=False)
    observed = efficient.fit_transform(writable)
    signs = np.sign(np.sum(expected * observed, axis=0))
    signs[signs == 0] = 1
    observed *= signs
    return {
        "components": int(components),
        "max_abs_projection_difference": float(np.max(np.abs(expected - observed))),
        "mean_abs_projection_difference": float(np.mean(np.abs(expected - observed))),
        "explained_variance_ratio_max_abs_difference": float(
            np.max(np.abs(canonical.explained_variance_ratio_ -
                          efficient.explained_variance_ratio_))
        ),
    }


def run_pca_feasibility(
    uint8_matrix: np.ndarray,
    output_dir: str | Path,
    *,
    component_counts: Sequence[int] = (128, 256, 512),
    transform_chunk_rows: int = 128,
    random_state: int = SEED,
) -> dict:
    """Fit the shared scaler and independent randomized PCAs; never fit a classifier."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows, width = uint8_matrix.shape
    if width != RGB_WIDTH:
        raise ValueError(f"expected {RGB_WIDTH} RGB values, received {width}")
    scaled_path = output / "scaled_float32.dat"
    scaled = np.memmap(scaled_path, mode="w+", dtype=np.float32, shape=(rows, width))
    started = time.perf_counter()
    for start in range(0, rows, transform_chunk_rows):
        stop = min(start + transform_chunk_rows, rows)
        scaled[start:stop] = uint8_matrix[start:stop]
    conversion_seconds = time.perf_counter() - started

    started = time.perf_counter()
    scaler = StandardScaler(copy=False).fit(scaled)
    scaler_fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    for start in range(0, rows, transform_chunk_rows):
        stop = min(start + transform_chunk_rows, rows)
        scaler.transform(scaled[start:stop], copy=False)
    scaled.flush()
    scale_transform_seconds = time.perf_counter() - started
    joblib.dump(scaler, output / "scaler.joblib")

    pca_reports = {}
    working_path = output / "pca_work_float32.dat"
    for count in component_counts:
        count = int(count)
        if count > min(rows, width):
            raise ValueError(f"PCA-{count} exceeds min(matrix shape)={min(rows, width)}")
        working = np.memmap(working_path, mode="w+", dtype=np.float32, shape=(rows, width))
        for start in range(0, rows, transform_chunk_rows):
            stop = min(start + transform_chunk_rows, rows)
            working[start:stop] = scaled[start:stop]
        working.flush()
        pca = PCA(n_components=count, svd_solver="randomized", random_state=random_state,
                  copy=False)
        started = time.perf_counter()
        projection = pca.fit_transform(working)
        fit_transform_seconds = time.perf_counter() - started
        projection_path = output / f"projection_pca{count}.npy"
        np.save(projection_path, np.asarray(projection, dtype=np.float32))
        joblib.dump(pca, output / f"pca{count}.joblib")
        pca_reports[str(count)] = {
            "fit_transform_seconds": fit_transform_seconds,
            "projection_shape": list(projection.shape),
            "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
            "projection_bytes": projection_path.stat().st_size,
        }
        del pca, projection, working
    report = {
        "matrix_shape": [int(rows), int(width)],
        "matrix_dtype": str(uint8_matrix.dtype),
        "conversion_seconds": conversion_seconds,
        "scaler_fit_seconds": scaler_fit_seconds,
        "scale_transform_seconds": scale_transform_seconds,
        "scaled_memmap_bytes": scaled_path.stat().st_size,
        "working_memmap_bytes": working_path.stat().st_size,
        "peak_process_rss_bytes": peak_rss_bytes(),
        "pca": pca_reports,
        "classifier_fitted": False,
    }
    save_json_atomic(report, output / "feasibility_report.json")
    return report


def resource_estimates(rows: int, components: Sequence[int] = (128, 256, 512)) -> dict:
    """Return transparent storage estimates; these are not measured runtime claims."""
    uint8_bytes = rows * RGB_WIDTH
    float32_bytes = rows * RGB_WIDTH * 4
    basis = {str(k): int(k * RGB_WIDTH * 4) for k in components}
    projections = {str(k): int(rows * k * 4) for k in components}
    return {
        "rows": int(rows),
        "features": RGB_WIDTH,
        "uint8_cache_bytes": uint8_bytes,
        "scaled_float32_memmap_bytes": float32_bytes,
        "pca_work_float32_memmap_bytes": float32_bytes,
        "pca_basis_float32_bytes": basis,
        "projection_float32_bytes": projections,
        "dominant_randomized_pca_complexity": "approximately O(n_rows * 30000 * n_components)",
        "note": (
            "disk figures are exact array payloads; peak RAM and wall time require "
            "Colab measurement"
        ),
    }


def extrapolate_from_benchmark(report: dict, target_rows: int, *, folds: int = 1) -> dict:
    """Give a labeled first-order runtime projection; never present it as measurement."""
    benchmark_rows = int(report["matrix_shape"][0])
    ratio = target_rows / benchmark_rows
    pca_seconds = {
        key: float(value["fit_transform_seconds"]) * ratio * folds
        for key, value in report["pca"].items()
    }
    shared_seconds = (
        float(report["conversion_seconds"])
        + float(report["scaler_fit_seconds"])
        + float(report["scale_transform_seconds"])
    ) * ratio * folds
    return {
        "status": "rough_extrapolation_not_measurement",
        "benchmark_rows": benchmark_rows,
        "target_rows_per_fit": int(target_rows),
        "folds": int(folds),
        "assumption": "first-order linear scaling in rows at fixed feature/component width",
        "shared_scaler_and_conversion_seconds": shared_seconds,
        "pca_fit_transform_seconds_by_width": pca_seconds,
        "limitations": (
            "randomized-PCA memory pressure, I/O caching, BLAS behavior, throttling, and "
            "Colab interruption risk may make actual scaling nonlinear"
        ),
    }


def optimization_contract() -> dict:
    """Expose V2's exact future candidate budgets without selecting RGB winners."""
    from producevision360 import config as cfg

    models = {}
    for key in ("logistic_regression", "linear_svm", "random_forest"):
        spec = cfg.MODELS[key]
        if spec.search_method == "grid":
            candidates = [dict(item) for item in ParameterGrid(spec.search_space)]
        elif spec.search_method == "random":
            candidates = [
                dict(item)
                for item in ParameterSampler(
                    spec.search_space,
                    n_iter=spec.search_iterations,
                    random_state=cfg.RANDOM_STATE,
                )
            ]
        else:
            raise ValueError(f"unsupported V2 search method: {spec.search_method}")
        models[key] = {
            "search_method": spec.search_method,
            "candidate_count": len(candidates),
            "candidates": candidates,
            "selection_metric": cfg.CV_SCORING,
            "folds": cfg.N_FOLDS,
            "winner_source": "future direct-RGB cross-validation only",
            "reuse_historical_v2_winner": False,
        }
    return {
        "random_state": cfg.RANDOM_STATE,
        "fixed_before_training": {
            "samples_labels_partitions_folds": "exact V2 artifacts",
            "representation": "verified processed RGB route, 100x100x3, HWC C-order",
            "scaler": "StandardScaler fitted on fold-training rows",
            "pca": "independent randomized fits per fold/width, random_state=42",
            "classifier_families": list(models),
            "candidate_lists_and_budgets": "exactly inherited from V2",
        },
        "selected_automatically_later": {
            "per_classifier_winner": "highest mean five-fold macro-F1 under V2 rule",
            "overall_operational_model": "V2 Validation/latency/size rule after CV lock",
        },
        "models": models,
        "phase1_classifier_training_permitted": False,
    }


def archive_layout_record(layout: ArchiveLayout) -> dict:
    return asdict(layout)


# ---------------------------------------------------------------------------
# Phase 2: shared fold transformations
# ---------------------------------------------------------------------------


def ordered_frame_sha256(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    """Hash ordered identity fields without depending on CSV formatting."""
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"identity frame is missing columns: {sorted(missing)}")
    digest = hashlib.sha256()
    for row in frame.loc[:, list(columns)].itertuples(index=False, name=None):
        digest.update(json.dumps(row, separators=(",", ":"), default=str).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def cv_frame(subset: pd.DataFrame) -> pd.DataFrame:
    """Return the exact saved V2 CV rows in their persisted order."""
    required = {"image_relative_path", "encoded_label", "fold_id"}
    missing = required.difference(subset.columns)
    if missing:
        raise ValueError(f"subset is missing columns: {sorted(missing)}")
    frame = subset.loc[subset["fold_id"] >= 0].copy().reset_index(drop=True)
    frame["image_relative_path"] = frame["image_relative_path"].map(normalise_path)
    if len(frame) != EXPECTED_CV_ROWS:
        raise ValueError(f"expected {EXPECTED_CV_ROWS} CV rows, received {len(frame)}")
    return frame


def fold_indices(
    fold_ids: Sequence[int],
    fold: int,
    *,
    expected_train: int = 20_960,
    expected_valid: int = EXPECTED_FOLD_ROWS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint V2 fold indices and enforce the expected cardinalities."""
    values = np.asarray(fold_ids, dtype=np.int16)
    train = np.flatnonzero(values != fold)
    valid = np.flatnonzero(values == fold)
    if len(train) != expected_train or len(valid) != expected_valid:
        raise ValueError(
            f"fold {fold}: expected {expected_train}/{expected_valid} train/held-out rows, "
            f"received {len(train)}/{len(valid)}"
        )
    if np.intersect1d(train, valid).size:
        raise ValueError(f"fold {fold}: training and held-out indices overlap")
    return train, valid


def phase2_base_context(
    *, archive_sha256: str, subset_sha256: str, route: str, cv_rows: pd.DataFrame
) -> dict:
    """Identity shared by every Phase 2 transformation and search artifact."""
    return {
        "archive_sha256": str(archive_sha256),
        "subset_sha256": str(subset_sha256),
        "route": str(route),
        "cv_order_sha256": ordered_frame_sha256(
            cv_rows, ("image_relative_path", "encoded_label", "fold_id")
        ),
        "rgb_shape": list(RGB_SHAPE),
        "flatten_order": "HWC_C",
        "random_state": SEED,
    }


def review_phase1_artifacts(folder: str | Path) -> dict:
    """Verify required Phase 1 reports before Phase 2 is allowed to run."""
    import sklearn

    root = Path(folder)
    required = {
        "environment": "environment.json",
        "optimization": "optimization_contract.json",
        "dataset": "dataset_verification.json",
        "alignment": "v2_alignment.json",
        "fixture": "rgb_fixture.json",
        "parity": "pca_copy_parity.json",
        "benchmark": "benchmark_feasibility_report.json",
        "runtime": "runtime_extrapolations.json",
        "decision": "phase1_decision.json",
    }
    reports = {}
    missing = []
    for key, name in required.items():
        path = root / name
        if path.is_file():
            reports[key] = load_json(path)
        else:
            missing.append(name)
    if missing:
        raise FileNotFoundError(f"missing Phase 1 artifacts: {missing}")

    dataset = reports["dataset"]
    alignment = reports["alignment"]
    decision = reports["decision"]
    optimization = reports["optimization"]
    fixture = reports["fixture"]
    if dataset.get("selected_route") != PREFERRED_ROUTE:
        raise ValueError("Phase 2 requires the verified native-100 preferred route")
    preferred = dataset.get("preferred", {})
    if preferred.get("status") != "verified" or preferred.get("identity_matches_v2") is not True:
        raise ValueError("preferred native-100 dataset did not pass exact V2 reconciliation")
    if (
        alignment.get("final_rows") != EXPECTED_FINAL_ROWS
        or alignment.get("cv_rows") != EXPECTED_CV_ROWS
        or alignment.get("classes") != EXPECTED_CLASSES
    ):
        raise ValueError("Phase 1 V2 alignment counts are incomplete or inconsistent")
    if fixture.get("shape") != [RGB_WIDTH] or fixture.get("dtype") != "uint8":
        raise ValueError("Phase 1 RGB fixture does not represent 30,000 uint8 HWC values")
    model_counts = {
        key: value.get("candidate_count")
        for key, value in optimization.get("models", {}).items()
    }
    if model_counts != {"logistic_regression": 4, "linear_svm": 6, "random_forest": 4}:
        raise ValueError(f"unexpected Phase 1 optimization contract: {model_counts}")
    parity = reports["parity"]
    if (
        float(parity.get("max_abs_projection_difference", np.inf)) > 1e-4
        or float(parity.get("explained_variance_ratio_max_abs_difference", np.inf)) > 1e-6
    ):
        raise ValueError(f"Phase 1 PCA copy-policy parity failed: {parity}")
    if not decision.get("benchmark_completed"):
        raise ValueError("Phase 1 representative benchmark was not completed")
    recorded_sklearn = reports["environment"].get("scikit_learn")
    if recorded_sklearn != sklearn.__version__:
        raise ValueError(
            "Phase 1/Phase 2 sklearn versions differ: "
            f"{recorded_sklearn!r} != {sklearn.__version__!r}"
        )

    pilot = root / "fold0_pca512"
    pilot_manifest_path = pilot / "artifact_manifest.json"
    pilot_report_path = pilot / "feasibility_report.json"
    pilot_rows_path = root / "fold0_training_rows.csv"
    for path in (pilot_manifest_path, pilot_report_path, pilot_rows_path):
        if not path.is_file():
            raise FileNotFoundError(f"missing completed full-fold pilot artifact: {path}")
    pilot_context = {
        "archive_sha256": preferred["sha256"],
        "subset_sha256": alignment["sha256"],
        "fold": 0,
        "components": 512,
        "route": dataset["selected_route"],
        "seed": SEED,
    }
    pilot_manifest = load_json(pilot_manifest_path)
    verify_artifact_manifest(pilot, pilot_manifest, context=pilot_context)
    pilot_report = load_json(pilot_report_path)
    pca512 = pilot_report.get("pca", {}).get("512", {})
    if (
        pilot_report.get("matrix_shape") != [20_960, RGB_WIDTH]
        or pilot_report.get("classifier_fitted") is not False
        or pca512.get("projection_shape") != [20_960, 512]
    ):
        raise ValueError("full-fold PCA-512 pilot report has an incompatible shape or scope")
    return {
        "status": "verified_for_phase2",
        "selected_route": dataset["selected_route"],
        "archive_sha256": preferred["sha256"],
        "subset_sha256": alignment["sha256"],
        "environment": reports["environment"],
        "parity": parity,
        "benchmark": reports["benchmark"],
        "full_fold_pilot": pilot_report,
        "decision_flag_matches_pilot": decision.get("full_fold_pilot_completed") is True,
        "decision": decision,
    }


def _copy_rows_to_float32(
    source: np.ndarray,
    indices: np.ndarray,
    destination: np.ndarray,
    chunk_rows: int,
) -> None:
    for start in range(0, len(indices), chunk_rows):
        stop = min(start + chunk_rows, len(indices))
        destination[start:stop] = source[indices[start:stop]]
    if hasattr(destination, "flush"):
        destination.flush()


def _transform_held_out(
    source: np.ndarray,
    indices: np.ndarray,
    scaler: StandardScaler,
    pca: PCA,
    destination: np.ndarray,
    chunk_rows: int,
) -> None:
    for start in range(0, len(indices), chunk_rows):
        stop = min(start + chunk_rows, len(indices))
        block = np.asarray(source[indices[start:stop]], dtype=np.float32)
        block = scaler.transform(block, copy=False)
        destination[start:stop] = pca.transform(block).astype(np.float32, copy=False)
    if hasattr(destination, "flush"):
        destination.flush()


def _phase1_pilot(
    phase1_root: str | Path,
    *,
    expected_context: dict,
    expected_train_rows: pd.DataFrame,
) -> tuple[StandardScaler, PCA, np.ndarray] | None:
    """Return the fold-0 PCA-512 pilot only after strict identity/integrity checks."""
    root = Path(phase1_root)
    pilot = root / "fold0_pca512"
    manifest_path = pilot / "artifact_manifest.json"
    rows_path = root / "fold0_training_rows.csv"
    if not manifest_path.is_file() or not rows_path.is_file():
        return None
    saved_manifest = load_json(manifest_path)
    verify_artifact_manifest(pilot, saved_manifest, context=expected_context)
    saved_rows = pd.read_csv(rows_path)
    columns = ["image_relative_path", "encoded_label", "fold_id"]
    for frame in (saved_rows, expected_train_rows):
        if set(columns).difference(frame.columns):
            raise ValueError("pilot row manifest is missing identity columns")
    left = saved_rows[columns].copy()
    right = expected_train_rows[columns].copy().reset_index(drop=True)
    left["image_relative_path"] = left["image_relative_path"].map(normalise_path)
    right["image_relative_path"] = right["image_relative_path"].map(normalise_path)
    if not left.reset_index(drop=True).equals(right):
        raise ValueError("Phase 1 pilot training row order does not match Phase 2 fold 0")

    scaler = joblib.load(pilot / "scaler.joblib")
    pca = joblib.load(pilot / "pca512.joblib")
    projection = np.load(pilot / "projection_pca512.npy", mmap_mode="r")
    if (
        getattr(scaler, "n_features_in_", None) != RGB_WIDTH
        or getattr(scaler, "n_samples_seen_", None) != len(right)
        or pca.n_components_ != 512
        or pca.svd_solver != "randomized"
        or pca.random_state != SEED
        or projection.shape != (len(right), 512)
    ):
        raise ValueError("Phase 1 pilot estimator/projection configuration is incompatible")
    return scaler, pca, projection


def projection_parity_report(
    observed: np.ndarray,
    expected: np.ndarray,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-4,
) -> dict:
    """Summarize whether two projection fixtures meet the preregistered tolerance."""
    observed = np.asarray(observed, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if observed.shape != expected.shape:
        return {
            "accepted": False,
            "observed_shape": list(observed.shape),
            "expected_shape": list(expected.shape),
            "reason": "shape_mismatch",
        }
    difference = observed - expected
    denominator = max(float(np.linalg.norm(expected)), np.finfo(np.float64).eps)
    return {
        "accepted": bool(np.allclose(observed, expected, rtol=rtol, atol=atol)),
        "rtol": rtol,
        "atol": atol,
        "max_abs_difference": float(np.max(np.abs(difference))),
        "mean_abs_difference": float(np.mean(np.abs(difference))),
        "relative_l2_difference": float(np.linalg.norm(difference) / denominator),
        "observed_shape": list(observed.shape),
        "expected_shape": list(expected.shape),
    }


def prepare_fold_transformations(
    rgb_cache: np.ndarray,
    cv_rows: pd.DataFrame,
    fold: int,
    output_dir: str | Path,
    *,
    base_context: dict,
    component_counts: Sequence[int] = PCA_COMPONENTS,
    chunk_rows: int = 128,
    phase1_root: str | Path | None = None,
    expected_train: int = 20_960,
    expected_valid: int = EXPECTED_FOLD_ROWS,
) -> dict:
    """Fit one fold's shared scaler and independent PCA widths, then save projections."""
    import sklearn

    if rgb_cache.shape != (len(cv_rows), RGB_WIDTH) or rgb_cache.dtype != np.uint8:
        raise ValueError("RGB cache shape/dtype does not match the ordered CV frame")
    train_idx, valid_idx = fold_indices(
        cv_rows["fold_id"], fold, expected_train=expected_train, expected_valid=expected_valid
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_rows = cv_rows.iloc[train_idx].reset_index(drop=True)
    valid_rows = cv_rows.iloc[valid_idx].reset_index(drop=True)
    context = {
        **base_context,
        "fold": int(fold),
        "train_order_sha256": ordered_frame_sha256(
            train_rows, ("image_relative_path", "encoded_label", "fold_id")
        ),
        "valid_order_sha256": ordered_frame_sha256(
            valid_rows, ("image_relative_path", "encoded_label", "fold_id")
        ),
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "sklearn_version": sklearn.__version__,
        "scaler": "StandardScaler(copy=False)",
        "pca_solver": "randomized",
    }
    row_file = output / "rows.npz"
    np.savez_compressed(
        row_file,
        train_index=train_idx,
        valid_index=valid_idx,
        y_train=train_rows["encoded_label"].to_numpy(dtype=np.int32),
        y_valid=valid_rows["encoded_label"].to_numpy(dtype=np.int32),
        train_path=train_rows["image_relative_path"].astype(str).to_numpy(),
        valid_path=valid_rows["image_relative_path"].astype(str).to_numpy(),
    )

    pilot = None
    pilot_reuse = {
        "available": False,
        "accepted": False,
        "reason": "not_applicable",
    }
    if fold == 0 and phase1_root is not None and 512 in component_counts:
        pilot_context = {
            "archive_sha256": base_context["archive_sha256"],
            "subset_sha256": base_context["subset_sha256"],
            "fold": 0,
            "components": 512,
            "route": base_context["route"],
            "seed": SEED,
        }
        pilot = _phase1_pilot(
            phase1_root, expected_context=pilot_context, expected_train_rows=train_rows
        )
        if pilot is not None:
            pilot_reuse["available"] = True
            check_rows = min(16, len(train_idx))
            check = np.asarray(rgb_cache[train_idx[:check_rows]], dtype=np.float32)
            check = pilot[0].transform(check, copy=False)
            observed = pilot[1].transform(check).astype(np.float32, copy=False)
            expected = np.asarray(pilot[2][:check_rows], dtype=np.float32)
            parity = projection_parity_report(observed, expected)
            pilot_reuse.update(parity)
            if parity["accepted"]:
                pilot_reuse["reason"] = "identity_integrity_configuration_and_fixture_match"
            else:
                pilot_reuse["reason"] = "numeric_fixture_mismatch_refit_required"
                pilot = None
        else:
            pilot_reuse["reason"] = "pilot_artifacts_unavailable_refit_required"

    scaled_path = output / "scaled_train_float32.dat"
    scaled = np.memmap(
        scaled_path, mode="w+", dtype=np.float32, shape=(len(train_idx), RGB_WIDTH)
    )
    started = time.perf_counter()
    _copy_rows_to_float32(rgb_cache, train_idx, scaled, chunk_rows)
    cache_seconds = time.perf_counter() - started
    if pilot is None:
        scaler = StandardScaler(copy=False)
        started = time.perf_counter()
        scaler.fit(scaled)
        scaler_fit_seconds = time.perf_counter() - started
    else:
        scaler = pilot[0]
        scaler_fit_seconds = 0.0
    started = time.perf_counter()
    for start in range(0, len(scaled), chunk_rows):
        stop = min(start + chunk_rows, len(scaled))
        scaler.transform(scaled[start:stop], copy=False)
    scaled.flush()
    scaler_transform_seconds = time.perf_counter() - started
    joblib.dump(scaler, output / "scaler.joblib")

    reports = {}
    for components in [int(value) for value in component_counts]:
        train_projection_path = output / f"train_pca{components}.npy"
        pca_path = output / f"pca{components}.joblib"
        reused_pilot = pilot is not None and components == 512
        if reused_pilot:
            pca = pilot[1]
            np.save(train_projection_path, np.asarray(pilot[2], dtype=np.float32))
            fit_transform_seconds = 0.0
        else:
            working_path = output / "pca_work_float32.dat"
            working = np.memmap(
                working_path, mode="w+", dtype=np.float32, shape=(len(train_idx), RGB_WIDTH)
            )
            _copy_rows_to_float32(scaled, np.arange(len(train_idx)), working, chunk_rows)
            pca = PCA(
                n_components=components,
                svd_solver="randomized",
                random_state=SEED,
                copy=False,
            )
            started = time.perf_counter()
            train_projection = pca.fit_transform(working).astype(np.float32, copy=False)
            fit_transform_seconds = time.perf_counter() - started
            np.save(train_projection_path, train_projection)
            del working, train_projection
        joblib.dump(pca, pca_path)
        valid_projection_path = output / f"valid_pca{components}.npy"
        valid_projection = np.lib.format.open_memmap(
            valid_projection_path,
            mode="w+",
            dtype=np.float32,
            shape=(len(valid_idx), components),
        )
        started = time.perf_counter()
        _transform_held_out(
            rgb_cache, valid_idx, scaler, pca, valid_projection, chunk_rows
        )
        valid_transform_seconds = time.perf_counter() - started
        del valid_projection
        reports[str(components)] = {
            "fit_transform_seconds": fit_transform_seconds,
            "valid_transform_seconds": valid_transform_seconds,
            "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
            "reused_phase1_pilot": reused_pilot,
        }
        del pca
        gc.collect()

    del scaled
    working_path = output / "pca_work_float32.dat"
    if working_path.exists():
        working_path.unlink()
    if scaled_path.exists():
        scaled_path.unlink()
    report = {
        "status": "complete",
        "context": context,
        "cache_seconds": cache_seconds,
        "scaler_fit_seconds": scaler_fit_seconds,
        "scaler_transform_seconds": scaler_transform_seconds,
        "peak_process_rss_bytes": peak_rss_bytes(),
        "phase1_pilot_reuse": pilot_reuse,
        "components": reports,
    }
    report_path = save_json_atomic(report, output / "transformation_report.json")
    completed = [
        row_file,
        output / "scaler.joblib",
        report_path,
    ]
    for components in component_counts:
        completed.extend(
            [
                output / f"pca{int(components)}.joblib",
                output / f"train_pca{int(components)}.npy",
                output / f"valid_pca{int(components)}.npy",
            ]
        )
    manifest = artifact_manifest(completed, context=context)
    save_json_atomic(manifest, output / "artifact_manifest.json")
    verify_artifact_manifest(output, manifest, context=context)
    return report


# ---------------------------------------------------------------------------
# Phase 2: classifier-only automatic optimization
# ---------------------------------------------------------------------------


def v2_candidates(model_key: str) -> list[dict]:
    """Enumerate the exact V2 candidate list in its deterministic order."""
    if model_key not in MODEL_KEYS:
        raise KeyError(f"unsupported RGB classifier: {model_key}")
    return optimization_contract()["models"][model_key]["candidates"]


def candidate_components(model_key: str, params: dict) -> int:
    if "pca__n_components" in params:
        return int(params["pca__n_components"])
    if model_key == "random_forest":
        return 128
    raise ValueError(f"{model_key}: candidate has no PCA component setting")


def build_rgb_classifier(model_key: str, params: dict):
    """Build only the V2 classifier step; scaler/PCA were fitted once per fold."""
    if model_key == "logistic_regression":
        return LogisticRegression(
            C=float(params["clf__C"]), max_iter=1000, random_state=SEED
        )
    if model_key == "linear_svm":
        estimator = LinearSVC(
            C=float(params["clf__estimator__C"]),
            max_iter=5000,
            tol=1e-3,
            random_state=SEED,
        )
        # Keep V2's two concurrent OVR fits, but expose class-level progress.
        # run_rgb_search selects joblib's threading backend to avoid Colab
        # worker-process stalls/copies without changing any fitted estimator.
        return OneVsRestClassifier(estimator, n_jobs=2, verbose=10)
    if model_key == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(params["clf__n_estimators"]),
            max_depth=int(params["clf__max_depth"]),
            min_samples_leaf=int(params["clf__min_samples_leaf"]),
            max_features=params["clf__max_features"],
            max_samples=0.5,
            random_state=SEED,
            n_jobs=2,
        )
    raise KeyError(f"unsupported RGB classifier: {model_key}")


def load_fold_projection(
    transformations_root: str | Path, fold: int, components: int
) -> dict:
    """Load one immutable fold/width bundle after checksum and boundary validation."""
    folder = Path(transformations_root) / f"fold_{fold}"
    manifest = load_json(folder / "artifact_manifest.json")
    context = manifest["context"]
    verify_artifact_manifest(folder, manifest, context=context)
    if int(context["fold"]) != fold:
        raise ValueError(f"fold directory/context mismatch: {fold} != {context['fold']}")
    rows = np.load(folder / "rows.npz", allow_pickle=True)
    train_idx = rows["train_index"]
    valid_idx = rows["valid_index"]
    if np.intersect1d(train_idx, valid_idx).size:
        raise ValueError(f"fold {fold}: saved train/held-out indices overlap")
    X_train = np.load(folder / f"train_pca{components}.npy", mmap_mode="r")
    X_valid = np.load(folder / f"valid_pca{components}.npy", mmap_mode="r")
    y_train = rows["y_train"]
    y_valid = rows["y_valid"]
    if X_train.shape != (len(y_train), components):
        raise ValueError(f"fold {fold}: invalid training projection shape {X_train.shape}")
    if X_valid.shape != (len(y_valid), components):
        raise ValueError(f"fold {fold}: invalid held-out projection shape {X_valid.shape}")
    if not np.isfinite(X_train).all() or not np.isfinite(X_valid).all():
        raise ValueError(f"fold {fold}: projection contains non-finite values")
    return {
        "X_train": X_train,
        "X_valid": X_valid,
        "y_train": y_train,
        "y_valid": y_valid,
        "valid_path": rows["valid_path"],
        "context": context,
        "manifest_sha256": sha256_file(folder / "artifact_manifest.json"),
    }


def publish_completed_directory(source: str | Path, target: str | Path) -> str:
    """Copy one completed artifact unit to Drive and verify it before publication."""
    source = Path(source)
    target = Path(target)
    source_manifest = load_json(source / "artifact_manifest.json")
    verify_artifact_manifest(source, source_manifest, context=source_manifest["context"])
    if target.is_dir():
        target_manifest = load_json(target / "artifact_manifest.json")
        verify_artifact_manifest(target, target_manifest, context=source_manifest["context"])
        if target_manifest != source_manifest:
            raise ValueError(f"existing published artifact differs: {target}")
        return "reused"
    target.parent.mkdir(parents=True, exist_ok=True)
    incoming = target.with_name(target.name + ".incoming")
    if incoming.exists():
        raise FileExistsError(
            f"incomplete prior publication exists: {incoming}; inspect it before removal"
        )
    shutil.copytree(source, incoming)
    copied_manifest = load_json(incoming / "artifact_manifest.json")
    verify_artifact_manifest(incoming, copied_manifest, context=source_manifest["context"])
    os.replace(incoming, target)
    return "published"


def stage_search_transformations(
    source_root: str | Path,
    local_root: str | Path,
    component_counts: Sequence[int],
    *,
    show_progress: bool = True,
) -> Path:
    """Verify Drive bundles once and stage only classifier-required arrays locally."""
    source_root = Path(source_root)
    local_root = Path(local_root)
    widths = sorted({int(value) for value in component_counts})
    fold_bar = tqdm(
        range(EXPECTED_FOLDS),
        desc="Verify/stage RGB fold projections",
        unit="fold",
        disable=not show_progress,
    )
    for fold in fold_bar:
        source = source_root / f"fold_{fold}"
        target = local_root / f"fold_{fold}"
        if target.exists():
            fold_bar.set_postfix_str(f"fold {fold + 1}/{EXPECTED_FOLDS}: verifying local cache")
            manifest = load_json(target / "artifact_manifest.json")
            verify_artifact_manifest(target, manifest, context=manifest["context"])
            fold_bar.set_postfix_str(f"fold {fold + 1}/{EXPECTED_FOLDS}: reused")
            continue
        target.mkdir(parents=True, exist_ok=False)
        fold_bar.set_postfix_str(f"fold {fold + 1}/{EXPECTED_FOLDS}: verifying Drive bundle")
        source_manifest = load_json(source / "artifact_manifest.json")
        context = source_manifest["context"]
        verify_artifact_manifest(source, source_manifest, context=context)
        files = [source / "rows.npz"]
        for components in widths:
            files.extend(
                [
                    source / f"train_pca{components}.npy",
                    source / f"valid_pca{components}.npy",
                ]
            )
        copied = []
        file_bar = tqdm(
            files,
            desc=f"Fold {fold + 1}: copy projection files",
            unit="file",
            leave=False,
            disable=not show_progress,
        )
        for path in file_bar:
            file_bar.set_postfix_str(path.name)
            destination = target / path.name
            shutil.copy2(path, destination)
            copied.append(destination)
        fold_bar.set_postfix_str(f"fold {fold + 1}/{EXPECTED_FOLDS}: verifying staged copy")
        manifest = artifact_manifest(copied, context=context)
        save_json_atomic(manifest, target / "artifact_manifest.json")
        verify_artifact_manifest(target, manifest, context=context)
    return local_root


def select_best_configuration(table: pd.DataFrame, *, expected_candidates: int) -> dict:
    """Apply V2's highest mean macro-F1 rule with candidate order as deterministic tie-break."""
    required = {"configuration", "params_json", "mean_test_score", "cv_folds"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"search table is missing columns: {sorted(missing)}")
    if len(table) != expected_candidates or not (table["cv_folds"] == EXPECTED_FOLDS).all():
        raise ValueError("search is incomplete; automatic selection is not allowed")
    ranked = table.sort_values(
        ["mean_test_score", "configuration"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)
    winner = ranked.iloc[0]
    return {
        "configuration": int(winner["configuration"]),
        "params": json.loads(str(winner["params_json"])),
        "mean_macro_f1": float(winner["mean_test_score"]),
        "std_macro_f1": float(winner["std_test_score"]),
        "selection_rule": "maximum mean five-fold macro-F1; candidate order breaks exact ties",
    }


def run_rgb_search(
    model_key: str,
    transformations_root: str | Path,
    output_dir: str | Path,
    *,
    labels: np.ndarray | None = None,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Run the exact V2 candidate budget on precomputed fold projections only."""
    candidates = v2_candidates(model_key)
    output = Path(output_dir)
    checkpoints = output / "checkpoints"
    predictions = output / "predictions"
    checkpoints.mkdir(parents=True, exist_ok=True)
    predictions.mkdir(parents=True, exist_ok=True)
    fixed_labels = np.arange(EXPECTED_CLASSES) if labels is None else np.asarray(labels)
    table_rows = []
    shared_identity = None
    bundle_cache = {}

    candidate_bar = tqdm(
        enumerate(candidates, start=1),
        total=len(candidates),
        desc="Logistic Regression candidate search" if model_key == "logistic_regression" else f"{model_key} candidate search",
        unit="candidate",
        disable=not show_progress,
    )
    for number, params in candidate_bar:
        components = candidate_components(model_key, params)
        candidate_bar.set_postfix_str(
            f"configuration {number}/{len(candidates)}, PCA={components}"
        )
        fold_scores = []
        fold_seconds = []
        fold_warning_counts = []
        fold_bar = tqdm(
            range(EXPECTED_FOLDS),
            desc=f"Configuration {number}/{len(candidates)} folds",
            unit="fold",
            leave=False,
            disable=not show_progress,
        )
        for fold in fold_bar:
            fold_bar.set_postfix_str(f"fold {fold + 1}/{EXPECTED_FOLDS}: loading projection")
            cache_key = (fold, components)
            if cache_key not in bundle_cache:
                bundle_cache[cache_key] = load_fold_projection(
                    transformations_root, fold, components
                )
            bundle = bundle_cache[cache_key]
            identity_keys = (
                "archive_sha256",
                "subset_sha256",
                "route",
                "cv_order_sha256",
                "sklearn_version",
            )
            identity = {key: bundle["context"][key] for key in identity_keys}
            if shared_identity is None:
                shared_identity = identity
            elif identity != shared_identity:
                raise ValueError("fold transformation identities are inconsistent")
            checkpoint_context = {
                "model_key": model_key,
                "configuration": number,
                "params": params,
                "fold": fold,
                "components": components,
                "transform_manifest_sha256": bundle["manifest_sha256"],
                **identity,
            }
            context_sha = hashlib.sha256(
                json.dumps(checkpoint_context, sort_keys=True).encode("utf-8")
            ).hexdigest()
            checkpoint = checkpoints / f"configuration_{number}_fold_{fold}.json"
            prediction_path = predictions / f"configuration_{number}_fold_{fold}.npy"
            if checkpoint.is_file() and prediction_path.is_file():
                fold_bar.set_postfix_str(f"fold {fold + 1}/{EXPECTED_FOLDS}: checking checkpoint")
                saved = load_json(checkpoint)
                if saved.get("context_sha256") != context_sha:
                    raise ValueError(f"stale search checkpoint: {checkpoint}")
                if sha256_file(prediction_path) != saved.get("prediction_sha256"):
                    raise ValueError(f"prediction checksum mismatch: {prediction_path}")
                score = float(saved["macro_f1"])
                seconds = float(saved["fit_seconds"])
                warning_count = int(saved.get('warning_count', 0))
                state = "reused"
            else:
                classifier = build_rgb_classifier(model_key, params)
                fold_bar.set_postfix_str(f"fold {fold + 1}/{EXPECTED_FOLDS}: fitting classifier")
                started = time.perf_counter()
                heartbeat_stop = None
                heartbeat_thread = None
                if model_key == "linear_svm" and show_progress:
                    heartbeat_stop = threading.Event()
                    heartbeat_thread = threading.Thread(
                        target=_long_fit_heartbeat,
                        kwargs={
                            "stop": heartbeat_stop,
                            "description": (
                                f"SVM cfg {number}/{len(candidates)}, "
                                f"fold {fold + 1}/{EXPECTED_FOLDS}, "
                                f"PCA-{components}, C={params['clf__estimator__C']}"
                            ),
                            "class_count": int(np.unique(bundle["y_train"]).size),
                        },
                        daemon=True,
                    )
                    heartbeat_thread.start()
                with warnings.catch_warnings(record=True) as caught_warnings:
                    warnings.simplefilter('always')
                    try:
                        if model_key == "linear_svm":
                            # LinearSVC's independent one-vs-rest fits release the GIL.
                            # Threads avoid loky child-process contention in Colab;
                            # limiting native pools prevents hidden oversubscription.
                            with joblib.parallel_backend(SVM_CV_BACKEND, n_jobs=2):
                                with threadpool_limits(limits=1):
                                    classifier.fit(bundle['X_train'], bundle['y_train'])
                        else:
                            classifier.fit(bundle['X_train'], bundle['y_train'])
                    finally:
                        if heartbeat_stop is not None:
                            heartbeat_stop.set()
                        if heartbeat_thread is not None:
                            heartbeat_thread.join(timeout=2.0)
                seconds = time.perf_counter() - started
                warning_records = [
                    {'category': item.category.__name__, 'message': str(item.message)}
                    for item in caught_warnings
                ]
                warning_count = len(warning_records)
                prediction = classifier.predict(bundle["X_valid"]).astype(np.int32)
                score = float(
                    f1_score(
                        bundle["y_valid"],
                        prediction,
                        labels=fixed_labels,
                        average="macro",
                        zero_division=0,
                    )
                )
                np.save(prediction_path, prediction)
                save_json_atomic(
                    {
                        "context": checkpoint_context,
                        "context_sha256": context_sha,
                        "macro_f1": score,
                        "fit_seconds": seconds,
                        "warning_count": warning_count,
                        "warnings": warning_records,
                        "held_out_rows": len(prediction),
                        "prediction_sha256": sha256_file(prediction_path),
                    },
                    checkpoint,
                )
                del classifier, prediction
                gc.collect()
                state = "trained"
            fold_scores.append(score)
            fold_seconds.append(seconds)
            fold_warning_counts.append(warning_count)
            fold_bar.set_postfix(
                state=state,
                macro_f1=f"{score:.4f}",
                fit=f"{seconds:.1f}s",
            )
        row = {
            "configuration": number,
            "params_json": json.dumps(params, sort_keys=True),
            "pca_components": components,
            "mean_test_score": float(np.mean(fold_scores)),
            "std_test_score": float(np.std(fold_scores, ddof=0)),
            "cv_folds": EXPECTED_FOLDS,
            "fold_scores": json.dumps(fold_scores),
            "fit_seconds_total": float(np.sum(fold_seconds)),
            "mean_fit_seconds": float(np.mean(fold_seconds)),
            "warning_count": int(np.sum(fold_warning_counts)),
        }
        row.update(
            {f'fold_{index + 1}_macro_f1': score for index, score in enumerate(fold_scores)}
        )
        row.update(
            {f'fold_{index + 1}_fit_seconds': seconds for index, seconds in enumerate(fold_seconds)}
        )
        row.update(params)
        table_rows.append(row)
        candidate_bar.set_postfix(
            configuration=number,
            mean_f1=f"{row['mean_test_score']:.4f}",
            fold_sd=f"{row['std_test_score']:.4f}",
        )
    table = pd.DataFrame(table_rows)
    winner = select_best_configuration(table, expected_candidates=len(candidates))
    table = table.sort_values(
        ["mean_test_score", "configuration"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)
    table["rank_test_score"] = np.arange(1, len(table) + 1)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "cv_search_results.csv", index=False)
    save_json_atomic(
        {
            "model_key": model_key,
            "winner": winner,
            "candidate_count": len(candidates),
            "transform_identity": shared_identity,
            "validation_used": False,
            "test_used": False,
        },
        output / "selected_configuration.json",
    )
    return table, winner


def save_rgb_search_summary(
    model_key: str,
    table: pd.DataFrame,
    winner: dict,
    output_dir: str | Path,
    *,
    experiments_dir: str | Path | None = None,
    notebook_name: str | None = None,
) -> dict:
    '''Save a V2-shaped, explicitly CV-only summary and candidate run records.'''
    expected = len(v2_candidates(model_key))
    selected = select_best_configuration(table, expected_candidates=expected)
    if selected != winner:
        raise ValueError('provided winner does not match automatic selection')
    output = Path(output_dir)
    selected_row = table.loc[table['configuration'] == winner['configuration']].iloc[0]
    names = {
        'logistic_regression': ('Logistic Regression', 'IT25100025', 'LR'),
        'linear_svm': ('Linear SVM', 'IT25102112', 'SVM'),
        'random_forest': ('Random Forest', 'IT25101896', 'RF'),
    }
    display_name, it_number, prefix = names[model_key]
    default_notebooks = {
        'logistic_regression': '02_logistic.ipynb',
        'linear_svm': '03_svm.ipynb',
        'random_forest': '04_forest.ipynb',
    }
    summary = {
        'schema_version': 1,
        'model_key': model_key,
        'model': display_name,
        'it_number': it_number,
        'family': 'classical',
        'feature_set': 'rgb_100x100_flattened',
        'phase': 'cross_validation',
        'configurations_trained': expected,
        'selected_hyperparameters': winner['params'],
        'cv_macro_f1_mean': winner['mean_macro_f1'],
        'cv_macro_f1_std': winner['std_macro_f1'],
        'cv_fold_scores': json.loads(str(selected_row['fold_scores'])),
        'fit_seconds_total': float(selected_row['fit_seconds_total']),
        'val_accuracy': None,
        'val_macro_f1': None,
        'val_weighted_f1': None,
        'val_top3_accuracy': None,
        'train_seconds': None,
        'latency_ms_b1': None,
        'latency_ms_b64': None,
        'model_size_mb': None,
        'model_path': None,
        'validation_used': False,
        'test_used': False,
        'selection_rule': winner['selection_rule'],
        'limitations': [
            'cross-validation optimization only; no final model is fitted',
            'Validation and Test are intentionally unavailable in this phase',
            'frame-level folds can be optimistic',
        ],
    }
    save_json_atomic(summary, output / 'model_summary.json')

    if experiments_dir is not None:
        runs = Path(experiments_dir) / 'runs'
        runs.mkdir(parents=True, exist_ok=True)
        snapshot = environment_snapshot()
        environment = {
            'python': snapshot['python'],
            'platform': snapshot['platform'],
            'numpy': snapshot['numpy'],
            'pandas': snapshot['pandas'],
            'sklearn': snapshot['scikit_learn'],
            'gpu': 'none',
        }
        for _, row in table.sort_values('configuration').iterrows():
            number = int(row['configuration'])
            params = json.loads(str(row['params_json']))
            record = {
                'experiment_id': f'{prefix}-RGB-{number:03d}',
                'timestamp_utc': pd.Timestamp.now(tz='UTC').isoformat(),
                'notebook': notebook_name or default_notebooks[model_key],
                'model': display_name,
                'it_number': it_number,
                'stage': 'tuning',
                'feature_set': 'rgb_100x100_flattened',
                'hyperparameters': params,
                'cv_macro_f1_mean': float(row['mean_test_score']),
                'cv_macro_f1_std': float(row['std_test_score']),
                'val_accuracy': None,
                'val_macro_f1': None,
                'val_weighted_f1': None,
                'val_top3_accuracy': None,
                'train_seconds': float(row['fit_seconds_total']),
                'latency_ms_b1': None,
                'model_size_mb': None,
                'notes': 'RGB ablation resumable CV search; Validation and Test not loaded',
                'val_metrics': {},
                'cv_summary': {
                    'cv_mean': float(row['mean_test_score']),
                    'cv_std': float(row['std_test_score']),
                    'cv_folds': int(row['cv_folds']),
                    'fold_scores': json.loads(str(row['fold_scores'])),
                    'mean_fit_seconds': float(row['mean_fit_seconds']),
                },
                'extra': {
                    'configuration': number,
                    'warning_count': int(row['warning_count']),
                },
                'environment': environment,
            }
            save_json_atomic(record, runs / f'{record["experiment_id"]}.json')
    return summary


def plot_logistic_search(table: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    '''Create compact CV-only diagnostics for LR selection, stability, and compute cost.'''
    import matplotlib.pyplot as plt

    required = {
        'configuration', 'pca_components', 'clf__C', 'mean_test_score',
        'std_test_score', 'fit_seconds_total',
    }
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f'LR plot table is missing columns: {sorted(missing)}')
    figures = Path(output_dir) / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    ordered = table.sort_values('configuration')
    paths = []

    fig, ax = plt.subplots(figsize=(8, 5))
    for components, group in ordered.groupby('pca_components', sort=True):
        group = group.sort_values('clf__C')
        ax.errorbar(
            group['clf__C'], group['mean_test_score'], yerr=group['std_test_score'],
            marker='o', capsize=5, linewidth=2, label=f'PCA {components}',
        )
    ax.set_xscale('log')
    ax.set_xlabel('Inverse regularization strength (C)')
    ax.set_ylabel('Mean five-fold macro-F1')
    ax.set_title('Direct-RGB Logistic Regression: CV search surface')
    ax.grid(alpha=0.25)
    ax.legend(title='Projection')
    fig.tight_layout()
    path = figures / 'cv_search_surface.png'
    fig.savefig(path, dpi=160, bbox_inches='tight')
    paths.append(path)
    plt.show()
    plt.close(fig)

    fold_columns = [f'fold_{index}_macro_f1' for index in range(1, EXPECTED_FOLDS + 1)]
    scores = ordered[fold_columns].to_numpy(dtype=float)
    labels = [
        f'#{int(row.configuration)}: PCA {int(row.pca_components)}, C={row["clf__C"]:g}'
        for _, row in ordered.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    image = ax.imshow(scores, aspect='auto', cmap='viridis', vmin=0, vmax=1)
    ax.set_xticks(
        range(EXPECTED_FOLDS),
        [f'Fold {index}' for index in range(1, EXPECTED_FOLDS + 1)],
    )
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title('Held-out macro-F1 by candidate and fold')
    for row_index in range(scores.shape[0]):
        for column in range(scores.shape[1]):
            ax.text(
                column, row_index, f'{scores[row_index, column]:.3f}',
                ha='center', va='center', fontsize=8,
                color='white' if scores[row_index, column] < 0.65 else 'black',
            )
    fig.colorbar(image, ax=ax, label='Macro-F1')
    fig.tight_layout()
    path = figures / 'cv_fold_stability.png'
    fig.savefig(path, dpi=160, bbox_inches='tight')
    paths.append(path)
    plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(labels, ordered['fit_seconds_total'] / 60.0, color='#4C78A8')
    ax.bar_label(bars, fmt='%.1f min', padding=3, fontsize=8)
    ax.set_ylabel('Total fit time across five folds (minutes)')
    ax.set_title('Direct-RGB Logistic Regression: candidate compute cost')
    ax.tick_params(axis='x', rotation=20)
    fig.tight_layout()
    path = figures / 'cv_fit_time.png'
    fig.savefig(path, dpi=160, bbox_inches='tight')
    paths.append(path)
    plt.show()
    plt.close(fig)
    return paths


def plot_svm_search(table: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    '''Create CV diagnostics for SVM selection, fold stability, and compute cost.'''
    import matplotlib.pyplot as plt

    parameter = 'clf__estimator__C'
    required = {
        'configuration', 'pca_components', parameter, 'mean_test_score',
        'std_test_score', 'fit_seconds_total',
    }
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f'SVM plot table is missing columns: {sorted(missing)}')
    figures = Path(output_dir) / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    ordered = table.sort_values('configuration')
    paths = []

    fig, ax = plt.subplots(figsize=(8, 5))
    for components, group in ordered.groupby('pca_components', sort=True):
        group = group.sort_values(parameter)
        ax.errorbar(
            group[parameter], group['mean_test_score'], yerr=group['std_test_score'],
            marker='o', capsize=5, linewidth=2, label=f'PCA {components}',
        )
    ax.set_xscale('log')
    ax.set_xlabel('Inverse regularization strength (C)')
    ax.set_ylabel('Mean five-fold macro-F1')
    ax.set_title('Direct-RGB Linear SVM: CV search surface')
    ax.grid(alpha=0.25)
    ax.legend(title='Projection')
    fig.tight_layout()
    path = figures / 'cv_search_surface.png'
    fig.savefig(path, dpi=160, bbox_inches='tight')
    paths.append(path)
    plt.show()
    plt.close(fig)

    fold_columns = [f'fold_{index}_macro_f1' for index in range(1, EXPECTED_FOLDS + 1)]
    scores = ordered[fold_columns].to_numpy(dtype=float)
    labels = [
        f'#{int(row.configuration)}: PCA {int(row.pca_components)}, C={row[parameter]:g}'
        for _, row in ordered.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    image = ax.imshow(scores, aspect='auto', cmap='viridis', vmin=0, vmax=1)
    ax.set_xticks(
        range(EXPECTED_FOLDS),
        [f'Fold {index}' for index in range(1, EXPECTED_FOLDS + 1)],
    )
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title('Held-out macro-F1 by SVM candidate and fold')
    for row_index in range(scores.shape[0]):
        for column in range(scores.shape[1]):
            ax.text(
                column, row_index, f'{scores[row_index, column]:.3f}',
                ha='center', va='center', fontsize=8,
                color='white' if scores[row_index, column] < 0.65 else 'black',
            )
    fig.colorbar(image, ax=ax, label='Macro-F1')
    fig.tight_layout()
    path = figures / 'cv_fold_stability.png'
    fig.savefig(path, dpi=160, bbox_inches='tight')
    paths.append(path)
    plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(labels, ordered['fit_seconds_total'] / 60.0, color='#E45756')
    ax.bar_label(bars, fmt='%.1f min', padding=3, fontsize=8)
    ax.set_ylabel('Total fit time across five folds (minutes)')
    ax.set_title('Direct-RGB Linear SVM: candidate compute cost')
    ax.tick_params(axis='x', rotation=20)
    fig.tight_layout()
    path = figures / 'cv_fit_time.png'
    fig.savefig(path, dpi=160, bbox_inches='tight')
    paths.append(path)
    plt.show()
    plt.close(fig)
    return paths
