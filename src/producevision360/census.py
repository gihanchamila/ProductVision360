"""Deterministic, read-only census for ProduceVision360 image datasets.

Filename-derived fields are relationship candidates, not physical-object or
proxy-group identifiers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Iterable

import pandas as pd
from PIL import Image, UnidentifiedImageError

PARTITIONS = ("Training", "Validation", "Test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
EXPECTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EMBEDDED_MANIFEST = "_pipeline/ProduceVision360_group_pipeline/02_encoded_split_manifest.csv"
OUTPUT_NAMESPACE = "final_evaluation"
EXPECTED_IMAGES = 184_838
EXPECTED_CLASSES = 262
MANIFEST_COLUMNS = (
    "sample_id", "source_relative_path", "pipeline_partition", "class_label",
    "filename", "extension", "image_format", "width", "height", "file_size",
    "sha256", "candidate_rotation_prefix", "candidate_frame_index",
    "candidate_size_suffix", "filename_pattern", "source_metadata",
    "relationship_evidence", "image_valid", "validation_error",
)
_FILENAME_RE = re.compile(
    r"^(?:(?P<rotation>r\d*)_)?(?P<frame>\d+)(?:_(?P<size>\d+))?$",
    flags=re.IGNORECASE,
)


def normalize_relative_path(value: str | Path) -> str:
    """Return a stable POSIX relative path without machine-specific prefixes."""
    text = str(value).replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a safe relative path, got {value!r}")
    return path.as_posix()


def parse_filename(filename: str) -> dict[str, object]:
    """Parse official-style rotation/frame names without inferring object identity."""
    match = _FILENAME_RE.fullmatch(Path(filename).stem)
    if not match:
        return {
            "candidate_rotation_prefix": None,
            "candidate_frame_index": None,
            "candidate_size_suffix": None,
            "filename_pattern": "unparsed",
        }
    rotation = match.group("rotation")
    return {
        "candidate_rotation_prefix": rotation.lower() if rotation else None,
        "candidate_frame_index": int(match.group("frame")),
        "candidate_size_suffix": int(match.group("size")) if match.group("size") else None,
        "filename_pattern": "rotation_frame_size" if rotation else "frame_size",
    }


def stable_sample_id(relative_path: str, file_sha256: str) -> str:
    value = f"producevision360-sample-v1\0{relative_path}\0{file_sha256}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _partition_and_class(relative_path: str) -> tuple[str | None, str | None]:
    parts = PurePosixPath(relative_path).parts
    for index, part in enumerate(parts):
        if part in PARTITIONS:
            label = parts[index + 1] if index + 1 < len(parts) else None
            return part, label
    return None, None


def _inspect_image(data: bytes) -> tuple[str | None, int | None, int | None, bool, str]:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            return image.format, int(image.width), int(image.height), True, ""
    except (UnidentifiedImageError, OSError, ValueError) as error:
        return None, None, None, False, type(error).__name__


def _record(relative_path: str, partition: str | None, class_label: str | None,
            data: bytes | None, source_metadata: dict[str, object] | None = None) -> dict:
    relative_path = normalize_relative_path(relative_path)
    filename = PurePosixPath(relative_path).name
    parsed = parse_filename(filename)
    if data is None:
        digest, image_format, width, height, size = "", None, None, None, 0
        valid, error = False, "FileNotFoundError: source record is missing"
    else:
        digest = hashlib.sha256(data).hexdigest()
        image_format, width, height, valid, error = _inspect_image(data)
        size = len(data)
    evidence = ["exact_sha256"] if digest else []
    if parsed["filename_pattern"] != "unparsed":
        evidence.append("filename_candidate")
    return {
        "sample_id": stable_sample_id(relative_path, digest),
        "source_relative_path": relative_path,
        "pipeline_partition": partition,
        "class_label": class_label,
        "filename": filename,
        "extension": PurePosixPath(filename).suffix.lower(),
        "image_format": image_format,
        "width": width,
        "height": height,
        "file_size": size,
        "sha256": digest,
        **parsed,
        "source_metadata": json.dumps(source_metadata or {}, sort_keys=True, separators=(",", ":")),
        "relationship_evidence": ";".join(evidence),
        "image_valid": valid,
        "validation_error": error,
    }


def canonical_manifest(records: Iterable[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(list(records), columns=MANIFEST_COLUMNS)
    if frame.empty:
        return frame
    if frame["source_relative_path"].duplicated().any():
        paths = frame.loc[frame["source_relative_path"].duplicated(), "source_relative_path"]
        raise ValueError(f"Duplicate source paths in inventory: {paths.head(3).tolist()}")
    return frame.sort_values("source_relative_path", kind="stable").reset_index(drop=True)


def census_zip(path: Path) -> pd.DataFrame:
    """Inventory original images in a zip without extracting or modifying it."""
    records = []
    with zipfile.ZipFile(path) as archive:
        lookup = {
            normalize_relative_path(name): name
            for name in archive.namelist()
            if not name.endswith("/")
        }
        embedded_member = lookup.get(EMBEDDED_MANIFEST)
        embedded = None
        if embedded_member is not None:
            text = archive.read(embedded_member).decode("utf-8-sig")
            embedded = list(csv.DictReader(io.StringIO(text)))
        if embedded is not None:
            for source_row in embedded:
                relative_path = normalize_relative_path(source_row["image_relative_path"])
                member = lookup.get(relative_path)
                records.append(_record(
                    relative_path,
                    source_row.get("pipeline_split"),
                    source_row.get("class_name"),
                    archive.read(member) if member is not None else None,
                    {
                        "encoded_label": source_row.get("encoded_label"),
                        "manifest": EMBEDDED_MANIFEST,
                    },
                ))
        else:
            for relative_path in sorted(lookup):
                if PurePosixPath(relative_path).suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                partition, class_label = _partition_and_class(relative_path)
                if partition is not None:
                    records.append(_record(
                        relative_path, partition, class_label, archive.read(lookup[relative_path])
                    ))
    return canonical_manifest(records)


def census_directory(path: Path) -> pd.DataFrame:
    """Inventory a partitioned image directory without changing source files."""
    records = []
    files = (item for item in path.rglob("*") if item.is_file())
    for file_path in sorted(files, key=lambda item: item.relative_to(path).as_posix()):
        relative_path = file_path.relative_to(path).as_posix()
        if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        partition, class_label = _partition_and_class(relative_path)
        if partition is not None:
            records.append(_record(relative_path, partition, class_label, file_path.read_bytes()))
    return canonical_manifest(records)


def dataset_fingerprint(manifest: pd.DataFrame) -> str:
    """Hash canonical inventory facts without absolute paths or dataframe metadata."""
    fields = (
        "sample_id", "source_relative_path", "pipeline_partition", "class_label",
        "file_size", "sha256", "image_format", "width", "height", "image_valid",
    )
    digest = hashlib.sha256()
    for row in manifest.loc[:, fields].itertuples(index=False, name=None):
        values = [None if pd.isna(value) else value for value in row]
        line = json.dumps(values, ensure_ascii=False, separators=(",", ":"), default=str)
        digest.update(line.encode("utf-8") + b"\n")
    return digest.hexdigest()


def duplicate_report(manifest: pd.DataFrame) -> pd.DataFrame:
    columns = list(MANIFEST_COLUMNS) + [
        "duplicate_count", "cross_partition", "conflicting_labels"
    ]
    valid_hash = manifest["sha256"].astype(str).str.len() > 0
    duplicate_rows = manifest.loc[valid_hash].copy()
    duplicate_rows["duplicate_count"] = duplicate_rows.groupby("sha256")["sample_id"].transform("size")
    duplicate_rows = duplicate_rows[duplicate_rows["duplicate_count"] > 1].copy()
    if duplicate_rows.empty:
        return pd.DataFrame(columns=columns)
    grouped = duplicate_rows.groupby("sha256", sort=False)
    duplicate_rows["cross_partition"] = grouped["pipeline_partition"].transform("nunique") > 1
    duplicate_rows["conflicting_labels"] = grouped["class_label"].transform("nunique") > 1
    return duplicate_rows.loc[:, columns].sort_values(
        ["sha256", "source_relative_path"], kind="stable"
    ).reset_index(drop=True)


def build_summary(manifest: pd.DataFrame, duplicates: pd.DataFrame, source: Path) -> dict:
    classes = sorted(manifest["class_label"].dropna().astype(str).unique().tolist())
    dimensions = Counter(
        f"{int(width)}x{int(height)}"
        for width, height in manifest.loc[
            manifest["image_valid"], ["width", "height"]
        ].itertuples(index=False)
    )
    formats = Counter(manifest["image_format"].dropna().astype(str))
    return {
        "schema_version": 1,
        "source_name": source.name,
        "source_kind": "zip" if source.is_file() else "directory",
        "images": int(len(manifest)),
        "classes": len(classes),
        "pipeline_partitions": {
            name: int((manifest["pipeline_partition"] == name).sum()) for name in PARTITIONS
        },
        "class_counts": {
            str(key): int(value)
            for key, value in manifest["class_label"].value_counts().sort_index().items()
        },
        "valid_images": int(manifest["image_valid"].sum()),
        "invalid_images": int((~manifest["image_valid"]).sum()),
        "unexpected_extensions": int(
            (~manifest["extension"].isin(EXPECTED_IMAGE_EXTENSIONS)).sum()
        ),
        "formats": dict(sorted(formats.items())),
        "dimensions": dict(sorted(dimensions.items())),
        "exact_duplicate_groups": int(duplicates["sha256"].nunique()) if not duplicates.empty else 0,
        "exact_duplicate_records": int(len(duplicates)),
        "cross_partition_duplicate_groups": int(
            duplicates.loc[duplicates["cross_partition"], "sha256"].nunique()
        ) if not duplicates.empty else 0,
        "conflicting_label_duplicate_groups": int(
            duplicates.loc[duplicates["conflicting_labels"], "sha256"].nunique()
        ) if not duplicates.empty else 0,
        "unparsed_filenames": int((manifest["filename_pattern"] == "unparsed").sum()),
        "expected_images": EXPECTED_IMAGES,
        "expected_classes": EXPECTED_CLASSES,
        "image_count_matches_previous_audit": len(manifest) == EXPECTED_IMAGES,
        "class_count_matches_previous_audit": len(classes) == EXPECTED_CLASSES,
    }


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_outputs(source: Path, output_dir: Path, overwrite: bool = False) -> dict[str, Path]:
    """Run the census and write one coherent output bundle."""
    source = source.resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}; use --overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = census_zip(source) if source.is_file() else census_directory(source)
    duplicates = duplicate_report(manifest)
    fingerprint = dataset_fingerprint(manifest)
    summary = build_summary(manifest, duplicates, source)
    summary["dataset_fingerprint"] = fingerprint
    paths = {
        "manifest": output_dir / "manifest.parquet",
        "census": output_dir / "census.json",
        "duplicates": output_dir / "duplicates.csv",
        "fingerprint": output_dir / "fingerprint.json",
    }
    manifest.to_parquet(paths["manifest"], index=False)
    duplicates.to_csv(paths["duplicates"], index=False, lineterminator="\n")
    _write_json(paths["census"], summary)
    _write_json(paths["fingerprint"], {
        "algorithm": "sha256",
        "canonical_schema": "producevision360-census-v1",
        "images": int(len(manifest)),
        "fingerprint": fingerprint,
    })
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Partitioned directory or image zip")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data") / "metadata" / OUTPUT_NAMESPACE,
        help="Census bundle directory (default: data/metadata/final_evaluation)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing census bundle")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for name, path in write_outputs(args.source, args.output, args.overwrite).items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
