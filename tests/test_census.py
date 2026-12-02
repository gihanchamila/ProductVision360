"""Focused tests for the read-only dataset census."""

import csv
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image

from producevision360.census import (
    EMBEDDED_MANIFEST,
    census_zip,
    dataset_fingerprint,
    duplicate_report,
    parse_filename,
    stable_sample_id,
    write_outputs,
)


def _jpeg(color: tuple[int, int, int]) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (100, 100), color).save(stream, format="JPEG")
    return stream.getvalue()


def _archive(path: Path) -> Path:
    red, green = _jpeg((255, 0, 0)), _jpeg((0, 255, 0))
    rows = [
        ("Training/Apple/r0_1_100.jpg", "Apple", 0, "Training", red),
        ("Validation/Apple/r0_2_100.jpg", "Apple", 0, "Validation", red),
        ("Test/Pear/not_a_frame.jpg", "Pear", 1, "Test", red),
        ("Training/Pear/r2_3_100.jpg", "Pear", 1, "Training", green),
        ("Test/Pear/r2_4_100.jpg", "Pear", 1, "Test", b"not an image"),
    ]
    manifest = io.StringIO()
    writer = csv.writer(manifest, lineterminator="\n")
    writer.writerow(("image_relative_path", "class_name", "encoded_label", "pipeline_split"))
    for relative, label, encoded, partition, _ in rows:
        writer.writerow((relative, label, encoded, partition))
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr(EMBEDDED_MANIFEST, manifest.getvalue())
        for relative, _, _, _, data in rows:
            archive.writestr(relative, data)
    return path


def test_filename_fields_are_candidates_and_invalid_names_are_safe() -> None:
    parsed = parse_filename("r2_31_100.jpg")
    assert parsed["candidate_rotation_prefix"] == "r2"
    assert parsed["candidate_frame_index"] == 31
    assert parsed["candidate_size_suffix"] == 100
    assert parse_filename("fruit-front.jpg")["filename_pattern"] == "unparsed"


def test_sample_ids_are_stable_and_path_sensitive() -> None:
    first = stable_sample_id("Training/A/1_100.jpg", "abc")
    assert first == stable_sample_id("Training/A/1_100.jpg", "abc")
    assert first != stable_sample_id("Test/A/1_100.jpg", "abc")


def test_inventory_is_complete_ordered_and_read_only(tmp_path: Path) -> None:
    source = _archive(tmp_path / "images.zip")
    before = source.read_bytes()
    manifest = census_zip(source)
    assert len(manifest) == 5
    assert manifest["source_relative_path"].tolist() == sorted(manifest["source_relative_path"])
    assert manifest["sample_id"].nunique() == 5
    assert int((~manifest["image_valid"]).sum()) == 1
    assert manifest.loc[manifest["filename"] == "not_a_frame.jpg", "filename_pattern"].item() == "unparsed"
    assert source.read_bytes() == before


def test_duplicates_include_partition_and_label_conflicts(tmp_path: Path) -> None:
    duplicates = duplicate_report(census_zip(_archive(tmp_path / "images.zip")))
    assert duplicates["sha256"].nunique() == 1
    assert len(duplicates) == 3
    assert duplicates["cross_partition"].all()
    assert duplicates["conflicting_labels"].all()


def test_fingerprint_and_outputs_are_deterministic(tmp_path: Path) -> None:
    source = _archive(tmp_path / "images.zip")
    first_manifest, second_manifest = census_zip(source), census_zip(source)
    pd.testing.assert_frame_equal(first_manifest, second_manifest)
    assert dataset_fingerprint(first_manifest) == dataset_fingerprint(second_manifest)
    first_paths = write_outputs(source, tmp_path / "first")
    second_paths = write_outputs(source, tmp_path / "second")
    pd.testing.assert_frame_equal(
        pd.read_parquet(first_paths["manifest"]),
        pd.read_parquet(second_paths["manifest"]),
    )
    first = json.loads(first_paths["fingerprint"].read_text())["fingerprint"]
    second = json.loads(second_paths["fingerprint"].read_text())["fingerprint"]
    assert first == second


def test_missing_manifest_member_is_retained_as_invalid(tmp_path: Path) -> None:
    source = tmp_path / "missing.zip"
    manifest = (
        "image_relative_path,class_name,encoded_label,pipeline_split\n"
        "Training/Apple/1_100.jpg,Apple,0,Training\n"
    )
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr(EMBEDDED_MANIFEST, manifest)
    row = census_zip(source).iloc[0]
    assert not bool(row["image_valid"])
    assert row["file_size"] == 0
    assert "missing" in row["validation_error"].lower()
