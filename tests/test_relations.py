"""Synthetic validation for V3 relationship investigation utilities."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from producevision360.relations import (
    add_image_scores,
    audit_lineage,
    cache_identity,
    calibration_sample,
    combine_candidates,
    decoded_pixel_sha256,
    difference_hash,
    embedding_candidates,
    generate_candidates,
    resume_review,
    save_review,
    stable_pair_id,
    threshold_diagnostics,
    validate_annotations,
)


def _image(color: tuple[int, int, int], *, image_format: str = "PNG") -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(stream, format=image_format)
    return stream.getvalue()


def _manifest() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "sample_id": "a",
            "source_relative_path": "Training/Apple/r0_1_100.jpg",
            "pipeline_partition": "Training",
            "class_label": "Apple",
            "sha256": "same",
            "candidate_rotation_prefix": "r0",
            "candidate_frame_index": 1,
        },
        {
            "sample_id": "b",
            "source_relative_path": "Validation/Apple/r0_3_100.jpg",
            "pipeline_partition": "Validation",
            "class_label": "Apple",
            "sha256": "other-b",
            "candidate_rotation_prefix": "r0",
            "candidate_frame_index": 3,
        },
        {
            "sample_id": "c",
            "source_relative_path": "Test/Pear/not-a-frame.jpg",
            "pipeline_partition": "Test",
            "class_label": "Pear",
            "sha256": "same",
            "candidate_rotation_prefix": None,
            "candidate_frame_index": None,
        },
        {
            "sample_id": "d",
            "source_relative_path": "Test/Apple/r2_20_100.jpg",
            "pipeline_partition": "Test",
            "class_label": "Apple",
            "sha256": "other-d",
            "candidate_rotation_prefix": "r2",
            "candidate_frame_index": 20,
        },
    ])


def test_candidate_generation_is_deterministic_unique_and_cross_partition() -> None:
    first = generate_candidates(_manifest(), frame_window=4)
    second = generate_candidates(_manifest().sample(frac=1, random_state=5), frame_window=4)
    pd.testing.assert_frame_equal(first, second)
    assert first["pair_id"].is_unique
    filename_pair = first.query("sample_id_a == 'a' and sample_id_b == 'b'").iloc[0]
    assert filename_pair["frame_distance"] == 2
    assert bool(filename_pair["cross_partition"])
    duplicate = first.query("sample_id_a == 'a' and sample_id_b == 'c'").iloc[0]
    assert bool(duplicate["cross_class"])
    assert bool(duplicate["exact_byte_match"])


def test_invalid_filename_does_not_create_filename_candidate() -> None:
    pairs = generate_candidates(_manifest(), frame_window=30)
    pair = pairs.query("sample_id_a == 'a' and sample_id_b == 'c'").iloc[0]
    assert pair["candidate_methods"] == "exact_byte"


def test_decoded_hash_ignores_encoding_and_image_scores_decode_once() -> None:
    png = _image((200, 10, 20), image_format="PNG")
    bmp = _image((200, 10, 20), image_format="BMP")
    assert decoded_pixel_sha256(png) == decoded_pixel_sha256(bmp)
    assert difference_hash(png) == difference_hash(bmp)
    pairs = pd.DataFrame([
        {"source_path_a": "a.png", "source_path_b": "b.bmp"},
        {"source_path_a": "a.png", "source_path_b": "c.png"},
    ])
    images = {"a.png": png, "b.bmp": bmp, "c.png": _image((0, 0, 0))}
    calls = []
    scored = add_image_scores(pairs, lambda path: calls.append(path) or images[path])
    assert sorted(calls) == sorted(images)
    assert bool(scored.loc[0, "decoded_pixel_match"])
    assert scored["dhash_distance"].between(0, 64).all()


def test_embedding_retrieval_is_unique_and_aligned() -> None:
    manifest = _manifest().dropna(subset=["candidate_frame_index"]).reset_index(drop=True)
    embeddings = np.array([[1, 0], [0.99, 0.01], [0, 1]], dtype=np.float32)
    pairs = embedding_candidates(manifest, embeddings, neighbors=1)
    assert pairs["pair_id"].is_unique
    assert {"a", "b"} == set(pairs.iloc[0][["sample_id_a", "sample_id_b"]])
    combined = combine_candidates(generate_candidates(_manifest()), pairs)
    assert combined["pair_id"].is_unique
    assert "embedding_cosine" in combined
    with pytest.raises(ValueError, match="aligned"):
        embedding_candidates(manifest, embeddings[:2])


def test_lineage_maps_parents_and_reports_missing_conflicts_and_labels() -> None:
    lineage = pd.DataFrame([
        {
            "class_name": "Apple",
            "source_relative_path": "Apple/r0_1_100.jpg",
            "augmented_relative_path": "Training/Apple/r0_1_100__aug_0000.jpg",
        },
        {
            "class_name": "Pear",
            "source_relative_path": "Pear/missing.jpg",
            "augmented_relative_path": "Training/Pear/missing__aug_0000.jpg",
        },
        {
            "class_name": "Apple",
            "source_relative_path": "Apple/r0_3_100.jpg",
            "augmented_relative_path": "Training/Apple/r0_1_100__aug_0000.jpg",
        },
    ])
    audit, summary = audit_lineage(lineage, _manifest())
    assert summary == {
        "schema_version": 1,
        "records": 3,
        "unique_children": 2,
        "missing_parent_records": 1,
        "conflicting_children": 1,
        "label_mismatches": 1,
    }
    assert audit["parent_sample_id"].notna().sum() == 2


def test_calibration_review_validation_resume_and_thresholds(tmp_path: Path) -> None:
    pairs = generate_candidates(_manifest(), frame_window=4)
    pairs["dhash_distance"] = [0, 10]
    sample = calibration_sample(pairs, target_size=2, random_state=7)
    assert len(sample) == 2
    sample.loc[sample.index[0], "annotation"] = "duplicate"
    sample.loc[sample.index[1], "annotation"] = "different_object"
    assert validate_annotations(sample)["reviewed"] == 2
    output = save_review(sample, tmp_path / "review.csv")
    assert output.is_file()
    restored = resume_review(sample.drop(columns=["annotation", "reviewer_notes"]), output)
    assert restored["annotation"].tolist() == sample["annotation"].tolist()
    diagnostics = threshold_diagnostics(
        sample,
        score_column="dhash_distance",
        thresholds=[0, 5, 10],
        higher_is_related=False,
    )
    assert diagnostics["reviewed_pairs"].eq(2).all()
    assert "recall_on_retrieved_pairs" in diagnostics


def test_annotation_validation_rejects_invalid_labels_and_duplicate_pairs() -> None:
    review = pd.DataFrame({"pair_id": ["x"], "annotation": ["probably"]})
    with pytest.raises(ValueError, match="Unknown"):
        validate_annotations(review)
    review = pd.DataFrame({"pair_id": ["x", "x"], "annotation": ["uncertain", ""]})
    with pytest.raises(ValueError, match="duplicate"):
        validate_annotations(review)


def test_pair_and_cache_identities_are_stable_and_configuration_sensitive() -> None:
    assert stable_pair_id("a", "b") == stable_pair_id("b", "a")
    first = cache_identity("manifest", {"model": "MobileNetV2", "size": 224})
    assert first == cache_identity("manifest", {"size": 224, "model": "MobileNetV2"})
    assert first != cache_identity("changed", {"model": "MobileNetV2", "size": 224})
