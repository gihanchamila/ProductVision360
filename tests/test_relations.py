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
    audit_metadata_bundle,
    cache_identity,
    calibration_sample,
    combine_candidates,
    decoded_pixel_sha256,
    difference_hash,
    embedding_candidates,
    focused_sequence_review,
    generate_candidates,
    group_support,
    provisional_components,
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


def test_focused_sequence_review_is_small_deterministic_and_resumable() -> None:
    manifest = _manifest()
    pairs = generate_candidates(
        manifest, frame_window=4, include_same_rotation_only=True
    )
    pairs["dhash_distance"] = range(len(pairs))
    first = focused_sequence_review(manifest, pairs, target_size=1)
    first.loc[0, "annotation"] = "same_sequence"
    resumed = focused_sequence_review(
        manifest, pairs, target_size=1, previous=first
    )
    assert len(resumed) == 1
    assert resumed.loc[0, "annotation"] == "same_sequence"
    review = pd.DataFrame({"pair_id": ["x", "x"], "annotation": ["uncertain", ""]})
    with pytest.raises(ValueError, match="duplicate"):
        validate_annotations(review)


def test_pair_and_cache_identities_are_stable_and_configuration_sensitive() -> None:
    assert stable_pair_id("a", "b") == stable_pair_id("b", "a")
    first = cache_identity("manifest", {"model": "MobileNetV2", "size": 224})
    assert first == cache_identity("manifest", {"size": 224, "model": "MobileNetV2"})
    assert first != cache_identity("changed", {"model": "MobileNetV2", "size": 224})


def test_calibration_sample_round_robins_across_classes() -> None:
    rows = []
    for class_name in ("Apple", "Banana", "Cherry"):
        for index in range(4):
            rows.append({
                "pair_id": f"{class_name}-{index}",
                "class_label_a": class_name,
                "class_label_b": class_name,
                "candidate_methods": "filename_neighborhood",
                "cross_partition": True,
                "rotation_a": "r0",
                "rotation_b": "r0",
                "frame_distance": index + 1,
                "dhash_distance": index,
                "exact_byte_match": False,
            })
    sample = calibration_sample(pd.DataFrame(rows), target_size=6, random_state=11)
    assert sample["class_label_a"].value_counts().to_dict() == {
        "Apple": 2, "Banana": 2, "Cherry": 2,
    }


def test_metadata_audit_and_provisional_transitive_components() -> None:
    manifest = _manifest().iloc[:3].copy()
    pairs = pd.DataFrame([
        {
            "pair_id": stable_pair_id("a", "b"),
            "sample_id_a": "a", "sample_id_b": "b",
            "source_path_a": manifest.iloc[0]["source_relative_path"],
            "source_path_b": manifest.iloc[1]["source_relative_path"],
            "class_label_a": "Apple", "class_label_b": "Apple",
            "partition_a": "Training", "partition_b": "Validation",
            "frame_index_a": 1, "frame_index_b": 3, "frame_distance": 2,
            "exact_byte_match": False, "cross_partition": True,
            "cross_class": False, "dhash_distance": 1,
        },
        {
            "pair_id": stable_pair_id("b", "c"),
            "sample_id_a": "b", "sample_id_b": "c",
            "source_path_a": manifest.iloc[1]["source_relative_path"],
            "source_path_b": manifest.iloc[2]["source_relative_path"],
            "class_label_a": "Apple", "class_label_b": "Pear",
            "partition_a": "Validation", "partition_b": "Test",
            "frame_index_a": 3, "frame_index_b": np.nan, "frame_distance": np.nan,
            "exact_byte_match": False, "cross_partition": True,
            "cross_class": True, "dhash_distance": 2,
        },
    ])
    audit = audit_metadata_bundle(manifest, pairs)
    assert audit["missing_pair_endpoints"] == 0
    assert audit["endpoint_metadata_mismatches"] == 0
    groups = provisional_components(manifest, pairs, [True, True], rule_name="test-chain")
    assert groups["provisional_group_id"].nunique() == 1
    assert groups["component_size"].eq(3).all()
    support = group_support(manifest, groups)
    assert support.set_index("class_label").loc["Apple", "groups"] == 1


def test_provisional_components_are_deterministic_and_validate_coverage() -> None:
    manifest = _manifest().iloc[:3].copy()
    pairs = generate_candidates(manifest, frame_window=4)
    first = provisional_components(manifest, pairs, [True] * len(pairs), rule_name="all")
    shuffled_pairs = pairs.sample(frac=1, random_state=5)
    second = provisional_components(
        manifest.sample(frac=1, random_state=4),
        shuffled_pairs,
        [True] * len(shuffled_pairs),
        rule_name="all",
    )
    assert first.set_index("sample_id")["provisional_group_id"].to_dict() == second.set_index(
        "sample_id"
    )["provisional_group_id"].to_dict()
    with pytest.raises(ValueError, match="one boolean"):
        provisional_components(manifest, pairs, [], rule_name="all")
