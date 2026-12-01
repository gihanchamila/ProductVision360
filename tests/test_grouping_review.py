from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from producevision360.grouping_review import (
    generate_review_package,
    reviewer_package_text,
    select_review_cases,
    verify_review_package,
)
from producevision360.review_agreement import (
    analyze_reviewer_agreement,
    linearly_weighted_kappa,
    validate_reviewer_forms,
)
from producevision360.phase1d_review import require_mandatory_boolean_checks


def _metadata() -> pd.DataFrame:
    rows = []
    for index in range(8):
        rows.append(
            {
                "row_id": f"row-{index}",
                "image_relative_path": f"Training/class/image-{index}.jpg",
                "encoded_label": index // 4,
                "dhash": "0000000000000000",
                "sequence_id": f"sequence-{index // 2}",
                "frame_number": index,
                "final_split": "Training",
            }
        )
    return pd.DataFrame(rows)


def _cases() -> tuple[list[dict[str, object]], dict[str, object]]:
    cases = [
        {
            "pair_id": "pv1d-opaque-a",
            "hidden_stratum": "bridge_edge",
            "left_row_id": "private-row-a",
            "right_row_id": "private-row-b",
            "left_path": "Training/class/a.jpg",
            "right_path": "Validation/class/b.jpg",
            "label": 7,
            "cosine_similarity": 0.981,
            "dhash_hamming": 1,
            "component_id": "private-component",
            "component_size": 4,
            "component_band": "01-10",
            "cosine_band": "0980-0985",
        },
        {
            "pair_id": "pv1d-opaque-b",
            "hidden_stratum": "direct_accepted_edge",
            "left_row_id": "private-row-c",
            "right_row_id": "private-row-d",
            "left_path": "Training/class/c.jpg",
            "right_path": "Validation/class/d.jpg",
            "label": 8,
            "cosine_similarity": 0.99,
            "dhash_hamming": 0,
            "component_id": "private-component-2",
            "component_size": 2,
            "component_band": "01-10",
            "cosine_band": "0985-plus",
        },
        {
            "pair_id": "pv1d-opaque-c",
            "hidden_stratum": "direct_accepted_edge",
            "left_row_id": "private-row-e",
            "right_row_id": "private-row-f",
            "left_path": "Training/class/e.jpg",
            "right_path": "Validation/class/f.jpg",
            "label": 9,
            "cosine_similarity": 0.992,
            "dhash_hamming": 1,
            "component_id": "private-component-3",
            "component_size": 3,
            "component_band": "01-10",
            "cosine_band": "0985-plus",
        },
    ]
    summary = {
        "plan": {"seed": 20261201},
        "selected_counts": {"bridge_edge": 1, "direct_accepted_edge": 2},
        "total_selected": 3,
    }
    return cases, summary


def _png(color: str = "green") -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (5, 5), color).save(stream, format="PNG")
    return stream.getvalue()


def test_selection_is_deterministic_deduplicated_and_rejects_test_paths() -> None:
    embeddings = np.zeros((8, 1280), dtype=np.float32)
    for index in range(8):
        angle = (index % 4) * 0.15
        embeddings[index, 0] = np.cos(angle)
        embeddings[index, 1] = np.sin(angle)
    first, first_summary = select_review_cases(_metadata(), embeddings, [], [])
    second, second_summary = select_review_cases(_metadata(), embeddings, [], [])
    assert first == second
    assert first_summary == second_summary
    pairs = [{row["left_row_id"], row["right_row_id"]} for row in first]
    assert len({frozenset(pair) for pair in pairs}) == len(pairs)
    bridge_labels = {
        row["label"] for row in first if row["hidden_stratum"] == "bridge_edge"
    }
    assert len(bridge_labels) > 1
    assert all(row["pair_id"].startswith("pv1d-") for row in first)
    assert not any(
        row_id in row["pair_id"]
        for row in first
        for row_id in (row["left_row_id"], row["right_row_id"])
    )
    forbidden = _metadata()
    forbidden.loc[0, "image_relative_path"] = "Test/locked.jpg"
    with pytest.raises(ValueError, match="Test"):
        select_review_cases(forbidden, embeddings, [], [])


def test_generated_reviewer_packages_are_blinded(tmp_path: Path) -> None:
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        paths = (
            "Training/class/a.jpg",
            "Validation/class/b.jpg",
            "Training/class/c.jpg",
            "Validation/class/d.jpg",
            "Training/class/e.jpg",
            "Validation/class/f.jpg",
            "Test/should-never-be-opened.jpg",
        )
        colors = ("red", "yellow", "blue", "green", "purple", "orange", "black")
        for path, color in zip(paths, colors):
            handle.writestr(path, _png(color))
    cases, summary = _cases()
    output = tmp_path / "package"
    completion = generate_review_package(
        cases,
        summary,
        archive_path=archive,
        output_root=output,
        source_artifact_hashes={"bounded": "a" * 64},
    )
    assert completion["status"] == "REVIEW_PACKAGE_READY_HUMAN_REVIEW_PENDING"
    assert verify_review_package(output) == completion
    for reviewer in ("reviewer_1", "reviewer_2"):
        exposed = reviewer_package_text(output, reviewer)
        for secret in ("private-row", "private-component", "cosine", "hidden_stratum"):
            assert secret not in exposed
        assert "Test/" not in exposed
    first_manifest = json.loads(
        (output / "reviewer_1" / "REVIEW_PACKAGE.json").read_text(encoding="utf-8")
    )
    second_manifest = json.loads(
        (output / "reviewer_2" / "REVIEW_PACKAGE.json").read_text(encoding="utf-8")
    )
    assert first_manifest["cases"] != second_manifest["cases"]
    assert (
        output / "reviewer_1" / "assets" / "pv1d-opaque-a_a.png"
    ).read_bytes() != (
        output / "reviewer_2" / "assets" / "pv1d-opaque-a_a.png"
    ).read_bytes()
    tampered = output / "reviewer_1" / "responses.csv"
    tampered.write_text(tampered.read_text(encoding="utf-8") + "tamper", encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_review_package(output)


def _complete_forms(package: Path) -> tuple[Path, Path, Path]:
    key = package / "COORDINATOR_KEY.csv"
    outputs = []
    ratings_by_reviewer = {
        "reviewer_1": {"pv1d-opaque-a": 1, "pv1d-opaque-b": 2, "pv1d-opaque-c": 3},
        "reviewer_2": {"pv1d-opaque-a": 1, "pv1d-opaque-b": 4, "pv1d-opaque-c": 3},
    }
    flags = {
        "pv1d-opaque-a": "no",
        "pv1d-opaque-b": "yes",
        "pv1d-opaque-c": "uncertain",
    }
    for reviewer in ("reviewer_1", "reviewer_2"):
        source = pd.read_csv(package / reviewer / "responses.csv", dtype=str)
        source["rating"] = source["pair_id"].map(ratings_by_reviewer[reviewer])
        source["label_quality_concern"] = source["pair_id"].map(flags)
        target = package / f"completed-{reviewer}.csv"
        source.to_csv(target, index=False, quoting=csv.QUOTE_ALL)
        outputs.append(target)
    return outputs[0], outputs[1], key


def test_agreement_analysis_requires_real_complete_ordinal_forms(tmp_path: Path) -> None:
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for path in (
            "Training/class/a.jpg",
            "Validation/class/b.jpg",
            "Training/class/c.jpg",
            "Validation/class/d.jpg",
            "Training/class/e.jpg",
            "Validation/class/f.jpg",
        ):
            handle.writestr(path, _png())
    cases, summary = _cases()
    package = tmp_path / "package"
    generate_review_package(
        cases,
        summary,
        archive_path=archive,
        output_root=package,
        source_artifact_hashes={"bounded": "a" * 64},
    )
    first, second, key = _complete_forms(package)
    result = analyze_reviewer_agreement(
        first, second, key, tmp_path / "agreement", bootstrap_iterations=20
    )
    assert result["exact_agreement"] == pytest.approx(2 / 3)
    assert result["threshold_approved"] is False
    queue = pd.read_csv(tmp_path / "agreement" / "ADJUDICATION_QUEUE.csv")
    assert len(queue) == 1
    assert np.isfinite(linearly_weighted_kappa([1, 2], [1, 4]))

    invalid = pd.read_csv(first, dtype=str)
    invalid.loc[0, "rating"] = "1.5"
    invalid_path = tmp_path / "invalid.csv"
    invalid.to_csv(invalid_path, index=False)
    with pytest.raises(ValueError, match="whole ordinal"):
        validate_reviewer_forms(invalid_path, second, key)

    incomplete = pd.read_csv(first, dtype=str).iloc[:1]
    incomplete_path = tmp_path / "incomplete.csv"
    incomplete.to_csv(incomplete_path, index=False)
    with pytest.raises(ValueError, match="incomplete"):
        validate_reviewer_forms(incomplete_path, second, key)

    wrong_package = pd.read_csv(first, dtype=str)
    wrong_package["package_id"] = "wrong-package"
    wrong_package_path = tmp_path / "wrong-package.csv"
    wrong_package.to_csv(wrong_package_path, index=False)
    with pytest.raises(ValueError, match="package identity"):
        validate_reviewer_forms(wrong_package_path, second, key)

    same_reviewer = pd.read_csv(second, dtype=str)
    same_reviewer["reviewer_id"] = "reviewer_1"
    same_reviewer_path = tmp_path / "same-reviewer.csv"
    same_reviewer.to_csv(same_reviewer_path, index=False)
    with pytest.raises(ValueError, match="different reviewer"):
        validate_reviewer_forms(first, same_reviewer_path, key)


def test_review_package_rejects_existing_output(tmp_path: Path) -> None:
    output = tmp_path / "existing"
    output.mkdir()
    cases, summary = _cases()
    with pytest.raises(FileExistsError):
        generate_review_package(
            cases,
            summary,
            archive_path=tmp_path / "unused.zip",
            output_root=output,
            source_artifact_hashes={"bounded": "a" * 64},
        )


def test_mandatory_boolean_checks_fail_closed() -> None:
    required = {"manifest_matches", "archive_matches"}
    assert require_mandatory_boolean_checks(
        {"manifest_matches": True, "archive_matches": True}, required
    )
    with pytest.raises(ValueError, match="incomplete"):
        require_mandatory_boolean_checks({}, required)
    with pytest.raises(ValueError, match="non-Boolean"):
        require_mandatory_boolean_checks(
            {"manifest_matches": 1, "archive_matches": True}, required
        )
    assert not require_mandatory_boolean_checks(
        {"manifest_matches": True, "archive_matches": False}, required
    )
