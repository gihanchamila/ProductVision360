from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks" / "rgb_ablation" / "src"))

import rgb_workflow as rgb  # noqa: E402


def _png_bytes(size=(100, 100), colour=(1, 2, 3)):
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="PNG")
    return buffer.getvalue()


def _archive(path: Path, *, size=(100, 100)):
    manifest = pd.DataFrame(
        {
            "image_relative_path": ["Training/A/a.png", "Validation/A/b.png", "Test/A/c.png"],
            "pipeline_split": ["Training", "Validation", "Test"],
            "encoded_label": [0, 0, 0],
        }
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("meta/manifest.csv", manifest.to_csv(index=False))
        archive.writestr("meta/mapping.json", json.dumps({"class_to_index": {"A": 0}}))
        for item in manifest["image_relative_path"]:
            archive.writestr(item, _png_bytes(size))
    return manifest


def test_processed_archive_and_metadata_verification(tmp_path):
    archive = tmp_path / "processed.zip"
    _archive(archive)
    layout = rgb.ArchiveLayout(
        rgb.PREFERRED_ROUTE, "meta/manifest.csv", "meta/mapping.json", (100, 100, 3)
    )
    report = rgb.verify_processed_archive(
        archive,
        layout,
        expected_splits={"Training": 1, "Validation": 1, "Test": 1},
        expected_classes=1,
    )
    assert report["status"] == "verified"
    assert report["images_audited"] == 3


def test_preferred_provenance_summary_is_required(tmp_path):
    archive = tmp_path / "processed.zip"
    _archive(archive)
    layout = rgb.ArchiveLayout(
        rgb.PREFERRED_ROUTE,
        "meta/manifest.csv",
        "meta/mapping.json",
        (100, 100, 3),
        summary_member="meta/stage_summary.json",
    )
    with pytest.raises(ValueError, match="missing provenance summary"):
        rgb.verify_processed_archive(
            archive,
            layout,
            expected_splits={"Training": 1, "Validation": 1, "Test": 1},
            expected_classes=1,
        )


def test_archive_rejects_wrong_resolution(tmp_path):
    archive = tmp_path / "wrong.zip"
    _archive(archive, size=(224, 224))
    layout = rgb.ArchiveLayout(
        rgb.PREFERRED_ROUTE, "meta/manifest.csv", "meta/mapping.json", (100, 100, 3)
    )
    with pytest.raises(ValueError, match="expected RGB"):
        rgb.verify_processed_archive(
            archive,
            layout,
            expected_splits={"Training": 1, "Validation": 1, "Test": 1},
            expected_classes=1,
        )


def test_mapping_and_manifest_comparison_is_exact():
    frame = pd.DataFrame(
        {
            "image_relative_path": ["Training/A/a.png"],
            "pipeline_split": ["Training"],
            "encoded_label": [0],
        }
    )
    assert rgb.compare_mappings({"A": 0}, {"A": 0})["matches"]
    assert rgb.compare_manifests(frame, frame.copy())["matches"]
    changed = frame.copy()
    changed.loc[0, "encoded_label"] = 1
    with pytest.raises(ValueError, match="manifests differ"):
        rgb.compare_manifests(changed, frame)


def test_saved_subset_and_folds_are_verified():
    subset = pd.DataFrame(
        {
            "image_relative_path": [f"Training/C{i % 2}/{i}.png" for i in range(4)],
            "encoded_label": [0, 1, 0, 1],
            "fold_id": [0, 0, 1, 1],
        }
    )
    reference = subset[["image_relative_path", "encoded_label"]].copy()
    reference["pipeline_split"] = "Training"
    result = rgb.verify_train_subset(
        subset,
        reference,
        expected_final_rows=4,
        expected_cv_rows=4,
        expected_folds=2,
        expected_fold_rows=2,
        expected_classes=2,
    )
    assert result["fold_counts"] == {"0": 2, "1": 2}


def test_rgb_flattening_is_uint8_hwc_c_order():
    image = np.zeros(rgb.RGB_SHAPE, dtype=np.uint8)
    image[0, 0] = [10, 20, 30]
    image[0, 1] = [40, 50, 60]
    flat = rgb.flatten_rgb(image)
    assert flat.shape == (30_000,)
    assert flat[:6].tolist() == [10, 20, 30, 40, 50, 60]


def test_route_selection_fails_closed():
    assert rgb.choose_dataset_route(
        {"status": "verified", "identity_matches_v2": True}, None
    ) == rgb.PREFERRED_ROUTE
    assert rgb.choose_dataset_route(None, {"status": "verified"}) == rgb.FALLBACK_ROUTE
    with pytest.raises(RuntimeError, match="no processed RGB source"):
        rgb.choose_dataset_route({"status": "rejected"}, None)


def test_fallback_checksum_matches_committed_v2_metadata():
    metadata = json.loads(
        (ROOT / "data" / "features" / "final_evaluation_v2" / "dataset_info.json").read_text()
    )
    assert (
        metadata["archive_sha256"]["ProduceVision360_group_pipeline_images.zip"]
        == rgb.FALLBACK_SHA256
    )


def test_transformers_fit_only_explicit_training_rows():
    X = np.array([[0, 0], [2, 2], [100, 100]], dtype=np.float32)
    scaler, pcas = rgb.fit_fold_transformers(X, [0, 1], [1])
    np.testing.assert_allclose(scaler.mean_, [1, 1])
    assert pcas[1].svd_solver == "randomized"
    assert pcas[1].random_state == 42


def test_memory_efficient_randomized_pca_matches_canonical_copy():
    generator = np.random.default_rng(42)
    X = generator.normal(size=(16, 30_000)).astype(np.float32)
    report = rgb.randomized_pca_parity(X, components=4)
    assert report["max_abs_projection_difference"] < 1e-4
    assert report["explained_variance_ratio_max_abs_difference"] < 1e-6


def test_optimization_contract_preserves_v2_budgets():
    contract = rgb.optimization_contract()
    assert {key: value["candidate_count"] for key, value in contract["models"].items()} == {
        "logistic_regression": 4,
        "linear_svm": 6,
        "random_forest": 4,
    }
    assert all(
        not model["reuse_historical_v2_winner"] for model in contract["models"].values()
    )
    assert contract["phase1_classifier_training_permitted"] is False


def test_resource_estimate_and_atomic_json(tmp_path):
    estimate = rgb.resource_estimates(2_048)
    assert estimate["uint8_cache_bytes"] == 2_048 * 30_000
    assert estimate["scaled_float32_memmap_bytes"] == 4 * 2_048 * 30_000
    target = rgb.save_json_atomic(estimate, tmp_path / "report.json")
    assert rgb.load_json(target)["features"] == 30_000
    manifest = rgb.artifact_manifest([target], context={"fold": 0, "components": 512})
    assert rgb.verify_artifact_manifest(
        tmp_path, manifest, context={"fold": 0, "components": 512}
    )
    with pytest.raises(ValueError, match="context"):
        rgb.verify_artifact_manifest(tmp_path, manifest, context={"fold": 1})


def test_runtime_extrapolation_is_clearly_labeled():
    report = {
        "matrix_shape": [100, 30_000],
        "conversion_seconds": 1,
        "scaler_fit_seconds": 2,
        "scale_transform_seconds": 3,
        "pca": {"128": {"fit_transform_seconds": 10}},
    }
    result = rgb.extrapolate_from_benchmark(report, 200, folds=5)
    assert result["status"] == "rough_extrapolation_not_measurement"
    assert result["shared_scaler_and_conversion_seconds"] == 60
    assert result["pca_fit_transform_seconds_by_width"]["128"] == 100


def test_phase1_notebook_schema_and_scope():
    notebook = nbformat.read(
        ROOT
        / "notebooks"
        / "rgb_ablation"
        / "notebooks"
        / "00_verify_feasibility.ipynb",
        as_version=4,
    )
    code = "\n".join(
        "".join(cell.source) for cell in notebook.cells if cell.cell_type == "code"
    )
    assert "RUN_FULL_FOLD_PILOT = False" in code
    assert ".fit(" not in code
