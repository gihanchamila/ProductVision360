from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import nbformat
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks" / "rgb_ablation" / "src"))

import rgb_workflow as rgb  # noqa: E402


def _base_context():
    return {
        "archive_sha256": "archive",
        "subset_sha256": "subset",
        "route": rgb.PREFERRED_ROUTE,
        "cv_order_sha256": "cv-order",
        "rgb_shape": [100, 100, 3],
        "flatten_order": "HWC_C",
        "random_state": 42,
    }


def test_ordered_identity_and_fold_boundaries():
    frame = pd.DataFrame(
        {
            "image_relative_path": ["Training/A/0.png", "Training/A/1.png", "Training/A/2.png"],
            "encoded_label": [0, 0, 0],
            "fold_id": [0, 1, 1],
        }
    )
    columns = ("image_relative_path", "encoded_label", "fold_id")
    assert rgb.ordered_frame_sha256(frame, columns) != rgb.ordered_frame_sha256(
        frame.iloc[::-1], columns
    )
    train, valid = rgb.fold_indices(frame["fold_id"], 0, expected_train=2, expected_valid=1)
    assert train.tolist() == [1, 2]
    assert valid.tolist() == [0]


def test_shared_fold_transformations_fit_train_only_and_independent_pcas(tmp_path):
    generator = np.random.default_rng(42)
    cache = generator.integers(0, 255, size=(10, rgb.RGB_WIDTH), dtype=np.uint8)
    rows = pd.DataFrame(
        {
            "image_relative_path": [f"Training/A/{i}.png" for i in range(10)],
            "encoded_label": [i % 2 for i in range(10)],
            "fold_id": [0, 0] + [1] * 8,
        }
    )
    output = tmp_path / "fold_0"
    report = rgb.prepare_fold_transformations(
        cache,
        rows,
        0,
        output,
        base_context=_base_context(),
        component_counts=(2, 3),
        chunk_rows=3,
        expected_train=8,
        expected_valid=2,
    )
    scaler = joblib.load(output / "scaler.joblib")
    np.testing.assert_allclose(scaler.mean_, cache[2:].mean(axis=0), rtol=0, atol=1e-12)
    pca2 = joblib.load(output / "pca2.joblib")
    pca3 = joblib.load(output / "pca3.joblib")
    assert pca2.n_components_ == 2
    assert pca3.n_components_ == 3
    assert pca2 is not pca3
    assert np.load(output / "train_pca2.npy").shape == (8, 2)
    assert np.load(output / "valid_pca3.npy").shape == (2, 3)
    assert report["components"]["2"]["reused_phase1_pilot"] is False


def test_v2_candidates_and_classifier_settings():
    assert [len(rgb.v2_candidates(key)) for key in rgb.MODEL_KEYS] == [4, 6, 4]
    lr = rgb.build_rgb_classifier(
        "logistic_regression", {"pca__n_components": 256, "clf__C": 0.1}
    )
    assert lr.C == 0.1 and lr.max_iter == 1000 and lr.random_state == 42
    svm = rgb.build_rgb_classifier(
        "linear_svm", {"pca__n_components": 512, "clf__estimator__C": 0.01}
    )
    assert svm.estimator.C == 0.01 and svm.estimator.tol == 1e-3 and svm.n_jobs == 2
    assert svm.verbose == 10 and rgb.SVM_CV_BACKEND == "threading"
    forest = rgb.build_rgb_classifier("random_forest", rgb.v2_candidates("random_forest")[0])
    assert forest.max_samples == 0.5 and forest.n_jobs == 2 and forest.random_state == 42


def test_automatic_selection_requires_complete_search():
    table = pd.DataFrame(
        {
            "configuration": [1, 2],
            "params_json": ['{"x": 1}', '{"x": 2}'],
            "mean_test_score": [0.8, 0.8],
            "std_test_score": [0.1, 0.2],
            "cv_folds": [5, 5],
        }
    )
    winner = rgb.select_best_configuration(table, expected_candidates=2)
    assert winner["configuration"] == 1
    incomplete = table.iloc[:1]
    with pytest.raises(ValueError, match="incomplete"):
        rgb.select_best_configuration(incomplete, expected_candidates=2)


def test_projection_parity_rejects_mismatch_without_relaxing_tolerance():
    expected = np.ones((2, 3), dtype=np.float32)
    accepted = rgb.projection_parity_report(expected.copy(), expected)
    rejected = rgb.projection_parity_report(expected + 0.1, expected)
    assert accepted["accepted"] is True
    assert rejected["accepted"] is False
    assert rejected["reason"] if "reason" in rejected else True


def _fake_projection_folds(root: Path):
    generator = np.random.default_rng(7)
    context = {
        **_base_context(),
        "sklearn_version": "test",
        "scaler": "StandardScaler(copy=False)",
        "pca_solver": "randomized",
    }
    for fold in range(5):
        folder = root / f"fold_{fold}"
        folder.mkdir(parents=True)
        y_train = np.array([0, 1] * 4, dtype=np.int32)
        y_valid = np.array([0, 1], dtype=np.int32)
        rows = folder / "rows.npz"
        np.savez_compressed(
            rows,
            train_index=np.arange(8),
            valid_index=np.arange(8, 10),
            y_train=y_train,
            y_valid=y_valid,
            train_path=np.array([f"train/{i}" for i in range(8)]),
            valid_path=np.array([f"valid/{fold}/{i}" for i in range(2)]),
        )
        files = [rows]
        for width in (256, 512):
            train = generator.normal(size=(8, width)).astype(np.float32)
            train[y_train == 1, 0] += 5
            valid = generator.normal(size=(2, width)).astype(np.float32)
            valid[y_valid == 1, 0] += 5
            train_path = folder / f"train_pca{width}.npy"
            valid_path = folder / f"valid_pca{width}.npy"
            np.save(train_path, train)
            np.save(valid_path, valid)
            files.extend([train_path, valid_path])
        fold_context = {**context, "fold": fold}
        manifest = rgb.artifact_manifest(files, context=fold_context)
        rgb.save_json_atomic(manifest, folder / "artifact_manifest.json")


def test_logistic_search_runs_all_candidates_and_selects_automatically(tmp_path):
    transforms = tmp_path / "transforms"
    _fake_projection_folds(transforms)
    table, winner = rgb.run_rgb_search(
        "logistic_regression",
        transforms,
        tmp_path / "results",
        labels=np.array([0, 1]),
        show_progress=False,
    )
    assert len(table) == 4
    assert (table["cv_folds"] == 5).all()
    assert winner["params"] in rgb.v2_candidates("logistic_regression")
    selected = json.loads((tmp_path / "results" / "selected_configuration.json").read_text())
    assert selected["validation_used"] is False
    assert selected["test_used"] is False


def test_logistic_search_reporting_is_cv_only_and_saves_plots(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    transforms = tmp_path / "transforms"
    _fake_projection_folds(transforms)
    output = tmp_path / "evaluation" / "logistic_regression"
    experiments = tmp_path / "experiments"
    table, winner = rgb.run_rgb_search(
        "logistic_regression",
        transforms,
        output,
        labels=np.array([0, 1]),
        show_progress=False,
    )
    summary = rgb.save_rgb_search_summary(
        "logistic_regression", table, winner, output, experiments_dir=experiments
    )
    figures = rgb.plot_logistic_search(table, output)

    assert summary["phase"] == "cross_validation"
    assert summary["validation_used"] is False and summary["test_used"] is False
    assert summary["val_macro_f1"] is None and summary["model_path"] is None
    assert len(list((experiments / "runs").glob("LR-RGB-*.json"))) == 4
    assert {path.name for path in figures} == {
        "cv_search_surface.png",
        "cv_fold_stability.png",
        "cv_fit_time.png",
    }
    assert all(path.is_file() for path in figures)


def test_svm_search_reporting_is_cv_only_and_saves_plots(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    transforms = tmp_path / "transforms"
    _fake_projection_folds(transforms)
    output = tmp_path / "evaluation" / "linear_svm"
    experiments = tmp_path / "experiments"
    table, winner = rgb.run_rgb_search(
        "linear_svm",
        transforms,
        output,
        labels=np.array([0, 1]),
        show_progress=False,
    )
    summary = rgb.save_rgb_search_summary(
        "linear_svm", table, winner, output, experiments_dir=experiments
    )
    figures = rgb.plot_svm_search(table, output)

    assert len(table) == 6
    assert summary["phase"] == "cross_validation"
    assert summary["validation_used"] is False and summary["test_used"] is False
    assert summary["val_macro_f1"] is None and summary["model_path"] is None
    assert len(list((experiments / "runs").glob("SVM-RGB-*.json"))) == 6
    assert {path.name for path in figures} == {
        "cv_search_surface.png",
        "cv_fold_stability.png",
        "cv_fit_time.png",
    }
    assert all(path.is_file() for path in figures)


def test_phase2_notebooks_preserve_execution_and_scope_boundaries():
    names = ("01_shared_pca.ipynb", "02_logistic.ipynb", "03_svm.ipynb", "04_forest.ipynb")
    for name in names:
        notebook = nbformat.read(
            ROOT / "notebooks" / "rgb_ablation" / "notebooks" / name,
            as_version=4,
        )
        code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
        if name != "01_shared_pca.ipynb":
            assert all(
                cell.execution_count is None
                for cell in notebook.cells
                if cell.cell_type == "code"
            )
            assert all(not cell.outputs for cell in notebook.cells if cell.cell_type == "code")
        assert ".fit(" not in code
        assert "SPLIT_VAL" not in code
        assert "SPLIT_TEST" not in code


def test_complete_logistic_notebook_is_single_run_v2_shaped_and_test_locked():
    path = (
        ROOT
        / "notebooks"
        / "rgb_ablation"
        / "notebooks"
        / "IT25100025_Logistic_Regression.ipynb"
    )
    notebook = nbformat.read(path, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    code = "\n".join(cell.source for cell in code_cells)
    markdown = "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "markdown"
    )

    assert all(cell.execution_count is None and not cell.outputs for cell in code_cells)
    for index, cell in enumerate(code_cells):
        compile(cell.source, f"{path.name}:cell-{index}", "exec")

    required = {
        "preprocessing_variants",
        "pca_variants",
        "configurations_trained",
        "selected_hyperparameters",
        "cv_macro_f1_mean",
        "cv_macro_f1_std",
        "val_accuracy",
        "val_macro_f1",
        "val_weighted_f1",
        "val_top3_accuracy",
        "numeric_variant_accuracy",
        "train_seconds",
        "latency_ms_b1",
        "latency_ms_b64",
        "model_size_mb",
        "model_path",
    }
    assert all(f"'{field}'" in code for field in required)
    assert "cv_selection_lock.json" in code
    assert code.index("cv_selection_lock.json") < code.index(
        "pipeline_split'].eq('Validation')"
    )
    assert "build_rgb_memmap(" in code and "show_progress=True" in code
    assert "prepare_fold_transformations(" in code
    assert "missing_folds" in code
    assert "results/evaluation/rgb_ablation/IT25100025_logistic_regression" in code
    assert "models/rgb_ablation/IT25100025_logistic_regression" in code
    assert "data/features/rgb_ablation/IT25100025_logistic_regression" in code
    assert "NOTEBOOK_NAME = 'IT25100025_Logistic_Regression.ipynb'" in code
    assert "Project Validation RGB" in code
    assert "HOG and HOG+HSV" in markdown
    assert "PCA-256 and PCA-512" in markdown
    assert "pipeline_split'].eq('Test')" not in code
    assert "'test_used': False" in code


def test_complete_svm_notebook_is_single_run_v2_shaped_and_test_locked():
    path = (
        ROOT
        / "notebooks"
        / "rgb_ablation"
        / "notebooks"
        / "IT25102112_Linear_SVM.ipynb"
    )
    notebook = nbformat.read(path, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    code = "\n".join(cell.source for cell in code_cells)
    markdown = "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "markdown"
    )

    assert all(cell.execution_count is None and not cell.outputs for cell in code_cells)
    for index, cell in enumerate(code_cells):
        compile(cell.source, f"{path.name}:cell-{index}", "exec")

    required = {
        "preprocessing_variants",
        "pca_variants",
        "configurations_trained",
        "selected_hyperparameters",
        "cv_macro_f1_mean",
        "cv_macro_f1_std",
        "val_accuracy",
        "val_macro_f1",
        "val_weighted_f1",
        "val_top3_accuracy",
        "numeric_variant_accuracy",
        "train_seconds",
        "latency_ms_b1",
        "latency_ms_b64",
        "model_size_mb",
        "model_path",
    }
    assert all(f"'{field}'" in code for field in required)
    assert "expected_candidates=6" in code
    assert "clf__estimator__C" in code
    assert "classifier.decision_function(X_val)" in code
    assert "predict_proba" not in code
    assert "cv_selection_lock.json" in code
    assert code.index("cv_selection_lock.json") < code.index(
        "pipeline_split'].eq('Validation')"
    )
    assert "build_rgb_memmap(" in code and "show_progress=True" in code
    assert "prepare_fold_transformations(" in code
    assert "missing_folds" in code
    assert "results/evaluation/rgb_ablation/IT25102112_linear_svm" in code
    assert "models/rgb_ablation/IT25102112_linear_svm" in code
    assert "data/features/rgb_ablation/IT25102112_linear_svm" in code
    assert "NOTEBOOK_NAME = 'IT25102112_Linear_SVM.ipynb'" in code
    assert "Project Validation RGB" in code
    assert "HOG and HOG+HSV" in markdown
    assert "PCA-256 and PCA-512" in markdown
    assert "pipeline_split'].eq('Test')" not in code
    assert "'test_used': False" in code


def test_complete_forest_notebook_is_single_run_v2_shaped_and_test_locked():
    path = (
        ROOT
        / "notebooks"
        / "rgb_ablation"
        / "notebooks"
        / "IT25101896_Random_Forest.ipynb"
    )
    notebook = nbformat.read(path, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    code = "\n".join(cell.source for cell in code_cells)
    markdown = "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "markdown"
    )

    assert all(cell.execution_count is None and not cell.outputs for cell in code_cells)
    for index, cell in enumerate(code_cells):
        compile(cell.source, f"{path.name}:cell-{index}", "exec")

    required = {
        "preprocessing_variants",
        "pca_variants",
        "forest_variants",
        "configurations_trained",
        "selected_hyperparameters",
        "cv_macro_f1_mean",
        "cv_macro_f1_std",
        "val_accuracy",
        "val_macro_f1",
        "val_weighted_f1",
        "val_top3_accuracy",
        "numeric_variant_accuracy",
        "train_seconds",
        "latency_ms_b1",
        "latency_ms_b64",
        "model_size_mb",
        "tree_node_memory_mb",
        "model_path",
    }
    assert all(f"'{field}'" in code for field in required)
    assert "expected_candidates=4" in code
    assert "clf__n_estimators" in code
    assert "clf__max_depth" in code
    assert "clf__min_samples_leaf" in code
    assert "clf__max_features" in code
    assert "classifier.predict_proba(X_val)" in code
    assert "decision_function" not in code
    assert "final_max_samples = min(20_960, len(y_final))" in code
    assert "max_samples=final_max_samples" in code
    assert "n_jobs=1" in code
    assert "cv_selection_lock.json" in code
    assert code.index("cv_selection_lock.json") < code.index(
        "pipeline_split'].eq('Validation')"
    )
    assert "build_rgb_memmap(" in code and "show_progress=True" in code
    assert "prepare_fold_transformations(" in code
    assert "component_counts=(128,)" in code
    assert "missing_folds" in code
    assert "results/evaluation/rgb_ablation/IT25101896_random_forest" in code
    assert "models/rgb_ablation/IT25101896_random_forest" in code
    assert "data/features/rgb_ablation/IT25101896_random_forest" in code
    assert "NOTEBOOK_NAME = 'IT25101896_Random_Forest.ipynb'" in code
    assert "PCA-128" in markdown
    assert "pipeline_split'].eq('Test')" not in code
    assert "'test_used': False" in code
