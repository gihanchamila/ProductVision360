"""Train and compare grouped-v3 Logistic Regression, Linear SVM, and Random Forest.

The runner consumes Notebook 07's universal HOG/HSV feature store, uses the
approved proxy-group folds, fits preprocessing inside every fold, evaluates on
grouped Validation, and never reads the official Test partition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .evaluation import compute_metrics
from .grouped_features import _group_round_robin
from .training_readiness import sha256_file

WORKFLOW_ID = "final_evaluation_v3_grouped"
MODEL_KEYS = ("logistic_regression", "linear_svm", "random_forest")
MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
    "random_forest": "Random Forest",
}
INDEX_COLUMNS = {
    "row_id", "image_relative_path", "encoded_label", "class_name",
    "group_id", "final_split", "shard", "offset",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)
    return path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def load_config(project_root: Path, config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or project_root / "configs/grouped_training_v3.json"
    config = read_json(path)
    if config.get("workflow_id") != WORKFLOW_ID:
        raise ValueError(f"workflow_id must be {WORKFLOW_ID}")
    folds, budget = int(config.get("n_folds", 0)), int(config.get("images_per_class", 0))
    if folds < 2 or budget < folds:
        raise ValueError("images_per_class must be at least n_folds")
    unknown = set(config.get("models", {})) - set(MODEL_KEYS)
    if unknown:
        raise ValueError(f"Unknown models in configuration: {sorted(unknown)}")
    return config


def verify_inputs(project_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Validate the approved protocol and immutable feature-store gates."""
    protocol_id, store_id = str(config["protocol_id"]), str(config["store_id"])
    protocol_dir = project_root / "results/evaluation" / WORKFLOW_ID / "cv_protocol" / protocol_id
    protocol_ready = read_json(protocol_dir / "CV_PROTOCOL_READY.json")
    if not (protocol_ready.get("status") == "READY"
            and protocol_ready.get("selection_approved") is True
            and protocol_ready.get("official_test_images_accessed") is False):
        raise ValueError("The grouped CV protocol is not approved and Test-locked")

    marker_path = (project_root / "results/evaluation" / WORKFLOW_ID
                   / "classical_features_universal" / store_id / protocol_id
                   / "CLASSICAL_FEATURES_READY.json")
    marker = read_json(marker_path)
    expected = {
        "status": "READY", "workflow_id": WORKFLOW_ID, "store_id": store_id,
        "protocol_id": protocol_id, "test_images_decoded": False,
        "models_trained": False, "fitted_preprocessing": False,
    }
    for key, value in expected.items():
        if marker.get(key) != value:
            raise ValueError(f"Feature readiness mismatch: {key}")

    feature_dir = resolve(project_root, marker["feature_directory"])
    feature_index = resolve(project_root, marker["feature_index"])
    protocol_manifest = resolve(project_root, marker["protocol_manifest"])
    missing = [str(path) for path in (feature_dir, feature_index, protocol_manifest)
               if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing Drive-backed artifacts:\n- " + "\n- ".join(missing))
    if sha256_file(feature_index) != marker["feature_index_sha256"]:
        raise ValueError("Feature-index SHA-256 mismatch")
    if sha256_file(protocol_manifest) != marker["protocol_manifest_sha256"]:
        raise ValueError("CV-protocol manifest SHA-256 mismatch")
    return {"marker": marker, "feature_dir": feature_dir,
            "feature_index": feature_index, "protocol_manifest": protocol_manifest}


def prepare_populations(inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Create the identical balanced, group-diverse population used by every model."""
    index = pd.read_parquet(inputs["feature_index"])
    missing = INDEX_COLUMNS - set(index.columns)
    if missing:
        raise ValueError(f"Feature index is missing: {sorted(missing)}")
    if index["row_id"].duplicated().any() or index["image_relative_path"].duplicated().any():
        raise ValueError("Feature-index identifiers are not unique")
    if index["final_split"].eq("Test").any():
        raise ValueError("Official Test rows exist in the feature store")

    protocol = pd.read_parquet(inputs["protocol_manifest"])
    protocol_columns = ["group_id", "encoded_label", "class_name", "cv_fold_id"]
    if set(protocol_columns) - set(protocol.columns) or protocol["group_id"].duplicated().any():
        raise ValueError("CV-protocol manifest is invalid")
    training = index[index["final_split"].eq("Training")].merge(
        protocol[protocol_columns], on="group_id", how="left", validate="many_to_one",
        suffixes=("", "_protocol"))
    validation = index[index["final_split"].eq("Validation")].copy()
    if training["cv_fold_id"].isna().any():
        raise ValueError("Some Training rows have no approved fold")
    if not training["encoded_label"].eq(training["encoded_label_protocol"]).all():
        raise ValueError("Protocol label mismatch")
    if not training["class_name"].eq(training["class_name_protocol"]).all():
        raise ValueError("Protocol class-name mismatch")
    training["fold_id"] = training["cv_fold_id"].astype(int)
    if training.groupby("group_id")["fold_id"].nunique().max() != 1:
        raise ValueError("A proxy group crosses CV folds")
    if set(training["group_id"]) & set(validation["group_id"]):
        raise ValueError("Training and Validation proxy groups overlap")

    selected: list[pd.DataFrame] = []
    budget, n_folds = int(config["images_per_class"]), int(config["n_folds"])
    for label, class_block in training.groupby("encoded_label", sort=True):
        capacities = class_block.groupby("fold_id").size().reindex(range(n_folds), fill_value=0)
        if (capacities == 0).any() or int(capacities.sum()) < budget:
            raise ValueError(f"Class {label} cannot support the requested grouped budget")
        # Guarantee held-out support in every fold, then distribute the remainder
        # proportionally to the approved fold population using deterministic
        # largest-remainder allocation. Rare folds are never over-requested.
        quotas = np.ones(n_folds, dtype=np.int64)
        remaining = budget - n_folds
        available = capacities.to_numpy(dtype=np.int64) - quotas
        ideal = remaining * available / available.sum()
        extra = np.minimum(np.floor(ideal).astype(np.int64), available)
        quotas += extra
        remaining -= int(extra.sum())
        fractions = ideal - np.floor(ideal)
        while remaining:
            candidates = np.flatnonzero(quotas < capacities.to_numpy(dtype=np.int64))
            if not len(candidates):
                raise ValueError(f"Class {label} budget allocation failed")
            fold = int(candidates[np.argmax(fractions[candidates])])
            quotas[fold] += 1
            fractions[fold] = -1.0
            remaining -= 1
        for fold, quota in enumerate(quotas):
            block = class_block[class_block["fold_id"].eq(fold)]
            selected.append(_group_round_robin(block, int(quota)))
    training = pd.concat(selected, ignore_index=True).sort_values(
        ["encoded_label", "fold_id", "group_id", "image_relative_path"],
        kind="mergesort").reset_index(drop=True)
    classes = int(index["encoded_label"].nunique())
    expected_rows = classes * int(config["images_per_class"])
    if len(training) != expected_rows or training.groupby("encoded_label").size().nunique() != 1:
        raise ValueError("Balanced Training selection failed")
    validation = validation.sort_values("image_relative_path", kind="mergesort").reset_index(drop=True)
    names = (index[["encoded_label", "class_name"]].drop_duplicates()
             .sort_values("encoded_label")["class_name"].tolist())
    if len(names) != classes:
        raise ValueError("Label mapping is not one-to-one")
    return {"training": training, "validation": validation,
            "classes": classes, "class_names": names}


def load_features(feature_dir: Path, rows: pd.DataFrame, feature_set: str) -> np.ndarray:
    """Gather selected rows from universal shards and verify their row IDs."""
    if feature_set not in {"hog", "hog_hsv"}:
        raise ValueError("feature_set must be hog or hog_hsv")
    ordered = rows.reset_index(drop=True).copy()
    ordered["_position"] = np.arange(len(ordered), dtype=np.int64)
    result: np.ndarray | None = None
    for shard_name, block in ordered.groupby("shard", sort=True):
        shard_path = feature_dir / str(shard_name)
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing feature shard: {shard_path}")
        offsets = block["offset"].to_numpy(dtype=np.int64)
        with np.load(shard_path, allow_pickle=False) as shard:
            if not {"hog", "hsv", "row_id"}.issubset(shard.files):
                raise ValueError(f"Invalid shard schema: {shard_path}")
            if not np.array_equal(shard["row_id"][offsets].astype(str),
                                  block["row_id"].astype(str).to_numpy()):
                raise ValueError(f"Shard row identity mismatch: {shard_path}")
            values = shard["hog"][offsets].astype(np.float32)
            if feature_set == "hog_hsv":
                values = np.concatenate(
                    [values, shard["hsv"][offsets].astype(np.float32)], axis=1)
        if result is None:
            result = np.empty((len(ordered), values.shape[1]), dtype=np.float32)
        result[block["_position"].to_numpy(dtype=np.int64)] = values
    if result is None or not np.isfinite(result).all():
        raise ValueError("Loaded features are empty or non-finite")
    return result


def build_pipeline(model_key: str, config: dict[str, Any]) -> Pipeline:
    seed, params = int(config["random_state"]), config["models"][model_key]
    if model_key == "logistic_regression":
        classifier = LogisticRegression(C=float(params["C"]),
                                        max_iter=int(params["max_iter"]), random_state=seed)
    elif model_key == "linear_svm":
        classifier = OneVsRestClassifier(
            LinearSVC(C=float(params["C"]), max_iter=int(params["max_iter"]),
                      tol=float(params["tol"]), random_state=seed), n_jobs=2)
    elif model_key == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=int(params["n_estimators"]), max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params["max_features"], max_samples=float(params["max_samples"]),
            n_jobs=2, random_state=seed)
    else:
        raise KeyError(f"Unsupported model: {model_key}")
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=int(config["pca_components"]),
                    svd_solver="randomized", random_state=seed)),
        ("clf", classifier),
    ])


def model_scores(model: Pipeline, X: np.ndarray) -> np.ndarray:
    method = model.predict_proba if hasattr(model, "predict_proba") else model.decision_function
    return np.asarray(method(X), dtype=np.float32)


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray,
                     class_names: list[str]) -> pd.DataFrame:
    labels = np.arange(len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"encoded_label": labels, "class_name": class_names,
                         "precision": precision, "recall": recall,
                         "f1": f1, "support": support})


def train_model(model_key: str, X_train: np.ndarray, training: pd.DataFrame,
                X_validation: np.ndarray, validation: pd.DataFrame,
                class_names: list[str], config: dict[str, Any],
                output_dir: Path) -> dict[str, Any]:
    """Run grouped CV, final fit, and grouped Validation evaluation."""
    model_dir = output_dir / model_key
    model_dir.mkdir(parents=True, exist_ok=True)
    y_train = training["encoded_label"].to_numpy(dtype=np.int32)
    y_validation = validation["encoded_label"].to_numpy(dtype=np.int32)
    fold_ids = training["fold_id"].to_numpy(dtype=np.int8)
    oof_prediction = np.full(len(training), -1, dtype=np.int32)
    oof_scores = np.full((len(training), len(class_names)), np.nan, dtype=np.float32)
    fold_records: list[dict[str, Any]] = []
    for fold in range(int(config["n_folds"])):
        print(f"[{MODEL_NAMES[model_key]}] CV fold {fold + 1}/{config['n_folds']}", flush=True)
        fit_index, held_index = np.flatnonzero(fold_ids != fold), np.flatnonzero(fold_ids == fold)
        model, started = build_pipeline(model_key, config), time.perf_counter()
        model.fit(X_train[fit_index], y_train[fit_index])
        fit_seconds = time.perf_counter() - started
        prediction, fold_scores = model.predict(X_train[held_index]), model_scores(model, X_train[held_index])
        oof_prediction[held_index], oof_scores[held_index] = prediction, fold_scores
        metrics = compute_metrics(y_train[held_index], prediction, fold_scores,
                                  num_classes=len(class_names))
        record = {"fold": fold, "fit_seconds": fit_seconds, **metrics}
        fold_records.append(record)
        write_json(model_dir / f"fold_{fold}_metrics.json", record)
    if (oof_prediction < 0).any() or not np.isfinite(oof_scores).all():
        raise ValueError("OOF prediction coverage is incomplete")
    oof_metrics = compute_metrics(y_train, oof_prediction, oof_scores,
                                  num_classes=len(class_names))
    np.savez_compressed(model_dir / "oof_predictions.npz",
                        row_id=training["row_id"].astype(str).to_numpy(), y_true=y_train,
                        y_pred=oof_prediction, scores=oof_scores, fold_id=fold_ids)

    print(f"[{MODEL_NAMES[model_key]}] final Training fit", flush=True)
    final_model, started = build_pipeline(model_key, config), time.perf_counter()
    final_model.fit(X_train, y_train)
    final_fit_seconds = time.perf_counter() - started
    print(f"[{MODEL_NAMES[model_key]}] grouped Validation evaluation", flush=True)
    validation_prediction = final_model.predict(X_validation).astype(np.int32)
    validation_scores = model_scores(final_model, X_validation)
    validation_metrics = compute_metrics(
        y_validation, validation_prediction, validation_scores, num_classes=len(class_names))
    np.savez_compressed(model_dir / "validation_predictions.npz",
                        row_id=validation["row_id"].astype(str).to_numpy(),
                        y_true=y_validation, y_pred=validation_prediction,
                        scores=validation_scores)
    per_class_report(y_validation, validation_prediction, class_names).to_csv(
        model_dir / "validation_per_class.csv", index=False)
    model_path = model_dir / "final_model.joblib"
    joblib.dump(final_model, model_path, compress=3)
    for _ in range(3):
        final_model.predict(X_validation[:1])
    count, started = min(256, len(X_validation)), time.perf_counter()
    for row in X_validation[:count]:
        final_model.predict(row.reshape(1, -1))
    latency = (time.perf_counter() - started) * 1000 / count
    fold_f1 = [float(record["macro_f1"]) for record in fold_records]
    summary = {
        "schema_version": 1, "workflow_id": WORKFLOW_ID,
        "run_kind": "reduced_budget_grouped_baseline", "model_key": model_key,
        "model": MODEL_NAMES[model_key], "feature_set": config["feature_set"],
        "training_rows": len(training), "validation_rows": len(validation),
        "classes": len(class_names), "images_per_class": config["images_per_class"],
        "pca_components": config["pca_components"],
        "hyperparameters": config["models"][model_key],
        "cv_macro_f1_mean": float(np.mean(fold_f1)),
        "cv_macro_f1_std": float(np.std(fold_f1)), "oof_metrics": oof_metrics,
        "validation_metrics": validation_metrics, "folds": fold_records,
        "final_fit_seconds": final_fit_seconds,
        "latency_ms_feature_vector_b1": latency,
        "model_size_mb": model_path.stat().st_size / 1_000_000,
        "model_path": str(model_path), "test_accessed": False,
        "generated_at_utc": utc_now(),
    }
    write_json(model_dir / "model_summary.json", summary)
    return summary


def compare_models(summaries: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    rows = [{
        "model_key": item["model_key"], "model": item["model"],
        "cv_macro_f1_mean": item["cv_macro_f1_mean"],
        "cv_macro_f1_std": item["cv_macro_f1_std"],
        "validation_accuracy": item["validation_metrics"]["accuracy"],
        "validation_macro_f1": item["validation_metrics"]["macro_f1"],
        "validation_weighted_f1": item["validation_metrics"]["weighted_f1"],
        "validation_top3_accuracy": item["validation_metrics"]["top3_accuracy"],
        "fit_seconds": item["final_fit_seconds"],
        "latency_ms_feature_vector_b1": item["latency_ms_feature_vector_b1"],
        "model_size_mb": item["model_size_mb"],
    } for item in summaries]
    table = pd.DataFrame(rows).sort_values(
        ["validation_macro_f1", "latency_ms_feature_vector_b1"],
        ascending=[False, True], kind="mergesort").reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    table.to_csv(output_dir / "model_comparison.csv", index=False)
    decision = {
        "schema_version": 1, "workflow_id": WORKFLOW_ID,
        "status": "REDUCED_BUDGET_VALIDATION_COMPARISON",
        "selection_data": "Grouped Validation only; official Test remained locked",
        "primary_metric": "validation_macro_f1",
        "selected_model_key": str(table.iloc[0]["model_key"]),
        "selected_model": str(table.iloc[0]["model"]),
        "validation_macro_f1": float(table.iloc[0]["validation_macro_f1"]),
        "models_compared": len(table), "test_accessed": False,
        "generated_at_utc": utc_now(),
    }
    write_json(output_dir / "comparison_summary.json", decision)
    return decision


def run_training(project_root: Path, model_keys: Sequence[str],
                 config_path: Path | None = None) -> dict[str, Any]:
    project_root = project_root.resolve()
    config = load_config(project_root, config_path)
    invalid = set(model_keys) - set(config["models"])
    if invalid:
        raise ValueError(f"Models not configured: {sorted(invalid)}")
    print("Verifying grouped protocol and feature-store digests...", flush=True)
    inputs = verify_inputs(project_root, config)
    populations = prepare_populations(inputs, config)
    print(
        f"Shared population: {len(populations['training']):,} Training rows, "
        f"{len(populations['validation']):,} Validation rows, "
        f"{populations['classes']} classes",
        flush=True,
    )
    identity = json.dumps({"config": config, "models": list(model_keys),
                           "feature_index": inputs["marker"]["feature_index_sha256"]},
                          sort_keys=True).encode()
    run_id = (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" +
              hashlib.sha256(identity).hexdigest()[:8])
    output_dir = (project_root / "results/evaluation" / WORKFLOW_ID
                  / "classical_models" / run_id)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "run_config.json", {
        "schema_version": 1, "workflow_id": WORKFLOW_ID, "run_id": run_id,
        "protocol_id": config["protocol_id"], "store_id": config["store_id"],
        "feature_index_sha256": inputs["marker"]["feature_index_sha256"],
        "protocol_manifest_sha256": inputs["marker"]["protocol_manifest_sha256"],
        "configuration": config, "models": list(model_keys),
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "test_accessed": False, "started_at_utc": utc_now(),
    })
    populations["training"].to_parquet(output_dir / "training_population.parquet", index=False)
    populations["validation"].to_parquet(output_dir / "validation_population.parquet", index=False)
    print("Loading Training HOG/HSV shards...", flush=True)
    X_train = load_features(inputs["feature_dir"], populations["training"], config["feature_set"])
    print("Loading Validation HOG/HSV shards...", flush=True)
    X_validation = load_features(inputs["feature_dir"], populations["validation"], config["feature_set"])
    summaries = [train_model(key, X_train, populations["training"], X_validation,
                             populations["validation"], populations["class_names"],
                             config, output_dir) for key in model_keys]
    comparison = compare_models(summaries, output_dir)
    complete = {"status": "COMPLETE", "workflow_id": WORKFLOW_ID, "run_id": run_id,
                "output_dir": str(output_dir), "models_trained": list(model_keys),
                "comparison": comparison, "test_accessed": False,
                "completed_at_utc": utc_now()}
    write_json(output_dir / "RUN_COMPLETE.json", complete)
    return complete


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and compare grouped-v3 classical models without Test access.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODEL_KEYS, default=list(MODEL_KEYS))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run_training(args.project_root, args.models, args.config)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
