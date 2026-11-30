"""Audited grouped-v3 Linear SVM training support for ProduceVision360.

The module deliberately contains no notebook state.  The companion notebook passes a
frozen settings dictionary to :func:`configure`, then calls the public stage functions.
Official Test is never resolved or read.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import time
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, PredefinedSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


CFG: dict[str, Any] = {}


def configure(settings: dict[str, Any], code_sha256: str) -> None:
    required = {
        "ROOT", "WORKFLOW", "STORE", "PROTOCOL", "MEMBER_ID", "MODEL_KEY",
        "RUN_TAG", "SEED", "N_CLASSES", "HOG", "HSV", "N_TRAIN", "N_VAL",
        "FOLD_COUNTS", "CANDIDATES", "MAX_ITER", "TOL", "SEARCH_N_JOBS",
    }
    missing = required - settings.keys()
    if missing:
        raise KeyError(f"Missing settings: {sorted(missing)}")
    CFG.clear()
    CFG.update(settings)
    CFG["CODE_SHA256"] = code_sha256


class FeatureSlice(TransformerMixin, BaseEstimator):
    """Clone-safe feature selector used inside the fitted sklearn Pipeline."""

    def __init__(self, modality: str = "combined", hog: int = 4356, hsv: int = 512):
        self.modality = modality
        self.hog = hog
        self.hsv = hsv

    def fit(self, X, y=None):
        expected = int(self.hog) + int(self.hsv)
        if X.ndim != 2 or X.shape[1] != expected:
            raise ValueError(f"Expected (*, {expected}) features, received {X.shape}")
        if self.modality not in {"hog", "hsv", "combined"}:
            raise ValueError(f"Unsupported modality: {self.modality}")
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        if self.modality == "hog":
            return X[:, :int(self.hog)]
        if self.modality == "hsv":
            return X[:, int(self.hog):int(self.hog) + int(self.hsv)]
        return X[:, :int(self.hog) + int(self.hsv)]


class ConvergenceCheckedLinearSVC(ClassifierMixin, BaseEstimator):
    """LinearSVC wrapper that makes a non-converged CV fit ineligible."""

    def __init__(self, candidate_id: str = "unset", C: float = 1.0,
                 class_weight=None, dual: str | bool = "auto",
                 loss: str = "squared_hinge", tol: float = 1e-4,
                 max_iter: int = 1000, random_state: int | None = None,
                 raise_on_nonconvergence: bool = True):
        self.candidate_id = candidate_id
        self.C = C
        self.class_weight = class_weight
        self.dual = dual
        self.loss = loss
        self.tol = tol
        self.max_iter = max_iter
        self.random_state = random_state
        self.raise_on_nonconvergence = raise_on_nonconvergence

    def fit(self, X, y):
        estimator = LinearSVC(
            C=self.C, class_weight=self.class_weight, dual=self.dual,
            loss=self.loss, tol=self.tol, max_iter=self.max_iter,
            random_state=self.random_state,
        )
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(X, y)
        iterations = int(np.max(np.atleast_1d(estimator.n_iter_)))
        warned = any(issubclass(item.category, ConvergenceWarning) for item in captured)
        self.converged_ = not warned and iterations < int(self.max_iter)
        if not self.converged_ and self.raise_on_nonconvergence:
            raise RuntimeError(
                f"{self.candidate_id} did not converge: iterations={iterations}, "
                f"max_iter={self.max_iter}, warning={warned}"
            )
        self.estimator_ = estimator
        self.classes_ = estimator.classes_
        self.n_features_in_ = estimator.n_features_in_
        self.iterations_ = iterations
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def decision_function(self, X):
        return self.estimator_.decision_function(X)


def sha256(path: Path, block: int = 2**20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)


def atomic_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(temporary, index=False)
    else:
        frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _root_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(CFG["ROOT"]) / path


def _identity() -> str:
    payload = {
        "member": CFG["MEMBER_ID"], "model": CFG["MODEL_KEY"],
        "store": CFG["STORE"], "protocol": CFG["PROTOCOL"],
        "tag": CFG["RUN_TAG"], "seed": CFG["SEED"],
        "candidates": CFG["CANDIDATES"], "max_iter": CFG["MAX_ITER"],
        "tol": CFG["TOL"], "search_n_jobs": CFG["SEARCH_N_JOBS"],
        "search": "checkpointed GridSearchCV with PredefinedSplit",
        "code": CFG["CODE_SHA256"],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def initialize() -> dict[str, Any]:
    """Verify immutable upstream artifacts and construct Training metadata."""
    root = Path(CFG["ROOT"])
    base = root / "results/evaluation" / CFG["WORKFLOW"]
    feature_ready_path = (base / "classical_features_universal" / CFG["STORE"]
                          / CFG["PROTOCOL"] / "CLASSICAL_FEATURES_READY.json")
    protocol_dir = base / "cv_protocol" / CFG["PROTOCOL"]
    protocol_ready_path = protocol_dir / "CV_PROTOCOL_READY.json"
    require(feature_ready_path.is_file(), f"Missing {feature_ready_path}")
    require(protocol_ready_path.is_file(), f"Missing {protocol_ready_path}")
    ready, protocol_ready = read_json(feature_ready_path), read_json(protocol_ready_path)
    require(ready.get("status") == "READY", "Feature store is not READY")
    require(protocol_ready.get("status") == "READY" and
            protocol_ready.get("selection_approved") is True,
            "Grouped protocol is not approved")
    require(protocol_ready.get("official_test_images_accessed") is False,
            "Protocol marker does not guarantee locked Test")
    require(ready.get("store_id") == CFG["STORE"] and
            ready.get("protocol_id") == CFG["PROTOCOL"], "Store/protocol mismatch")
    require([ready.get(k) for k in ("training_originals", "validation_originals", "classes")]
            == [CFG["N_TRAIN"], CFG["N_VAL"], CFG["N_CLASSES"]],
            "Population changed")
    require(ready.get("test_images_decoded") is False and
            ready.get("models_trained") is False and
            ready.get("fitted_preprocessing") is False,
            "Unexpected upstream feature-store state")
    require(sha256(protocol_ready_path) == ready["protocol_marker_sha256"],
            "Protocol marker digest mismatch")

    report_path = _root_path(ready["report"])
    require(sha256(report_path) == ready["report_sha256"], "Feature report digest mismatch")
    report = read_json(report_path)
    feature_dir = _root_path(ready["feature_directory"])
    index_path = _root_path(ready["feature_index"])
    manifest_path = _root_path(ready["protocol_manifest"])
    require(sha256(index_path) == ready["feature_index_sha256"],
            "Feature index digest mismatch")
    require(sha256(manifest_path) == ready["protocol_manifest_sha256"],
            "Protocol manifest digest mismatch")

    index = pd.read_parquet(index_path)
    required = {"row_id", "image_relative_path", "encoded_label", "class_name",
                "group_id", "final_split", "shard", "offset"}
    require(not (required - set(index.columns)), "Feature index schema mismatch")
    require(len(index) == CFG["N_TRAIN"] + CFG["N_VAL"], "Feature index row mismatch")
    require(index["row_id"].is_unique and index["image_relative_path"].is_unique,
            "Feature identities are not unique")
    require(not index["final_split"].eq("Test").any(), "Test rows found in feature store")

    manifest = pd.read_parquet(manifest_path)
    mcols = ["group_id", "encoded_label", "class_name", "cv_fold_id"]
    require(not (set(mcols) - set(manifest.columns)) and manifest["group_id"].is_unique,
            "Protocol manifest schema mismatch")
    train = index[index["final_split"].eq("Training")].merge(
        manifest[mcols], on="group_id", how="left", validate="many_to_one",
        suffixes=("", "_protocol"))
    val = index[index["final_split"].eq("Validation")].copy()
    require(len(train) == CFG["N_TRAIN"] and len(val) == CFG["N_VAL"],
            "Training/Validation population mismatch")
    require(not train["cv_fold_id"].isna().any(), "Training row without approved fold")
    require(train["encoded_label"].eq(train["encoded_label_protocol"]).all(),
            "Protocol labels differ")
    require(train["class_name"].eq(train["class_name_protocol"]).all(),
            "Protocol class names differ")
    train["cv_fold_id"] = train["cv_fold_id"].astype(np.int8)
    train = train.sort_values("row_id", kind="mergesort").reset_index(drop=True)
    val = val.sort_values("row_id", kind="mergesort").reset_index(drop=True)
    counts = train["cv_fold_id"].value_counts().sort_index().tolist()
    require(counts == CFG["FOLD_COUNTS"], f"Fold populations changed: {counts}")
    require(train.groupby("group_id")["cv_fold_id"].nunique().max() == 1,
            "A proxy group crosses folds")
    require(set(train["group_id"]).isdisjoint(val["group_id"]),
            "Training/Validation group overlap")
    require(train["encoded_label"].nunique() == CFG["N_CLASSES"] and
            val["encoded_label"].nunique() == CFG["N_CLASSES"], "Class coverage changed")
    expected_labels = set(range(CFG["N_CLASSES"]))
    require(set(train["encoded_label"].astype(int)) == expected_labels and
            set(val["encoded_label"].astype(int)) == expected_labels,
            "Encoded labels must be contiguous from zero for decision-column alignment")

    run_id = f"{CFG['RUN_TAG']}__build-{_identity()[:12]}"
    run = (base / f"{CFG['MEMBER_ID']}_{CFG['MODEL_KEY']}" / CFG["STORE"]
           / CFG["PROTOCOL"] / run_id)
    if (run / "LINEAR_SVM_READY.json").exists():
        raise RuntimeError(f"Completed run is immutable: {run}. Change RUN_TAG intentionally.")
    run.mkdir(parents=True, exist_ok=True)
    atomic_json(run / "run_config.json", {
        "schema_version": 1, "run_id": run_id, "created_at_utc": utc_now(),
        "workflow_id": CFG["WORKFLOW"], "member_id": CFG["MEMBER_ID"],
        "model_key": CFG["MODEL_KEY"], "store_id": CFG["STORE"],
        "protocol_id": CFG["PROTOCOL"], "code_sha256": CFG["CODE_SHA256"],
        "feature_marker_sha256": sha256(feature_ready_path),
        "protocol_marker_sha256": sha256(protocol_ready_path),
        "candidates": CFG["CANDIDATES"], "test_accessed": False,
        "search": {"implementation": "sklearn.model_selection.GridSearchCV",
                   "cv": "approved PredefinedSplit", "refit": False,
                   "scoring": "macro_f1", "n_jobs": CFG["SEARCH_N_JOBS"],
                   "checkpoint_unit": "preprocessing_family"},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
    })
    return {"run": run, "run_id": run_id, "feature_dir": feature_dir,
            "report": report, "train": train, "validation": val}


def verify_shards(context: dict[str, Any]) -> None:
    """Hash every published feature shard before decoding any numerical data."""
    records = context["report"]["shards"]
    require(len(records) == 68, "Expected 68 feature shards")
    total = 0
    for record in records:
        path = context["feature_dir"] / record["shard"]
        require(path.is_file() and path.stat().st_size == record["bytes"],
                f"Missing or resized shard: {path}")
        require(sha256(path) == record["sha256"], f"Shard digest mismatch: {path}")
        total += int(record["rows"])
    require(total == CFG["N_TRAIN"] + CFG["N_VAL"], "Shard catalog is incomplete")


def _materialize(frame: pd.DataFrame, feature_dir: Path, path: Path) -> np.memmap:
    """Create a local float32 memmap in metadata order with row-level identity checks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.npy")
    matrix = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32,
        shape=(len(frame), CFG["HOG"] + CFG["HSV"]))
    try:
        for shard_name, block in frame.groupby("shard", sort=True):
            block = block.sort_values("offset")
            offsets = block["offset"].to_numpy(dtype=np.int64)
            with np.load(feature_dir / str(shard_name), allow_pickle=False) as shard:
                require(np.array_equal(shard["row_id"][offsets].astype(str),
                                       block["row_id"].astype(str).to_numpy()),
                        f"Row identity mismatch in {shard_name}")
                hog, hsv = shard["hog"][offsets], shard["hsv"][offsets]
                require(hog.shape == (len(block), CFG["HOG"]) and
                        hsv.shape == (len(block), CFG["HSV"]), "Feature shape mismatch")
                require(hog.dtype == np.float16 and hsv.dtype == np.float16 and
                        np.isfinite(hog).all() and np.isfinite(hsv).all(),
                        "Invalid numerical feature values")
                positions = block.index.to_numpy(dtype=np.int64)
                matrix[positions, :CFG["HOG"]] = hog
                matrix[positions, CFG["HOG"]:] = hsv
        matrix.flush()
    finally:
        del matrix
    os.replace(temporary, path)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def load_training(context: dict[str, Any]) -> tuple[np.memmap, np.ndarray]:
    scratch = Path("/content") / "producevision360_svm" / context["run_id"]
    if not Path("/content").exists():
        scratch = Path(CFG["ROOT"]) / ".scratch" / context["run_id"]
    scratch.mkdir(parents=True, exist_ok=True)
    required_bytes = CFG["N_TRAIN"] * (CFG["HOG"] + CFG["HSV"]) * 4 + 2**30
    require(shutil.disk_usage(scratch).free >= required_bytes,
            "Insufficient local disk for Training matrix and preprocessing cache")
    matrix = _materialize(context["train"], context["feature_dir"],
                          scratch / "training_float32.npy")
    context["scratch"] = scratch
    context["X_train"] = matrix
    y = context["train"]["encoded_label"].to_numpy(dtype=np.int32)
    return matrix, y


def _candidate(candidate_id: str) -> dict[str, Any]:
    return next(item for item in CFG["CANDIDATES"] if item["id"] == candidate_id)


def build_pipeline(spec: dict[str, Any]) -> Pipeline:
    select = FeatureSlice(spec["modality"], CFG["HOG"], CFG["HSV"])
    pca: PCA | str = "passthrough"
    if spec["pca"] is not None:
        pca = PCA(n_components=int(spec["pca"]), svd_solver="randomized",
                  iterated_power=3, random_state=CFG["SEED"])
    classifier = ConvergenceCheckedLinearSVC(
        candidate_id=spec["id"], C=float(spec["C"]), class_weight=spec["weight"], dual="auto",
        loss="squared_hinge", tol=CFG["TOL"], max_iter=CFG["MAX_ITER"],
        random_state=CFG["SEED"])
    return Pipeline([("select", select), ("scale", StandardScaler()),
                     ("pca", pca), ("classifier", classifier)])


def _scores(y_true: np.ndarray, y_pred: np.ndarray,
            groups: pd.Series | np.ndarray | None = None) -> dict[str, float]:
    result = {"accuracy": float(accuracy_score(y_true, y_pred)),
              "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
              "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0))}
    if groups is not None:
        group_values = pd.Series(np.asarray(groups).astype(str))
        weights = 1.0 / group_values.map(group_values.value_counts()).to_numpy()
        result["group_weighted_macro_f1"] = float(
            f1_score(y_true, y_pred, average="macro", sample_weight=weights,
                     zero_division=0))
    return result


def _preprocessing_key(spec: dict[str, Any]) -> str:
    pca = "none" if spec["pca"] is None else str(int(spec["pca"]))
    return f"{spec['modality']}__pca_{pca}"


def _grid_entry(spec: dict[str, Any]) -> dict[str, list[Any]]:
    pca: PCA | str = "passthrough"
    if spec["pca"] is not None:
        pca = PCA(n_components=int(spec["pca"]), svd_solver="randomized",
                  iterated_power=3, random_state=CFG["SEED"])
    return {
        "select__modality": [spec["modality"]],
        "pca": [pca],
        "classifier__candidate_id": [spec["id"]],
        "classifier__C": [float(spec["C"])],
        "classifier__class_weight": [spec["weight"]],
        "classifier__raise_on_nonconvergence": [False],
    }


def _jsonable_cv_results(results: dict[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame(results).copy()
    for column in frame.columns:
        if column.startswith("param_"):
            frame[column] = frame[column].map(lambda value: str(value))
    return frame


def _eligible_prediction(estimator: Pipeline, X) -> np.ndarray | None:
    classifier = estimator.named_steps["classifier"]
    if not bool(getattr(classifier, "converged_", False)):
        return None
    return estimator.predict(X)


def _macro_f1_scorer(estimator: Pipeline, X, y) -> float:
    prediction = _eligible_prediction(estimator, X)
    return (np.nan if prediction is None else
            float(f1_score(y, prediction, average="macro", zero_division=0)))


def _weighted_f1_scorer(estimator: Pipeline, X, y) -> float:
    prediction = _eligible_prediction(estimator, X)
    return (np.nan if prediction is None else
            float(f1_score(y, prediction, average="weighted", zero_division=0)))


def _accuracy_scorer(estimator: Pipeline, X, y) -> float:
    prediction = _eligible_prediction(estimator, X)
    return np.nan if prediction is None else float(accuracy_score(y, prediction))


def run_dummy(context: dict[str, Any], y: np.ndarray) -> pd.DataFrame:
    rows = []
    folds = context["train"]["cv_fold_id"].to_numpy()
    for fold in range(5):
        fit, held = folds != fold, folds == fold
        model = DummyClassifier(strategy="prior").fit(np.zeros((fit.sum(), 1)), y[fit])
        rows.append({"candidate": "dummy_prior", "fold": fold,
                     **_scores(y[held], model.predict(np.zeros((held.sum(), 1))),
                               context["train"].loc[held, "group_id"])})
    result = pd.DataFrame(rows)
    atomic_table(result, context["run"] / "dummy_cv.csv")
    return result


def run_search(context: dict[str, Any], X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Run checkpointed GridSearchCV batches on the approved PredefinedSplit."""
    fold_ids = context["train"]["cv_fold_id"].to_numpy()
    splitter = PredefinedSplit(fold_ids)
    splits = list(splitter.split())
    require(len(splits) == 5, "Approved protocol must provide five folds")
    for fit_idx, held_idx in splits:
        require(set(context["train"].iloc[fit_idx]["group_id"]).isdisjoint(
                    context["train"].iloc[held_idx]["group_id"]), "CV group overlap")

    batches: dict[str, list[dict[str, Any]]] = {}
    for spec in CFG["CANDIDATES"]:
        batches.setdefault(_preprocessing_key(spec), []).append(spec)

    raw_frames: list[pd.DataFrame] = []
    for batch_name, specs in batches.items():
        directory = context["run"] / "gridsearch" / batch_name
        results_path = directory / "cv_results.csv"
        marker_path = directory / "GRIDSEARCH_BATCH_COMPLETE.json"
        if marker_path.is_file():
            marker = read_json(marker_path)
            require(results_path.is_file() and sha256(results_path) == marker["cv_results_sha256"],
                    f"GridSearchCV checkpoint mismatch: {batch_name}")
            raw_frames.append(pd.read_csv(results_path))
            print(f"Reused GridSearchCV batch: {batch_name}", flush=True)
            continue

        base = build_pipeline(specs[0])
        search = GridSearchCV(
            estimator=base,
            param_grid=[_grid_entry(spec) for spec in specs],
            scoring={
                "macro_f1": _macro_f1_scorer,
                "accuracy": _accuracy_scorer,
                "weighted_f1": _weighted_f1_scorer,
            },
            cv=splitter,
            refit=False,
            n_jobs=int(CFG["SEARCH_N_JOBS"]),
            pre_dispatch=int(CFG["SEARCH_N_JOBS"]),
            error_score=np.nan,
            return_train_score=False,
            verbose=2,
        )
        search.fit(X, y)
        frame = _jsonable_cv_results(search.cv_results_)
        directory.mkdir(parents=True, exist_ok=True)
        atomic_table(frame, results_path)
        atomic_json(marker_path, {
            "schema_version": 1,
            "status": "COMPLETE",
            "implementation": "sklearn.model_selection.GridSearchCV",
            "batch": batch_name,
            "candidate_ids": [spec["id"] for spec in specs],
            "folds": 5,
            "cv_results_sha256": sha256(results_path),
            "completed_at_utc": utc_now(),
        })
        raw_frames.append(frame)

    raw = pd.concat(raw_frames, ignore_index=True)
    candidate_column = "param_classifier__candidate_id"
    require(candidate_column in raw and raw[candidate_column].nunique() == len(CFG["CANDIDATES"]),
            "GridSearchCV did not return every registered candidate")
    atomic_table(raw, context["run"] / "gridsearch_cv_results.csv")

    rows: list[dict[str, Any]] = []
    for record in raw.to_dict("records"):
        candidate = str(record[candidate_column])
        for fold, (_, held_idx) in enumerate(splits):
            macro = record[f"split{fold}_test_macro_f1"]
            rows.append({
                "candidate": candidate,
                "fold": fold,
                "fit_rows": int(CFG["N_TRAIN"] - len(held_idx)),
                "held_rows": int(len(held_idx)),
                "held_groups": int(context["train"].iloc[held_idx]["group_id"].nunique()),
                "macro_f1": macro,
                "accuracy": record[f"split{fold}_test_accuracy"],
                "weighted_f1": record[f"split{fold}_test_weighted_f1"],
                "converged": bool(pd.notna(macro)),
                "mean_fit_seconds_gridsearch": record["mean_fit_time"],
                "std_fit_seconds_gridsearch": record["std_fit_time"],
            })
    fold_metrics = (pd.DataFrame(rows).sort_values(["candidate", "fold"])
                    .reset_index(drop=True))
    atomic_table(fold_metrics, context["run"] / "cv_fold_metrics.csv")
    return fold_metrics


def select_candidate(context: dict[str, Any], results: pd.DataFrame) -> dict[str, Any]:
    summary = (results.groupby("candidate", as_index=False)
               .agg(folds=("fold", "count"), converged_folds=("converged", "sum"),
                    mean_macro_f1=("macro_f1", "mean"),
                    std_macro_f1=("macro_f1", lambda values: float(np.std(values, ddof=0))),
                    mean_accuracy=("accuracy", "mean"),
                    mean_weighted_f1=("weighted_f1", "mean"),
                    mean_fit_seconds=("mean_fit_seconds_gridsearch", "first"),
                    std_fit_seconds=("std_fit_seconds_gridsearch", "first")))
    eligible = summary[(summary["folds"] == 5) & (summary["converged_folds"] == 5)].copy()
    require(not eligible.empty, "No candidate passed the five-fold convergence gate")
    eligible = eligible.sort_values(["mean_macro_f1", "candidate"],
                                    ascending=[False, True], kind="mergesort")
    winner = str(eligible.iloc[0]["candidate"])
    selected_spec = _candidate(winner)
    fold_ids = context["train"]["cv_fold_id"].to_numpy()
    decision = cross_val_predict(
        build_pipeline(selected_spec), context["X_train"],
        context["train"]["encoded_label"].to_numpy(dtype=np.int32),
        cv=PredefinedSplit(fold_ids), method="decision_function",
        n_jobs=int(CFG["SEARCH_N_JOBS"]),
        pre_dispatch=int(CFG["SEARCH_N_JOBS"]), verbose=2,
    ).astype(np.float32)
    require(decision.shape == (CFG["N_TRAIN"], CFG["N_CLASSES"]),
            f"Unexpected OOF decision shape: {decision.shape}")
    predicted = decision.argmax(axis=1).astype(np.int32)
    oof = context["train"][["row_id", "group_id", "encoded_label", "cv_fold_id"]].copy()
    oof = oof.rename(columns={"encoded_label": "y_true"})
    oof["y_pred"] = predicted
    oof["max_decision"] = decision.max(axis=1)
    pooled_oof = _scores(oof["y_true"].to_numpy(dtype=np.int32),
                         oof["y_pred"].to_numpy(dtype=np.int32), oof["group_id"])
    selection = {"selected": selected_spec,
                 "search_implementation": "checkpointed sklearn GridSearchCV with approved PredefinedSplit",
                 "selection_rule": "highest GridSearchCV mean fold macro F1 among candidates converged on all five folds; candidate id tie-break",
                 "mean_fold_macro_f1": float(eligible.iloc[0]["mean_macro_f1"]),
                 "std_fold_macro_f1": float(eligible.iloc[0]["std_macro_f1"]),
                 "pooled_oof": pooled_oof,
                 "validation_used_for_selection": False, "selected_at_utc": utc_now()}
    atomic_table(summary.sort_values("mean_macro_f1", ascending=False),
                 context["run"] / "candidate_summary.csv")
    atomic_table(oof, context["run"] / "oof_predictions.parquet")
    atomic_json(context["run"] / "selection.json", selection)
    return selection


def fit_final(context: dict[str, Any], X: np.ndarray, y: np.ndarray,
              selection: dict[str, Any]) -> Pipeline:
    path, marker = context["run"] / "model.joblib", context["run"] / "FINAL_FIT.json"
    if marker.is_file():
        record = read_json(marker)
        require(sha256(path) == record["model_sha256"], "Final model digest mismatch")
        return joblib.load(path)
    model = clone(build_pipeline(selection["selected"]))
    started = datetime.now(timezone.utc)
    model.fit(X, y)
    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    estimator = model.named_steps["classifier"]
    iterations = int(estimator.iterations_)
    joblib.dump(model, path, compress=3)
    atomic_json(marker, {"model_sha256": sha256(path), "fit_rows": CFG["N_TRAIN"],
                         "fit_seconds": elapsed, "iterations": iterations,
                         "converged": True,
                         "search_implementation": "sklearn GridSearchCV"})
    return model


def evaluate_validation(context: dict[str, Any], model: Pipeline) -> dict[str, Any]:
    """Open Validation numerical features only after selection and final fitting."""
    X_val = _materialize(context["validation"], context["feature_dir"],
                         context["scratch"] / "validation_float32.npy")
    y_true = context["validation"]["encoded_label"].to_numpy(dtype=np.int32)
    started = time.perf_counter()
    y_pred = model.predict(np.asarray(X_val)).astype(np.int32)
    decision = model.decision_function(np.asarray(X_val)).astype(np.float32)
    seconds = time.perf_counter() - started
    metrics = {"rows": len(y_true), "groups": int(context["validation"]["group_id"].nunique()),
               **_scores(y_true, y_pred, context["validation"]["group_id"]),
               "prediction_seconds": seconds,
               "mean_max_decision": float(decision.max(axis=1).mean()),
               "scores_are_calibrated_probabilities": False}
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(CFG["N_CLASSES"]), zero_division=0)
    names = (context["validation"][["encoded_label", "class_name"]].drop_duplicates()
             .set_index("encoded_label")["class_name"].reindex(range(CFG["N_CLASSES"])))
    per_class = pd.DataFrame({"encoded_label": np.arange(CFG["N_CLASSES"]),
                              "class_name": names.to_numpy(), "precision": precision,
                              "recall": recall, "f1": f1, "images": support})
    atomic_table(per_class, context["run"] / "validation_per_class.csv")
    atomic_table(pd.DataFrame({"row_id": context["validation"]["row_id"],
                               "y_true": y_true, "y_pred": y_pred,
                               "max_decision": decision.max(axis=1)}),
                 context["run"] / "validation_predictions.parquet")
    atomic_json(context["run"] / "validation_metrics.json", metrics)
    return metrics


def finalize(context: dict[str, Any], selection: dict[str, Any],
             validation_metrics: dict[str, Any]) -> dict[str, Any]:
    model_path = context["run"] / "model.joblib"
    summary = {"status": "READY", "workflow_id": CFG["WORKFLOW"],
               "member_id": CFG["MEMBER_ID"], "model_key": CFG["MODEL_KEY"],
               "run_id": context["run_id"], "store_id": CFG["STORE"],
               "protocol_id": CFG["PROTOCOL"], "selected": selection["selected"],
               "cv_mean_macro_f1": selection["mean_fold_macro_f1"],
               "cv_std_macro_f1": selection["std_fold_macro_f1"],
               "validation": validation_metrics, "training_originals": CFG["N_TRAIN"],
               "validation_originals": CFG["N_VAL"], "model_bytes": model_path.stat().st_size,
               "model_sha256": sha256(model_path), "test_images_accessed": False,
               "validation_used_for_selection": False,
               "scores_are_calibrated_probabilities": False,
               "search_implementation": selection["search_implementation"],
               "physical_specimen_independence_certified": False,
               "limitations": ["Proxy groups do not certify physical specimen identity.",
                               "Grouped Validation has historical evaluation exposure.",
                               "LinearSVC decision margins are not calibrated probabilities.",
                               "GridSearchCV is checkpointed by preprocessing family; an interrupted active family is rerun."],
               "completed_at_utc": utc_now()}
    atomic_json(context["run"] / "executive_summary.json", summary)
    model_summary = {
        "schema_version": 1,
        "model": {"key": CFG["MODEL_KEY"], "display_name": "Linear SVM",
                  "family": "classical_linear", "member_id": CFG["MEMBER_ID"],
                  "input_features": "HOG and HSV engineered image features"},
        "dataset": {"training_originals": CFG["N_TRAIN"],
                    "validation_originals": CFG["N_VAL"], "classes": CFG["N_CLASSES"],
                    "grouped_protocol": CFG["PROTOCOL"]},
        "search": {"method": "GridSearchCV", "primary_metric": "five-fold macro F1",
                   "configurations": len(CFG["CANDIDATES"]), "folds": 5,
                   "total_cv_fits": len(CFG["CANDIDATES"]) * 5,
                   "selection_rule": selection["selection_rule"]},
        "selected_hyperparameters": selection["selected"],
        "cv_metrics": {"macro_f1_mean": selection["mean_fold_macro_f1"],
                       "macro_f1_std": selection["std_fold_macro_f1"],
                       "pooled_oof_accuracy": selection["pooled_oof"]["accuracy"],
                       "pooled_oof_macro_f1": selection["pooled_oof"]["macro_f1"],
                       "pooled_oof_weighted_f1": selection["pooled_oof"]["weighted_f1"],
                       "pooled_oof_group_weighted_macro_f1":
                           selection["pooled_oof"]["group_weighted_macro_f1"]},
        "validation_metrics": {key: validation_metrics[key] for key in
            ("accuracy", "macro_f1", "weighted_f1", "group_weighted_macro_f1")},
        "runtime": {"final_fit": read_json(context["run"] / "FINAL_FIT.json"),
                    "validation_prediction_seconds": validation_metrics["prediction_seconds"]},
        "artifact": {"model_path": str(model_path.relative_to(CFG["ROOT"])),
                     "results_path": str(context["run"].relative_to(CFG["ROOT"])),
                     "model_bytes": model_path.stat().st_size},
        "safety": {"validation_used_for_selection": False, "test_images_accessed": False,
                   "physical_specimen_independence_certified": False,
                   "score_note": "LinearSVC decision margins are not calibrated probabilities"},
        "limitations": summary["limitations"],
    }
    atomic_json(context["run"] / "model_summary.json", model_summary)
    atomic_json(context["run"] / "verification_report.json", {
        "schema_version": 1, "status": "VERIFIED", "run_id": context["run_id"],
        "verified_at_utc": utc_now(),
        "checks": {"upstream_readiness_markers": True, "feature_shard_hashes": True,
                   "approved_predefined_folds": True,
                   "training_validation_row_disjoint": True,
                   "training_validation_group_disjoint": True,
                   "all_selected_cv_folds_converged": True,
                   "validation_excluded_from_selection": True,
                   "official_test_locked": True, "final_model_checksum_verified": True,
                   "oof_population_complete": True, "validation_population_complete": True},
        "evidence": {"executive_summary": "executive_summary.json",
                     "model_summary": "model_summary.json", "selection": "selection.json",
                     "validation_metrics": "validation_metrics.json",
                     "candidate_summary": "candidate_summary.csv"},
        "important_qualification": "Proxy groups do not certify physical specimen identity."})
    _create_summary_plots(context, selection, validation_metrics)
    artifacts = {}
    for path in sorted(context["run"].rglob("*")):
        if path.is_file() and path.name != "LINEAR_SVM_READY.json":
            artifacts[str(path.relative_to(context["run"]))] = sha256(path)
    marker = {"schema_version": 1, "status": "READY", "run_id": context["run_id"],
              "selected_candidate": selection["selected"]["id"],
              "artifacts_sha256": artifacts, "test_images_accessed": False,
              "generated_at_utc": utc_now()}
    atomic_json(context["run"] / "LINEAR_SVM_READY.json", marker)
    return summary


def _save_plot(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _create_summary_plots(context: dict[str, Any], selection: dict[str, Any],
                          validation_metrics: dict[str, Any]) -> None:
    """Create the four concise plots embedded by the companion notebook."""
    sns.set_theme(style="whitegrid", context="notebook", palette="colorblind")
    plot_dir = context["run"] / "plots"
    plot_dir.mkdir(exist_ok=True)
    candidates = pd.read_csv(context["run"] / "candidate_summary.csv").sort_values(
        "mean_macro_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.errorbar(candidates["mean_macro_f1"], candidates["candidate"],
                xerr=candidates["std_macro_f1"], fmt="o", capsize=4)
    ax.set(xlabel="Five-fold macro F1 (mean ± population std)", ylabel="Candidate",
           title="Linear SVM GridSearchCV results")
    _save_plot(fig, plot_dir / "01_search_results.png")

    common = ["accuracy", "macro_f1", "weighted_f1", "group_weighted_macro_f1"]
    performance = pd.DataFrame([
        {"population": population, "metric": metric, "value": values[metric]}
        for population, values in (("Pooled OOF", selection["pooled_oof"]),
                                   ("Grouped Validation", validation_metrics))
        for metric in common])
    atomic_table(performance, context["run"] / "performance_summary.csv")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=performance, y="metric", x="value", hue="population", ax=ax)
    ax.set(xlim=(0, 1), title="Selected Linear SVM: OOF and Validation metrics")
    _save_plot(fig, plot_dir / "02_performance_summary.png")

    per_class = pd.read_csv(context["run"] / "validation_per_class.csv").nsmallest(15, "f1")
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=per_class, y="class_name", x="f1", color="steelblue", ax=ax)
    ax.set(xlim=(0, 1), title="15 weakest grouped Validation classes")
    _save_plot(fig, plot_dir / "03_weakest_validation_classes.png")

    predictions = pd.read_parquet(context["run"] / "validation_predictions.parquet")
    names = (context["validation"][["encoded_label", "class_name"]].drop_duplicates()
             .set_index("encoded_label")["class_name"].to_dict())
    errors = predictions[predictions["y_true"] != predictions["y_pred"]]
    pairs = (errors.groupby(["y_true", "y_pred"]).size().rename("count").reset_index()
             .sort_values("count", ascending=False).head(15))
    pairs["actual_class"] = pairs["y_true"].map(names)
    pairs["predicted_class"] = pairs["y_pred"].map(names)
    pairs["pair"] = pairs["actual_class"].astype(str) + " → " + pairs["predicted_class"].astype(str)
    atomic_table(pairs, context["run"] / "validation_confusion_pairs.csv")
    fig, ax = plt.subplots(figsize=(11, 7))
    if len(pairs):
        sns.barplot(data=pairs, y="pair", x="count", color="steelblue", ax=ax)
    else:
        ax.text(.5, .5, "No Validation misclassifications", ha="center", transform=ax.transAxes)
    ax.set_title("Most frequent grouped Validation confusion pairs")
    _save_plot(fig, plot_dir / "04_validation_confusion_pairs.png")


def human_summary_tables(context: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Small presentation tables backed by the published common summary."""
    summary = read_json(context["run"] / "model_summary.json")
    overview = pd.DataFrame([
        ("Model", summary["model"]["display_name"]),
        ("Model family", summary["model"]["family"]),
        ("Input features", summary["model"]["input_features"]),
        ("Search method", summary["search"]["method"]),
        ("Search configurations", summary["search"]["configurations"]),
        ("Total CV fits", summary["search"]["total_cv_fits"]),
        ("Training originals", summary["dataset"]["training_originals"]),
        ("Validation originals", summary["dataset"]["validation_originals"]),
        ("Classes", summary["dataset"]["classes"]),
    ], columns=["Item", "Value"])
    parameters = pd.DataFrame(list(summary["selected_hyperparameters"].items()),
                              columns=["Hyperparameter", "Selected value"])
    cv, val = summary["cv_metrics"], summary["validation_metrics"]
    metrics = pd.DataFrame([
        ("CV macro F1 mean", cv["macro_f1_mean"]),
        ("CV macro F1 std", cv["macro_f1_std"]),
        ("Pooled OOF accuracy", cv["pooled_oof_accuracy"]),
        ("Pooled OOF macro F1", cv["pooled_oof_macro_f1"]),
        ("Validation accuracy", val["accuracy"]),
        ("Validation macro F1", val["macro_f1"]),
        ("Validation weighted F1", val["weighted_f1"]),
        ("Validation group-weighted macro F1", val["group_weighted_macro_f1"]),
    ], columns=["Metric", "Value"])
    metrics["Value"] = metrics["Value"].astype(float).round(6)
    safety = pd.DataFrame([
        ("Validation used for selection", summary["safety"]["validation_used_for_selection"]),
        ("Official Test accessed", summary["safety"]["test_images_accessed"]),
        ("Physical specimen independence certified",
         summary["safety"]["physical_specimen_independence_certified"]),
        ("Score interpretation", summary["safety"]["score_note"]),
    ], columns=["Safety check", "Status"])
    return {"overview": overview, "hyperparameters": parameters,
            "metrics": metrics, "safety": safety}


def key_plot_paths(context: dict[str, Any]) -> list[Path]:
    return sorted((context["run"] / "plots").glob("*.png"))
