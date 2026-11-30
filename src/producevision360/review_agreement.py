"""Validation and agreement analysis for completed Phase 1D reviewer forms."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .grouping_review import PUBLIC_RESPONSE_FIELDS
from .phase1b_integrity import atomic_write_json, sha256_file


ALLOWED_RATINGS = {1, 2, 3, 4, 5}
ALLOWED_QUALITY_FLAGS = {"yes", "no", "uncertain"}


def linearly_weighted_kappa(left: Sequence[int], right: Sequence[int]) -> float:
    """Return Cohen's kappa with linear disagreement weights for ratings 1-5."""

    first = np.asarray(left, dtype=np.int64)
    second = np.asarray(right, dtype=np.int64)
    if first.shape != second.shape or first.ndim != 1 or not len(first):
        raise ValueError("Kappa inputs must be equal-length non-empty vectors")
    if not set(first).issubset(ALLOWED_RATINGS) or not set(second).issubset(ALLOWED_RATINGS):
        raise ValueError("Kappa ratings must be integers from 1 through 5")
    confusion = np.zeros((5, 5), dtype=np.float64)
    for a, b in zip(first, second):
        confusion[a - 1, b - 1] += 1.0
    confusion /= confusion.sum()
    weights = np.abs(np.subtract.outer(np.arange(5), np.arange(5))) / 4.0
    observed = float((weights * confusion).sum())
    expected = np.outer(confusion.sum(axis=1), confusion.sum(axis=0))
    expected_disagreement = float((weights * expected).sum())
    if expected_disagreement == 0.0:
        return 1.0 if observed == 0.0 else float("nan")
    return 1.0 - observed / expected_disagreement


def _metrics(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    confusion = np.zeros((5, 5), dtype=np.int64)
    for first, second in zip(left, right):
        confusion[int(first) - 1, int(second) - 1] += 1
    return {
        "pairs": int(len(left)),
        "exact_agreement": float(np.mean(left == right)),
        "within_one_category_agreement": float(np.mean(np.abs(left - right) <= 1)),
        "linearly_weighted_cohen_kappa": float(linearly_weighted_kappa(left, right)),
        "rating_confusion_matrix_rows_reviewer_1_columns_reviewer_2": confusion.tolist(),
    }


def _load_completed_response(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(frame.columns) != PUBLIC_RESPONSE_FIELDS:
        raise ValueError(f"Reviewer response schema is invalid: {path}")
    if frame.empty or frame["pair_id"].duplicated().any():
        raise ValueError(f"Reviewer response pair IDs are empty or duplicated: {path}")
    try:
        numeric_ratings = pd.to_numeric(frame["rating"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(f"Reviewer ratings are incomplete or invalid: {path}") from error
    if not np.equal(numeric_ratings, np.floor(numeric_ratings)).all():
        raise ValueError(f"Reviewer ratings must be whole ordinal categories: {path}")
    ratings = numeric_ratings.astype(int)
    if not set(ratings).issubset(ALLOWED_RATINGS):
        raise ValueError(f"Reviewer ratings must be integers 1-5: {path}")
    if not set(frame["label_quality_concern"]).issubset(ALLOWED_QUALITY_FLAGS):
        raise ValueError(f"Reviewer label-quality flags are incomplete or invalid: {path}")
    frame = frame.copy()
    frame["rating"] = ratings
    return frame


def validate_reviewer_forms(
    reviewer_1_path: str | Path,
    reviewer_2_path: str | Path,
    coordinator_key_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    first = _load_completed_response(reviewer_1_path)
    second = _load_completed_response(reviewer_2_path)
    key = pd.read_csv(coordinator_key_path, dtype=str, keep_default_na=False)
    required_key = {"package_id", "pair_id", "hidden_stratum", "bootstrap_cluster_id"}
    if not required_key.issubset(key.columns) or key.empty or key["pair_id"].duplicated().any():
        raise ValueError("Coordinator key is incomplete or has duplicate pair IDs")
    package_values = set(key["package_id"])
    if len(package_values) != 1:
        raise ValueError("Coordinator key does not contain one package identity")
    package_id = next(iter(package_values))
    if set(first["package_id"]) != {package_id} or set(second["package_id"]) != {package_id}:
        raise ValueError("Reviewer package identity does not match the coordinator key")
    if first["reviewer_id"].nunique() != 1 or second["reviewer_id"].nunique() != 1:
        raise ValueError("Each form must contain exactly one reviewer identity")
    if first["reviewer_id"].iloc[0] == second["reviewer_id"].iloc[0]:
        raise ValueError("Independent forms must have different reviewer identities")
    expected = set(key["pair_id"])
    if set(first["pair_id"]) != expected or set(second["pair_id"]) != expected:
        raise ValueError("Reviewer forms are incomplete or contain unexpected pair IDs")
    first = first.set_index("pair_id").loc[key["pair_id"]].reset_index()
    second = second.set_index("pair_id").loc[key["pair_id"]].reset_index()
    return first, second, key.reset_index(drop=True), package_id


def analyze_reviewer_agreement(
    reviewer_1_path: str | Path,
    reviewer_2_path: str | Path,
    coordinator_key_path: str | Path,
    output_root: str | Path,
    *,
    bootstrap_iterations: int = 2000,
    bootstrap_seed: int = 20261201,
) -> dict[str, Any]:
    """Analyze frozen real forms and prepare—not resolve—an adjudication queue."""

    first, second, key, package_id = validate_reviewer_forms(
        reviewer_1_path, reviewer_2_path, coordinator_key_path
    )
    root = Path(output_root)
    if root.exists():
        raise FileExistsError("Agreement output is immutable; choose a fresh directory")
    root.mkdir(parents=True)
    left = first["rating"].to_numpy(dtype=np.int64)
    right = second["rating"].to_numpy(dtype=np.int64)
    result = _metrics(left, right)

    cluster_values = key["bootstrap_cluster_id"].where(
        key["bootstrap_cluster_id"].ne(""), key["pair_id"]
    )
    clusters = sorted(cluster_values.unique())
    indices_by_cluster = {
        cluster: np.flatnonzero(cluster_values.to_numpy() == cluster) for cluster in clusters
    }
    rng = np.random.default_rng(bootstrap_seed)
    bootstrap = []
    for _ in range(int(bootstrap_iterations)):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        indices = np.concatenate([indices_by_cluster[value] for value in sampled])
        bootstrap.append(linearly_weighted_kappa(left[indices], right[indices]))
    finite = np.asarray([value for value in bootstrap if np.isfinite(value)], dtype=float)
    result["kappa_cluster_bootstrap"] = {
        "resampling_unit": "hidden dependency component/diagnostic cluster",
        "clusters": len(clusters),
        "iterations": int(bootstrap_iterations),
        "seed": int(bootstrap_seed),
        "finite_iterations": int(len(finite)),
        "percentile_95_interval": (
            [float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))]
            if len(finite)
            else None
        ),
        "limitation": (
            "Cluster bootstrap accounts for shared registered components, but may not "
            "capture every dependence caused by repeated images across diagnostic strata."
        ),
    }
    result["label_quality_exact_agreement"] = float(
        np.mean(
            first["label_quality_concern"].to_numpy()
            == second["label_quality_concern"].to_numpy()
        )
    )
    by_stratum = {}
    for stratum, selected in key.groupby("hidden_stratum", sort=True):
        indices = selected.index.to_numpy(dtype=np.int64)
        by_stratum[str(stratum)] = _metrics(left[indices], right[indices])
    result.update(
        {
            "schema_version": 1,
            "status": "AGREEMENT_MEASURED_ADJUDICATION_PENDING",
            "package_id": package_id,
            "reviewer_1": first["reviewer_id"].iloc[0],
            "reviewer_2": second["reviewer_id"].iloc[0],
            "response_sha256": {
                "reviewer_1": sha256_file(reviewer_1_path),
                "reviewer_2": sha256_file(reviewer_2_path),
                "coordinator_key": sha256_file(coordinator_key_path),
            },
            "agreement_by_hidden_stratum": by_stratum,
            "threshold_approved": False,
            "scientific_interpretation": (
                "Agreement measures rating consistency only; it does not prove threshold "
                "correctness or physical-specimen identity."
            ),
        }
    )
    atomic_write_json(root / "REVIEWER_AGREEMENT.json", result)

    queue = key[["package_id", "pair_id", "hidden_stratum"]].copy()
    queue["reviewer_1_rating"] = left
    queue["reviewer_2_rating"] = right
    queue["reviewer_1_label_quality"] = first["label_quality_concern"]
    queue["reviewer_2_label_quality"] = second["label_quality_concern"]
    queue = queue.loc[
        (queue["reviewer_1_rating"] != queue["reviewer_2_rating"])
        | (queue["reviewer_1_label_quality"] != queue["reviewer_2_label_quality"])
    ].copy()
    queue["adjudicated_rating"] = ""
    queue["adjudicated_label_quality"] = ""
    queue["adjudicator_reason"] = ""
    queue.to_csv(root / "ADJUDICATION_QUEUE.csv", index=False, quoting=csv.QUOTE_ALL)
    return result
