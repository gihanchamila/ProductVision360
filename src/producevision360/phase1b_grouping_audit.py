"""Preregistered bounded real-development audit for exact proxy grouping.

Run from the repository root in a supported Colab environment::

    PYTHONPATH=src python -m producevision360.phase1b_grouping_audit \
      --project-root /content/drive/MyDrive/ProduceVision360 \
      --run-id phase1b-YYYYMMDD-team \
      --prepare

Review ``PREREGISTRATION.json`` and ``PREFLIGHT.json``, then execute the immutable run::

    PYTHONPATH=src python -m producevision360.phase1b_grouping_audit \
      --project-root /content/drive/MyDrive/ProduceVision360 \
      --run-id phase1b-YYYYMMDD-team \
      --execute

The command opens only explicitly registered Training/Validation image paths. It does
not list archive members, build a full graph, publish a manifest, or write READY markers.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import shutil
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from . import grouped_protocol as legacy_protocol
from .exact_grouping import (
    AcceptedEdges,
    CandidatePairs,
    bridge_edge_indices,
    component_assignments,
    edge_identity_set,
    enumerate_dhash_candidates,
    graph_diagnostics,
    hamming64_exact,
    normalize_float32_embeddings,
    prepare_rows,
    verify_cosine_edges,
)
from .exact_grouping_oracle import brute_force_oracle, stable_oracle_component_ids
from .grouping_audit_embeddings import (
    DevelopmentSample,
    canonical_json_sha256,
    environment_facts,
    generate_bounded_embedding_artifact,
    sha256_file,
    supported_environment,
    validate_embedding_artifact,
)
from .phase1b_integrity import finalize_and_publish_completion


CONFIG_RELATIVE = Path("configs/grouped_evaluation_v3_exact_phase1b_draft.json")
ORCHESTRATION_RELATIVE = Path(
    "notebooks/03_evaluation/grouped_v3/01B_exact_proxy_grouping_bounded_validation.ipynb"
)
REQUIRED_DEVELOPMENT_COLUMNS = {
    "image_relative_path",
    "encoded_label",
    "group_id",
    "final_split",
    "dhash",
}
CSV_FIELDS = [
    "experiment",
    "algorithm",
    "rows",
    "classes",
    "cosine_threshold",
    "dhash_radius",
    "configured_k",
    "actual_nonself_neighbors",
    "candidate_pairs",
    "accepted_edges",
    "missing_edges",
    "unexpected_edges",
    "component_differences",
    "runtime_seconds",
    "peak_tracemalloc_bytes",
    "status",
    "notes",
]


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _stable_rank(seed: int, value: object) -> str:
    return hashlib.sha256(f"{seed}\x1f{value}".encode("utf-8")).hexdigest()


def _row_identity(frame: pd.DataFrame) -> pd.Series:
    if "row_id" in frame and frame["row_id"].notna().all():
        values = frame["row_id"].astype(str)
    else:
        values = frame["image_relative_path"].astype(str).map(
            lambda value: "development-path-"
            + hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]
        )
    if values.duplicated().any() or values.eq("").any():
        raise ValueError("Development row identities are not unique and non-empty")
    return values


def load_development_manifest(path: Path, config: dict[str, Any]) -> pd.DataFrame:
    """Load a pre-existing development-only table and reject Test evidence."""

    frame = pd.read_csv(path)
    missing = REQUIRED_DEVELOPMENT_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Development manifest is missing columns: {sorted(missing)}")
    paths = frame["image_relative_path"].astype(str).str.replace("\\", "/", regex=False)
    allowed = tuple(config["input"]["allowed_image_prefixes"])
    if not paths.str.startswith(allowed).all():
        raise ValueError("Development manifest contains a forbidden path prefix")
    has_test_path = paths.str.startswith("Test/").any()
    has_test_marker = paths.str.contains("LockedOfficialTest", case=False).any()
    if has_test_path or has_test_marker:
        raise ValueError("Official Test rows are forbidden in the Phase 1B manifest")
    if "source_split" in frame and not frame["source_split"].astype(str).eq("SourceTraining").all():
        raise ValueError("Phase 1B input contains a non-SourceTraining source_split")
    if not frame["final_split"].isin(["Training", "Validation"]).all():
        raise ValueError("Phase 1B input contains a non-development final_split")
    frame = frame.copy()
    frame["image_relative_path"] = paths
    frame["encoded_label"] = pd.to_numeric(frame["encoded_label"], errors="raise").astype(int)
    frame["row_id"] = _row_identity(frame)
    if frame["image_relative_path"].duplicated().any():
        raise ValueError("Development manifest contains duplicate image paths")
    required_rows = int(config["input"]["required_rows"])
    required_classes = int(config["input"]["required_classes"])
    if len(frame) != required_rows or frame["encoded_label"].nunique() != required_classes:
        raise ValueError(
            f"Unexpected development population: {len(frame):,} rows, "
            f"{frame['encoded_label'].nunique()} classes"
        )
    return frame


def select_preregistered_sample(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Select rows using metadata-only rules before new numerical evidence is viewed."""

    settings = config["sample"]
    seed = int(config["random_state"])
    class_rows = frame.groupby("encoded_label").size().rename("rows")
    class_groups = frame.groupby("encoded_label")["group_id"].nunique().rename("groups")
    component_sizes = frame.groupby(["encoded_label", "group_id"]).size().rename("size")
    largest = component_sizes.groupby("encoded_label").max().rename("largest_component")
    summary = pd.concat([class_rows, class_groups, largest], axis=1).reset_index()
    small = set(
        summary.loc[
            summary["rows"] <= int(settings["include_all_classes_with_at_most_rows"]),
            "encoded_label",
        ].astype(int)
    )
    large = summary.loc[~summary["encoded_label"].isin(small)].copy()
    sparse = large.nsmallest(
        int(settings["force_sparse_group_class_count"]), ["groups", "encoded_label"]
    )["encoded_label"].astype(int).tolist()
    component = large.nlargest(
        int(settings["force_large_component_class_count"]),
        ["largest_component", "encoded_label"],
    )["encoded_label"].astype(int).tolist()
    forced = list(dict.fromkeys(sparse + component))
    target = int(settings["larger_class_count"])
    if len(forced) > target:
        raise ValueError("Forced larger-class strata exceed the registered larger-class count")
    remaining = [
        int(value)
        for value in large["encoded_label"]
        if int(value) not in set(forced)
    ]
    remaining.sort(key=lambda value: _stable_rank(seed, value))
    selected_labels = sorted(small | set(forced + remaining[: target - len(forced)]))
    selected = frame.loc[frame["encoded_label"].isin(selected_labels)].copy()
    selected = selected.sort_values(["encoded_label", "row_id"]).reset_index(drop=True)
    if len(selected) > int(settings["maximum_sample_rows"]):
        raise ResourceWarning(
            f"Preregistered sample has {len(selected):,} rows, above the registered limit"
        )
    same_label_pairs = int(
        selected.groupby("encoded_label").size().map(lambda count: count * (count - 1) // 2).sum()
    )
    if same_label_pairs > int(settings["maximum_oracle_same_label_pairs"]):
        raise ResourceWarning(
            f"Preregistered sample has {same_label_pairs:,} same-label oracle pairs, "
            "above the registered limit"
        )
    selected.attrs["selection_summary"] = {
        "rows": len(selected),
        "classes": len(selected_labels),
        "small_classes": len(small),
        "larger_classes": target,
        "selected_labels": selected_labels,
        "forced_sparse_labels": sparse,
        "forced_large_component_labels": component,
        "same_label_oracle_pairs": same_label_pairs,
    }
    return selected


def _sample_object(frame: pd.DataFrame) -> DevelopmentSample:
    return DevelopmentSample(
        tuple(frame["row_id"].astype(str)),
        tuple(frame["image_relative_path"].astype(str)),
        tuple(frame["encoded_label"].astype(int)),
    )


def _measure(call: Callable[[], Any]) -> tuple[Any, float, int]:
    tracemalloc.start()
    started = time.perf_counter()
    try:
        value = call()
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return value, elapsed, int(peak)


def _components_from_groups(row_ids: Sequence[str], groups: Sequence[str]) -> set[frozenset[str]]:
    members: dict[str, set[str]] = {}
    for row_id, group in zip(row_ids, groups):
        members.setdefault(str(group), set()).add(str(row_id))
    return {frozenset(value) for value in members.values()}


@dataclass(frozen=True)
class FixedKResult:
    configured_k: int
    actual_nonself_neighbors: int
    candidate_edges: frozenset[tuple[str, str]]
    accepted_edges: frozenset[tuple[str, str]]
    production_components: frozenset[frozenset[str]] | None


def fixed_k_current_semantics(
    metadata: pd.DataFrame,
    embeddings: np.ndarray,
    configured_k: int,
    cosine_threshold: float,
    hamming_radius: int,
    *,
    call_production: bool,
) -> FixedKResult:
    """Reproduce the exact current sklearn call and optionally call production code."""

    from sklearn.neighbors import NearestNeighbors

    normalized = normalize_float32_embeddings(embeddings, len(metadata))
    candidates: set[tuple[str, str]] = set()
    accepted: set[tuple[str, str]] = set()
    actual_max = 0
    for _, class_rows in metadata.groupby("encoded_label", sort=True):
        indices = class_rows.index.to_numpy(dtype=np.int64)
        count = len(indices)
        if count < 2:
            continue
        requested = min(max(2, int(configured_k) + 1), count - 1)
        distances, neighbors = NearestNeighbors(
            n_neighbors=requested, metric="cosine"
        ).fit(normalized[indices]).kneighbors()
        actual_max = max(actual_max, neighbors.shape[1])
        for local_left in range(count):
            global_left = int(indices[local_left])
            for distance, local_right in zip(distances[local_left], neighbors[local_left]):
                global_right = int(indices[int(local_right)])
                if global_left == global_right:
                    continue
                left_id = str(metadata.at[global_left, "row_id"])
                right_id = str(metadata.at[global_right, "row_id"])
                edge = tuple(sorted((left_id, right_id)))
                candidates.add(edge)
                if (
                    1.0 - float(distance) >= float(cosine_threshold)
                    and hamming64_exact(
                        metadata.at[global_left, "dhash"],
                        metadata.at[global_right, "dhash"],
                    )
                    <= int(hamming_radius)
                ):
                    accepted.add(edge)
    production_components = None
    if call_production:
        settings = {
            "audit": {"nearest_neighbors_per_image": int(configured_k)},
            "proxy_groups": {
                "cosine_similarity_min": float(cosine_threshold),
                "dhash_hamming_max": int(hamming_radius),
                "edge_rule": "both",
            },
        }
        production_groups = legacy_protocol.similarity_groups(
            metadata[["row_id", "image_relative_path", "encoded_label", "dhash"]],
            normalized,
            settings,
        )
        production_components = frozenset(
            _components_from_groups(metadata["row_id"].astype(str), production_groups.astype(str))
        )
    return FixedKResult(
        configured_k=int(configured_k),
        actual_nonself_neighbors=actual_max,
        candidate_edges=frozenset(candidates),
        accepted_edges=frozenset(accepted),
        production_components=production_components,
    )


def _component_difference_count(
    left: set[frozenset[str]] | frozenset[frozenset[str]],
    right: set[frozenset[str]] | frozenset[frozenset[str]],
) -> int:
    return len(set(left).symmetric_difference(set(right)))


def _precision_result(
    rows: Any,
    candidates: CandidatePairs,
    matrix: np.ndarray,
    threshold: float,
    batch_size: int,
    ambiguity_band: float,
) -> tuple[AcceptedEdges, dict[str, Any]]:
    float32_edges = verify_cosine_edges(
        rows,
        candidates,
        matrix,
        threshold,
        batch_size=batch_size,
        ambiguity_band=ambiguity_band,
    )
    roundtrip = matrix.astype(np.float16).astype(np.float32)
    float16_edges = verify_cosine_edges(
        rows,
        candidates,
        roundtrip,
        threshold,
        batch_size=batch_size,
        ambiguity_band=ambiguity_band,
    )
    normalized32 = normalize_float32_embeddings(matrix, len(matrix))
    normalized16 = normalize_float32_embeddings(roundtrip, len(roundtrip))
    left = candidates.left
    right = candidates.right
    canonical32 = normalized32[rows.original_positions]
    canonical16 = normalized16[rows.original_positions]
    cos32 = np.einsum(
        "ij,ij->i", canonical32[left].astype(np.float64), canonical32[right].astype(np.float64)
    )
    cos16 = np.einsum(
        "ij,ij->i", canonical16[left].astype(np.float64), canonical16[right].astype(np.float64)
    )
    error = np.abs(cos32 - cos16)
    float32_set = edge_identity_set(rows, float32_edges)
    float16_set = edge_identity_set(rows, float16_edges)
    summary = {
        "candidate_pairs": len(candidates),
        "absolute_error_quantiles": {
            str(q): float(np.quantile(error, q)) for q in (0.5, 0.9, 0.95, 0.99, 1.0)
        }
        if len(error)
        else {},
        "maximum_absolute_error": float(error.max()) if len(error) else 0.0,
        "near_threshold_pairs_within_1e_5": int((np.abs(cos32 - threshold) <= 1e-5).sum()),
        "threshold_decision_changes": len(float32_set.symmetric_difference(float16_set)),
        "float32_only_edges": len(float32_set - float16_set),
        "float16_only_edges": len(float16_set - float32_set),
    }
    return float16_edges, summary


def _candidate_cosines(
    rows: Any, candidates: CandidatePairs, embeddings: np.ndarray
) -> np.ndarray:
    normalized = normalize_float32_embeddings(embeddings, len(embeddings))
    canonical = normalized[rows.original_positions]
    return np.einsum(
        "ij,ij->i",
        canonical[candidates.left].astype(np.float64),
        canonical[candidates.right].astype(np.float64),
    )


def _cross_label_diagnostics(
    metadata: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    maximum_rows: int,
    seed: int,
    hamming_radius: int,
    cosine_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run a bounded cross-label dataset-quality diagnostic without merging labels."""

    order = sorted(
        range(len(metadata)),
        key=lambda index: _stable_rank(seed, metadata.iloc[index]["row_id"]),
    )[:maximum_rows]
    subset = metadata.iloc[order].reset_index(drop=True)
    matrix = normalize_float32_embeddings(embeddings[np.asarray(order)], len(order))
    candidates = 0
    high_cosine: list[dict[str, Any]] = []
    for left in range(len(subset)):
        for right in range(left + 1, len(subset)):
            if int(subset.at[left, "encoded_label"]) == int(
                subset.at[right, "encoded_label"]
            ):
                continue
            distance = hamming64_exact(subset.at[left, "dhash"], subset.at[right, "dhash"])
            if distance > hamming_radius:
                continue
            candidates += 1
            cosine = float(
                matrix[left].astype(np.float64) @ matrix[right].astype(np.float64)
            )
            if cosine >= cosine_threshold:
                high_cosine.append(
                    {
                        "left_row_id": str(subset.at[left, "row_id"]),
                        "right_row_id": str(subset.at[right, "row_id"]),
                        "left_path": str(subset.at[left, "image_relative_path"]),
                        "right_path": str(subset.at[right, "image_relative_path"]),
                        "left_label": int(subset.at[left, "encoded_label"]),
                        "right_label": int(subset.at[right, "encoded_label"]),
                        "dhash_hamming": distance,
                        "cosine_similarity": cosine,
                    }
                )
    high_cosine.sort(
        key=lambda row: (
            -row["cosine_similarity"],
            row["left_row_id"],
            row["right_row_id"],
        )
    )
    total_pairs = len(subset) * (len(subset) - 1) // 2
    same_label_pairs = int(
        subset.groupby("encoded_label").size().map(lambda size: size * (size - 1) // 2).sum()
    )
    summary = {
        "status": "MEASURED",
        "sample_rows": len(subset),
        "sample_classes": int(subset["encoded_label"].nunique()),
        "different_label_pairs_evaluated": total_pairs - same_label_pairs,
        "dhash_near_candidates": candidates,
        "high_cosine_cases": len(high_cosine),
        "labels_automatically_merged": False,
        "dataset_annotations_modified": False,
    }
    return summary, high_cosine


def _endpoint_diagnostics(
    rows: Any,
    groups: Sequence[str],
    embeddings: np.ndarray,
    *,
    exact_maximum_rows: int,
    sampled_pairs: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Measure minimum sampled endpoint cosine for nontrivial components."""

    normalized = normalize_float32_embeddings(embeddings, len(embeddings))
    canonical = normalized[rows.original_positions]
    members: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        members.setdefault(str(group), []).append(index)
    output: list[dict[str, Any]] = []
    for group, indices in members.items():
        if len(indices) <= 10:
            continue
        if len(indices) <= exact_maximum_rows:
            pairs = list(itertools.combinations(indices, 2))
            mode = "exact_all_endpoint_pairs"
        else:
            group_seed = int(hashlib.sha256(group.encode("utf-8")).hexdigest()[:16], 16)
            rng = np.random.default_rng(group_seed ^ seed)
            local_pairs: set[tuple[int, int]] = set()
            maximum_pairs = len(indices) * (len(indices) - 1) // 2
            target = min(sampled_pairs, maximum_pairs)
            while len(local_pairs) < target:
                selected = rng.choice(len(indices), size=2, replace=False)
                left, right = sorted((int(selected[0]), int(selected[1])))
                local_pairs.add((left, right))
            pairs = [(indices[left], indices[right]) for left, right in sorted(local_pairs)]
            mode = "deterministic_sample"
        values = [
            float(
                canonical[left].astype(np.float64)
                @ canonical[right].astype(np.float64)
            )
            for left, right in pairs
        ]
        minimum_index = int(np.argmin(values))
        left, right = pairs[minimum_index]
        output.append(
            {
                "group_id": group,
                "component_rows": len(indices),
                "mode": mode,
                "endpoint_pairs_evaluated": len(pairs),
                "minimum_endpoint_cosine": values[minimum_index],
                "left_row_id": rows.row_ids[left],
                "right_row_id": rows.row_ids[right],
            }
        )
    return sorted(output, key=lambda row: (-row["component_rows"], row["group_id"]))


def _manual_review_rows(
    metadata: pd.DataFrame,
    rows: Any,
    candidates: CandidatePairs,
    edges: AcceptedEdges,
    groups: Sequence[str],
    embeddings: np.ndarray,
    endpoint_diagnostics: list[dict[str, Any]],
    cross_label_cases: list[dict[str, Any]],
    sequence_cases: list[dict[str, Any]],
    *,
    threshold: float,
    seed: int,
    per_category: int,
) -> pd.DataFrame:
    """Create a deterministic metadata-only blinded review package."""

    metadata_by_id = metadata.set_index("row_id", drop=False)
    records: list[dict[str, Any]] = []

    def add(category: str, left_id: str, right_id: str, cosine: float, hamming: int) -> None:
        left = metadata_by_id.loc[left_id]
        right = metadata_by_id.loc[right_id]
        records.append(
            {
                "review_category": category,
                "left_row_id": left_id,
                "right_row_id": right_id,
                "left_path": left["image_relative_path"],
                "right_path": right["image_relative_path"],
                "left_label": int(left["encoded_label"]),
                "right_label": int(right["encoded_label"]),
                "cosine_similarity": cosine,
                "dhash_hamming": hamming,
                "reviewer_1": "",
                "reviewer_2": "",
                "adjudication": "",
                "notes": "",
            }
        )

    accepted_order = sorted(
        range(len(edges)),
        key=lambda index: _stable_rank(
            seed, f"accepted:{rows.row_ids[edges.left[index]]}:{rows.row_ids[edges.right[index]]}"
        ),
    )[:per_category]
    for index in accepted_order:
        add(
            "direct_accepted_edge",
            rows.row_ids[int(edges.left[index])],
            rows.row_ids[int(edges.right[index])],
            float(edges.cosine[index]),
            int(edges.hamming[index]),
        )

    candidate_cosines = _candidate_cosines(rows, candidates, embeddings)
    accepted_pairs = {(int(left), int(right)) for left, right in zip(edges.left, edges.right)}
    rejected = [
        index
        for index, (left, right) in enumerate(zip(candidates.left, candidates.right))
        if (int(left), int(right)) not in accepted_pairs
        and threshold - 0.005 <= candidate_cosines[index] < threshold
    ]
    rejected.sort(key=lambda index: (threshold - candidate_cosines[index], index))
    for index in rejected[:per_category]:
        add(
            "near_threshold_rejected",
            rows.row_ids[int(candidates.left[index])],
            rows.row_ids[int(candidates.right[index])],
            float(candidate_cosines[index]),
            int(candidates.hamming[index]),
        )

    for index in bridge_edge_indices(rows.size, edges.left, edges.right)[:per_category]:
        add(
            "bridge_edge",
            rows.row_ids[int(edges.left[index])],
            rows.row_ids[int(edges.right[index])],
            float(edges.cosine[index]),
            int(edges.hamming[index]),
        )

    for record in endpoint_diagnostics[:per_category]:
        left_id, right_id = record["left_row_id"], record["right_row_id"]
        add(
            "large_component_endpoints",
            left_id,
            right_id,
            float(record["minimum_endpoint_cosine"]),
            hamming64_exact(
                metadata_by_id.loc[left_id, "dhash"], metadata_by_id.loc[right_id, "dhash"]
            ),
        )

    for record in cross_label_cases[:per_category]:
        add(
            "cross_label_candidate",
            record["left_row_id"],
            record["right_row_id"],
            float(record["cosine_similarity"]),
            int(record["dhash_hamming"]),
        )
    for record in sequence_cases[:per_category]:
        add(
            "sequence_adjacent_cross_partition",
            record["left_row_id"],
            record["right_row_id"],
            float(record["cosine_similarity"]),
            int(record["dhash_hamming"]),
        )
    return pd.DataFrame.from_records(records)


def _sequence_sensitivity(frame: pd.DataFrame, buffers: Sequence[int]) -> list[dict[str, Any]]:
    required = {"sequence_id", "frame_number", "final_split", "encoded_label"}
    if not required.issubset(frame.columns):
        missing = sorted(required - set(frame))
        return [{"status": "BLOCKED", "reason": f"Missing columns: {missing}"}]
    usable = frame.dropna(subset=["frame_number"]).copy()
    usable["frame_number"] = pd.to_numeric(usable["frame_number"], errors="raise").astype(int)
    validation = usable.loc[usable["final_split"].eq("Validation")]
    validation_index = {
        key: np.sort(rows["frame_number"].to_numpy())
        for key, rows in validation.groupby(["encoded_label", "sequence_id"])
    }
    training = usable.loc[usable["final_split"].eq("Training")].copy()
    distances = np.full(len(training), np.iinfo(np.int64).max, dtype=np.int64)
    for offset, (_, row) in enumerate(training.iterrows()):
        values = validation_index.get((int(row["encoded_label"]), row["sequence_id"]))
        if values is None or not len(values):
            continue
        frame_number = int(row["frame_number"])
        position = int(np.searchsorted(values, frame_number))
        choices = []
        if position < len(values):
            choices.append(abs(int(values[position]) - frame_number))
        if position:
            choices.append(abs(int(values[position - 1]) - frame_number))
        distances[offset] = min(choices)
    output = []
    for buffer in buffers:
        excluded = distances <= int(buffer)
        kept = training.loc[~excluded]
        output.append(
            {
                "status": "MEASURED",
                "buffer": int(buffer),
                "training_rows_excluded": int(excluded.sum()),
                "training_rows_remaining": int((~excluded).sum()),
                "classes_remaining": int(kept["encoded_label"].nunique()),
                "proxy_groups_remaining": int(kept["group_id"].nunique()),
                "specimen_independence_certified": False,
            }
        )
    return output


def _sequence_review_cases(
    frame: pd.DataFrame, embeddings: np.ndarray, maximum_cases: int
) -> list[dict[str, Any]]:
    required = {
        "row_id",
        "sequence_id",
        "frame_number",
        "final_split",
        "encoded_label",
        "dhash",
    }
    if not required.issubset(frame.columns):
        return []
    normalized = normalize_float32_embeddings(embeddings, len(frame))
    usable = frame.dropna(subset=["frame_number"]).copy()
    usable["frame_number"] = pd.to_numeric(usable["frame_number"], errors="raise").astype(int)
    validation = usable.loc[usable["final_split"].eq("Validation")]
    lookup = {
        key: rows.sort_values("frame_number")
        for key, rows in validation.groupby(["encoded_label", "sequence_id"])
    }
    index_by_id = {str(row_id): index for index, row_id in enumerate(frame["row_id"])}
    cases: list[dict[str, Any]] = []
    for _, row in usable.loc[usable["final_split"].eq("Training")].iterrows():
        candidates = lookup.get((int(row["encoded_label"]), row["sequence_id"]))
        if candidates is None or candidates.empty:
            continue
        distances = (candidates["frame_number"] - int(row["frame_number"])).abs()
        nearest = candidates.loc[distances.idxmin()]
        left_id, right_id = str(row["row_id"]), str(nearest["row_id"])
        left_index, right_index = index_by_id[left_id], index_by_id[right_id]
        cases.append(
            {
                "left_row_id": left_id,
                "right_row_id": right_id,
                "frame_distance": int(
                    abs(int(row["frame_number"]) - int(nearest["frame_number"]))
                ),
                "cosine_similarity": float(
                    normalized[left_index].astype(np.float64)
                    @ normalized[right_index].astype(np.float64)
                ),
                "dhash_hamming": hamming64_exact(row["dhash"], nearest["dhash"]),
            }
        )
    cases.sort(
        key=lambda value: (
            value["frame_distance"],
            value["left_row_id"],
            value["right_row_id"],
        )
    )
    return cases[:maximum_cases]


def prepare_run(project_root: Path, run_id: str) -> dict[str, Any]:
    config_path = project_root / CONFIG_RELATIVE
    config = _read_json(config_path)
    if config.get("status") != "DRAFT_NOT_APPROVED":
        raise ValueError("Phase 1B configuration must remain an unapproved draft")
    output_root = project_root / config["output"]["relative_root"] / run_id
    if output_root.exists():
        raise FileExistsError(f"Run directory already exists: {output_root}")
    output_root.mkdir(parents=True)
    manifest_path = project_root / config["input"]["development_manifest_relative_path"]
    archive_path = project_root / config["input"]["images_archive_relative_path"]
    facts = environment_facts()
    supported, failures = supported_environment(facts)
    available = {
        "development_manifest": manifest_path.is_file(),
        "images_archive": archive_path.is_file(),
    }
    preflight: dict[str, Any] = {
        "status": "PREFLIGHT_PENDING",
        "run_id": run_id,
        "configuration": str(config_path),
        "configuration_sha256": sha256_file(config_path),
        "environment": facts,
        "environment_supported": supported,
        "environment_failures": failures,
        "available_inputs": available,
        "official_test_images_accessed": False,
        "production_artifacts_modified": False,
    }
    if not available["development_manifest"]:
        preflight["status"] = "BLOCKED_MISSING_DEVELOPMENT_MANIFEST"
        _write_json(output_root / "PREFLIGHT.json", preflight)
        return preflight
    frame = load_development_manifest(manifest_path, config)
    try:
        selected = select_preregistered_sample(frame, config)
    except ResourceWarning as error:
        preflight["status"] = "BLOCKED_RESOURCE_LIMIT"
        preflight["resource_error"] = str(error)
        _write_json(output_root / "PREFLIGHT.json", preflight)
        return preflight
    selection = selected.attrs["selection_summary"]
    selected_path = output_root / "selected_development_rows.csv"
    selected.to_csv(selected_path, index=False)
    preregistration = {
        "schema_version": 2,
        "status": "PREREGISTERED_NOT_EXECUTED",
        "run_id": run_id,
        "configuration": config,
        "configuration_sha256": canonical_json_sha256(config),
        "configuration_file_sha256": sha256_file(project_root / CONFIG_RELATIVE),
        "development_manifest_path": str(manifest_path),
        "development_manifest_sha256": sha256_file(manifest_path),
        "selected_rows_path": str(selected_path),
        "selected_rows_sha256": sha256_file(selected_path),
        "selection": selection,
        "archive_path": str(archive_path),
        "official_test_access_forbidden": True,
        "production_publication_forbidden": True,
        "manual_review_status": "PENDING",
    }
    _write_json(output_root / "PREREGISTRATION.json", preregistration)
    if not available["images_archive"]:
        preflight["status"] = "BLOCKED_MISSING_IMAGES_ARCHIVE"
    elif not supported:
        preflight["status"] = "BLOCKED_UNSUPPORTED_AUDIT_ENVIRONMENT"
    else:
        preflight["status"] = "READY_FOR_REVIEW_BEFORE_EXECUTION"
    preflight["selection"] = selection
    preflight["disk_free_bytes"] = shutil.disk_usage(output_root).free
    _write_json(output_root / "PREFLIGHT.json", preflight)
    return preflight


def execute_run(project_root: Path, run_id: str) -> dict[str, Any]:
    config_path = project_root / CONFIG_RELATIVE
    config = _read_json(config_path)
    output_root = project_root / config["output"]["relative_root"] / run_id
    preflight = _read_json(output_root / "PREFLIGHT.json")
    preregistration = _read_json(output_root / "PREREGISTRATION.json")
    if preflight.get("status") != "READY_FOR_REVIEW_BEFORE_EXECUTION":
        raise RuntimeError(f"Run is not executable: {preflight.get('status')}")
    if preregistration.get("status") != "PREREGISTERED_NOT_EXECUTED":
        raise RuntimeError("Preregistration is missing or has already been executed")
    if canonical_json_sha256(config) != preregistration.get("configuration_sha256"):
        raise ValueError("Canonical configuration changed after preregistration")
    if sha256_file(config_path) != preregistration.get("configuration_file_sha256"):
        raise ValueError("Configuration file bytes changed after preregistration")
    manifest_path = Path(preregistration["development_manifest_path"])
    if sha256_file(manifest_path) != preregistration["development_manifest_sha256"]:
        raise ValueError("Development manifest changed after preregistration")
    selected_path = Path(preregistration["selected_rows_path"])
    if sha256_file(selected_path) != preregistration["selected_rows_sha256"]:
        raise ValueError("Registered sample file changed after preregistration")
    selected = pd.read_csv(selected_path)
    sample = _sample_object(selected)
    artifact = output_root / "bounded_float32_mobilenetv2_embeddings.npz"
    artifact_marker = output_root / "bounded_float32_mobilenetv2_embeddings.json"
    marker = generate_bounded_embedding_artifact(
        preregistration["archive_path"],
        sample,
        artifact,
        artifact_marker,
        dataset_id="ProduceVision360-SourceTraining-bounded-phase1b",
        dataset_manifest_sha256=preregistration["development_manifest_sha256"],
        experiment_config=config,
        configuration_path=config_path,
        orchestration_path=project_root / ORCHESTRATION_RELATIVE,
        batch_size=int(config["embedding"]["batch_size"]),
        progress=print,
    )
    validate_embedding_artifact(artifact, artifact_marker, sample, marker)
    with np.load(artifact, allow_pickle=False) as saved:
        embeddings = saved["embedding"].copy()
        dhashes = saved["dhash"].astype(str)
    metadata = selected.copy()
    metadata["dhash"] = dhashes
    rows = prepare_rows(metadata["row_id"], metadata["encoded_label"], metadata["dhash"])
    edge_settings = config["edge_discovery"]
    primary_cosine = float(edge_settings["provisional_cosine_threshold"])
    primary_radius = int(edge_settings["provisional_dhash_radius"])
    result_rows: list[dict[str, Any]] = []

    def record(**values: Any) -> None:
        result_rows.append({field: values.get(field) for field in CSV_FIELDS})

    candidates, candidate_time, candidate_peak = _measure(
        lambda: enumerate_dhash_candidates(
            rows,
            primary_radius,
            backend=edge_settings["candidate_backend"],
            block_size=int(edge_settings["hamming_block_size"]),
            maximum_pairs=int(edge_settings["maximum_candidate_pairs"]),
            maximum_mask_probes=int(edge_settings["maximum_mask_probes"]),
        )
    )
    exact_edges, edge_time, edge_peak = _measure(
        lambda: verify_cosine_edges(
            rows,
            candidates,
            embeddings,
            primary_cosine,
            batch_size=int(edge_settings["cosine_batch_size"]),
            ambiguity_band=float(edge_settings["cosine_ambiguity_band"]),
        )
    )
    exact_groups = component_assignments(rows, exact_edges)
    exact_components = _components_from_groups(rows.row_ids, exact_groups)
    diagnostics = graph_diagnostics(
        rows,
        candidates,
        exact_edges,
        exact_groups,
        large_component_thresholds=config["graph_diagnostics"]["large_component_thresholds"],
    )

    oracle, oracle_time, oracle_peak = _measure(
        lambda: brute_force_oracle(
            sample.row_ids,
            sample.encoded_labels,
            dhashes,
            embeddings,
            hamming_radius=primary_radius,
            cosine_threshold=primary_cosine,
        )
    )
    exact_set = edge_identity_set(rows, exact_edges)
    missing = set(oracle.edge_identities) - exact_set
    unexpected = exact_set - set(oracle.edge_identities)
    oracle_component_ids = stable_oracle_component_ids(oracle)
    oracle_components = _components_from_groups(
        sample.row_ids, [oracle_component_ids[value] for value in sample.row_ids]
    )
    component_difference = _component_difference_count(exact_components, oracle_components)
    record(
        experiment="candidate_recall",
        algorithm="exact_dhash_first",
        rows=rows.size,
        classes=len(np.unique(rows.labels)),
        cosine_threshold=primary_cosine,
        dhash_radius=primary_radius,
        candidate_pairs=len(candidates),
        accepted_edges=len(exact_edges),
        missing_edges=len(missing),
        unexpected_edges=len(unexpected),
        component_differences=component_difference,
        runtime_seconds=candidate_time + edge_time,
        peak_tracemalloc_bytes=max(candidate_peak, edge_peak),
        status="PASS" if not missing and not unexpected and component_difference == 0 else "FAIL",
        notes=f"backend={candidates.backend}",
    )
    record(
        experiment="candidate_recall",
        algorithm="independent_bruteforce_oracle",
        rows=rows.size,
        classes=len(np.unique(rows.labels)),
        cosine_threshold=primary_cosine,
        dhash_radius=primary_radius,
        candidate_pairs=oracle.dhash_candidates,
        accepted_edges=len(oracle.edge_identities),
        missing_edges=0,
        unexpected_edges=0,
        component_differences=0,
        runtime_seconds=oracle_time,
        peak_tracemalloc_bytes=oracle_peak,
        status="REFERENCE",
        notes=f"same-label pairs evaluated={oracle.evaluated_pairs}",
    )

    fixed_k_reports = []
    for configured_k in edge_settings["fixed_k_configuration_grid"]:
        fixed, elapsed, peak = _measure(
            lambda configured_k=configured_k: fixed_k_current_semantics(
                metadata.reset_index(drop=True),
                embeddings,
                int(configured_k),
                primary_cosine,
                primary_radius,
                call_production=int(configured_k) == 5,
            )
        )
        fixed_missing = set(oracle.edge_identities) - set(fixed.accepted_edges)
        fixed_unexpected = set(fixed.accepted_edges) - set(oracle.edge_identities)
        production_difference = None
        if fixed.production_components is not None:
            production_difference = _component_difference_count(
                fixed.production_components, oracle_components
            )
        fixed_k_reports.append(
            {
                "configured_k": fixed.configured_k,
                "actual_nonself_neighbors": fixed.actual_nonself_neighbors,
                "candidate_edges": len(fixed.candidate_edges),
                "accepted_edges": len(fixed.accepted_edges),
                "missing_edges": len(fixed_missing),
                "unexpected_edges": len(fixed_unexpected),
                "production_component_difference": production_difference,
            }
        )
        record(
            experiment="candidate_recall",
            algorithm="current_fixed_k_sklearn",
            rows=rows.size,
            classes=len(np.unique(rows.labels)),
            cosine_threshold=primary_cosine,
            dhash_radius=primary_radius,
            configured_k=int(configured_k),
            actual_nonself_neighbors=fixed.actual_nonself_neighbors,
            candidate_pairs=len(fixed.candidate_edges),
            accepted_edges=len(fixed.accepted_edges),
            missing_edges=len(fixed_missing),
            unexpected_edges=len(fixed_unexpected),
            component_differences=production_difference,
            runtime_seconds=elapsed,
            peak_tracemalloc_bytes=peak,
            status="MEASURED",
            notes="k=5 additionally calls actual production similarity_groups",
        )

    precision_edges, precision = _precision_result(
        rows,
        candidates,
        embeddings,
        primary_cosine,
        int(edge_settings["cosine_batch_size"]),
        float(edge_settings["cosine_ambiguity_band"]),
    )
    precision_groups = component_assignments(rows, precision_edges)
    precision["component_differences"] = _component_difference_count(
        exact_components, _components_from_groups(rows.row_ids, precision_groups)
    )
    record(
        experiment="precision_sensitivity",
        algorithm="float16_roundtrip_vs_true_float32",
        rows=rows.size,
        classes=len(np.unique(rows.labels)),
        cosine_threshold=primary_cosine,
        dhash_radius=primary_radius,
        candidate_pairs=len(candidates),
        accepted_edges=len(precision_edges),
        missing_edges=precision["float32_only_edges"],
        unexpected_edges=precision["float16_only_edges"],
        component_differences=precision["component_differences"],
        status="MEASURED",
        notes=f"maximum_absolute_error={precision['maximum_absolute_error']}",
    )

    grid_reports: list[dict[str, Any]] = []
    candidate_by_radius: dict[int, CandidatePairs] = {primary_radius: candidates}
    for radius in edge_settings["dhash_radius_grid"]:
        radius = int(radius)
        if radius not in candidate_by_radius:
            candidate_by_radius[radius] = enumerate_dhash_candidates(
                rows,
                radius,
                backend=edge_settings["candidate_backend"],
                block_size=int(edge_settings["hamming_block_size"]),
                maximum_pairs=int(edge_settings["maximum_candidate_pairs"]),
                maximum_mask_probes=int(edge_settings["maximum_mask_probes"]),
            )
        radius_candidates = candidate_by_radius[radius]
        for threshold in edge_settings["cosine_threshold_grid"]:
            threshold = float(threshold)
            grid_edges, elapsed, peak = _measure(
                lambda threshold=threshold, radius_candidates=radius_candidates: (
                    verify_cosine_edges(
                        rows,
                        radius_candidates,
                        embeddings,
                        threshold,
                        batch_size=int(edge_settings["cosine_batch_size"]),
                        ambiguity_band=float(edge_settings["cosine_ambiguity_band"]),
                    )
                )
            )
            groups = component_assignments(rows, grid_edges)
            grid_diagnostics = graph_diagnostics(
                rows,
                radius_candidates,
                grid_edges,
                groups,
                large_component_thresholds=(
                    config["graph_diagnostics"]["large_component_thresholds"]
                ),
            )
            grid_reports.append(
                {
                    "cosine_threshold": threshold,
                    "dhash_radius": radius,
                    "candidate_backend": radius_candidates.backend,
                    **grid_diagnostics,
                }
            )
            record(
                experiment="threshold_graph_stability",
                algorithm="exact_dhash_first",
                rows=rows.size,
                classes=len(np.unique(rows.labels)),
                cosine_threshold=threshold,
                dhash_radius=radius,
                candidate_pairs=len(radius_candidates),
                accepted_edges=len(grid_edges),
                runtime_seconds=elapsed,
                peak_tracemalloc_bytes=peak,
                status="MEASURED",
                notes=f"groups={grid_diagnostics['groups']}; backend={radius_candidates.backend}",
            )

    cross_result, cross_time, cross_peak = _measure(
        lambda: _cross_label_diagnostics(
            metadata,
            embeddings,
            maximum_rows=int(config["sample"]["cross_label_maximum_rows"]),
            seed=int(config["random_state"]),
            hamming_radius=primary_radius,
            cosine_threshold=primary_cosine,
        )
    )
    cross_summary, cross_cases = cross_result
    record(
        experiment="cross_label_diagnostic",
        algorithm="bounded_exact_pairwise_dhash_then_cosine",
        rows=cross_summary["sample_rows"],
        classes=cross_summary["sample_classes"],
        cosine_threshold=primary_cosine,
        dhash_radius=primary_radius,
        candidate_pairs=cross_summary["dhash_near_candidates"],
        accepted_edges=cross_summary["high_cosine_cases"],
        runtime_seconds=cross_time,
        peak_tracemalloc_bytes=cross_peak,
        status="MEASURED",
        notes="dataset-quality diagnostic only; labels are never merged",
    )
    endpoint_diagnostics = _endpoint_diagnostics(
        rows,
        exact_groups,
        embeddings,
        exact_maximum_rows=int(
            config["graph_diagnostics"]["diameter_exact_maximum_component_rows"]
        ),
        sampled_pairs=int(
            config["graph_diagnostics"]["endpoint_sample_pairs_per_large_component"]
        ),
        seed=int(config["random_state"]),
    )
    sequence = _sequence_sensitivity(
        selected, config["sequence_sensitivity"]["buffer_grid"]
    )
    sequence_cases = _sequence_review_cases(
        metadata,
        embeddings,
        int(config["graph_diagnostics"]["manual_review_per_category"]),
    )
    results_frame = pd.DataFrame(result_rows, columns=CSV_FIELDS)
    results_frame.to_csv(output_root / "GROUPING_SENSITIVITY_RESULTS.csv", index=False)
    validation_status = (
        "PASS" if not missing and not unexpected and component_difference == 0 else "FAIL"
    )
    _write_json(
        output_root / "EXACT_EDGE_VALIDATION.json",
        {
            "status": validation_status,
            "oracle_missing_edges": sorted(missing)[:100],
            "oracle_unexpected_edges": sorted(unexpected)[:100],
            "oracle_component_differences": component_difference,
            "fixed_k": fixed_k_reports,
            "precision": precision,
            "primary_graph": diagnostics,
            "official_test_images_accessed": False,
            "production_artifacts_modified": False,
        },
    )
    _write_json(output_root / "THRESHOLD_GRAPH_STABILITY.json", grid_reports)
    _write_json(
        output_root / "CROSS_LABEL_DIAGNOSTICS.json",
        {"summary": cross_summary, "high_cosine_cases": cross_cases},
    )
    _write_json(output_root / "COMPONENT_ENDPOINT_DIAGNOSTICS.json", endpoint_diagnostics)
    _write_json(output_root / "SEQUENCE_BUFFER_SENSITIVITY.json", sequence)
    review = _manual_review_rows(
        metadata,
        rows,
        candidates,
        exact_edges,
        exact_groups,
        embeddings,
        endpoint_diagnostics,
        cross_cases,
        sequence_cases,
        threshold=primary_cosine,
        seed=int(config["graph_diagnostics"]["manual_review_seed"]),
        per_category=int(config["graph_diagnostics"]["manual_review_per_category"]),
    )
    review.to_csv(output_root / "MANUAL_REVIEW_TEMPLATE.csv", index=False)
    completion = {
        "status": "BOUNDED_AUDIT_COMPLETE_NOT_SCIENTIFICALLY_APPROVED",
        "technical_edge_agreement": not missing and not unexpected and component_difference == 0,
        "manual_review_status": "PENDING",
        "scientific_protocol_authorized": False,
        "production_ready": False,
        "official_test_images_accessed": False,
        "full_development_graph_generated": False,
        "models_trained": False,
    }
    required_artifacts = [
        "bounded_float32_mobilenetv2_embeddings.json",
        "bounded_float32_mobilenetv2_embeddings.npz",
        "COMPONENT_ENDPOINT_DIAGNOSTICS.json",
        "CROSS_LABEL_DIAGNOSTICS.json",
        "EXACT_EDGE_VALIDATION.json",
        "GROUPING_SENSITIVITY_RESULTS.csv",
        "MANUAL_REVIEW_TEMPLATE.csv",
        "PREFLIGHT.json",
        "PREREGISTRATION.json",
        "selected_development_rows.csv",
        "SEQUENCE_BUFFER_SENSITIVITY.json",
        "THRESHOLD_GRAPH_STABILITY.json",
    ]
    return finalize_and_publish_completion(
        output_root,
        completion,
        required_artifacts=required_artifacts,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    project_root = args.project_root.resolve()
    result = (
        prepare_run(project_root, args.run_id)
        if args.prepare
        else execute_run(project_root, args.run_id)
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
