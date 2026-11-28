"""Read-only scientific leakage gate for candidate v3 grouped partitions.

This command reuses the SourceTraining embedding cache produced by
``grouped_protocol.py audit``.  It does not decode Test images, train a model,
change the grouping configuration, or create the authoritative v3 manifest.

For each declared candidate it:

* runs the actual project grouping and split-assignment functions;
* verifies Training/Validation and CV group disjointness;
* measures residual adjacent-frame crossings after the proposed split;
* measures nearest cross-split MobileNetV2/dHash similarity;
* maps every offline augmentation to its parent's proposed split; and
* writes resumable, reviewable evidence under the v3 audit directory.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from . import grouped_protocol as gp


CANDIDATES = (
    {
        "candidate": "candidate_A_0980_h2",
        "cosine_similarity_min": 0.980,
        "dhash_hamming_max": 2,
        "edge_rule": "both",
    },
    {
        "candidate": "candidate_B_0985_h4",
        "cosine_similarity_min": 0.985,
        "dhash_hamming_max": 4,
        "edge_rule": "both",
    },
)


def _normalise(value: object) -> str:
    return gp.normalise_zip_path(str(value))


def _write_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _ordered_paths_sha256(paths: pd.Series) -> str:
    digest = hashlib.sha256()
    for path in paths.astype(str):
        digest.update(path.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _candidate_settings(settings: dict, candidate: dict) -> dict:
    trial = copy.deepcopy(settings)
    trial["proxy_groups"].update({
        "cosine_similarity_min": candidate["cosine_similarity_min"],
        "dhash_hamming_max": candidate["dhash_hamming_max"],
        "edge_rule": candidate["edge_rule"],
    })
    return trial


def _load_or_create_groups(metadata: pd.DataFrame, embeddings: np.ndarray,
                           settings: dict, candidate: dict,
                           candidate_dir: Path) -> pd.Series:
    """Reuse candidate group IDs only when paths and configuration match exactly."""
    cache_path = candidate_dir / "candidate_group_ids.csv"
    identity_path = candidate_dir / "candidate_configuration.json"
    identity = {
        "candidate": candidate,
        "rows": int(len(metadata)),
        "paths_sha256": _ordered_paths_sha256(metadata["image_relative_path"]),
    }
    if cache_path.is_file() and identity_path.is_file():
        cached_identity = json.loads(identity_path.read_text(encoding="utf-8"))
        cached = pd.read_csv(cache_path)
        expected_columns = {"image_relative_path", "group_id"}
        if cached_identity == identity and expected_columns <= set(cached):
            if cached["image_relative_path"].astype(str).tolist() == metadata[
                    "image_relative_path"].astype(str).tolist():
                print(f"Reusing candidate groups: {cache_path}", flush=True)
                return pd.Series(cached["group_id"].astype(str).to_numpy(),
                                 index=metadata.index, dtype="object")
        raise ValueError(f"Stale candidate cache must be reviewed: {candidate_dir}")

    print(f"Computing groups for {candidate['candidate']}...", flush=True)
    groups = gp.similarity_groups(metadata, embeddings, settings)
    pd.DataFrame({
        "image_relative_path": metadata["image_relative_path"].astype(str),
        "group_id": groups.astype(str),
    }).to_csv(cache_path, index=False)
    _write_json(identity, identity_path)
    return groups


def _add_filename_evidence(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    parsed = [gp.filename_sequence(path, label) for path, label in zip(
        result["image_relative_path"], result["encoded_label"])]
    result["sequence_id"] = [item[0] for item in parsed]
    result["frame_number"] = pd.array([item[1] for item in parsed], dtype="Int64")
    return result


def _nearest_frame_rows(reference: pd.DataFrame, query: pd.DataFrame) -> pd.DataFrame:
    """Nearest filename-frame distance within each class/prefix sequence."""
    references: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    usable_reference = reference.dropna(subset=["frame_number"])
    for key, rows in usable_reference.groupby(["encoded_label", "sequence_id"], sort=False):
        ordered = rows.sort_values("frame_number")
        references[(int(key[0]), str(key[1]))] = (
            ordered["frame_number"].astype(int).to_numpy(),
            ordered.index.to_numpy(),
        )

    output = []
    for query_index, row in query.dropna(subset=["frame_number"]).iterrows():
        key = (int(row["encoded_label"]), str(row["sequence_id"]))
        if key not in references:
            continue
        frames, indices = references[key]
        frame = int(row["frame_number"])
        insertion = int(np.searchsorted(frames, frame))
        choices = [position for position in (insertion - 1, insertion)
                   if 0 <= position < len(frames)]
        best = min(choices, key=lambda position: abs(int(frames[position]) - frame))
        reference_index = int(indices[best])
        output.append({
            "query_path": str(row["image_relative_path"]),
            "reference_path": str(reference.at[reference_index, "image_relative_path"]),
            "encoded_label": int(row["encoded_label"]),
            "sequence_id": str(row["sequence_id"]),
            "query_frame": frame,
            "reference_frame": int(frames[best]),
            "frame_distance": abs(int(frames[best]) - frame),
            "query_group_id": str(row["group_id"]),
            "reference_group_id": str(reference.at[reference_index, "group_id"]),
        })
    return pd.DataFrame(output)


def _distance_summary(rows: pd.DataFrame, total_queries: int) -> pd.DataFrame:
    output = []
    for distance in (0, 1, 2, 3, 5, 10, 20):
        count = int((rows["frame_distance"] <= distance).sum()) if len(rows) else 0
        output.append({
            "maximum_frame_distance": distance,
            "query_images_with_nearby_reference": count,
            "total_query_images": int(total_queries),
            "fraction": count / total_queries if total_queries else 0.0,
        })
    return pd.DataFrame(output)


def _nearest_embedding_rows(assigned: pd.DataFrame,
                            embeddings: np.ndarray) -> pd.DataFrame:
    from sklearn.neighbors import NearestNeighbors

    output = []
    for label, rows in assigned.groupby("encoded_label", sort=True):
        train_idx = rows.index[rows["final_split"] == "Training"].to_numpy()
        val_idx = rows.index[rows["final_split"] == "Validation"].to_numpy()
        if not len(train_idx) or not len(val_idx):
            raise ValueError(f"Class {label} is absent from proposed Training or Validation")
        search = NearestNeighbors(n_neighbors=1, metric="cosine").fit(embeddings[train_idx])
        distances, neighbors = search.kneighbors(embeddings[val_idx])
        for query, local, distance in zip(val_idx, neighbors[:, 0], distances[:, 0]):
            neighbor = int(train_idx[int(local)])
            output.append({
                "encoded_label": int(label),
                "validation_path": str(assigned.at[query, "image_relative_path"]),
                "training_path": str(assigned.at[neighbor, "image_relative_path"]),
                "validation_group_id": str(assigned.at[query, "group_id"]),
                "training_group_id": str(assigned.at[neighbor, "group_id"]),
                "cosine_similarity": float(1.0 - distance),
                "dhash_hamming": gp.hamming64(
                    assigned.at[query, "dhash"], assigned.at[neighbor, "dhash"]),
            })
    return pd.DataFrame(output).sort_values(
        ["cosine_similarity", "dhash_hamming"], ascending=[False, True]
    ).reset_index(drop=True)


def _similarity_summary(rows: pd.DataFrame) -> dict:
    summary = {
        "median_nearest_cosine": float(rows["cosine_similarity"].median()),
        "p95_nearest_cosine": float(rows["cosine_similarity"].quantile(0.95)),
        "median_nearest_dhash_hamming": float(rows["dhash_hamming"].median()),
    }
    for cosine in (0.970, 0.975, 0.980, 0.985, 0.990, 0.995):
        for hamming in (2, 4):
            key = f"nearest_both_cos_{cosine:.3f}_h{hamming}_fraction"
            summary[key] = float(((rows["cosine_similarity"] >= cosine) &
                                  (rows["dhash_hamming"] <= hamming)).mean())
    return summary


def _read_augmentation_manifest(images_zip: Path, member: str) -> pd.DataFrame:
    member = _normalise(member)
    with zipfile.ZipFile(images_zip) as archive:
        lookup = {_normalise(name): name for name in archive.namelist()}
        if member not in lookup:
            raise FileNotFoundError(f"Augmentation manifest is missing from archive: {member}")
        with archive.open(lookup[member]) as handle:
            frame = pd.read_csv(handle)
    aliases = {
        "source_path": "source_relative_path",
        "augmented_path": "augmented_relative_path",
    }
    frame = frame.rename(columns={key: value for key, value in aliases.items()
                                  if key in frame and value not in frame})
    required = {"source_relative_path", "augmented_relative_path"}
    missing = required - set(frame)
    if missing:
        raise ValueError(f"Augmentation manifest is missing columns: {sorted(missing)}")
    for column in required:
        frame[column] = frame[column].map(_normalise)
    return frame


def _augmentation_audit(augmentation: pd.DataFrame,
                        assigned: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    parents = assigned[["image_relative_path", "encoded_label", "group_id",
                        "final_split", "fold_id"]].rename(
        columns={"image_relative_path": "source_relative_path"})
    joined = augmentation.merge(parents, on="source_relative_path", how="left",
                                validate="many_to_one", indicator=True)
    missing = int((joined["_merge"] != "both").sum())
    if missing:
        raise ValueError(f"{missing} augmentation rows have no SourceTraining parent")
    joined = joined.drop(columns="_merge")
    unsafe = joined[joined["final_split"] != "Training"].copy()
    summary = {
        "augmentation_rows": int(len(joined)),
        "unique_augmentation_parents": int(joined["source_relative_path"].nunique()),
        "augmentation_rows_with_new_training_parent": int(
            (joined["final_split"] == "Training").sum()),
        "augmentation_rows_with_new_validation_parent": int(
            (joined["final_split"] == "Validation").sum()),
        "unique_new_validation_parents_with_augmentations": int(
            unsafe["source_relative_path"].nunique()),
        "old_cnn_loader_would_leak": bool(len(unsafe)),
    }
    return summary, unsafe


def _cv_audit(assigned: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    training = assigned[assigned["final_split"] == "Training"]
    expected = set(training["encoded_label"].unique())
    rows = []
    for fold in range(n_folds):
        held_out = training[training["fold_id"] == fold]
        fit = training[training["fold_id"] != fold]
        overlap = set(held_out["group_id"]) & set(fit["group_id"])
        adjacent = _nearest_frame_rows(fit, held_out)
        rows.append({
            "fold": fold,
            "training_images": int(len(fit)),
            "validation_images": int(len(held_out)),
            "group_overlap": int(len(overlap)),
            "missing_training_classes": int(len(expected - set(fit["encoded_label"]))),
            "missing_validation_classes": int(len(expected - set(held_out["encoded_label"]))),
            "validation_images_with_training_frame_distance_le_1": int(
                (adjacent["frame_distance"] <= 1).sum()),
            "validation_images_with_training_frame_distance_le_2": int(
                (adjacent["frame_distance"] <= 2).sum()),
        })
    return pd.DataFrame(rows)


def audit_candidate(metadata: pd.DataFrame, embeddings: np.ndarray,
                    augmentation: pd.DataFrame, settings: dict, candidate: dict,
                    output_root: Path) -> dict:
    name = str(candidate["candidate"])
    candidate_dir = output_root / name
    candidate_dir.mkdir(parents=True, exist_ok=True)
    trial = _candidate_settings(settings, candidate)
    groups = _load_or_create_groups(metadata, embeddings, trial, candidate, candidate_dir)

    frame = metadata.copy()
    frame["group_id"] = groups.to_numpy()
    frame = _add_filename_evidence(frame)
    assigned = gp.assign_grouped_splits(
        frame,
        validation_fraction=float(settings["validation_fraction"]),
        n_cv_folds=int(settings["n_cv_folds"]),
        seed=int(settings["random_state"]),
        minimum_groups_per_class=int(settings["proxy_groups"]["minimum_groups_per_class"]),
    )
    if not assigned["image_relative_path"].is_unique:
        raise AssertionError("Proposed manifest contains duplicate image paths")
    structural = gp.validate_grouped_manifest(assigned, int(settings["n_cv_folds"]))
    if set(assigned.loc[assigned["final_split"] == "Validation", "encoded_label"]) != set(
            assigned["encoded_label"]):
        raise AssertionError("Proposed Validation is missing classes")

    assigned_columns = [
        "image_relative_path", "encoded_label", "pipeline_split", "final_split",
        "group_id", "sequence_id", "frame_number", "fold_id", "dhash",
    ]
    assigned[assigned_columns].to_csv(
        candidate_dir / "assigned_source_training.csv", index=False)

    training = assigned[assigned["final_split"] == "Training"]
    validation = assigned[assigned["final_split"] == "Validation"]
    adjacent = _nearest_frame_rows(training, validation)
    adjacent.to_csv(candidate_dir / "validation_nearest_training_frame.csv", index=False)
    adjacent_summary = _distance_summary(adjacent, len(validation))
    adjacent_summary.to_csv(candidate_dir / "adjacent_frame_summary.csv", index=False)

    nearest = _nearest_embedding_rows(assigned, embeddings)
    nearest.to_csv(candidate_dir / "validation_nearest_training_similarity.csv", index=False)

    augmentation_summary, unsafe_augmentations = _augmentation_audit(augmentation, assigned)
    unsafe_augmentations.to_csv(
        candidate_dir / "augmentations_with_new_validation_parent.csv", index=False)

    cv = _cv_audit(assigned, int(settings["n_cv_folds"]))
    cv.to_csv(candidate_dir / "cv_fold_leakage_audit.csv", index=False)

    frame_le1 = int((adjacent["frame_distance"] <= 1).sum())
    frame_le2 = int((adjacent["frame_distance"] <= 2).sum())
    summary = {
        **candidate,
        **structural,
        **_similarity_summary(nearest),
        **augmentation_summary,
        "validation_images_with_training_frame_distance_le_1": frame_le1,
        "validation_images_with_training_frame_distance_le_1_fraction": (
            frame_le1 / len(validation) if len(validation) else 0.0),
        "validation_images_with_training_frame_distance_le_2": frame_le2,
        "validation_images_with_training_frame_distance_le_2_fraction": (
            frame_le2 / len(validation) if len(validation) else 0.0),
        "cv_group_overlap_max": int(cv["group_overlap"].max()),
        "cv_missing_training_classes_max": int(cv["missing_training_classes"].max()),
        "cv_missing_validation_classes_max": int(cv["missing_validation_classes"].max()),
        "structural_gate_passed": bool(
            structural["train_validation_group_overlap"] == 0
            and cv["group_overlap"].max() == 0
            and cv["missing_training_classes"].max() == 0
            and cv["missing_validation_classes"].max() == 0
        ),
        "scientific_leakage_gate": "REVIEW_REQUIRED",
        "test_images_accessed": False,
    }
    _write_json(summary, candidate_dir / "candidate_leakage_summary.json")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--images-zip", type=Path)
    parser.add_argument(
        "--augmentation-member",
        default="_pipeline/ProduceVision360_group_pipeline/04_augmentation_manifest.csv",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = args.project_root.resolve()
    config_path = args.config or project_root / "configs/grouped_evaluation_v3.json"
    images_zip = args.images_zip or (
        project_root / "data/processed/ProduceVision360_group_pipeline_images.zip")
    settings = gp.read_json(config_path)
    if settings.get("workflow_id") != "final_evaluation_v3_grouped":
        raise ValueError("Unexpected workflow_id")
    if bool(settings["proxy_groups"].get("reviewed")):
        raise PermissionError("Leakage gate requires proxy_groups.reviewed=false")
    if not images_zip.is_file():
        raise FileNotFoundError(images_zip)

    paths = gp.resolve_paths(project_root, settings)
    metadata, embeddings = gp.load_embedding_shards(paths)
    if metadata["pipeline_split"].eq("Test").any():
        raise AssertionError("Test rows were found in the embedding cache")
    if not metadata["image_relative_path"].is_unique:
        raise AssertionError("Embedding cache contains duplicate paths")
    augmentation = _read_augmentation_manifest(images_zip, args.augmentation_member)

    output_root = paths.results / "leakage_gate"
    output_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for candidate in CANDIDATES:
        summaries.append(audit_candidate(
            metadata, embeddings, augmentation, settings, candidate, output_root))

    table = pd.DataFrame(summaries)
    table.to_csv(output_root / "candidate_leakage_comparison.csv", index=False)
    completion = {
        "workflow_id": settings["workflow_id"],
        "status": "candidate_leakage_gate_complete_manifest_not_built",
        "candidates": [item["candidate"] for item in summaries],
        "source_training_rows": int(len(metadata)),
        "classes": int(metadata["encoded_label"].nunique()),
        "test_images_accessed": False,
        "configuration_modified": False,
        "authoritative_manifest_built": False,
        "next_action": "Review candidate_leakage_comparison.csv before selecting a rule.",
    }
    _write_json(completion, output_root / "LEAKAGE_GATE_COMPLETE.json")
    print("\nLEAKAGE GATE COMPLETE\n", flush=True)
    print(table.to_string(index=False), flush=True)
    print(f"\nResults: {output_root}", flush=True)
    print("No Test images accessed. No model trained. No manifest built.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
