"""Candidate relationship and calibration tools for the V3 dataset investigation.

This module produces evidence about pairs.  It intentionally does not assign proxy
groups: filename proximity and visual similarity are candidate-retrieval signals, not
proof that two frames show the same physical object.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import precision_recall_fscore_support
from sklearn.neighbors import NearestNeighbors

PAIR_COLUMNS = (
    "pair_id",
    "sample_id_a",
    "sample_id_b",
    "source_path_a",
    "source_path_b",
    "class_label_a",
    "class_label_b",
    "partition_a",
    "partition_b",
    "rotation_a",
    "rotation_b",
    "frame_index_a",
    "frame_index_b",
    "frame_distance",
    "candidate_methods",
    "exact_byte_match",
    "cross_partition",
    "cross_class",
)
ANNOTATION_LABELS = {
    "same_object",
    "same_sequence",
    "duplicate",
    "different_object",
    "uncertain",
}
RELATED_LABELS = {"same_object", "same_sequence", "duplicate"}


def _clean(value: object) -> object:
    return None if pd.isna(value) else value


def stable_pair_id(sample_id_a: str, sample_id_b: str) -> str:
    """Return an order-independent identifier for one unordered sample pair."""
    first, second = sorted((str(sample_id_a), str(sample_id_b)))
    value = f"producevision360-pair-v1\0{first}\0{second}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _pair_key(sample_id_a: str, sample_id_b: str) -> tuple[str, str]:
    first, second = sorted((str(sample_id_a), str(sample_id_b)))
    if first == second:
        raise ValueError("A candidate pair must contain two different samples")
    return first, second


def _validate_manifest(manifest: pd.DataFrame) -> None:
    required = {
        "sample_id",
        "source_relative_path",
        "pipeline_partition",
        "class_label",
        "sha256",
        "candidate_rotation_prefix",
        "candidate_frame_index",
    }
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if manifest["sample_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate sample IDs")


def generate_candidates(
    manifest: pd.DataFrame,
    *,
    frame_window: int = 4,
    include_same_rotation_only: bool = False,
) -> pd.DataFrame:
    """Generate deterministic exact-hash and filename-neighborhood candidate pairs.

    Filename pairs are compared only within a class to control candidate volume.  This
    does not make class membership relationship evidence.  Exact hashes are compared
    globally so cross-class duplicates cannot be hidden.
    """
    _validate_manifest(manifest)
    if frame_window < 1:
        raise ValueError("frame_window must be at least 1")
    ordered = manifest.sort_values("sample_id", kind="stable").reset_index(drop=True)
    evidence: dict[tuple[str, str], set[str]] = defaultdict(set)

    valid_hashes = ordered[ordered["sha256"].fillna("").astype(str).str.len() > 0]
    for _, rows in valid_hashes.groupby("sha256", sort=True):
        identifiers = sorted(rows["sample_id"].astype(str).tolist())
        for left in range(len(identifiers)):
            for right in range(left + 1, len(identifiers)):
                evidence[(identifiers[left], identifiers[right])].add("exact_byte")

    parsed = ordered.dropna(subset=["candidate_frame_index"]).copy()
    parsed["candidate_frame_index"] = parsed["candidate_frame_index"].astype(int)
    for _, rows in parsed.groupby("class_label", dropna=False, sort=True):
        rows = rows.sort_values(
            ["candidate_frame_index", "sample_id"], kind="stable"
        ).reset_index(drop=True)
        frames = rows["candidate_frame_index"].to_numpy()
        for left in range(len(rows)):
            right = left + 1
            while right < len(rows) and frames[right] - frames[left] <= frame_window:
                rotation_a = _clean(rows.loc[left, "candidate_rotation_prefix"])
                rotation_b = _clean(rows.loc[right, "candidate_rotation_prefix"])
                if not include_same_rotation_only or rotation_a == rotation_b:
                    key = _pair_key(rows.loc[left, "sample_id"], rows.loc[right, "sample_id"])
                    evidence[key].add("filename_neighborhood")
                right += 1

    lookup = ordered.set_index("sample_id", drop=False)
    records = []
    for (sample_a, sample_b), methods in evidence.items():
        a, b = lookup.loc[sample_a], lookup.loc[sample_b]
        frame_a = _clean(a["candidate_frame_index"])
        frame_b = _clean(b["candidate_frame_index"])
        records.append({
            "pair_id": stable_pair_id(sample_a, sample_b),
            "sample_id_a": sample_a,
            "sample_id_b": sample_b,
            "source_path_a": a["source_relative_path"],
            "source_path_b": b["source_relative_path"],
            "class_label_a": _clean(a["class_label"]),
            "class_label_b": _clean(b["class_label"]),
            "partition_a": _clean(a["pipeline_partition"]),
            "partition_b": _clean(b["pipeline_partition"]),
            "rotation_a": _clean(a["candidate_rotation_prefix"]),
            "rotation_b": _clean(b["candidate_rotation_prefix"]),
            "frame_index_a": frame_a,
            "frame_index_b": frame_b,
            "frame_distance": (
                abs(int(frame_a) - int(frame_b))
                if frame_a is not None and frame_b is not None
                else None
            ),
            "candidate_methods": ";".join(sorted(methods)),
            "exact_byte_match": "exact_byte" in methods,
            "cross_partition": a["pipeline_partition"] != b["pipeline_partition"],
            "cross_class": a["class_label"] != b["class_label"],
        })
    return pd.DataFrame(records, columns=PAIR_COLUMNS).sort_values(
        ["pair_id"], kind="stable"
    ).reset_index(drop=True)


def decoded_pixel_sha256(image_bytes: bytes) -> str:
    """Hash EXIF-corrected RGB pixels plus dimensions, independent of file encoding."""
    with Image.open(io.BytesIO(image_bytes)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        header = f"RGB:{rgb.width}x{rgb.height}\0".encode("ascii")
        return hashlib.sha256(header + rgb.tobytes()).hexdigest()


def difference_hash(image_bytes: bytes, hash_size: int = 8) -> int:
    """Return a compact dHash; use Hamming distance only after dataset calibration."""
    if hash_size < 2:
        raise ValueError("hash_size must be at least 2")
    with Image.open(io.BytesIO(image_bytes)) as image:
        gray = ImageOps.exif_transpose(image).convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.LANCZOS
        )
        pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(left: int, right: int) -> int:
    return int(int(left) ^ int(right)).bit_count()


def add_image_scores(
    pairs: pd.DataFrame,
    read_bytes: Callable[[str], bytes],
    *,
    hash_size: int = 8,
) -> pd.DataFrame:
    """Add decoded-pixel equality and dHash distance, decoding each image once."""
    required = {"source_path_a", "source_path_b"}
    if missing := required - set(pairs.columns):
        raise ValueError(f"Pairs are missing columns: {sorted(missing)}")
    output = pairs.copy()
    paths = sorted(set(output["source_path_a"]) | set(output["source_path_b"]))
    decoded, dhashes = {}, {}
    for path in paths:
        data = read_bytes(str(path))
        decoded[path] = decoded_pixel_sha256(data)
        dhashes[path] = difference_hash(data, hash_size=hash_size)
    output["decoded_pixel_match"] = [
        decoded[a] == decoded[b]
        for a, b in zip(output["source_path_a"], output["source_path_b"])
    ]
    output["dhash_distance"] = [
        hamming_distance(dhashes[a], dhashes[b])
        for a, b in zip(output["source_path_a"], output["source_path_b"])
    ]
    return output


def embedding_candidates(
    manifest: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    neighbors: int = 5,
    within_class: bool = True,
) -> pd.DataFrame:
    """Retrieve cosine-nearest candidates from fixed embeddings without thresholding."""
    _validate_manifest(manifest)
    if len(manifest) != len(embeddings):
        raise ValueError("Manifest and embedding rows are not aligned")
    if neighbors < 1:
        raise ValueError("neighbors must be at least 1")
    groups: Iterable[tuple[object, pd.DataFrame]]
    indexed = manifest.reset_index(names="embedding_row")
    groups = indexed.groupby("class_label", sort=True) if within_class else [(None, indexed)]
    records: dict[tuple[str, str], dict] = {}
    for _, rows in groups:
        if len(rows) < 2:
            continue
        row_indices = rows["embedding_row"].to_numpy(dtype=int)
        count = min(neighbors + 1, len(rows))
        model = NearestNeighbors(n_neighbors=count, metric="cosine", algorithm="brute")
        matrix = np.asarray(embeddings[row_indices], dtype=np.float32)
        distances, local_indices = model.fit(matrix).kneighbors(matrix)
        for source_local, (row_distances, neighbor_rows) in enumerate(
            zip(distances, local_indices)
        ):
            for distance, target_local in zip(row_distances[1:], neighbor_rows[1:]):
                source = rows.iloc[source_local]
                target = rows.iloc[int(target_local)]
                key = _pair_key(source["sample_id"], target["sample_id"])
                similarity = 1.0 - float(distance)
                previous = records.get(key)
                if previous is None or similarity > previous["embedding_cosine"]:
                    if str(source["sample_id"]) == key[0]:
                        a, b = source, target
                    else:
                        a, b = target, source
                    frame_a = _clean(a["candidate_frame_index"])
                    frame_b = _clean(b["candidate_frame_index"])
                    records[key] = {
                        "pair_id": stable_pair_id(*key),
                        "sample_id_a": key[0],
                        "sample_id_b": key[1],
                        "source_path_a": a["source_relative_path"],
                        "source_path_b": b["source_relative_path"],
                        "class_label_a": _clean(a["class_label"]),
                        "class_label_b": _clean(b["class_label"]),
                        "partition_a": _clean(a["pipeline_partition"]),
                        "partition_b": _clean(b["pipeline_partition"]),
                        "rotation_a": _clean(a["candidate_rotation_prefix"]),
                        "rotation_b": _clean(b["candidate_rotation_prefix"]),
                        "frame_index_a": frame_a,
                        "frame_index_b": frame_b,
                        "frame_distance": (
                            abs(int(frame_a) - int(frame_b))
                            if frame_a is not None and frame_b is not None
                            else None
                        ),
                        "candidate_methods": "embedding_knn_within_class"
                        if within_class
                        else "embedding_knn_global",
                        "exact_byte_match": False,
                        "cross_partition": a["pipeline_partition"] != b["pipeline_partition"],
                        "cross_class": a["class_label"] != b["class_label"],
                        "embedding_cosine": similarity,
                    }
    columns = list(PAIR_COLUMNS) + ["embedding_cosine"]
    return pd.DataFrame(records.values(), columns=columns).sort_values(
        "pair_id"
    ).reset_index(drop=True)


def combine_candidates(*candidate_sets: pd.DataFrame) -> pd.DataFrame:
    """Union candidate sets, preserving one row and all evidence per unordered pair."""
    records: dict[str, dict] = {}
    for candidates in candidate_sets:
        if candidates["pair_id"].duplicated().any():
            raise ValueError("Candidate inputs must contain one row per pair_id")
        for incoming in candidates.to_dict("records"):
            pair_id = incoming["pair_id"]
            if pair_id not in records:
                records[pair_id] = incoming
                continue
            current = records[pair_id]
            methods = set(str(current.get("candidate_methods", "")).split(";"))
            methods.update(str(incoming.get("candidate_methods", "")).split(";"))
            current["candidate_methods"] = ";".join(sorted(methods - {""}))
            for column, value in incoming.items():
                if column in {"candidate_methods", "pair_id"} or pd.isna(value):
                    continue
                if column in {"exact_byte_match", "cross_partition", "cross_class"}:
                    current[column] = bool(current.get(column, False) or value)
                elif column == "embedding_cosine":
                    current[column] = max(float(current.get(column, -np.inf)), float(value))
                elif pd.isna(current.get(column)):
                    current[column] = value
    return pd.DataFrame(records.values()).sort_values("pair_id").reset_index(drop=True)


def audit_lineage(lineage: pd.DataFrame, manifest: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Map historical augmentation children to canonical originals and report conflicts."""
    aliases = {
        "parent": ("source_relative_path", "parent_path", "original_path"),
        "child": ("augmented_relative_path", "child_path", "augmented_path"),
        "label": ("class_name", "class_label", "label"),
    }
    resolved = {}
    for role, choices in aliases.items():
        resolved[role] = next((name for name in choices if name in lineage.columns), None)
    if not resolved["parent"] or not resolved["child"]:
        raise ValueError("Lineage needs recognizable parent and child path columns")

    canonical = manifest.copy()
    parent_lookup = {}
    for row in canonical.itertuples(index=False):
        path = PurePosixPath(str(row.source_relative_path).replace("\\", "/")).as_posix()
        parent_lookup[path] = row
        parts = PurePosixPath(path).parts
        if parts and parts[0] in {"Training", "Validation", "Test"}:
            parent_lookup[PurePosixPath(*parts[1:]).as_posix()] = row

    records = []
    for source_row in lineage.to_dict("records"):
        parent_path = PurePosixPath(
            str(source_row[resolved["parent"]]).replace("\\", "/")
        ).as_posix()
        child_path = PurePosixPath(
            str(source_row[resolved["child"]]).replace("\\", "/")
        ).as_posix()
        parent = parent_lookup.get(parent_path)
        if parent is None and not parent_path.startswith("Training/"):
            parent = parent_lookup.get(f"Training/{parent_path}")
        source_label = source_row.get(resolved["label"]) if resolved["label"] else None
        parent_label = None if parent is None else parent.class_label
        records.append({
            "child_path": child_path,
            "parent_path": parent_path,
            "parent_sample_id": None if parent is None else parent.sample_id,
            "source_label": source_label,
            "parent_label": parent_label,
            "parent_found": parent is not None,
            "label_consistent": (
                True
                if source_label is None
                else parent is not None and source_label == parent_label
            ),
        })
    audit = pd.DataFrame(records)
    if audit.empty:
        child_conflict = pd.Series(dtype=bool)
        audit["conflicting_parent"] = pd.Series(dtype=bool)
    else:
        child_conflict = audit.groupby("child_path")["parent_path"].transform("nunique") > 1
        audit["conflicting_parent"] = child_conflict
    summary = {
        "schema_version": 1,
        "records": int(len(audit)),
        "unique_children": int(audit["child_path"].nunique()) if not audit.empty else 0,
        "missing_parent_records": int((~audit["parent_found"]).sum()) if not audit.empty else 0,
        "conflicting_children": int(audit.loc[child_conflict, "child_path"].nunique())
        if not audit.empty
        else 0,
        "label_mismatches": int((~audit["label_consistent"]).sum()) if not audit.empty else 0,
    }
    return audit.sort_values(["child_path", "parent_path"]).reset_index(drop=True), summary


def calibration_sample(
    pairs: pd.DataFrame,
    *,
    target_size: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """Select a diverse review set across evidence, partitions, classes, and score bins."""
    if target_size < 1:
        raise ValueError("target_size must be at least 1")
    if pairs.empty:
        return pairs.copy()
    frame = pairs.copy()
    frame["review_stratum"] = frame.get(
        "candidate_methods", pd.Series("other", index=frame.index)
    ).fillna("other").astype(str)
    frame["review_stratum"] += np.where(
        frame["cross_partition"], "|cross_partition", "|same_partition"
    )
    if {"class_label_a", "class_label_b"} <= set(frame.columns):
        left = frame["class_label_a"].fillna("missing").astype(str)
        right = frame["class_label_b"].fillna("missing").astype(str)
        frame["_class_key"] = np.where(
            left == right,
            left,
            np.where(left < right, left + "->" + right, right + "->" + left),
        )
    else:
        frame["_class_key"] = "all"
    if {"rotation_a", "rotation_b"} <= set(frame.columns):
        missing_rotation = frame["rotation_a"].isna() | frame["rotation_b"].isna()
        same_rotation = frame["rotation_a"] == frame["rotation_b"]
        frame["review_stratum"] += np.select(
            [missing_rotation, same_rotation],
            ["|rotation_missing", "|same_rotation"],
            default="|different_rotation",
        )
    if "frame_distance" in frame:
        distance = pd.to_numeric(frame["frame_distance"], errors="coerce")
        frame["review_stratum"] += np.select(
            [distance.isna(), distance <= 1, distance <= 4],
            ["|frame_missing", "|frame_adjacent", "|frame_near"],
            default="|frame_distant",
        )
    if "dhash_distance" in frame:
        ranks = frame["dhash_distance"].rank(method="first", pct=True)
        frame["review_stratum"] += pd.cut(
            ranks, [0, 0.33, 0.67, 1.0], labels=["|dhash_low", "|dhash_mid", "|dhash_high"],
            include_lowest=True,
        ).astype(str)
    rng = np.random.default_rng(random_state)
    frame["_tie"] = rng.random(len(frame))
    frame["_priority"] = frame.get(
        "exact_byte_match", pd.Series(False, index=frame.index)
    ).fillna(False).astype(int)
    strata = frame[["_class_key", "review_stratum"]].drop_duplicates().sort_values(
        ["_class_key", "review_stratum"], kind="stable"
    )
    strata["_stratum_tie"] = rng.random(len(strata))
    frame = frame.merge(
        strata, on=["_class_key", "review_stratum"], how="left", validate="many_to_one"
    )

    # Build a diverse vectorized queue within every class, then sample classes in
    # rounds. Including class names in review_stratum previously exhausted a capped
    # budget lexicographically before most classes were reached.
    frame = frame.sort_values(
        ["_priority", "_tie", "pair_id"],
        ascending=[False, True, True],
        kind="stable",
    )
    frame["_stratum_rank"] = frame.groupby(
        ["_class_key", "review_stratum"], sort=True
    ).cumcount()
    frame = frame.sort_values(
        ["_class_key", "_stratum_rank", "_priority", "_stratum_tie", "_tie", "pair_id"],
        ascending=[True, True, False, True, True, True],
        kind="stable",
    )
    frame["_class_rank"] = frame.groupby("_class_key", sort=True).cumcount()
    chosen = frame.sort_values(
        ["_class_rank", "_class_key", "_priority", "_tie", "pair_id"],
        ascending=[True, True, False, True, True],
        kind="stable",
    ).head(min(target_size, len(frame)))
    output = (
        pd.DataFrame(chosen)
        .drop(columns=[
            "_tie", "_priority", "_class_key", "_stratum_tie",
            "_stratum_rank", "_class_rank",
        ])
        .sort_values("pair_id")
        .reset_index(drop=True)
    )
    output["annotation"] = ""
    output["reviewer_notes"] = ""
    return output


def audit_metadata_bundle(
    manifest: pd.DataFrame,
    pairs: pd.DataFrame,
    *,
    review: pd.DataFrame | None = None,
    lineage: pd.DataFrame | None = None,
) -> dict:
    """Return integrity counts without silently repairing saved evidence."""
    _validate_manifest(manifest)
    required_pairs = {
        "pair_id", "sample_id_a", "sample_id_b", "source_path_a", "source_path_b",
        "class_label_a", "class_label_b", "partition_a", "partition_b",
        "frame_index_a", "frame_index_b", "frame_distance", "exact_byte_match",
        "cross_partition", "cross_class", "dhash_distance",
    }
    missing = required_pairs - set(pairs.columns)
    if missing:
        raise ValueError(f"Pairs are missing columns: {sorted(missing)}")
    lookup = manifest.set_index("sample_id", drop=False)
    endpoints_exist = pairs["sample_id_a"].isin(lookup.index) & pairs["sample_id_b"].isin(
        lookup.index
    )
    valid_pairs = pairs.loc[endpoints_exist]
    metadata_mismatches = 0
    exact_mismatches = 0
    if not valid_pairs.empty:
        for suffix in ("a", "b"):
            rows = lookup.loc[valid_pairs[f"sample_id_{suffix}"]]
            metadata_mismatches += int(
                (valid_pairs[f"source_path_{suffix}"].to_numpy()
                 != rows["source_relative_path"].to_numpy()).sum()
                + (valid_pairs[f"class_label_{suffix}"].to_numpy()
                   != rows["class_label"].to_numpy()).sum()
                + (valid_pairs[f"partition_{suffix}"].to_numpy()
                   != rows["pipeline_partition"].to_numpy()).sum()
            )
        hash_a = lookup.loc[valid_pairs["sample_id_a"], "sha256"].to_numpy()
        hash_b = lookup.loc[valid_pairs["sample_id_b"], "sha256"].to_numpy()
        exact_mismatches = int(
            (valid_pairs["exact_byte_match"].to_numpy() != (hash_a == hash_b)).sum()
        )
    frame_distance = np.abs(
        pd.to_numeric(pairs["frame_index_a"], errors="coerce")
        - pd.to_numeric(pairs["frame_index_b"], errors="coerce")
    )
    result = {
        "manifest_rows": int(len(manifest)),
        "manifest_duplicate_sample_ids": int(manifest["sample_id"].duplicated().sum()),
        "manifest_duplicate_paths": int(manifest["source_relative_path"].duplicated().sum()),
        "pair_rows": int(len(pairs)),
        "duplicate_pair_ids": int(pairs["pair_id"].duplicated().sum()),
        "duplicate_pair_endpoints": int(
            pairs.duplicated(["sample_id_a", "sample_id_b"]).sum()
        ),
        "missing_pair_endpoints": int((~endpoints_exist).sum()),
        "self_pairs": int((pairs["sample_id_a"] == pairs["sample_id_b"]).sum()),
        "noncanonical_pair_orientation": int(
            (pairs["sample_id_a"].astype(str) >= pairs["sample_id_b"].astype(str)).sum()
        ),
        "endpoint_metadata_mismatches": metadata_mismatches,
        "exact_byte_flag_mismatches": exact_mismatches,
        "cross_partition_flag_mismatches": int(
            (pairs["cross_partition"]
             != (pairs["partition_a"] != pairs["partition_b"])).sum()
        ),
        "cross_class_flag_mismatches": int(
            (pairs["cross_class"] != (pairs["class_label_a"] != pairs["class_label_b"])).sum()
        ),
        "frame_distance_mismatches": int(
            (~np.isclose(pairs["frame_distance"], frame_distance, equal_nan=True)).sum()
        ),
        "invalid_dhash_distances": int(
            ((pairs["dhash_distance"] < 0) | (pairs["dhash_distance"] > 64)).sum()
        ),
    }
    if review is not None:
        result.update({
            "review_rows": int(len(review)),
            "duplicate_review_pair_ids": int(review["pair_id"].duplicated().sum()),
            "review_pairs_missing_from_candidates": int(
                (~review["pair_id"].isin(pairs["pair_id"])).sum()
            ),
        })
    if lineage is not None:
        result.update({
            "lineage_rows": int(len(lineage)),
            "duplicate_lineage_children": int(lineage["child_path"].duplicated().sum()),
            "lineage_missing_parents": int((~lineage["parent_found"]).sum()),
            "lineage_label_mismatches": int((~lineage["label_consistent"]).sum()),
            "lineage_conflicting_parents": int(lineage["conflicting_parent"].sum()),
            "lineage_parent_ids_missing_from_manifest": int(
                (~lineage["parent_sample_id"].isin(manifest["sample_id"])).sum()
            ),
        })
    return result


def provisional_components(
    manifest: pd.DataFrame,
    pairs: pd.DataFrame,
    accepted: Sequence[bool],
    *,
    rule_name: str,
) -> pd.DataFrame:
    """Build deterministic exploratory components for an explicit edge rule.

    The returned IDs are visibly provisional and must not be written into the
    authoritative manifest.
    """
    if not rule_name.strip():
        raise ValueError("rule_name must describe the provisional edge rule")
    if manifest["sample_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate sample IDs")
    mask = np.asarray(accepted, dtype=bool)
    if len(mask) != len(pairs):
        raise ValueError("accepted must contain one boolean per pair")
    identifiers = manifest["sample_id"].astype(str).tolist()
    positions = {sample_id: index for index, sample_id in enumerate(identifiers)}
    parent = np.arange(len(identifiers), dtype=np.int64)
    size = np.ones(len(identifiers), dtype=np.int64)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    selected = pairs.loc[mask, ["sample_id_a", "sample_id_b"]]
    missing = (set(selected["sample_id_a"]) | set(selected["sample_id_b"])) - set(positions)
    if missing:
        raise ValueError(f"Accepted pairs reference {len(missing)} missing samples")
    for sample_a, sample_b in selected.itertuples(index=False, name=None):
        root_a, root_b = find(positions[str(sample_a)]), find(positions[str(sample_b)])
        if root_a == root_b:
            continue
        if size[root_a] < size[root_b]:
            root_a, root_b = root_b, root_a
        parent[root_b] = root_a
        size[root_a] += size[root_b]

    roots = [find(index) for index in range(len(identifiers))]
    members: dict[int, list[str]] = defaultdict(list)
    for sample_id, root in zip(identifiers, roots):
        members[root].append(sample_id)
    group_ids = {
        root: "provisional-" + hashlib.sha256(
            f"producevision360-provisional-v1\0{rule_name}\0{min(values)}".encode("utf-8")
        ).hexdigest()[:20]
        for root, values in members.items()
    }
    return pd.DataFrame({
        "sample_id": identifiers,
        "provisional_group_id": [group_ids[root] for root in roots],
        "component_size": [len(members[root]) for root in roots],
        "rule_name": rule_name,
    })


def group_support(manifest: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-class support for explicitly provisional assignments."""
    required = {"sample_id", "provisional_group_id"}
    missing = required - set(assignments.columns)
    if missing:
        raise ValueError(f"Assignments are missing columns: {sorted(missing)}")
    if assignments["sample_id"].duplicated().any():
        raise ValueError("Assignments contain duplicate sample IDs")
    merged = manifest[["sample_id", "class_label"]].merge(
        assignments[["sample_id", "provisional_group_id"]],
        on="sample_id",
        how="left",
        validate="one_to_one",
    )
    if merged["provisional_group_id"].isna().any():
        raise ValueError("Assignments do not cover every manifest sample")
    sizes = merged.groupby(["class_label", "provisional_group_id"]).size()
    return pd.DataFrame({
        "images": merged.groupby("class_label").size(),
        "groups": sizes.groupby(level=0).size(),
        "smallest_group": sizes.groupby(level=0).min(),
        "largest_group": sizes.groupby(level=0).max(),
    }).reset_index()


def validate_annotations(review: pd.DataFrame, *, allow_unreviewed: bool = True) -> dict:
    """Validate resumable manual labels without converting uncertainty to a decision."""
    if "pair_id" not in review or "annotation" not in review:
        raise ValueError("Review data needs pair_id and annotation columns")
    if review["pair_id"].duplicated().any():
        raise ValueError("Review data contains duplicate pair IDs")
    labels = review["annotation"].fillna("").astype(str).str.strip()
    invalid = sorted(set(labels) - ANNOTATION_LABELS - ({""} if allow_unreviewed else set()))
    if invalid:
        raise ValueError(f"Unknown annotation labels: {invalid}")
    return {
        "rows": int(len(review)),
        "reviewed": int((labels != "").sum()),
        "unreviewed": int((labels == "").sum()),
        "uncertain": int((labels == "uncertain").sum()),
        "label_counts": {str(k): int(v) for k, v in labels[labels != ""].value_counts().items()},
    }


def save_review(review: pd.DataFrame, path: Path) -> Path:
    """Save review progress atomically after validating labels."""
    validate_annotations(review)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    review.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(path)
    return path


def resume_review(sample: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Restore annotations by pair ID while retaining current candidate evidence."""
    path = Path(path)
    if not path.is_file():
        return sample.copy()
    previous = pd.read_csv(path, keep_default_na=False)
    validate_annotations(previous)
    decisions = previous[["pair_id", "annotation", "reviewer_notes"]]
    current = sample.drop(columns=["annotation", "reviewer_notes"], errors="ignore")
    restored = current.merge(decisions, on="pair_id", how="left")
    restored[["annotation", "reviewer_notes"]] = restored[
        ["annotation", "reviewer_notes"]
    ].fillna("")
    return restored


def pair_contact_sheet(
    review: pd.DataFrame,
    read_bytes: Callable[[str], bytes],
    *,
    start: int = 0,
    count: int = 8,
):
    """Create a compact two-column contact sheet for a slice of candidate pairs."""
    import matplotlib.pyplot as plt

    subset = review.iloc[start:start + count]
    if subset.empty:
        raise ValueError("The selected review slice is empty")
    figure, axes = plt.subplots(len(subset), 2, figsize=(8, 3 * len(subset)), squeeze=False)
    for row_index, row in enumerate(subset.itertuples(index=False)):
        for column, suffix in enumerate(("a", "b")):
            path = getattr(row, f"source_path_{suffix}")
            with Image.open(io.BytesIO(read_bytes(path))) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                axes[row_index, column].imshow(rgb)
            label = getattr(row, f"class_label_{suffix}", "")
            partition = getattr(row, f"partition_{suffix}", "")
            axes[row_index, column].set_title(
                f"{partition} | {label}\n{PurePosixPath(path).name}"
            )
            axes[row_index, column].axis("off")
        methods = getattr(row, "candidate_methods", "")
        distance = getattr(row, "frame_distance", "")
        annotation = getattr(row, "annotation", "")
        axes[row_index, 0].set_ylabel(
            f"{str(row.pair_id)[:10]}\n{methods}\nframe distance={distance}\n{annotation}",
            rotation=0,
            ha="right",
            va="center",
        )
    figure.tight_layout()
    return figure


def threshold_diagnostics(
    review: pd.DataFrame,
    *,
    score_column: str,
    thresholds: Sequence[float],
    higher_is_related: bool,
) -> pd.DataFrame:
    """Evaluate thresholds on reviewed retrieved pairs; this is not retrieval recall."""
    validate_annotations(review)
    usable = review[
        review["annotation"].isin(RELATED_LABELS | {"different_object"})
        & review[score_column].notna()
    ].copy()
    truth = usable["annotation"].isin(RELATED_LABELS).to_numpy()
    records = []
    for threshold in thresholds:
        scores = usable[score_column].to_numpy(dtype=float)
        predicted = scores >= threshold if higher_is_related else scores <= threshold
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predicted, average="binary", zero_division=0
        )
        records.append({
            "score": score_column,
            "threshold": float(threshold),
            "higher_is_related": higher_is_related,
            "reviewed_pairs": int(len(usable)),
            "true_positive": int(np.sum(predicted & truth)),
            "false_positive": int(np.sum(predicted & ~truth)),
            "false_negative": int(np.sum(~predicted & truth)),
            "true_negative": int(np.sum(~predicted & ~truth)),
            "precision": float(precision),
            "recall_on_retrieved_pairs": float(recall),
            "f1": float(f1),
        })
    return pd.DataFrame(records)


def cache_identity(manifest_fingerprint: str, configuration: dict) -> str:
    """Fingerprint a cache from source identity and transformation configuration."""
    payload = json.dumps(
        {"manifest_fingerprint": manifest_fingerprint, "configuration": configuration},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def focused_sequence_review(
    manifest: pd.DataFrame,
    pairs: pd.DataFrame,
    *,
    target_size: int = 64,
    random_state: int = 42,
    previous: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Select a small deterministic pilot for validating filename sequences.

    The pilot contains at most one difficult same-rotation pair per selected class.
    It is validation evidence for the documented sequence proxy, not a similarity
    threshold-training set. Existing annotations are restored by pair ID.
    """
    if target_size < 1:
        raise ValueError("target_size must be at least 1")
    required = {
        "pair_id", "class_label_a", "class_label_b", "rotation_a", "rotation_b",
        "frame_distance", "dhash_distance", "exact_byte_match", "cross_partition",
    }
    if missing := required - set(pairs.columns):
        raise ValueError(f"Pairs are missing columns: {sorted(missing)}")
    classes = sorted(manifest["class_label"].astype(str).unique())
    candidates = pairs[
        pairs["class_label_a"].eq(pairs["class_label_b"])
        & pairs["rotation_a"].fillna("__missing__").eq(
            pairs["rotation_b"].fillna("__missing__")
        )
        & pairs["frame_distance"].between(1, 4)
        & ~pairs["exact_byte_match"]
    ].copy()
    candidates = candidates[candidates["class_label_a"].isin(classes)]
    candidates = candidates.sort_values(
        ["class_label_a", "cross_partition", "dhash_distance", "frame_distance", "pair_id"],
        ascending=[True, False, False, False, True],
        kind="stable",
    ).drop_duplicates("class_label_a", keep="first")

    rng = np.random.default_rng(random_state)
    candidates["_selection_order"] = rng.random(len(candidates))
    selected = candidates.sort_values(
        ["_selection_order", "class_label_a", "pair_id"], kind="stable"
    ).head(min(target_size, len(candidates))).drop(columns="_selection_order")
    selected = selected.sort_values("pair_id", kind="stable").reset_index(drop=True)
    selected["review_stratum"] = "sequence_proxy_pilot_hard_pair"
    selected["annotation"] = ""
    selected["reviewer_notes"] = ""
    if previous is not None:
        validate_annotations(previous)
        decisions = previous[["pair_id", "annotation", "reviewer_notes"]]
        selected = selected.drop(
            columns=["annotation", "reviewer_notes"]
        ).merge(decisions, on="pair_id", how="left", validate="one_to_one")
        selected[["annotation", "reviewer_notes"]] = selected[
            ["annotation", "reviewer_notes"]
        ].fillna("")
    return selected
