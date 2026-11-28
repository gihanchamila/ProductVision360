"""Colab-ready partition audit and grouped split builder for evaluation v3.

The module deliberately separates two operations:

1. ``audit`` computes image evidence and measures similarity between the existing
   random-frame Training and Validation partitions.
2. ``build`` creates a new grouped manifest only after a human has reviewed the
   evidence and explicitly accepted proxy grouping in the JSON configuration.

The official Test images are not decoded, embedded, clustered, or used to choose
thresholds here. They remain locked and are copied into the output manifest with
their limitation recorded. This module never overwrites final_evaluation_v2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from PIL import Image


SOURCE_TRAIN = "SourceTraining"
LOCKED_TEST = "LockedOfficialTest"


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(value: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    return path


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_id(*parts: object, length: int = 16) -> str:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]


def normalise_zip_path(value: str | Path) -> str:
    value = str(value).replace("\\", "/")
    return value[2:] if value.startswith("./") else value


def source_split(pipeline_split: str) -> str:
    return LOCKED_TEST if str(pipeline_split) == "Test" else SOURCE_TRAIN


_FRAME_PATTERN = re.compile(r"^(?P<prefix>(?:r\d*_)*)?(?P<frame>\d+)(?:_\d+)?$", re.I)


def filename_sequence(path: str, encoded_label: int) -> tuple[str, int | None]:
    """Return an auditable filename-based sequence candidate and frame number.

    Prefixes are evidence only; they are not asserted to be physical-object IDs.
    Examples include ``plain``, ``r_``, ``r0_``, and ``r2_``.
    """
    stem = Path(str(path)).stem.lower()
    match = _FRAME_PATTERN.match(stem)
    if not match:
        return f"class-{int(encoded_label):03d}|unparsed", None
    prefix = match.group("prefix") or "plain"
    return f"class-{int(encoded_label):03d}|{prefix.rstrip('_')}", int(match.group("frame"))


def dhash64(image: Image.Image) -> int:
    """Compute a deterministic 64-bit difference hash without extra packages."""
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming64(left: int | str, right: int | str) -> int:
    if isinstance(left, str):
        left = int(left, 16)
    if isinstance(right, str):
        right = int(right, 16)
    return int(int(left) ^ int(right)).bit_count()


@dataclass(frozen=True)
class AuditPaths:
    cache: Path
    results: Path
    manifest: Path
    fold_manifest: Path

    @property
    def shards(self) -> Path:
        return self.cache / "mobilenetv2_shards"

    @property
    def shard_index(self) -> Path:
        return self.cache / "shard_index.csv"


def resolve_paths(project_root: Path, settings: dict) -> AuditPaths:
    paths = settings["paths"]
    return AuditPaths(
        cache=project_root / paths["audit_cache"],
        results=project_root / paths["audit_results"],
        manifest=project_root / paths["manifest"],
        fold_manifest=project_root / paths["fold_manifest"],
    )


def load_manifest_from_archive(images_zip: Path, member: str) -> pd.DataFrame:
    member = normalise_zip_path(member)
    with zipfile.ZipFile(images_zip) as archive:
        lookup = {normalise_zip_path(name): name for name in archive.namelist()}
        if member not in lookup:
            raise FileNotFoundError(f"{member} is not present in {images_zip}")
        with archive.open(lookup[member]) as handle:
            frame = pd.read_csv(handle)
    required = {"image_relative_path", "class_name", "encoded_label", "pipeline_split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Split manifest is missing columns: {sorted(missing)}")
    frame["image_relative_path"] = frame["image_relative_path"].map(normalise_zip_path)
    frame["encoded_label"] = frame["encoded_label"].astype(int)
    frame["source_split"] = frame["pipeline_split"].map(source_split)
    parsed = [filename_sequence(path, label) for path, label in zip(
        frame["image_relative_path"], frame["encoded_label"])]
    frame["sequence_id"] = [item[0] for item in parsed]
    frame["frame_number"] = pd.array([item[1] for item in parsed], dtype="Int64")
    return frame


def _tensorflow_model():
    import tensorflow as tf

    model = tf.keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", pooling="avg", input_shape=(224, 224, 3))
    model.trainable = False
    return tf, model


def _archive_lookup(archive: zipfile.ZipFile) -> dict[str, str]:
    return {normalise_zip_path(name): name for name in archive.namelist()}


def _read_rgb_batch(archive: zipfile.ZipFile, lookup: dict[str, str], paths: Sequence[str],
                    image_size: tuple[int, int]) -> tuple[np.ndarray, list[str]]:
    rows, hashes = [], []
    for path in paths:
        key = normalise_zip_path(path)
        if key not in lookup:
            raise FileNotFoundError(f"Image is missing from archive: {key}")
        with archive.open(lookup[key]) as handle, Image.open(handle) as image:
            image = image.convert("RGB")
            hashes.append(f"{dhash64(image):016x}")
            resized = image.resize(image_size, Image.Resampling.BILINEAR)
            rows.append(np.asarray(resized, dtype=np.float32))
    return np.stack(rows), hashes


def create_embedding_shards(images_zip: Path, pool: pd.DataFrame, paths: AuditPaths,
                            settings: dict, rebuild: bool = False) -> pd.DataFrame:
    """Embed SourceTraining images in resumable, metadata-bound NPZ shards."""
    audit = settings["audit"]
    shard_size = int(audit["shard_size"])
    batch_size = int(audit["batch_size"])
    image_size = tuple(int(value) for value in audit["image_size"])
    paths.shards.mkdir(parents=True, exist_ok=True)
    tf, model = _tensorflow_model()
    ordered = pool.sort_values("image_relative_path").reset_index(drop=True)
    archive_digest = sha256_file(images_zip)
    index_rows = []

    with zipfile.ZipFile(images_zip) as archive:
        lookup = _archive_lookup(archive)
        for start in range(0, len(ordered), shard_size):
            stop = min(start + shard_size, len(ordered))
            part = ordered.iloc[start:stop].copy()
            identity = stable_id(archive_digest, *part["image_relative_path"].tolist())
            destination = paths.shards / f"shard_{start:07d}_{stop:07d}_{identity}.npz"
            if destination.exists() and not rebuild:
                with np.load(destination, allow_pickle=False) as saved:
                    saved_paths = saved["image_relative_path"].astype(str)
                if saved_paths.tolist() != part["image_relative_path"].tolist():
                    raise ValueError(f"Stale or mismatched shard: {destination}")
            else:
                all_embeddings, all_hashes = [], []
                for batch_start in range(0, len(part), batch_size):
                    batch_paths = part["image_relative_path"].iloc[
                        batch_start:batch_start + batch_size].tolist()
                    images, hashes = _read_rgb_batch(
                        archive, lookup, batch_paths, image_size=image_size)
                    images = tf.keras.applications.mobilenet_v2.preprocess_input(images)
                    embedded = model.predict(images, batch_size=batch_size, verbose=0)
                    all_embeddings.append(embedded.astype(np.float16))
                    all_hashes.extend(hashes)
                np.savez_compressed(
                    destination,
                    image_relative_path=part["image_relative_path"].to_numpy(dtype=str),
                    encoded_label=part["encoded_label"].to_numpy(dtype=np.int32),
                    pipeline_split=part["pipeline_split"].to_numpy(dtype=str),
                    dhash=np.asarray(all_hashes, dtype="U16"),
                    embedding=np.concatenate(all_embeddings).astype(np.float16),
                )
            index_rows.append({
                "shard": destination.relative_to(paths.cache).as_posix(),
                "start": start,
                "stop": stop,
                "rows": len(part),
                "identity": identity,
                "archive_sha256": archive_digest,
            })
            print(f"Ready: {destination.name} ({stop:,}/{len(ordered):,})", flush=True)

    index = pd.DataFrame(index_rows)
    index.to_csv(paths.shard_index, index=False)
    return index


def load_embedding_shards(paths: AuditPaths) -> tuple[pd.DataFrame, np.ndarray]:
    if not paths.shard_index.exists():
        raise FileNotFoundError(f"Run audit embedding stage first: {paths.shard_index}")
    index = pd.read_csv(paths.shard_index)
    metadata, embeddings = [], []
    for relative in index["shard"]:
        shard = paths.cache / str(relative)
        with np.load(shard, allow_pickle=False) as saved:
            metadata.append(pd.DataFrame({
                "image_relative_path": saved["image_relative_path"].astype(str),
                "encoded_label": saved["encoded_label"].astype(int),
                "pipeline_split": saved["pipeline_split"].astype(str),
                "dhash": saved["dhash"].astype(str),
            }))
            embeddings.append(saved["embedding"].astype(np.float32))
    frame = pd.concat(metadata, ignore_index=True)
    matrix = np.concatenate(embeddings)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix /= np.maximum(norms, 1e-12)
    return frame, matrix


def old_validation_neighbors(metadata: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    """Nearest existing-Training neighbor for every existing-Validation image."""
    from sklearn.neighbors import NearestNeighbors

    rows = []
    for label, label_rows in metadata.groupby("encoded_label", sort=True):
        train_idx = label_rows.index[label_rows["pipeline_split"] == "Training"].to_numpy()
        val_idx = label_rows.index[label_rows["pipeline_split"] == "Validation"].to_numpy()
        if not len(train_idx) or not len(val_idx):
            raise ValueError(f"Class {label} is absent from old Training or Validation")
        search = NearestNeighbors(n_neighbors=1, metric="cosine").fit(embeddings[train_idx])
        distances, local_indices = search.kneighbors(embeddings[val_idx])
        for query, local, distance in zip(val_idx, local_indices[:, 0], distances[:, 0]):
            neighbor = train_idx[int(local)]
            rows.append({
                "encoded_label": int(label),
                "validation_path": metadata.at[query, "image_relative_path"],
                "training_path": metadata.at[neighbor, "image_relative_path"],
                "cosine_similarity": float(1.0 - distance),
                "dhash_hamming": hamming64(metadata.at[query, "dhash"],
                                             metadata.at[neighbor, "dhash"]),
            })
    return pd.DataFrame(rows).sort_values(
        ["cosine_similarity", "dhash_hamming"], ascending=[False, True]).reset_index(drop=True)


def threshold_summary(pairs: pd.DataFrame, settings: dict) -> pd.DataFrame:
    rows = []
    for cosine in settings["audit"]["cosine_thresholds"]:
        for hamming in settings["audit"]["dhash_hamming_thresholds"]:
            cosine_hit = pairs["cosine_similarity"] >= float(cosine)
            hash_hit = pairs["dhash_hamming"] <= int(hamming)
            rows.append({
                "cosine_similarity_min": float(cosine),
                "dhash_hamming_max": int(hamming),
                "n_validation": len(pairs),
                "n_meeting_both": int((cosine_hit & hash_hit).sum()),
                "fraction_meeting_both": float((cosine_hit & hash_hit).mean()),
                "n_meeting_either": int((cosine_hit | hash_hit).sum()),
                "fraction_meeting_either": float((cosine_hit | hash_hit).mean()),
            })
    return pd.DataFrame(rows)


class UnionFind:
    def __init__(self, size: int):
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, item: int) -> int:
        item = int(item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = int(self.parent[item])
        return item

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def similarity_groups(metadata: pd.DataFrame, embeddings: np.ndarray,
                      settings: dict) -> pd.Series:
    """Build within-class proxy groups using a reviewed similarity rule."""
    from sklearn.neighbors import NearestNeighbors

    proxy = settings["proxy_groups"]
    cosine_min = float(proxy["cosine_similarity_min"])
    hamming_max = int(proxy["dhash_hamming_max"])
    edge_rule = str(proxy["edge_rule"]).lower()
    if edge_rule not in {"both", "either"}:
        raise ValueError("proxy_groups.edge_rule must be 'both' or 'either'")
    n_neighbors = max(2, int(settings["audit"]["nearest_neighbors_per_image"]) + 1)
    output = pd.Series(index=metadata.index, dtype="object")

    for label, label_rows in metadata.groupby("encoded_label", sort=True):
        global_idx = label_rows.index.to_numpy()
        count = len(global_idx)
        components = UnionFind(count)
        if count < 2:
            output.at[global_idx[0]] = (
                f"class-{int(label):03d}-proxy-"
                f"{stable_id(label_rows.iloc[0]['image_relative_path'])}")
            continue
        # With X=None, sklearn excludes each query row from its own neighbors.
        # Therefore the requested count must be at most count - 1.
        search = NearestNeighbors(n_neighbors=min(n_neighbors, count - 1), metric="cosine")
        distances, neighbors = search.fit(embeddings[global_idx]).kneighbors()
        for local_left in range(count):
            for distance, local_right in zip(distances[local_left], neighbors[local_left]):
                if int(local_right) == local_left:
                    continue
                cosine_hit = (1.0 - float(distance)) >= cosine_min
                hash_hit = hamming64(label_rows.iloc[local_left]["dhash"],
                                     label_rows.iloc[int(local_right)]["dhash"]) <= hamming_max
                connected = (cosine_hit and hash_hit) if edge_rule == "both" else (cosine_hit or hash_hit)
                if connected:
                    components.union(local_left, int(local_right))
        members: dict[int, list[str]] = {}
        for local, path in enumerate(label_rows["image_relative_path"]):
            members.setdefault(components.find(local), []).append(str(path))
        component_ids = {
            root: f"class-{int(label):03d}-proxy-{stable_id(*sorted(paths_in_group))}"
            for root, paths_in_group in members.items()
        }
        for local, global_row in enumerate(global_idx):
            output.at[global_row] = component_ids[components.find(local)]
    return output


def assign_grouped_splits(frame: pd.DataFrame, validation_fraction: float,
                          n_cv_folds: int, seed: int,
                          minimum_groups_per_class: int) -> pd.DataFrame:
    """Assign whole groups to Validation, then balance remaining groups across CV folds."""
    required = {"encoded_label", "group_id", "image_relative_path"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Grouping frame is missing columns: {sorted(missing)}")
    result = frame.copy()
    result["final_split"] = ""
    result["fold_id"] = -1
    failures = []

    for label, label_rows in result.groupby("encoded_label", sort=True):
        group_sizes = label_rows.groupby("group_id").size().to_dict()
        if len(group_sizes) < minimum_groups_per_class:
            failures.append({"encoded_label": int(label), "groups": len(group_sizes),
                             "required": minimum_groups_per_class})
            continue
        ordered_groups = sorted(group_sizes, key=lambda group: stable_id(seed, label, group))
        target = max(1, int(round(len(label_rows) * validation_fraction)))
        validation_groups, validation_rows = [], 0
        for group in ordered_groups:
            groups_left_after = len(ordered_groups) - len(validation_groups) - 1
            if validation_rows < target and groups_left_after >= n_cv_folds:
                validation_groups.append(group)
                validation_rows += int(group_sizes[group])
        training_groups = [group for group in ordered_groups if group not in validation_groups]
        if not validation_groups or len(training_groups) < n_cv_folds:
            failures.append({"encoded_label": int(label), "groups": len(group_sizes),
                             "required": n_cv_folds + 1})
            continue

        validation_mask = (result["encoded_label"] == label) & result["group_id"].isin(validation_groups)
        training_mask = (result["encoded_label"] == label) & result["group_id"].isin(training_groups)
        result.loc[validation_mask, "final_split"] = "Validation"
        result.loc[training_mask, "final_split"] = "Training"

        fold_loads = np.zeros(n_cv_folds, dtype=np.int64)
        for group in sorted(training_groups, key=lambda item: (-group_sizes[item], stable_id(seed, item))):
            fold = int(np.argmin(fold_loads))
            group_mask = training_mask & (result["group_id"] == group)
            result.loc[group_mask, "fold_id"] = fold
            fold_loads[fold] += int(group_sizes[group])

    if failures:
        examples = pd.DataFrame(failures).sort_values("groups").head(20).to_dict("records")
        raise ValueError(
            "Grouped split refused: some classes do not have enough proxy groups. "
            f"Examples: {examples}")
    return result


def validate_grouped_manifest(frame: pd.DataFrame, n_cv_folds: int) -> dict:
    train_val = frame[frame["final_split"].isin(["Training", "Validation"])].copy()
    overlap = (train_val.groupby("group_id")["final_split"].nunique() > 1)
    if overlap.any():
        raise AssertionError(f"{int(overlap.sum())} group IDs cross Training/Validation")
    if (train_val["final_split"] == "").any():
        raise AssertionError("Some SourceTraining rows have no final split")
    training = train_val[train_val["final_split"] == "Training"]
    invalid_folds = sorted(set(training["fold_id"].astype(int)) - set(range(n_cv_folds)))
    if invalid_folds:
        raise AssertionError(f"Unexpected training fold IDs: {invalid_folds}")
    fold_class_counts = training.groupby("fold_id")["encoded_label"].nunique()
    expected_classes = int(train_val["encoded_label"].nunique())
    if len(fold_class_counts) != n_cv_folds or (fold_class_counts != expected_classes).any():
        raise AssertionError("Every training fold must contain every class")
    return {
        "rows": int(len(frame)),
        "source_training_rows": int(len(train_val)),
        "locked_test_rows": int((frame["final_split"] == "Test").sum()),
        "classes": expected_classes,
        "groups": int(train_val["group_id"].nunique()),
        "training_rows": int((train_val["final_split"] == "Training").sum()),
        "validation_rows": int((train_val["final_split"] == "Validation").sum()),
        "fold_rows": {str(int(key)): int(value) for key, value in training.groupby("fold_id").size().items()},
        "train_validation_group_overlap": 0,
        "test_independence": "not assessed; official Test remained locked",
    }


def run_audit(images_zip: Path, manifest_member: str, project_root: Path,
              settings: dict, rebuild: bool = False) -> dict:
    paths = resolve_paths(project_root, settings)
    paths.cache.mkdir(parents=True, exist_ok=True)
    paths.results.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest_from_archive(images_zip, manifest_member)
    pool = manifest[manifest["source_split"] == SOURCE_TRAIN].copy()
    create_embedding_shards(images_zip, pool, paths, settings, rebuild=rebuild)
    metadata, embeddings = load_embedding_shards(paths)
    pairs = old_validation_neighbors(metadata, embeddings)
    thresholds = threshold_summary(pairs, settings)
    pairs.to_csv(paths.results / "old_validation_nearest_training.csv", index=False)
    pairs.head(500).to_csv(paths.results / "nearest_pair_review_sample.csv", index=False)
    thresholds.to_csv(paths.results / "similarity_threshold_summary.csv", index=False)
    summary = {
        "workflow_id": settings["workflow_id"],
        "status": "audit_complete_manifest_not_built",
        "images_zip": str(images_zip),
        "images_zip_sha256": sha256_file(images_zip),
        "source_training_rows": int(len(pool)),
        "old_training_rows": int((pool["pipeline_split"] == "Training").sum()),
        "old_validation_rows": int((pool["pipeline_split"] == "Validation").sum()),
        "classes": int(pool["encoded_label"].nunique()),
        "median_nearest_cosine_similarity": float(pairs["cosine_similarity"].median()),
        "p95_nearest_cosine_similarity": float(pairs["cosine_similarity"].quantile(0.95)),
        "median_nearest_dhash_hamming": float(pairs["dhash_hamming"].median()),
        "proxy_groups_reviewed": bool(settings["proxy_groups"]["reviewed"]),
        "test_used": False,
    }
    write_json(summary, paths.results / "audit_summary.json")
    return summary


def build_manifest(images_zip: Path, manifest_member: str, project_root: Path,
                   settings: dict, accept_proxy_groups: bool = False) -> dict:
    proxy = settings["proxy_groups"]
    if not bool(proxy.get("reviewed")) or not accept_proxy_groups:
        raise PermissionError(
            "Manifest build refused. Review audit outputs, choose thresholds, set "
            "proxy_groups.reviewed=true, and pass --accept-proxy-groups.")
    paths = resolve_paths(project_root, settings)
    original = load_manifest_from_archive(images_zip, manifest_member)
    pool = original[original["source_split"] == SOURCE_TRAIN].copy()
    metadata, embeddings = load_embedding_shards(paths)
    expected = pool.sort_values("image_relative_path")["image_relative_path"].tolist()
    actual = metadata.sort_values("image_relative_path")["image_relative_path"].tolist()
    if expected != actual:
        raise ValueError("Embedding cache does not match the SourceTraining manifest")
    metadata["group_id"] = similarity_groups(metadata, embeddings, settings)
    enriched = pool.drop(columns=["pipeline_split"]).merge(
        metadata[["image_relative_path", "dhash", "group_id"]],
        on="image_relative_path", how="left", validate="one_to_one")
    grouped = assign_grouped_splits(
        enriched,
        validation_fraction=float(settings["validation_fraction"]),
        n_cv_folds=int(settings["n_cv_folds"]),
        seed=int(settings["random_state"]),
        minimum_groups_per_class=int(proxy["minimum_groups_per_class"]),
    )
    grouped["group_method"] = "reviewed_proxy_similarity_cluster"
    grouped["augmentation_parent"] = ""

    test = original[original["source_split"] == LOCKED_TEST].copy()
    test["final_split"] = "Test"
    test["fold_id"] = -1
    test["dhash"] = ""
    test["group_id"] = test["image_relative_path"].map(
        lambda path: f"locked-test-unverified-{stable_id(path)}")
    test["group_method"] = "locked_official_split_not_audited"
    test["augmentation_parent"] = ""
    test = test.drop(columns=["pipeline_split"])

    columns = [
        "image_relative_path", "class_name", "encoded_label", "source_split",
        "final_split", "group_id", "group_method", "sequence_id", "frame_number",
        "fold_id", "dhash", "augmentation_parent",
    ]
    final = pd.concat([grouped[columns], test[columns]], ignore_index=True)
    report = validate_grouped_manifest(final, int(settings["n_cv_folds"]))
    paths.manifest.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(paths.manifest, index=False)
    final[final["final_split"] == "Training"][
        ["image_relative_path", "encoded_label", "group_id", "fold_id"]
    ].to_csv(paths.fold_manifest, index=False)
    report.update({
        "workflow_id": settings["workflow_id"],
        "manifest": str(paths.manifest),
        "manifest_sha256": sha256_file(paths.manifest),
        "grouping_configuration": proxy,
    })
    write_json(report, paths.results / "manifest_validation_report.json")
    return report


def _default_project_root() -> Path:
    colab = Path("/content/drive/MyDrive/ProduceVision360")
    return colab if colab.exists() else Path(__file__).resolve().parents[1]


def _default_manifest_member() -> str:
    return "_pipeline/ProduceVision360_group_pipeline/02_encoded_split_manifest.csv"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "build"))
    parser.add_argument("--project-root", type=Path, default=_default_project_root())
    parser.add_argument("--config", type=Path)
    parser.add_argument("--images-zip", type=Path)
    parser.add_argument("--manifest-member", default=_default_manifest_member())
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--accept-proxy-groups", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = args.project_root.resolve()
    config_path = args.config or project_root / "configs" / "grouped_evaluation_v3.json"
    images_zip = args.images_zip or (
        project_root / "data" / "processed" / "ProduceVision360_group_pipeline_images.zip")
    settings = read_json(config_path)
    if settings.get("workflow_id") != "final_evaluation_v3_grouped":
        raise ValueError("Refusing to run with an unexpected workflow_id")
    if not images_zip.is_file():
        raise FileNotFoundError(f"Image archive not found: {images_zip}")

    if args.command == "audit":
        result = run_audit(images_zip, args.manifest_member, project_root, settings,
                           rebuild=args.rebuild)
    else:
        result = build_manifest(images_zip, args.manifest_member, project_root, settings,
                                accept_proxy_groups=args.accept_proxy_groups)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
