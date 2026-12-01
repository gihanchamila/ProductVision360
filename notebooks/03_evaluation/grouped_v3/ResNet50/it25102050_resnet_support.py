"""Audited grouped-v3 ResNet50 transfer-learning support.

The frozen ImageNet backbone is used as a deterministic feature extractor. Embeddings
are checkpointed in shards; classifier heads are selected with the approved outer
folds and a disjoint approved inner fold for early stopping. Validation images remain
closed until selection and the final Training fit are complete. Official Test is never
listed, decoded, embedded, or evaluated.
"""

from __future__ import annotations

import gc
import hashlib
import io
import json
import os
import platform
import shutil
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import (accuracy_score, f1_score, log_loss,
                             precision_recall_fscore_support, top_k_accuracy_score)


CFG: dict[str, Any] = {}


def configure(settings: dict[str, Any], code_sha256: str) -> None:
    required = {"ROOT", "WORKFLOW", "STORE", "PROTOCOL", "MEMBER_ID", "MODEL_KEY",
                "RUN_TAG", "SEED", "N_CLASSES", "N_TRAIN", "N_VAL", "FOLD_COUNTS",
                "CANDIDATES", "IMAGE_SIZE", "EMBED_BATCH", "EMBED_SHARD_ROWS"}
    missing = required - settings.keys()
    if missing: raise KeyError(f"Missing settings: {sorted(missing)}")
    CFG.clear(); CFG.update(settings); CFG["CODE_SHA256"] = code_sha256


def require(condition: bool, message: str) -> None:
    if not condition: raise RuntimeError(message)


def sha256(path: Path, block: int = 2**20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(block), b""): digest.update(chunk)
    return digest.hexdigest()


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
    if path.suffix == ".parquet": frame.to_parquet(temporary, index=False)
    else: frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def root_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(CFG["ROOT"]) / path


def run_identity() -> str:
    payload = {key: CFG[key] for key in ("MEMBER_ID", "MODEL_KEY", "STORE", "PROTOCOL",
                                         "RUN_TAG", "SEED", "CANDIDATES", "CODE_SHA256")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def initialize() -> dict[str, Any]:
    root = Path(CFG["ROOT"]); base = root / "results/evaluation" / CFG["WORKFLOW"]
    ready_path = (base / "classical_features_universal" / CFG["STORE"] / CFG["PROTOCOL"]
                  / "CLASSICAL_FEATURES_READY.json")
    protocol_path = base / "cv_protocol" / CFG["PROTOCOL"] / "CV_PROTOCOL_READY.json"
    require(ready_path.is_file() and protocol_path.is_file(), "Missing grouped-v3 readiness marker")
    ready, protocol = read_json(ready_path), read_json(protocol_path)
    require(ready.get("status") == "READY" and protocol.get("status") == "READY" and
            protocol.get("selection_approved") is True, "Grouped protocol is not READY")
    require(ready.get("test_images_decoded") is False and
            protocol.get("official_test_images_accessed") is False, "Test lock failed")
    require(ready.get("store_id") == CFG["STORE"] and ready.get("protocol_id") == CFG["PROTOCOL"],
            "Store/protocol identity mismatch")
    require([ready.get("training_originals"), ready.get("validation_originals"), ready.get("classes")]
            == [CFG["N_TRAIN"], CFG["N_VAL"], CFG["N_CLASSES"]], "Population changed")
    require(sha256(protocol_path) == ready["protocol_marker_sha256"],
            "Protocol marker checksum mismatch")
    report_path = root_path(ready["report"]); report = read_json(report_path)
    require(sha256(report_path) == ready["report_sha256"], "Feature report checksum mismatch")
    index_path, manifest_path = root_path(ready["feature_index"]), root_path(ready["protocol_manifest"])
    require(sha256(index_path) == ready["feature_index_sha256"], "Index checksum mismatch")
    require(sha256(manifest_path) == ready["protocol_manifest_sha256"], "Manifest checksum mismatch")
    index, manifest = pd.read_parquet(index_path), pd.read_parquet(manifest_path)
    required = {"row_id", "image_relative_path", "encoded_label", "class_name", "group_id",
                "final_split"}
    require(not (required - set(index.columns)) and index["row_id"].is_unique and
            index["image_relative_path"].is_unique, "Feature index schema/identity mismatch")
    require(not index["final_split"].eq("Test").any(), "Test rows found in development index")
    mcols = ["group_id", "encoded_label", "class_name", "cv_fold_id"]
    require(not (set(mcols) - set(manifest.columns)) and manifest["group_id"].is_unique,
            "CV manifest schema mismatch")
    train = index[index["final_split"].eq("Training")].merge(
        manifest[mcols], on="group_id", how="left", validate="many_to_one",
        suffixes=("", "_protocol"))
    validation = index[index["final_split"].eq("Validation")].copy()
    require(len(train) == CFG["N_TRAIN"] and len(validation) == CFG["N_VAL"],
            "Training/Validation size mismatch")
    require(not train["cv_fold_id"].isna().any() and
            train["encoded_label"].eq(train["encoded_label_protocol"]).all() and
            train["class_name"].eq(train["class_name_protocol"]).all(), "Protocol join mismatch")
    train["cv_fold_id"] = train["cv_fold_id"].astype(np.int8)
    train = train.sort_values("row_id", kind="mergesort").reset_index(drop=True)
    validation = validation.sort_values("row_id", kind="mergesort").reset_index(drop=True)
    require(train["cv_fold_id"].value_counts().sort_index().tolist() == CFG["FOLD_COUNTS"],
            "Fold counts changed")
    require(train.groupby("group_id")["cv_fold_id"].nunique().max() == 1 and
            set(train["group_id"]).isdisjoint(validation["group_id"]), "Proxy-group overlap")
    require(train["encoded_label"].nunique() == CFG["N_CLASSES"] and
            validation["encoded_label"].nunique() == CFG["N_CLASSES"], "Class coverage changed")
    archive = root / "data/processed/ProduceVision360_group_pipeline_images.zip"
    require(archive.is_file(), f"Missing image archive: {archive}")
    expected_archive_sha = report["archive_sha256"].get(archive.name)
    require(isinstance(expected_archive_sha, str), "Image archive digest is not anchored")
    run_id = f"{CFG['RUN_TAG']}__{run_identity()}"
    run = (base / f"{CFG['MEMBER_ID']}_{CFG['MODEL_KEY']}" / CFG["STORE"] /
           CFG["PROTOCOL"] / run_id)
    if (run / "RESNET50_READY.json").exists():
        raise RuntimeError(f"Completed run is immutable: {run}. Change RUN_TAG intentionally.")
    run.mkdir(parents=True, exist_ok=True)
    atomic_json(run / "run_config.json", {
        "schema_version": 1, "run_id": run_id, "created_at_utc": utc_now(),
        "workflow_id": CFG["WORKFLOW"], "member_id": CFG["MEMBER_ID"],
        "model_key": CFG["MODEL_KEY"], "store_id": CFG["STORE"], "protocol_id": CFG["PROTOCOL"],
        "code_sha256": CFG["CODE_SHA256"], "feature_marker_sha256": sha256(ready_path),
        "protocol_marker_sha256": sha256(protocol_path), "archive_expected_sha256": expected_archive_sha,
        "backbone": "ResNet50",
        "preprocessing": "RGB to BGR; subtract ImageNet means [103.939,116.779,123.68]",
        "candidates": CFG["CANDIDATES"], "test_accessed": False,
        "environment": {"python": platform.python_version(), "numpy": np.__version__}})
    return {"run": run, "run_id": run_id, "train": train, "validation": validation,
            "archive_source": archive, "archive_sha256": expected_archive_sha}


def prepare_local_archive(context: dict[str, Any]) -> Path:
    scratch = Path("/content") / "producevision360_resnet" / context["run_id"]
    if not Path("/content").exists(): scratch = Path(CFG["ROOT"]) / ".scratch" / context["run_id"]
    scratch.mkdir(parents=True, exist_ok=True); destination = scratch / context["archive_source"].name
    require(shutil.disk_usage(scratch).free >= context["archive_source"].stat().st_size + 2**30,
            "Insufficient local disk for the verified image archive")
    if not destination.is_file() or destination.stat().st_size != context["archive_source"].stat().st_size:
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        shutil.copyfile(context["archive_source"], temporary); os.replace(temporary, destination)
    require(sha256(destination) == context["archive_sha256"], "Local image archive checksum mismatch")
    context["scratch"], context["archive"] = scratch, destination
    return destination


def tensorflow_setup() -> dict[str, Any]:
    import tensorflow as tf
    tf.keras.utils.set_random_seed(CFG["SEED"])
    try: tf.config.experimental.enable_op_determinism()
    except Exception: pass
    gpus = tf.config.list_physical_devices("GPU")
    require(bool(gpus), "ResNet embedding extraction requires a Colab GPU runtime")
    from tensorflow.keras import mixed_precision
    mixed_precision.set_global_policy("mixed_float16")
    return {"tensorflow": tf.__version__, "gpus": [gpu.name for gpu in gpus],
            "mixed_precision_policy": mixed_precision.global_policy().name}


def build_backbone():
    import tensorflow as tf
    model = tf.keras.applications.ResNet50(
        include_top=False, weights="imagenet", pooling="avg",
        input_shape=(*CFG["IMAGE_SIZE"], 3))
    model.trainable = False
    return model


def preprocess_pixels(pixels: np.ndarray) -> np.ndarray:
    """Apply the official ResNet50 RGB-to-BGR ImageNet preprocessing."""
    import tensorflow as tf
    return tf.keras.applications.resnet50.preprocess_input(pixels.astype(np.float32))


def _archive_members(handle: zipfile.ZipFile) -> dict[str, str]:
    return {name.replace("\\", "/").lstrip("./"): name for name in handle.namelist()}


def _read_batch(handle: zipfile.ZipFile, members: dict[str, str], paths: list[str]) -> np.ndarray:
    images = []
    for raw in paths:
        key = str(raw).replace("\\", "/").lstrip("./")
        require(not key.startswith("Test/"), "Attempted Test image access")
        require(key in members, f"Image missing from archive: {key}")
        with Image.open(io.BytesIO(handle.read(members[key]))) as image:
            rgb = image.convert("RGB")
            if rgb.size != tuple(reversed(CFG["IMAGE_SIZE"])):
                rgb = rgb.resize(tuple(reversed(CFG["IMAGE_SIZE"])), Image.Resampling.BILINEAR)
            images.append(np.asarray(rgb, dtype=np.uint8))
    return np.stack(images)


def _embedding_block_identity(block: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for row in block[["row_id", "image_relative_path", "encoded_label"]].itertuples(index=False, name=None):
        digest.update(json.dumps([str(row[0]), str(row[1]), int(row[2])], separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def embed_population(context: dict[str, Any], split: str) -> Path:
    require(split in {"training", "validation"}, "Unsupported embedding split")
    if split == "validation":
        require((context["run"] / "FINAL_FIT.json").is_file(),
                "Validation is locked until selection and final Training fit")
    frame = context["train"] if split == "training" else context["validation"]
    out = context["run"] / "embeddings" / split; out.mkdir(parents=True, exist_ok=True)
    backbone = build_backbone(); import tensorflow as tf
    with zipfile.ZipFile(context["archive"]) as archive:
        members = _archive_members(archive)
        for shard, start in enumerate(range(0, len(frame), CFG["EMBED_SHARD_ROWS"])):
            stop = min(len(frame), start + CFG["EMBED_SHARD_ROWS"]); block = frame.iloc[start:stop]
            path, marker = out / f"shard_{shard:04d}.npz", out / f"shard_{shard:04d}.json"
            identity = {"run_id": context["run_id"], "model_key": CFG["MODEL_KEY"],
                        "code_sha256": CFG["CODE_SHA256"], "population_sha256": _embedding_block_identity(block)}
            if marker.is_file():
                record = read_json(marker)
                require(path.is_file() and sha256(path) == record["sha256"] and
                        record["start"] == start and record["stop"] == stop and
                        all(record.get(key) == value for key, value in identity.items()),
                        f"Embedding checkpoint mismatch: {path}")
                continue
            parts = []
            for batch_start in range(0, len(block), CFG["EMBED_BATCH"]):
                paths = block["image_relative_path"].iloc[batch_start:batch_start+CFG["EMBED_BATCH"]].tolist()
                pixels = _read_batch(archive, members, paths)
                embedding = backbone.predict(preprocess_pixels(pixels),
                                             batch_size=len(pixels), verbose=0)
                parts.append(np.asarray(embedding, dtype=np.float16))
            X = np.concatenate(parts); require(X.shape == (len(block), 2048) and np.isfinite(X).all(),
                                               "Invalid ResNet embeddings")
            temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.npz")
            np.savez(temporary, X=X, row_id=block["row_id"].astype(str).to_numpy(),
                     y=block["encoded_label"].to_numpy(dtype=np.int32))
            os.replace(temporary, path)
            atomic_json(marker, {"sha256": sha256(path), "start": start, "stop": stop,
                                 "rows": len(block), "dimensions": 2048, **identity})
            print(f"{split} embeddings: {stop:,}/{len(frame):,}", flush=True)
    del backbone; tf.keras.backend.clear_session(); gc.collect()
    atomic_json(out / "EMBEDDINGS_READY.json", {"status": "READY", "rows": len(frame),
                                                "shards": int(np.ceil(len(frame)/CFG["EMBED_SHARD_ROWS"])),
                                                "dimensions": 2048, "split": split})
    return out


def load_embeddings(context: dict[str, Any], split: str) -> tuple[np.ndarray, np.ndarray]:
    frame = context["train"] if split == "training" else context["validation"]
    directory = context["run"] / "embeddings" / split
    require((directory / "EMBEDDINGS_READY.json").is_file(), f"{split} embeddings are not READY")
    arrays, rows, labels = [], [], []
    for path in sorted(directory.glob("shard_*.npz")):
        marker = read_json(path.with_suffix(".json")); require(sha256(path) == marker["sha256"],
                                                               "Embedding shard checksum mismatch")
        with np.load(path, allow_pickle=False) as saved:
            arrays.append(saved["X"]); rows.append(saved["row_id"]); labels.append(saved["y"])
    X, row_id, y = np.concatenate(arrays), np.concatenate(rows), np.concatenate(labels)
    require(X.shape == (len(frame), 2048) and
            np.array_equal(row_id.astype(str), frame["row_id"].astype(str).to_numpy()) and
            np.array_equal(y, frame["encoded_label"].to_numpy()), "Embedding identity mismatch")
    return X, y.astype(np.int32)


def build_head(spec: dict[str, Any]):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(CFG["SEED"])
    regularizer = tf.keras.regularizers.l2(float(spec["l2"])) if spec["l2"] else None
    inputs = tf.keras.Input((2048,), dtype=tf.float32, name="resnet_embedding")
    x = inputs
    if int(spec["hidden_units"]) > 0:
        x = tf.keras.layers.Dense(int(spec["hidden_units"]), activation="swish",
                                  kernel_regularizer=regularizer)(x)
        x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(float(spec["dropout"]))(x)
    outputs = tf.keras.layers.Dense(CFG["N_CLASSES"], activation="softmax", dtype="float32")(x)
    model = tf.keras.Model(inputs, outputs, name="resnet50_head")
    model.compile(optimizer=tf.keras.optimizers.AdamW(
                      learning_rate=float(spec["learning_rate"]), weight_decay=float(spec["weight_decay"])),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def restored_best_epoch(history: dict[str, list[float]]) -> int:
    values = np.asarray(history.get("val_loss", []), dtype=np.float64)
    require(values.size > 0 and np.isfinite(values).all(), "Missing or invalid validation-loss history")
    return int(np.argmin(values)) + 1


def _class_weight(y: np.ndarray) -> dict[int, float]:
    counts = np.bincount(y, minlength=CFG["N_CLASSES"]).astype(float)
    require(np.all(counts > 0), "A fitting population lacks a class")
    values = len(y) / (CFG["N_CLASSES"] * counts)
    return {index: float(value) for index, value in enumerate(values)}


def metrics(y: np.ndarray, probability: np.ndarray, groups: pd.Series | np.ndarray) -> dict[str, float]:
    prediction = probability.argmax(axis=1); labels = np.arange(CFG["N_CLASSES"])
    group_values = pd.Series(np.asarray(groups).astype(str)); weights = 1/group_values.map(group_values.value_counts()).to_numpy()
    return {"accuracy": float(accuracy_score(y, prediction)),
            "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, prediction, average="weighted", zero_division=0)),
            "group_weighted_macro_f1": float(f1_score(y, prediction, average="macro",
                                                       sample_weight=weights, zero_division=0)),
            "log_loss": float(log_loss(y, probability, labels=labels)),
            "top3_accuracy": float(top_k_accuracy_score(y, probability, k=3, labels=labels)),
            "top5_accuracy": float(top_k_accuracy_score(y, probability, k=5, labels=labels))}


def run_dummy(context: dict[str, Any], y: np.ndarray) -> pd.DataFrame:
    """Training-prior baseline on the same outer folds; no image features are used."""
    fold_ids = context["train"]["cv_fold_id"].to_numpy(); rows = []
    for fold in range(5):
        fit, held = fold_ids != fold, fold_ids == fold
        prior = np.bincount(y[fit], minlength=CFG["N_CLASSES"]).astype(np.float64)
        prior /= prior.sum(); probability = np.repeat(prior[None, :], held.sum(), axis=0)
        rows.append({"candidate": "dummy_prior", "fold": fold,
                     **metrics(y[held], probability,
                               context["train"].loc[held, "group_id"])})
    result = pd.DataFrame(rows); atomic_table(result, context["run"] / "dummy_cv.csv")
    return result


def checkpoint(run: Path, candidate_id: str, fold: int) -> Path:
    return run / "cv" / candidate_id / f"fold_{fold}"


def run_search(context: dict[str, Any], X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    import tensorflow as tf
    fold_ids = context["train"]["cv_fold_id"].to_numpy(); rows = []
    for spec in CFG["CANDIDATES"]:
        for outer in range(5):
            inner = (outer + 1) % 5
            fit = np.flatnonzero((fold_ids != outer) & (fold_ids != inner))
            early = np.flatnonzero(fold_ids == inner); held = np.flatnonzero(fold_ids == outer)
            require(set(context["train"].iloc[fit]["group_id"]).isdisjoint(
                    context["train"].iloc[early]["group_id"]) and
                    set(context["train"].iloc[fit]["group_id"]).isdisjoint(
                    context["train"].iloc[held]["group_id"]), "Nested group overlap")
            directory = checkpoint(context["run"], spec["id"], outer)
            marker, metric_path = directory / "TASK_COMPLETE.json", directory / "metrics.json"
            pred_path = directory / "predictions.npz"
            if marker.is_file():
                mark = read_json(marker); require(sha256(metric_path) == mark["metrics_sha256"] and
                                                  sha256(pred_path) == mark["predictions_sha256"],
                                                  "Head checkpoint checksum mismatch")
                rows.append(read_json(metric_path)); continue
            tf.keras.backend.clear_session(); head = build_head(spec)
            callbacks = [tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=int(spec["patience"]), restore_best_weights=True,
                min_delta=1e-4)]
            started = time.perf_counter()
            history = head.fit(X[fit], y[fit], validation_data=(X[early], y[early]),
                               epochs=int(spec["max_epochs"]), batch_size=int(spec["batch_size"]),
                               class_weight=_class_weight(y[fit]) if spec["balanced"] else None,
                               callbacks=callbacks, verbose=2)
            elapsed = time.perf_counter() - started
            probability = head.predict(X[held], batch_size=int(spec["batch_size"]), verbose=0).astype(np.float32)
            best_epoch = restored_best_epoch(history.history)
            record = {"candidate": spec["id"], "outer_fold": outer, "inner_fold": inner,
                      "fit_rows": len(fit), "early_stop_rows": len(early), "held_rows": len(held),
                      "epochs": best_epoch, "restored_best_epoch": best_epoch,
                      "epochs_executed": len(history.history["loss"]), "fit_seconds": elapsed,
                      **metrics(y[held], probability, context["train"].iloc[held]["group_id"])}
            directory.mkdir(parents=True, exist_ok=True)
            temporary = pred_path.with_name(f".{pred_path.name}.{uuid.uuid4().hex}.tmp.npz")
            np.savez_compressed(temporary, row_id=context["train"].iloc[held]["row_id"].astype(str),
                                y_true=y[held], probability=probability)
            os.replace(temporary, pred_path); atomic_json(metric_path, record)
            atomic_json(marker, {"metrics_sha256": sha256(metric_path),
                                 "predictions_sha256": sha256(pred_path)})
            rows.append(record); del head, probability; tf.keras.backend.clear_session(); gc.collect()
            print(f"{spec['id']} fold {outer}: macro F1={record['macro_f1']:.6f}, epochs={record['epochs']}")
    result = pd.DataFrame(rows).sort_values(["candidate", "outer_fold"]).reset_index(drop=True)
    atomic_table(result, context["run"] / "cv_fold_metrics.csv"); return result


def select_candidate(context: dict[str, Any], result: pd.DataFrame) -> dict[str, Any]:
    summary = (result.groupby("candidate", as_index=False)
               .agg(folds=("outer_fold", "count"), mean_macro_f1=("macro_f1", "mean"),
                    std_macro_f1=("macro_f1", lambda values: float(np.std(values, ddof=0))), mean_group_f1=("group_weighted_macro_f1", "mean"),
                    mean_log_loss=("log_loss", "mean"), median_epochs=("restored_best_epoch", "median"),
                    mean_epochs_executed=("epochs_executed", "mean"),
                    total_fit_seconds=("fit_seconds", "sum")))
    eligible = summary[summary["folds"] == 5].sort_values(
        ["mean_macro_f1", "candidate"], ascending=[False, True], kind="mergesort")
    require(not eligible.empty, "No complete ResNet candidate")
    winner = str(eligible.iloc[0]["candidate"])
    spec = next(item for item in CFG["CANDIDATES"] if item["id"] == winner)
    probability = np.empty((CFG["N_TRAIN"], CFG["N_CLASSES"]), dtype=np.float32)
    indexer = pd.Index(context["train"]["row_id"].astype(str))
    covered = np.zeros(CFG["N_TRAIN"], dtype=bool)
    for fold in range(5):
        with np.load(checkpoint(context["run"], winner, fold) / "predictions.npz",
                     allow_pickle=False) as saved:
            positions = indexer.get_indexer(saved["row_id"].astype(str))
            require(np.all(positions >= 0) and not covered[positions].any(),
                    "OOF row identity mismatch")
            probability[positions] = saved["probability"]; covered[positions] = True
    require(covered.all(), "Selected candidate has incomplete OOF coverage")
    pooled_oof = metrics(context["train"]["encoded_label"].to_numpy(dtype=np.int32),
                         probability, context["train"]["group_id"])
    oof_path = context["run"] / "oof_predictions.npz"
    temporary = context["run"] / ".oof_predictions.tmp.npz"
    np.savez_compressed(temporary, row_id=context["train"]["row_id"].astype(str),
                        y_true=context["train"]["encoded_label"].to_numpy(dtype=np.int32),
                        y_pred=probability.argmax(axis=1).astype(np.int32), probability=probability)
    os.replace(temporary, oof_path)
    selection = {"selected": spec, "recommended_epochs": int(eligible.iloc[0]["median_epochs"]),
                 "mean_fold_macro_f1": float(eligible.iloc[0]["mean_macro_f1"]),
                 "std_fold_macro_f1": float(eligible.iloc[0]["std_macro_f1"]),
                 "pooled_oof": pooled_oof,
                 "selection_rule": "highest mean outer-fold macro F1; candidate id tie-break",
                 "validation_used_for_selection": False, "selected_at_utc": utc_now()}
    atomic_table(summary.sort_values("mean_macro_f1", ascending=False),
                 context["run"] / "candidate_summary.csv")
    atomic_json(context["run"] / "selection.json", selection); return selection


def fit_final(context: dict[str, Any], X: np.ndarray, y: np.ndarray,
              selection: dict[str, Any]):
    import tensorflow as tf
    path, marker = context["run"] / "head.keras", context["run"] / "FINAL_FIT.json"
    if marker.is_file():
        record = read_json(marker); require(sha256(path) == record["head_sha256"],
                                            "Final head checksum mismatch")
        return tf.keras.models.load_model(path)
    tf.keras.backend.clear_session(); head = build_head(selection["selected"])
    epochs = max(1, int(selection["recommended_epochs"])); started = time.perf_counter()
    history = head.fit(X, y, epochs=epochs, batch_size=int(selection["selected"]["batch_size"]),
                       class_weight=_class_weight(y) if selection["selected"]["balanced"] else None,
                       verbose=2)
    elapsed = time.perf_counter() - started; head.save(path)
    atomic_json(context["run"] / "final_history.json", history.history)
    atomic_json(marker, {"head_sha256": sha256(path), "fit_rows": len(y), "epochs": epochs,
                         "fit_seconds": elapsed})
    return head


def evaluate_validation(context: dict[str, Any], head) -> dict[str, Any]:
    X, y = load_embeddings(context, "validation"); spec = read_json(context["run"] / "selection.json")["selected"]
    started = time.perf_counter(); probability = head.predict(
        X, batch_size=int(spec["batch_size"]), verbose=0).astype(np.float32)
    seconds = time.perf_counter() - started; prediction = probability.argmax(axis=1)
    result = {"rows": len(y), "groups": int(context["validation"]["group_id"].nunique()),
              **metrics(y, probability, context["validation"]["group_id"]),
              "prediction_seconds_embeddings_to_probabilities": seconds}
    precision, recall, f1, support = precision_recall_fscore_support(
        y, prediction, labels=np.arange(CFG["N_CLASSES"]), zero_division=0)
    names = (context["validation"][["encoded_label", "class_name"]].drop_duplicates()
             .set_index("encoded_label")["class_name"].reindex(range(CFG["N_CLASSES"])))
    atomic_table(pd.DataFrame({"encoded_label": np.arange(CFG["N_CLASSES"]),
                               "class_name": names.to_numpy(), "precision": precision,
                               "recall": recall, "f1": f1, "images": support}),
                 context["run"] / "validation_per_class.csv")
    temporary = context["run"] / ".validation_predictions.tmp.npz"
    np.savez_compressed(temporary, row_id=context["validation"]["row_id"].astype(str),
                        y_true=y, y_pred=prediction, probability=probability)
    os.replace(temporary, context["run"] / "validation_predictions.npz")
    atomic_json(context["run"] / "validation_metrics.json", result); return result


def export_image_model(context: dict[str, Any], head) -> Path:
    import tensorflow as tf
    backbone = build_backbone(); inputs = tf.keras.Input((*CFG["IMAGE_SIZE"], 3), dtype=tf.uint8,
                                                         name="rgb_0_255")
    # A frozen 1x1 convolution implements RGB->BGR plus mean subtraction using
    # only standard serializable Keras layers (no unsafe Lambda deserialization).
    preprocessing = tf.keras.layers.Conv2D(
        3, 1, use_bias=True, trainable=False, name="resnet50_preprocessing")
    x = preprocessing(tf.cast(inputs, tf.float32))
    embedding = backbone(x, training=False)
    probability = head(embedding, training=False)
    model = tf.keras.Model(inputs, probability, name="producevision360_resnet50")
    kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
    kernel[0, 0, 2, 0] = 1.0  # RGB blue -> BGR channel 0
    kernel[0, 0, 1, 1] = 1.0
    kernel[0, 0, 0, 2] = 1.0  # RGB red  -> BGR channel 2
    preprocessing.set_weights([
        kernel, np.asarray([-103.939, -116.779, -123.68], dtype=np.float32)])
    path = context["run"] / "image_model.keras"; model.save(path)
    sample = context["validation"].head(min(16, len(context["validation"])))
    with zipfile.ZipFile(context["archive"]) as archive:
        pixels = _read_batch(archive, _archive_members(archive), sample["image_relative_path"].tolist())
    reference = head(backbone(preprocess_pixels(pixels), training=False), training=False).numpy().astype(np.float32)
    exported = model(pixels, training=False).numpy().astype(np.float32)
    max_error = float(np.max(np.abs(reference - exported)))
    require(np.allclose(reference, exported, rtol=1e-5, atol=1e-5), "Exported image-model parity failed")
    atomic_json(context["run"] / "IMAGE_MODEL.json", {"sha256": sha256(path),
                                                       "input_shape": [None,*CFG["IMAGE_SIZE"],3],
                                                       "input_dtype": "uint8", "parity_rows": len(sample),
                                                       "parity_max_abs_error": max_error})
    return path


def finalize(context: dict[str, Any], selection: dict[str, Any], validation: dict[str, Any],
             runtime: dict[str, Any]) -> dict[str, Any]:
    import tensorflow as tf
    head_path, model_path = context["run"] / "head.keras", context["run"] / "image_model.keras"
    head_parameters = int(tf.keras.models.load_model(head_path).count_params())
    summary = {"status": "READY", "workflow_id": CFG["WORKFLOW"],
               "member_id": CFG["MEMBER_ID"], "model_key": CFG["MODEL_KEY"],
               "run_id": context["run_id"], "store_id": CFG["STORE"], "protocol_id": CFG["PROTOCOL"],
               "selected": selection["selected"], "selected_epochs": selection["recommended_epochs"],
               "cv_mean_macro_f1": selection["mean_fold_macro_f1"],
               "cv_std_macro_f1": selection["std_fold_macro_f1"], "validation": validation,
               "training_originals": CFG["N_TRAIN"], "validation_originals": CFG["N_VAL"],
               "head_sha256": sha256(head_path), "image_model_sha256": sha256(model_path),
               "head_parameters": head_parameters,
               "runtime": runtime, "test_images_accessed": False,
               "validation_used_for_selection": False, "backbone_trainable": False,
               "preprocessing": "RGB to BGR; subtract ImageNet means [103.939,116.779,123.68]",
               "physical_specimen_independence_certified": False,
               "limitations": ["Frozen ImageNet backbone; only the classifier head is trained.",
                               "Proxy groups do not certify physical specimen identity.",
                               "Grouped Validation has historical evaluation exposure."],
               "completed_at_utc": utc_now()}
    atomic_json(context["run"] / "executive_summary.json", summary)
    model_summary = {
        "schema_version": 1,
        "model": {"key": CFG["MODEL_KEY"], "display_name": "ResNet50",
                  "family": "cnn_transfer_learning", "member_id": CFG["MEMBER_ID"],
                  "input_features": "224x224 RGB images via frozen ImageNet ResNet50"},
        "dataset": {"training_originals": CFG["N_TRAIN"],
                    "validation_originals": CFG["N_VAL"], "classes": CFG["N_CLASSES"],
                    "grouped_protocol": CFG["PROTOCOL"]},
        "search": {"method": "Nested grouped Keras candidate search",
                   "implementation": "Explicit resumable outer/inner fold orchestration; Keras fit and EarlyStopping perform each training trial",
                   "why_not_generic_tuner": "GridSearchCV and stock KerasTuner do not preserve the approved outer fold plus disjoint inner early-stopping fold and per-fold resume contract without custom orchestration",
                   "primary_metric": "outer-fold macro F1", "configurations": len(CFG["CANDIDATES"]),
                   "outer_folds": 5, "total_head_fits": len(CFG["CANDIDATES"]) * 5,
                   "selection_rule": selection["selection_rule"]},
        "selected_hyperparameters": {**selection["selected"],
                                     "selected_epochs": selection["recommended_epochs"]},
        "cv_metrics": {"macro_f1_mean": selection["mean_fold_macro_f1"],
                       "macro_f1_std": selection["std_fold_macro_f1"],
                       **selection["pooled_oof"]},
        "validation_metrics": {key: validation[key] for key in
            ("accuracy", "macro_f1", "weighted_f1", "group_weighted_macro_f1",
             "top3_accuracy", "top5_accuracy", "log_loss")},
        "runtime": {"tensorflow": runtime,
                    "final_fit": read_json(context["run"] / "FINAL_FIT.json"),
                    "validation_head_prediction_seconds":
                        validation["prediction_seconds_embeddings_to_probabilities"]},
        "artifact": {"image_model_path": str(model_path.relative_to(CFG["ROOT"])),
                     "results_path": str(context["run"].relative_to(CFG["ROOT"])),
                     "image_model_bytes": model_path.stat().st_size,
                     "head_parameters": head_parameters},
        "safety": {"validation_used_for_selection": False, "test_images_accessed": False,
                   "physical_specimen_independence_certified": False,
                   "probability_note": "Softmax probabilities; calibration was not separately fitted",
                   "backbone_trainable": False},
        "limitations": summary["limitations"],
    }
    atomic_json(context["run"] / "model_summary.json", model_summary)
    atomic_json(context["run"] / "verification_report.json", {
        "schema_version": 1, "status": "VERIFIED", "run_id": context["run_id"],
        "verified_at_utc": utc_now(),
        "checks": {"upstream_readiness_markers": True, "approved_grouped_folds": True,
                   "outer_inner_heldout_groups_disjoint": True,
                   "training_validation_row_disjoint": True,
                   "training_validation_group_disjoint": True,
                   "validation_excluded_from_selection": True, "official_test_locked": True,
                   "embedding_shards_checksum_verified": True,
                   "final_head_checksum_verified": True, "image_model_checksum_verified": True,
                   "oof_population_complete": True, "validation_population_complete": True},
        "evidence": {"executive_summary": "executive_summary.json",
                     "model_summary": "model_summary.json", "selection": "selection.json",
                     "validation_metrics": "validation_metrics.json",
                     "candidate_summary": "candidate_summary.csv",
                     "image_model": "IMAGE_MODEL.json"},
        "important_qualification": "Proxy groups do not certify physical specimen identity."})
    _create_summary_plots(context, selection, validation)
    artifacts = {str(p.relative_to(context["run"])): sha256(p)
                 for p in sorted(context["run"].rglob("*"))
                 if p.is_file() and p.name != "RESNET50_READY.json"}
    atomic_json(context["run"] / "RESNET50_READY.json",
                {"schema_version": 1, "status": "READY", "run_id": context["run_id"],
                 "selected_candidate": selection["selected"]["id"],
                 "artifacts_sha256": artifacts, "test_images_accessed": False,
                 "generated_at_utc": utc_now()})
    return summary


def _save_plot(fig, path: Path) -> None:
    fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white"); plt.close(fig)


def _create_summary_plots(context: dict[str, Any], selection: dict[str, Any],
                          validation: dict[str, Any]) -> None:
    sns.set_theme(style="whitegrid", context="notebook", palette="colorblind")
    plots = context["run"] / "plots"; plots.mkdir(exist_ok=True)
    candidates = pd.read_csv(context["run"] / "candidate_summary.csv").sort_values("mean_macro_f1")
    fig, ax = plt.subplots(figsize=(10, 5)); ax.errorbar(candidates.mean_macro_f1, candidates.candidate, xerr=candidates.std_macro_f1, fmt="o", capsize=4); ax.set(xlabel="Outer-fold macro F1 (mean and population std)", ylabel="Head candidate", title="ResNet50 nested grouped head search"); _save_plot(fig, plots / "01_search_results.png")
    common = ["accuracy", "macro_f1", "weighted_f1", "group_weighted_macro_f1", "top3_accuracy", "top5_accuracy"]
    perf = pd.DataFrame([{"population": p, "metric": m, "value": values[m]} for p, values in (("Pooled OOF", selection["pooled_oof"]), ("Grouped Validation", validation)) for m in common]); atomic_table(perf, context["run"] / "performance_summary.csv")
    fig, ax = plt.subplots(figsize=(10, 6)); sns.barplot(data=perf, y="metric", x="value", hue="population", ax=ax); ax.set(xlim=(0, 1), title="Selected ResNet50 head: OOF and Validation metrics"); _save_plot(fig, plots / "02_performance_summary.png")
    weakest = pd.read_csv(context["run"] / "validation_per_class.csv").nsmallest(15, "f1"); fig, ax = plt.subplots(figsize=(10, 7)); sns.barplot(data=weakest, y="class_name", x="f1", color="steelblue", ax=ax); ax.set(xlim=(0, 1), title="15 weakest grouped Validation classes"); _save_plot(fig, plots / "03_weakest_validation_classes.png")
    with np.load(context["run"] / "validation_predictions.npz", allow_pickle=False) as data: true, pred = data["y_true"], data["y_pred"]
    names = context["validation"][["encoded_label", "class_name"]].drop_duplicates().set_index("encoded_label").class_name.to_dict(); pairs = pd.DataFrame({"y_true": true, "y_pred": pred}); pairs = pairs[pairs.y_true != pairs.y_pred].groupby(["y_true", "y_pred"]).size().rename("count").reset_index().sort_values("count", ascending=False).head(15); pairs["actual_class"] = pairs.y_true.map(names); pairs["predicted_class"] = pairs.y_pred.map(names); pairs["pair"] = pairs.actual_class.astype(str) + " -> " + pairs.predicted_class.astype(str); atomic_table(pairs, context["run"] / "validation_confusion_pairs.csv")
    fig, ax = plt.subplots(figsize=(11, 7)); sns.barplot(data=pairs, y="pair", x="count", color="steelblue", ax=ax) if len(pairs) else ax.text(.5, .5, "No Validation misclassifications", ha="center", transform=ax.transAxes); ax.set_title("Most frequent grouped Validation confusion pairs"); _save_plot(fig, plots / "04_validation_confusion_pairs.png")
    history = read_json(context["run"] / "final_history.json"); epochs = np.arange(1, len(history.get("loss", [])) + 1); fig, ax = plt.subplots(figsize=(9, 5)); ax.plot(epochs, history.get("loss", []), marker="o"); ax.set(xlabel="Epoch", ylabel="Training loss", title="Final classifier-head training history"); _save_plot(fig, plots / "05_final_training_loss.png")


def human_summary_tables(context: dict[str, Any]) -> dict[str, pd.DataFrame]:
    s = read_json(context["run"] / "model_summary.json")
    overview = pd.DataFrame([("Model", s["model"]["display_name"]), ("Model family", s["model"]["family"]), ("Input", s["model"]["input_features"]), ("Search method", s["search"]["method"]), ("Head configurations", s["search"]["configurations"]), ("Total head CV fits", s["search"]["total_head_fits"]), ("Training originals", s["dataset"]["training_originals"]), ("Validation originals", s["dataset"]["validation_originals"]), ("Classes", s["dataset"]["classes"]), ("Trainable head parameters", s["artifact"]["head_parameters"])], columns=["Item", "Value"])
    parameters = pd.DataFrame(list(s["selected_hyperparameters"].items()), columns=["Hyperparameter", "Selected value"])
    cv, val = s["cv_metrics"], s["validation_metrics"]; metrics_table = pd.DataFrame([("CV macro F1 mean", cv["macro_f1_mean"]), ("CV macro F1 std", cv["macro_f1_std"]), ("Pooled OOF macro F1", cv["macro_f1"]), ("Validation accuracy", val["accuracy"]), ("Validation macro F1", val["macro_f1"]), ("Validation weighted F1", val["weighted_f1"]), ("Validation group-weighted macro F1", val["group_weighted_macro_f1"]), ("Validation top-3 accuracy", val["top3_accuracy"]), ("Validation top-5 accuracy", val["top5_accuracy"]), ("Validation log loss", val["log_loss"])], columns=["Metric", "Value"]); metrics_table["Value"] = metrics_table.Value.astype(float).round(6)
    safety = pd.DataFrame([("Validation used for selection", s["safety"]["validation_used_for_selection"]), ("Official Test accessed", s["safety"]["test_images_accessed"]), ("Backbone trainable", s["safety"]["backbone_trainable"]), ("Physical specimen independence certified", s["safety"]["physical_specimen_independence_certified"]), ("Probability interpretation", s["safety"]["probability_note"])], columns=["Safety check", "Status"])
    return {"overview": overview, "hyperparameters": parameters, "metrics": metrics_table, "safety": safety}


def key_plot_paths(context: dict[str, Any]) -> list[Path]:
    return sorted((context["run"] / "plots").glob("*.png"))
