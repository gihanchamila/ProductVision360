"""Shared, leakage-aware transfer-learning workflow for ProduceVision360.

Backbones are frozen ImageNet feature extractors. Embeddings are cached so every
head configuration and outer CV fold can be reproduced cheaply. Hyperparameters
are selected only from outer-CV scores; the shared Validation split is reserved
for the final six-model comparison. Test data is never loaded by this module's
normal training entry points.
"""

from __future__ import annotations

import gc
import time
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from . import config as cfg
from . import evaluation as ev


def _tf():
    import tensorflow as tf
    return tf


def application_parts(spec: cfg.ModelSpec):
    """Return the configured Keras application class and preprocessing function."""
    tf = _tf()
    module = getattr(tf.keras.applications, spec.keras_module)
    return getattr(module, spec.keras_application), module.preprocess_input


def build_backbone(spec: cfg.ModelSpec):
    application, _ = application_parts(spec)
    model = application(include_top=False, weights='imagenet', pooling='avg',
                        input_shape=(224, 224, 3))
    model.trainable = False
    return model


def image_batches(archive, paths, preprocess, batch_size=cfg.EMBED_BATCH_SIZE):
    """Yield preprocessed image batches with a visible file-level progress bar."""
    paths = list(paths)
    bar = tqdm(total=len(paths), desc='Embedding images', unit='image')
    try:
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start:start + batch_size]
            images = np.stack([archive.read_rgb(path) for path in batch_paths]).astype(np.float32)
            bar.update(len(batch_paths))
            yield preprocess(images)
    finally:
        bar.close()


def cache_embeddings(archive, frame: pd.DataFrame, spec: cfg.ModelSpec, path: Path,
                     overwrite: bool = False) -> Path:
    """Cache embeddings and row metadata; an existing complete cache is resumed."""
    path = Path(path)
    if path.is_file() and not overwrite:
        with np.load(path, allow_pickle=True) as cached:
            if len(cached['y']) == len(frame):
                print(f'Reusing {len(frame):,} cached embeddings: {path}')
                return path
        raise ValueError(f'Incomplete cache exists at {path}; rerun with overwrite=True')

    required = {'image_relative_path', 'encoded_label'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'Embedding frame missing columns: {sorted(missing)}')
    cfg.ensure_dirs(path.parent)
    backbone = build_backbone(spec)
    _, preprocess = application_parts(spec)
    embeddings = np.empty((len(frame), int(spec.embedding_dim)), dtype=np.float16)
    cursor = 0
    for batch in image_batches(archive, frame['image_relative_path'], preprocess):
        block = backbone.predict(batch, verbose=0).astype(np.float16)
        embeddings[cursor:cursor + len(block)] = block
        cursor += len(block)
    payload = {
        'X': embeddings,
        'y': frame['encoded_label'].to_numpy(np.int32),
        'image_relative_path': frame['image_relative_path'].astype(str).to_numpy(),
    }
    for column in ('fold_id', 'class_rank'):
        if column in frame:
            payload[column] = frame[column].to_numpy(np.int32)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **payload)
    temporary.replace(path)
    # Release TensorFlow graph and allocator state before another backbone/stage.
    del payload, embeddings, backbone
    _tf().keras.backend.clear_session()
    gc.collect()
    return path


def load_embeddings(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as saved:
        return {name: saved[name] for name in saved.files}


def build_head(input_dim: int, num_classes: int, params: dict):
    tf = _tf()
    cfg.set_seeds()
    layers = [tf.keras.layers.Input(shape=(input_dim,))]
    if params.get('hidden_units', 0):
        layers.extend([
            tf.keras.layers.Dense(int(params['hidden_units']), activation='relu'),
            tf.keras.layers.Dropout(float(params['dropout'])),
        ])
    else:
        layers.append(tf.keras.layers.Dropout(float(params['dropout'])))
    layers.append(tf.keras.layers.Dense(num_classes, activation='softmax'))
    model = tf.keras.Sequential(layers, name='classification_head')
    model.compile(
        optimizer=tf.keras.optimizers.Adam(float(params['learning_rate'])),
        loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


class EpochProgress:
    """Factory for a Keras callback backed by tqdm without importing TF at module import."""

    @staticmethod
    def callback(total: int, description: str):
        tf = _tf()
        bar = tqdm(total=total, desc=description, unit='epoch')

        class Callback(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                bar.set_postfix(loss=f"{logs.get('loss', float('nan')):.3f}",
                                val=f"{logs.get('val_loss', float('nan')):.3f}")
                bar.update(1)

            def on_train_end(self, logs=None):
                bar.close()

        return Callback()


def _complete_params(partial: dict) -> dict:
    return {**cfg.HEAD_BASELINE, **partial}


def cross_validate_head(X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray,
                        num_classes: int, params: dict, run_name: str,
                        checkpoint_dir: Path | None = None) -> dict:
    """Outer five-fold CV with an inner stratified early-stopping split.

    The outer held-out fold is never used for early stopping. This avoids using
    evaluation labels to decide the number of epochs.
    """
    tf = _tf()
    params = _complete_params(params)
    rows, histories = [], []
    unique_folds = sorted(np.unique(fold_ids).tolist())
    for fold in tqdm(unique_folds, desc=f'{run_name}: outer CV', unit='fold'):
        checkpoint = None
        if checkpoint_dir is not None:
            identity_payload = {**params, '__shape__': list(X.shape),
                                '__fold_ids_sha256__': hashlib.sha256(
                                    np.asarray(fold_ids).tobytes()).hexdigest()}
            identity = hashlib.sha256(json.dumps(
                identity_payload, sort_keys=True).encode()).hexdigest()[:12]
            checkpoint = Path(checkpoint_dir) / f'{identity}_fold_{fold}.json'
            if checkpoint.is_file():
                saved = ev.load_json(checkpoint)
                rows.append(saved)
                histories.append({})
                continue
        outer_train = np.where(fold_ids != fold)[0]
        outer_valid = np.where(fold_ids == fold)[0]
        inner_train, inner_valid = train_test_split(
            outer_train, test_size=0.1, random_state=cfg.RANDOM_STATE + int(fold),
            stratify=y[outer_train])
        tf.keras.backend.clear_session()
        head = build_head(X.shape[1], num_classes, params)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=int(params['early_stopping_patience']),
                restore_best_weights=True),
            EpochProgress.callback(int(params['max_epochs']), f'{run_name} fold {fold + 1}'),
        ]
        started = time.perf_counter()
        history = head.fit(
            X[inner_train], y[inner_train], validation_data=(X[inner_valid], y[inner_valid]),
            epochs=int(params['max_epochs']), batch_size=int(params['batch_size']),
            callbacks=callbacks, verbose=0)
        scores = head.predict(X[outer_valid], batch_size=int(params['batch_size']), verbose=0)
        pred = scores.argmax(axis=1)
        row = {
            'fold': int(fold),
            'macro_f1': float(f1_score(y[outer_valid], pred, average='macro', zero_division=0)),
            'accuracy': float(np.mean(pred == y[outer_valid])),
            'epochs': len(history.history['loss']),
            'seconds': time.perf_counter() - started,
        }
        rows.append(row)
        if checkpoint is not None:
            cfg.ensure_dirs(checkpoint.parent)
            ev.save_json(row, checkpoint)
        histories.append(history.history)
    table = pd.DataFrame(rows)
    return {
        'params': params,
        'folds': table,
        'histories': histories,
        'cv_mean': float(table['macro_f1'].mean()),
        'cv_std': float(table['macro_f1'].std(ddof=0)),
        'recommended_epochs': max(1, int(round(table['epochs'].median()))),
    }


def tune_head(X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray,
              num_classes: int, spec: cfg.ModelSpec,
              checkpoint_dir: Path | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Evaluate every model-specific head setting on the same outer folds."""
    runs = spec.search_space['runs']
    if not isinstance(runs, list) or not runs:
        raise ValueError(f'{spec.key} must define its own non-empty search_space["runs"]')
    details, rows = [], []
    for index, params in enumerate(tqdm(runs, desc=f'{spec.display_name}: settings', unit='setting')):
        result = cross_validate_head(X, y, fold_ids, num_classes, params,
                                     f'{spec.experiment_prefix}-{index + 1}', checkpoint_dir)
        details.append(result)
        rows.append({
            'setting': index + 1, **params,
            'cv_macro_f1_mean': result['cv_mean'],
            'cv_macro_f1_std': result['cv_std'],
            'recommended_epochs': result['recommended_epochs'],
            'mean_seconds': float(result['folds']['seconds'].mean()),
        })
        ev.log_experiment(spec, 'tuning', result['params'],
                          cv_summary={'cv_mean': result['cv_mean'], 'cv_std': result['cv_std'],
                                      'cv_folds': cfg.N_FOLDS},
                          train_seconds=float(result['folds']['seconds'].sum()),
                          notes='outer CV; inner split used for early stopping')
    table = pd.DataFrame(rows).sort_values('cv_macro_f1_mean', ascending=False).reset_index(drop=True)
    return table, details


def fit_final_head(X: np.ndarray, y: np.ndarray, num_classes: int,
                   params: dict, epochs: int):
    """Refit selected settings on all supplied training embeddings for fixed CV-derived epochs."""
    params = _complete_params(params)
    head = build_head(X.shape[1], num_classes, params)
    callback = EpochProgress.callback(epochs, 'Final head fit')
    started = time.perf_counter()
    history = head.fit(X, y, epochs=epochs, batch_size=int(params['batch_size']),
                       callbacks=[callback], verbose=0)
    return head, history.history, time.perf_counter() - started


def evaluate_head(head, X: np.ndarray, y: np.ndarray, num_classes: int) -> dict:
    scores = head.predict(X, batch_size=cfg.HEAD_BASELINE['batch_size'], verbose=0)
    pred = scores.argmax(axis=1)
    return {'scores': scores, 'pred': pred,
            'metrics': ev.compute_metrics(y, pred, scores, num_classes=num_classes)}


def export_image_model(spec: cfg.ModelSpec, head, path: Path) -> Path:
    """Export one image-in/class-probabilities-out Keras model with preprocessing."""
    tf = _tf()
    backbone = build_backbone(spec)
    _, preprocess = application_parts(spec)
    inputs = tf.keras.Input(shape=(224, 224, 3), dtype=tf.float32, name='rgb_image_0_255')
    prepared = tf.keras.layers.Lambda(preprocess, name='imagenet_preprocessing')(inputs)
    probabilities = head(backbone(prepared, training=False), training=False)
    model = tf.keras.Model(inputs, probabilities, name=f'{spec.key}_classifier')
    path = Path(path)
    cfg.ensure_dirs(path.parent)
    temporary = path.with_name(f'{path.name}.tmp{path.suffix}')
    model.save(temporary)
    temporary.replace(path)
    return path


def save_head(head, path: Path) -> Path:
    """Atomically save the embedding classifier head."""
    path = Path(path)
    cfg.ensure_dirs(path.parent)
    temporary = path.with_name(f'{path.name}.tmp{path.suffix}')
    head.save(temporary)
    temporary.replace(path)
    return path


def augmented_training_frame(archive, class_names: list[str],
                             per_class: int = cfg.CNN_AUGMENTED_IMAGES_PER_CLASS) -> pd.DataFrame:
    """Build labels for offline augmented Training files from their class folders."""
    mapping = {name: index for index, name in enumerate(class_names)}
    rows = []
    for member in tqdm(sorted(archive.members), desc='Indexing augmented images', unit='file'):
        if cfg.AUGMENTED_FILENAME_MARKER not in member or not member.lower().endswith(cfg.IMAGE_EXTENSIONS):
            continue
        parts = member.replace('\\', '/').split('/')
        if len(parts) < 3 or parts[0] != cfg.SPLIT_TRAIN or parts[1] not in mapping:
            continue
        rows.append({'image_relative_path': member, 'class_name': parts[1],
                     'encoded_label': mapping[parts[1]], 'pipeline_split': cfg.SPLIT_TRAIN})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    parts = []
    for _, group in frame.groupby('encoded_label', sort=True):
        parts.append(group.sample(n=min(per_class, len(group)), random_state=cfg.RANDOM_STATE))
    return pd.concat(parts, ignore_index=True).sort_values(
        ['encoded_label', 'image_relative_path']).reset_index(drop=True)
