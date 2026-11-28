"""Final six-model comparison and irreversible-in-workflow Test gate.

Selection is based only on saved CV and Validation summaries.  The selection
file is created with exclusive-create semantics, then a separate unlock record
is written before any Test feature or embedding is materialized.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from . import data
from . import evaluation as ev
from . import features as feat


REQUIRED_SUMMARY_FIELDS = {
    'model_key', 'model', 'it_number', 'cv_macro_f1_mean', 'cv_macro_f1_std',
    'val_accuracy', 'val_macro_f1', 'val_weighted_f1', 'val_top3_accuracy',
    'latency_ms_b1', 'model_size_mb', 'selected_hyperparameters',
}


def load_model_summaries() -> pd.DataFrame:
    rows = []
    for key, spec in cfg.MODELS.items():
        path = cfg.stage_paths(spec.stage_key)['evaluation'] / cfg.MODEL_SUMMARY_FILENAME
        if not path.is_file():
            raise FileNotFoundError(f'Missing {spec.display_name} summary: {path}')
        row = ev.load_json(path)
        missing = REQUIRED_SUMMARY_FIELDS - set(row)
        if missing:
            raise ValueError(f'{path} is missing fields: {sorted(missing)}')
        if row['model_key'] != key or row['it_number'] != spec.it_number:
            raise ValueError(f'Identity mismatch in {path}')
        rows.append(row)
    table = pd.DataFrame(rows)
    numeric = ['cv_macro_f1_mean', 'cv_macro_f1_std', 'val_accuracy', 'val_macro_f1',
               'val_weighted_f1', 'val_top3_accuracy', 'latency_ms_b1', 'model_size_mb']
    if table[numeric].isna().any().any():
        raise ValueError('Every model summary must contain complete comparison metrics')
    return table


def choose_model(table: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the predeclared quality-tie-speed-size rule without Test data."""
    ranked = table.copy()
    best_quality = float(ranked['val_macro_f1'].max())
    ranked['within_quality_tie'] = (
        ranked['val_macro_f1'] >= best_quality - cfg.SELECTION_TIE_TOLERANCE)
    tied = ranked[ranked['within_quality_tie']].sort_values(
        list(cfg.SELECTION_TIEBREAKERS), ascending=True)
    outside = ranked[~ranked['within_quality_tie']].sort_values(
        'val_macro_f1', ascending=False)
    ranked = pd.concat([tied, outside], ignore_index=True)
    ranked['selection_rank'] = np.arange(1, len(ranked) + 1)
    chosen = tied.iloc[0]
    decision = {
        'schema_version': 1,
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'selection_data': 'Validation only; Test had not been materialized or scored',
        'primary_metric': cfg.PRIMARY_METRIC,
        'tie_tolerance': cfg.SELECTION_TIE_TOLERANCE,
        'tie_breakers': list(cfg.SELECTION_TIEBREAKERS),
        'selected_model_key': chosen['model_key'],
        'selected_model': chosen['model'],
        'best_quality_model': ranked.loc[ranked['val_macro_f1'].idxmax(), 'model'],
        'fastest_model': ranked.loc[ranked['latency_ms_b1'].idxmin(), 'model'],
        'smallest_model': ranked.loc[ranked['model_size_mb'].idxmin(), 'model'],
        'validation_macro_f1': float(chosen['val_macro_f1']),
        'comparison_rows': ranked.to_dict(orient='records'),
    }
    return ranked, decision


def _exclusive_json(path: Path, payload: dict) -> Path:
    """Create a JSON artifact once; refuse accidental overwrite."""
    path = Path(path)
    cfg.ensure_dirs(path.parent)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2, default=str)
    except Exception:
        if path.exists():
            path.unlink()
        raise
    return path


def lock_selection(decision: dict) -> Path:
    if Path(cfg.TEST_RESULTS_FILE).exists():
        raise RuntimeError('Test results already exist; selection cannot be changed')
    if Path(cfg.FINAL_SELECTION_FILE).exists():
        existing = ev.load_json(cfg.FINAL_SELECTION_FILE)
        stable_existing = {k: v for k, v in existing.items() if k != 'created_utc'}
        stable_decision = {k: v for k, v in decision.items() if k != 'created_utc'}
        if stable_existing != stable_decision:
            raise RuntimeError('Selection is already locked; comparison inputs or decision changed')
        return Path(cfg.FINAL_SELECTION_FILE)
    return _exclusive_json(cfg.FINAL_SELECTION_FILE, decision)


def unlock_test() -> Path:
    """Record the locked selection digest before any Test processing starts."""
    selection_path = Path(cfg.FINAL_SELECTION_FILE)
    if not selection_path.is_file():
        raise RuntimeError('Lock final_selection.json before accessing Test')
    digest = hashlib.sha256(selection_path.read_bytes()).hexdigest()
    payload = {'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
               'selection_sha256': digest,
               'statement': 'Selection was locked before Test materialization.'}
    if Path(cfg.TEST_UNLOCK_FILE).exists():
        existing = ev.load_json(cfg.TEST_UNLOCK_FILE)
        if existing['selection_sha256'] != digest:
            raise RuntimeError('Selection changed after Test was unlocked')
        return Path(cfg.TEST_UNLOCK_FILE)
    return _exclusive_json(cfg.TEST_UNLOCK_FILE, payload)


def assert_test_unlocked() -> None:
    if not Path(cfg.TEST_UNLOCK_FILE).is_file():
        raise RuntimeError('Call unlock_test() before loading or creating Test artifacts')


def evaluate_classical_test(spec: cfg.ModelSpec, num_classes: int) -> dict:
    assert_test_unlocked()
    import joblib
    model_path = cfg.stage_paths(spec.stage_key)['model'] / cfg.FINAL_MODEL_FILENAME
    model = joblib.load(model_path)
    source = cfg.CLASSICAL_FEATURE_FILES[cfg.SPLIT_TEST]
    local = data.copy_to_runtime(source, cfg.RUNTIME_CLASSICAL_FEATURES_DIR / source.name)
    X, y, meta = feat.load_feature_file(local)
    scores = model.predict_proba(X) if hasattr(model, 'predict_proba') else model.decision_function(X)
    pred = model.classes_[np.argmax(scores, axis=1)]
    return {'y': y, 'pred': pred, 'scores': scores,
            'paths': meta['image_relative_path'],
            'metrics': ev.compute_metrics(y, pred, scores, num_classes=num_classes)}


def evaluate_cnn_test(spec: cfg.ModelSpec, num_classes: int) -> dict:
    assert_test_unlocked()
    import tensorflow as tf
    from cnn import load_embeddings
    saved = load_embeddings(cfg.embedding_file(spec.key, cfg.SPLIT_TEST))
    head_path = cfg.stage_paths(spec.stage_key)['model'] / cfg.CNN_HEAD_FILENAME
    head = tf.keras.models.load_model(head_path)
    scores = head.predict(saved['X'], batch_size=cfg.HEAD_BASELINE['batch_size'], verbose=0)
    pred = scores.argmax(axis=1)
    return {'y': saved['y'], 'pred': pred, 'scores': scores,
            'paths': saved['image_relative_path'],
            'metrics': ev.compute_metrics(saved['y'], pred, scores, num_classes=num_classes)}


def test_result_row(spec: cfg.ModelSpec, result: dict, class_names: list[str]) -> dict:
    metrics = result['metrics']
    return {
        'model_key': spec.key, 'model': spec.display_name, 'it_number': spec.it_number,
        **metrics,
        'numeric_variant_accuracy': ev.numeric_variant_accuracy(
            result['y'], result['pred'], class_names),
    }
