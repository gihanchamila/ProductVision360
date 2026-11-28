"""
ProduceVision360 - shared training workflow for the three classical models
(Logistic Regression, Linear SVM, Random Forest).

Every classical notebook uses these functions, so all three are trained, cross-validated,
scored and timed in exactly the same way. Only the classifier and its search space
(defined in config.MODELS) differ.

Canonical module: ``producevision360.classical``. Archived notebooks may still use the
compatibility shim at ``src/classical.py``.
"""

from __future__ import annotations

import gc
import hashlib
import json
import threading
import warnings
from contextlib import contextmanager
from pathlib import Path

import joblib
import joblib.parallel
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tqdm.auto import tqdm

from . import config as cfg
from . import data
from . import evaluation as ev
from . import features as feat

# Show each convergence warning once instead of once per fold.
warnings.filterwarnings('once', category=ConvergenceWarning)

# ---------------------------------------------------------------------------
# 0. Progress bars for scikit-learn work (CV folds, search fits, forest trees)
# ---------------------------------------------------------------------------
# scikit-learn runs folds and trees through joblib. These hooks advance a tqdm bar each
# time the outermost joblib job finishes, so the bar shows completed fits and an ETA.
_ORIGINAL_CALL = joblib.parallel.Parallel.__call__
_ORIGINAL_PRINT_PROGRESS = joblib.parallel.Parallel.print_progress
_PROGRESS = threading.local()   # nesting depth, per thread
_BAR = {'bar': None}             # shared: joblib reports progress from a callback thread


def _tracked_call(self, iterable):
    depth = getattr(_PROGRESS, 'depth', 0)
    self._progress_outer = depth == 0
    _PROGRESS.depth = depth + 1
    try:
        return _ORIGINAL_CALL(self, iterable)
    finally:
        _PROGRESS.depth = depth


def _tracked_print_progress(self):
    bar = _BAR['bar']
    if bar is not None and getattr(self, '_progress_outer', False):
        bar.n = min(self.n_completed_tasks, bar.total or self.n_completed_tasks)
        bar.refresh()
    return _ORIGINAL_PRINT_PROGRESS(self)


@contextmanager
def progress(total: int, desc: str):
    """Show a progress bar (with elapsed time and ETA) for the joblib work inside the block."""
    joblib.parallel.Parallel.__call__ = _tracked_call
    joblib.parallel.Parallel.print_progress = _tracked_print_progress
    bar = _BAR['bar'] = tqdm(total=total, desc=desc, unit='fit')
    try:
        yield bar
        bar.n = total
        bar.refresh()
    finally:
        bar.close()
        _BAR['bar'] = None
        joblib.parallel.Parallel.__call__ = _ORIGINAL_CALL
        joblib.parallel.Parallel.print_progress = _ORIGINAL_PRINT_PROGRESS

# ---------------------------------------------------------------------------
# 1. Model construction
# ---------------------------------------------------------------------------

CLASSIFIERS = {
    'logistic_regression': lambda: LogisticRegression(random_state=cfg.RANDOM_STATE),
    # One binary SVM per class, trained in parallel (LinearSVC alone uses one core).
    'linear_svm': lambda: OneVsRestClassifier(LinearSVC(random_state=cfg.RANDOM_STATE),
                                              n_jobs=cfg.MODEL_N_JOBS),
    'random_forest': lambda: RandomForestClassifier(random_state=cfg.RANDOM_STATE,
                                                    n_jobs=cfg.MODEL_N_JOBS),
}


def build_pipeline(spec: cfg.ModelSpec, params: dict | None = None) -> Pipeline:
    """StandardScaler -> PCA -> classifier, with the spec's baseline settings plus `params`.

    Scaling and PCA sit inside the pipeline, so they are refitted on the training
    part of every CV fold and never see the held-out fold.
    """
    if spec.key not in CLASSIFIERS:
        raise KeyError(f'{spec.key} is not a classical model')
    cache = cfg.PIPELINE_CACHE_DIR / spec.key
    cfg.ensure_dirs(cache)
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(svd_solver=cfg.PCA_SVD_SOLVER, random_state=cfg.RANDOM_STATE)),
        ('clf', CLASSIFIERS[spec.key]()),
    ], memory=str(cache))
    pipeline.set_params(**{**spec.baseline_params, **(params or {})})
    return pipeline


def tunable_params(pipeline: Pipeline, spec: cfg.ModelSpec) -> dict:
    """The pipeline settings worth recording: everything in the baseline or search space."""
    names = set(spec.baseline_params) | set(spec.search_space)
    all_params = pipeline.get_params()
    return {name: all_params[name] for name in sorted(names)}

# ---------------------------------------------------------------------------
# 2. Data
# ---------------------------------------------------------------------------


def local_feature_file(split: str) -> Path:
    """Copy a Drive feature artifact once, then reuse the fast local copy."""
    source = cfg.CLASSICAL_FEATURE_FILES[split]
    destination = cfg.RUNTIME_CLASSICAL_FEATURES_DIR / source.name
    return data.copy_to_runtime(source, destination)


def load_cv_data(feature_set: str = cfg.DEFAULT_FEATURE_SET) -> dict:
    """Load only the RAM-bounded CV artifact; final Training/Validation stay on disk."""
    X, y, meta = feat.load_feature_file(local_feature_file(cfg.CV_POOL), feature_set)
    return {'feature_set': feature_set, 'X': X, 'y': y,
            'fold_id': meta['fold_id'], 'folds': data.predefined_folds(meta['fold_id'])}


def load_final_train(feature_set: str = cfg.DEFAULT_FEATURE_SET) -> dict:
    """Load only the larger final-fitting artifact."""
    X, y, meta = feat.load_feature_file(local_feature_file(cfg.TRAIN_SUBSET), feature_set)
    return {'feature_set': feature_set, 'X': X, 'y': y,
            'class_rank': meta.get('class_rank'), 'fold_id': meta.get('fold_id')}


def load_validation(feature_set: str = cfg.DEFAULT_FEATURE_SET) -> dict:
    """Load Validation only after final Training data has been released."""
    X, y, meta = feat.load_feature_file(local_feature_file(cfg.SPLIT_VAL), feature_set)
    return {'feature_set': feature_set, 'X': X, 'y': y,
            'paths': meta['image_relative_path']}


# ---------------------------------------------------------------------------
# 3. Cross-validation and hyperparameter search
# ---------------------------------------------------------------------------


def cv_jobs(spec: cfg.ModelSpec) -> int:
    """Parallel CV jobs for a model (1 for models that already use every core)."""
    return cfg.CV_N_JOBS_OVERRIDES.get(spec.key, cfg.CV_N_JOBS)


def candidate_params(spec: cfg.ModelSpec) -> list[dict]:
    """Deterministic, RAM-safe list of tuning configurations."""
    if spec.search_method == 'grid':
        return [dict(item) for item in ParameterGrid(spec.search_space)]
    if spec.search_method == 'random':
        return [dict(item) for item in ParameterSampler(
            spec.search_space, n_iter=spec.search_iterations, random_state=cfg.RANDOM_STATE)]
    raise ValueError(f'{spec.key}: unsupported search method {spec.search_method}')


def _checkpoint_path(folder: Path, params: dict, fold: int) -> Path:
    encoded = json.dumps(params, sort_keys=True, default=str).encode('utf-8')
    identity = hashlib.sha256(encoded).hexdigest()[:12]
    return Path(folder) / f'{identity}_fold_{fold}.json'


def evaluate_configuration(spec: cfg.ModelSpec, params: dict, X: np.ndarray, y: np.ndarray,
                           folds: list, checkpoint_dir: Path, description: str) -> dict:
    """Evaluate one configuration sequentially and checkpoint every completed fold."""
    checkpoint_dir = Path(checkpoint_dir)
    cfg.ensure_dirs(checkpoint_dir)
    scores, seconds = [], []
    fold_bar = tqdm(enumerate(folds), total=len(folds), desc=description, unit='fold')
    for fold_number, (train_idx, valid_idx) in fold_bar:
        checkpoint_identity = {**params, '__shape__': list(X.shape),
                               '__valid_sha256__': hashlib.sha256(
                                   np.asarray(valid_idx).tobytes()).hexdigest()}
        checkpoint = _checkpoint_path(checkpoint_dir, checkpoint_identity, fold_number)
        if checkpoint.is_file():
            saved = ev.load_json(checkpoint)
            scores.append(float(saved['macro_f1']))
            seconds.append(float(saved['fit_seconds']))
            fold_bar.set_postfix(state='reused', f1=f'{scores[-1]:.4f}')
            continue

        pipeline = build_pipeline(spec, params)
        timing = {}
        classifier = pipeline.named_steps['clf']
        with ev.timer(timing):
            if hasattr(classifier, 'n_estimators'):
                with progress(classifier.n_estimators, f'{description} fold {fold_number + 1}: trees'):
                    pipeline.fit(X[train_idx], y[train_idx])
            elif isinstance(classifier, OneVsRestClassifier):
                with progress(len(np.unique(y)), f'{description} fold {fold_number + 1}: classes'):
                    pipeline.fit(X[train_idx], y[train_idx])
            else:
                print(f'{description}: fitting fold {fold_number + 1}/{len(folds)}...', flush=True)
                pipeline.fit(X[train_idx], y[train_idx])
        prediction = pipeline.predict(X[valid_idx])
        score = float(f1_score(y[valid_idx], prediction, average='macro', zero_division=0))
        ev.save_json({'fold': fold_number, 'params': params, 'macro_f1': score,
                      'fit_seconds': timing['seconds']}, checkpoint)
        scores.append(score); seconds.append(float(timing['seconds']))
        fold_bar.set_postfix(state='saved', f1=f'{score:.4f}')
        del pipeline, prediction
        gc.collect()
    return {'cv_mean': float(np.mean(scores)), 'cv_std': float(np.std(scores, ddof=0)),
            'cv_folds': len(scores), 'fold_scores': scores,
            'fit_seconds_total': float(np.sum(seconds))}


def run_resumable_search(spec: cfg.ModelSpec, X: np.ndarray, y: np.ndarray, folds: list,
                         checkpoint_dir: Path) -> pd.DataFrame:
    """Configuration-by-configuration search that survives Colab restarts."""
    rows = []
    candidates = candidate_params(spec)
    for number, params in enumerate(tqdm(candidates, desc=f'{spec.display_name} settings',
                                         unit='setting'), start=1):
        result = evaluate_configuration(spec, params, X, y, folds, checkpoint_dir,
                                        f'{spec.experiment_prefix} setting {number}')
        row = {'configuration': number, 'params_json': json.dumps(params, sort_keys=True),
               'mean_test_score': result['cv_mean'], 'std_test_score': result['cv_std'],
               'fit_seconds_total': result['fit_seconds_total'],
               'fold_scores': json.dumps(result['fold_scores'])}
        row.update(params)
        rows.append(row)
    table = pd.DataFrame(rows).sort_values('mean_test_score', ascending=False).reset_index(drop=True)
    table['rank_test_score'] = np.arange(1, len(table) + 1)
    return table


def best_params_from_table(table: pd.DataFrame) -> dict:
    return json.loads(str(table.iloc[0]['params_json']))


def log_search_table(spec: cfg.ModelSpec, table: pd.DataFrame, feature_set: str) -> list[str]:
    """Log every completed configuration after a resumable search."""
    ids = []
    for _, row in table.iterrows():
        params = json.loads(str(row['params_json']))
        ids.append(ev.log_experiment(
            spec, 'tuning', params,
            cv_summary={'cv_mean': row['mean_test_score'], 'cv_std': row['std_test_score'],
                        'cv_folds': cfg.N_FOLDS},
            train_seconds=float(row['fit_seconds_total']), feature_set=feature_set,
            notes=f'resumable search rank {int(row["rank_test_score"])}'))
    return ids


# ---------------------------------------------------------------------------
# 4. Fitting and validation
# ---------------------------------------------------------------------------


def class_scores(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """Probabilities if the model has them, otherwise decision scores (Linear SVM)."""
    if hasattr(pipeline, 'predict_proba'):
        return pipeline.predict_proba(X)
    return pipeline.decision_function(X)


def fit_pipeline(pipeline: Pipeline, X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Fit without loading Validation or predicting Training, minimizing peak RAM."""
    pipeline = clone(pipeline)
    timing = {}
    classifier = pipeline.named_steps['clf']
    with ev.timer(timing):
        if hasattr(classifier, 'n_estimators'):
            with progress(classifier.n_estimators, f'Final fit: {classifier.n_estimators} trees'):
                pipeline.fit(X_train, y_train)
        elif isinstance(classifier, OneVsRestClassifier):
            with progress(len(np.unique(y_train)), 'Final fit: one-vs-rest classes'):
                pipeline.fit(X_train, y_train)
        else:
            print(f'Final fit on {len(y_train):,} rows...', flush=True)
            pipeline.fit(X_train, y_train)
    return {'pipeline': pipeline, 'train_seconds': timing['seconds']}


def validate_pipeline(pipeline: Pipeline, X_val: np.ndarray, y_val: np.ndarray,
                      num_classes: int) -> dict:
    """Evaluate a fitted pipeline after the Training matrix has been released."""
    scores = class_scores(pipeline, X_val)
    prediction = pipeline.classes_[np.argmax(scores, axis=1)]
    return {'val_pred': prediction, 'val_scores': scores,
            'val_metrics': ev.compute_metrics(y_val, prediction, scores,
                                              num_classes=num_classes)}


# ---------------------------------------------------------------------------
# 5. Latency (from raw image to prediction) and saving
# ---------------------------------------------------------------------------


def image_predictor(pipeline: Pipeline, feature_set: str):
    """predict_fn for ev.measure_latency: RGB images in, class ids out.

    Feature extraction is included, so the latency is what a checkout would see
    and is comparable with the CNNs, which also start from the image.
    """
    def predict(images: np.ndarray) -> np.ndarray:
        rows = []
        for rgb in images:
            hog_vector = feat.hog_from_rgb(rgb)[None, :]
            hsv_vector = feat.hsv_histogram(rgb)[None, :]
            rows.append(feat.combine_features(hog_vector, hsv_vector, feature_set)[0])
        return pipeline.predict(np.asarray(rows, dtype=np.float32))
    return predict


def load_latency_images(paths, count: int) -> np.ndarray:
    """A few Validation images straight from the Drive image zip (no full copy needed)."""
    archive = data.ImageArchive(cfg.IMAGES_ZIP)
    try:
        return np.stack([archive.read_rgb(p) for p in tqdm(list(paths)[:count],
                                                             desc='Reading latency images')])
    finally:
        archive.close()


def cap_rows_per_tree(pipeline: Pipeline, n_rows: int, cap: int) -> Pipeline:
    """Random Forest only: grow each tree on at most `cap` bootstrap rows.

    Tree size (and so memory) grows with the rows each tree sees. Capping it at the
    CV training-fold size keeps the final forest as large as the forests that were
    cross-validated, while all training rows are still used across the trees.
    """
    pipeline = clone(pipeline)
    pipeline.set_params(clf__max_samples=cap if n_rows > cap else None)
    return pipeline


def forest_memory_mb(pipeline: Pipeline) -> float:
    """In-memory size of a fitted forest's node arrays (each node stores one value per class)."""
    forest = pipeline.named_steps['clf']
    nodes = sum(tree.tree_.node_count for tree in forest.estimators_)
    return nodes * forest.n_classes_ * 8 / 1e6


def save_model(pipeline: Pipeline, folder: Path) -> Path:
    cfg.ensure_dirs(folder)
    path = Path(folder) / cfg.FINAL_MODEL_FILENAME
    temporary = path.with_suffix('.tmp.joblib')
    joblib.dump(pipeline, temporary, compress=3)
    temporary.replace(path)
    return path
