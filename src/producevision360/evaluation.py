"""
ProduceVision360 - shared evaluation, experiment-logging and plotting utilities.

All six algorithm notebooks and the comparison notebook import this module, so
every model is scored, timed, logged and plotted in exactly the same way.

Canonical module: ``producevision360.evaluation``. Archived notebooks may still use the
compatibility shim at ``src/evaluation.py``.

Sections
    1. Metrics
    2. Confusion analysis
    3. Timing, latency and model size
    4. Experiment tracking (append-only CSV + one JSON per run)
    5. Plots (each answers one analytical question)
    6. Small I/O helpers
"""

from __future__ import annotations

import json
import platform
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)

from . import config as cfg

# ---------------------------------------------------------------------------
# 1. Metrics
# ---------------------------------------------------------------------------


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: np.ndarray | None = None,
    num_classes: int | None = None,
    top_k: int = cfg.TOP_K,
) -> dict[str, float]:
    """Return the standard summary metrics used for every model.

    y_score is an (n_samples, num_classes) array of probabilities or decision
    scores. Top-k accuracy is reported only when it is given. num_classes defaults
    to the width of y_score, else to the largest label seen plus one; pass
    dataset_info['num_classes'] to be explicit.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if num_classes is None:
        num_classes = (y_score.shape[1] if y_score is not None
                       else int(max(y_true.max(), y_pred.max())) + 1)
    labels = np.arange(num_classes)

    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='macro', zero_division=0)
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='weighted', zero_division=0)

    metrics = {
        'n_samples': int(len(y_true)),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_precision': float(macro[0]),
        'macro_recall': float(macro[1]),
        'macro_f1': float(macro[2]),
        'weighted_precision': float(weighted[0]),
        'weighted_recall': float(weighted[1]),
        'weighted_f1': float(weighted[2]),
        f'top{top_k}_accuracy': float('nan'),
    }
    if y_score is not None:
        metrics[f'top{top_k}_accuracy'] = float(
            top_k_accuracy_score(y_true, y_score, k=top_k, labels=labels))
    return metrics


def per_class_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> pd.DataFrame:
    """Per-class precision, recall, F1 and support, sorted from worst to best F1."""
    labels = np.arange(len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    report = pd.DataFrame({
        'class_id': labels,
        'class_name': list(class_names),
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'support': support,
    })
    return report.sort_values('f1').reset_index(drop=True)


def train_validation_gap(train_metrics: dict, val_metrics: dict,
                         metric: str = cfg.PRIMARY_METRIC) -> float:
    """Training minus validation score. A large positive gap suggests overfitting."""
    return float(train_metrics[metric] - val_metrics[metric])


def summarize_cv(fold_scores: Iterable[float]) -> dict[str, float]:
    """Mean and standard deviation of per-fold scores."""
    scores = np.asarray(list(fold_scores), dtype=float)
    return {'cv_mean': float(scores.mean()), 'cv_std': float(scores.std(ddof=0)),
            'cv_folds': int(scores.size)}


def numeric_variant_label(class_name: str) -> str:
    """Remove only a trailing numeric variant, e.g. ``Apple Red 2`` -> ``Apple Red``.

    This is deliberately *not* called a produce-type or superclass mapping:
    Fruits-360 stores different varieties as different classes, and removing a
    suffix does not collapse every apple, pear, or tomato to one category.
    """
    parts = class_name.rsplit(' ', 1)
    return parts[0] if len(parts) == 2 and parts[1].isdigit() else class_name


def numeric_variant_accuracy(y_true: Sequence[int], y_pred: Sequence[int],
                             class_names: Sequence[str]) -> float:
    """Accuracy after collapsing only trailing-number variants."""
    names = np.asarray([numeric_variant_label(n) for n in class_names])
    return float(np.mean(names[np.asarray(y_true)] == names[np.asarray(y_pred)]))


# ---------------------------------------------------------------------------
# 2. Confusion analysis
# ---------------------------------------------------------------------------


def top_confused_pairs(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    k: int = cfg.TOP_CONFUSED_PAIRS,
) -> pd.DataFrame:
    """The k most frequent (true class -> predicted class) mistakes."""
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    np.fill_diagonal(matrix, 0)
    flat = np.argsort(matrix, axis=None)[::-1][:k]
    rows, cols = np.unravel_index(flat, matrix.shape)
    support = np.bincount(np.asarray(y_true), minlength=len(class_names))
    pairs = pd.DataFrame({
        'true_class': [class_names[r] for r in rows],
        'predicted_class': [class_names[c] for c in cols],
        'count': matrix[rows, cols],
        'share_of_true_class': matrix[rows, cols] / np.maximum(support[rows], 1),
        'same_numeric_variant_group': [
            numeric_variant_label(class_names[r]) == numeric_variant_label(class_names[c])
            for r, c in zip(rows, cols)
        ],
    })
    return pairs[pairs['count'] > 0].reset_index(drop=True)

# ---------------------------------------------------------------------------
# 3. Timing, latency and model size
# ---------------------------------------------------------------------------


@contextmanager
def timer(results: dict, key: str = 'seconds'):
    """Measure wall-clock time of a block: `with timer(t): model.fit(...)`."""
    start = time.perf_counter()
    try:
        yield results
    finally:
        results[key] = time.perf_counter() - start


def measure_latency(
    predict_fn: Callable[[Any], Any],
    samples: np.ndarray,
    batch_sizes: Sequence[int] = cfg.LATENCY_BATCH_SIZES,
    warmup_runs: int = cfg.LATENCY_WARMUP_RUNS,
    timed_runs: int = cfg.LATENCY_TIMED_RUNS,
) -> dict[str, float]:
    """Median prediction time per image for each batch size.

    predict_fn must take a batch exactly as it will arrive in practice. For
    classical models this means raw images plus feature extraction, so the
    latency is realistic and comparable with the CNNs.
    """
    from tqdm.auto import tqdm
    results: dict[str, float] = {}
    for batch_size in tqdm(list(batch_sizes), desc='Measuring latency (batch sizes)'):
        if len(samples) < batch_size:
            raise ValueError(f'Need at least {batch_size} samples for batch size {batch_size}')
        batch = samples[:batch_size]
        runs = timed_runs if batch_size == 1 else max(10, timed_runs // 10)
        for _ in tqdm(range(warmup_runs), desc=f'Warmup b{batch_size}',
                      unit='run', leave=False):
            predict_fn(batch)
        timings = []
        for _ in tqdm(range(runs), desc=f'Timing b{batch_size}',
                      unit='run', leave=False):
            start = time.perf_counter()
            predict_fn(batch)
            timings.append(time.perf_counter() - start)
        per_image_ms = 1000 * float(np.median(timings)) / batch_size
        results[f'latency_ms_b{batch_size}'] = per_image_ms
        results[f'throughput_img_s_b{batch_size}'] = 1000.0 / per_image_ms
    return results


def model_size_mb(path: str | Path) -> float:
    """Size on disk of a saved model file or folder, in megabytes."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_size / 1e6
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) / 1e6
    raise FileNotFoundError(path)

# ---------------------------------------------------------------------------
# 4. Experiment tracking (append-only; earlier results are never overwritten)
# ---------------------------------------------------------------------------


def _read_log(log_path: Path = cfg.EXPERIMENT_LOG_CSV) -> pd.DataFrame:
    if Path(log_path).is_file():
        return pd.read_csv(log_path)
    return pd.DataFrame(columns=list(cfg.EXPERIMENT_LOG_COLUMNS))


def next_experiment_id(prefix: str, log_path: Path = cfg.EXPERIMENT_LOG_CSV) -> str:
    """Next free ID for a model, e.g. 'LR-007'."""
    log = _read_log(log_path)
    ids = log.loc[log['experiment_id'].astype(str).str.startswith(f'{prefix}-'), 'experiment_id']
    numbers = [int(str(i).split('-')[-1]) for i in ids if str(i).split('-')[-1].isdigit()]
    return f'{prefix}-{(max(numbers) + 1) if numbers else 1:03d}'


@contextmanager
def _experiment_log_lock(log_path: Path):
    """Serialize concurrent Colab writers so CSV rows and sequential IDs stay valid."""
    lock_path = Path(f'{log_path}.lock')
    cfg.ensure_dirs(lock_path.parent)
    with lock_path.open('a+', encoding='utf-8') as lock:
        try:
            import fcntl  # Colab/Linux
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        except ImportError:
            fcntl = None  # Single-process fallback on non-POSIX systems.
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def log_experiment(
    spec: cfg.ModelSpec,
    stage: str,
    hyperparameters: dict,
    val_metrics: dict | None = None,
    cv_summary: dict | None = None,
    train_seconds: float | None = None,
    latency_ms_b1: float | None = None,
    model_size: float | None = None,
    feature_set: str | None = None,
    notes: str = '',
    extra: dict | None = None,
    log_path: Path = cfg.EXPERIMENT_LOG_CSV,
    runs_dir: Path = cfg.EXPERIMENT_RUNS_DIR,
) -> str:
    """Append one experiment row to the shared CSV and save full details as JSON.

    stage is one of 'baseline', 'tuning', 'final', 'ablation', 'cv' or 'test'.
    Returns the new experiment ID.
    """
    cfg.ensure_dirs(Path(log_path).parent, runs_dir)
    val_metrics = val_metrics or {}
    cv_summary = cv_summary or {}
    top_key = f'top{cfg.TOP_K}_accuracy'
    with _experiment_log_lock(Path(log_path)):
        experiment_id = next_experiment_id(spec.experiment_prefix, log_path)
        row = {
            'experiment_id': experiment_id,
            'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'notebook': spec.notebook_name,
            'model': spec.display_name,
            'it_number': spec.it_number,
            'stage': stage,
            'feature_set': feature_set or ('image_224' if spec.family == cfg.FAMILY_CNN
                                           else cfg.DEFAULT_FEATURE_SET),
            'hyperparameters': json.dumps(hyperparameters, sort_keys=True, default=str),
            'cv_macro_f1_mean': cv_summary.get('cv_mean'),
            'cv_macro_f1_std': cv_summary.get('cv_std'),
            'val_accuracy': val_metrics.get('accuracy'),
            'val_macro_f1': val_metrics.get('macro_f1'),
            'val_weighted_f1': val_metrics.get('weighted_f1'),
            'val_top3_accuracy': val_metrics.get(top_key),
            'train_seconds': train_seconds,
            'latency_ms_b1': latency_ms_b1,
            'model_size_mb': model_size,
            'notes': notes,
        }
        # Append one line; earlier rows are never rewritten.
        log_exists = Path(log_path).is_file()
        pd.DataFrame([row], columns=list(cfg.EXPERIMENT_LOG_COLUMNS)).to_csv(
            log_path, mode='a', header=not log_exists, index=False)
        details = {**row, 'hyperparameters': hyperparameters, 'val_metrics': val_metrics,
                   'cv_summary': cv_summary, 'extra': extra or {}, 'environment': environment_info()}
        save_json(details, Path(runs_dir) / f'{experiment_id}.json')
    print(f'Logged {experiment_id} | {stage} | val macro-F1={row["val_macro_f1"]} '
          f'| CV={row["cv_macro_f1_mean"]}')
    return experiment_id


def load_experiments(model_key: str | None = None,
                     log_path: Path = cfg.EXPERIMENT_LOG_CSV) -> pd.DataFrame:
    """Read the experiment log, optionally filtered to one model."""
    log = _read_log(log_path)
    if model_key is not None:
        log = log[log['model'] == cfg.get_model(model_key).display_name]
    return log.reset_index(drop=True)


def cv_results_frame(search) -> pd.DataFrame:
    """Tidy table from a fitted GridSearchCV / RandomizedSearchCV, best first."""
    results = pd.DataFrame(search.cv_results_)
    keep = [c for c in results.columns if c.startswith('param_')] + [
        'mean_test_score', 'std_test_score', 'mean_fit_time', 'rank_test_score']
    tidy = results[keep].rename(columns=lambda c: c.replace('param_', ''))
    return tidy.sort_values('rank_test_score').reset_index(drop=True)

# ---------------------------------------------------------------------------
# 5. Plots
# ---------------------------------------------------------------------------


def save_figure(fig: plt.Figure, folder: Path, name: str) -> Path:
    """Save a figure as PNG in the notebook's evaluation folder and return the path."""
    cfg.ensure_dirs(folder)
    path = Path(folder) / f'{name}.png'
    fig.savefig(path, dpi=cfg.FIGURE_DPI, bbox_inches='tight')
    print('Saved figure:', path)
    return path


def plot_hyperparameter_curve(cv_table: pd.DataFrame, param: str,
                              group_by: str | None = None, log_x: bool = False,
                              title: str = '') -> plt.Figure:
    """Q: how does one hyperparameter change cross-validated macro-F1?

    Shaded bands are +/- one standard deviation across folds.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    groups = cv_table.groupby(group_by) if group_by else [(None, cv_table)]
    for name, frame in groups:
        frame = frame.copy()
        frame[param] = frame[param].astype(str) if not log_x else frame[param].astype(float)
        frame = frame.sort_values(param)
        x = frame[param]
        y = frame['mean_test_score'].astype(float)
        s = frame['std_test_score'].astype(float)
        label = f'{group_by}={name}' if group_by else None
        ax.plot(x, y, marker='o', label=label)
        ax.fill_between(x, y - s, y + s, alpha=0.2)
    if log_x:
        ax.set_xscale('log')
    ax.set_xlabel(param)
    ax.set_ylabel(f'{cfg.N_FOLDS}-fold CV macro-F1')
    ax.set_title(title or f'Effect of {param} on cross-validated macro-F1')
    ax.grid(alpha=0.3)
    if group_by:
        ax.legend()
    fig.tight_layout()
    return fig


def plot_baseline_vs_tuned(baseline: dict, tuned: dict,
                           metrics: Sequence[str] = ('accuracy', 'macro_f1', 'weighted_f1'),
                           title: str = '') -> plt.Figure:
    """Q: did tuning improve validation performance, and on which metrics?"""
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(8, 5))
    bars_b = ax.bar(x - 0.2, [baseline[m] for m in metrics], 0.4, label='Baseline')
    bars_t = ax.bar(x + 0.2, [tuned[m] for m in metrics], 0.4, label='Tuned')
    ax.bar_label(bars_b, fmt='%.3f', fontsize=8)
    ax.bar_label(bars_t, fmt='%.3f', fontsize=8)
    ax.set_xticks(x, metrics)
    ax.set_ylabel('Validation score')
    ax.set_ylim(max(0.0, min(min(baseline[m], tuned[m]) for m in metrics) - 0.05), 1.0)
    ax.set_title(title or 'Baseline vs tuned (validation set)')
    ax.legend()
    fig.tight_layout()
    return fig


def plot_training_history(history: dict, title: str = '') -> plt.Figure:
    """Q: is the CNN head underfitting or overfitting, and when did it stop improving?

    history is a Keras History.history dict with loss/val_loss/accuracy/val_accuracy.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = np.arange(1, len(history['loss']) + 1)
    for ax, metric in zip(axes, ('loss', 'accuracy')):
        ax.plot(epochs, history[metric], marker='o', label='Training')
        ax.plot(epochs, history[f'val_{metric}'], marker='o', label='Validation')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.capitalize())
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title or 'Training vs validation curves')
    fig.tight_layout()
    return fig


def plot_learning_curve(sizes: Sequence[int], scores: Sequence[float],
                        title: str = '') -> plt.Figure:
    """Q: would more training data improve the model?"""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sizes, scores, marker='o')
    ax.set_xlabel('Training images per class')
    ax.set_ylabel('Validation macro-F1')
    ax.set_title(title or 'Learning curve')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_worst_classes(per_class: pd.DataFrame, n: int = cfg.WORST_CLASSES_TO_PLOT,
                       title: str = '') -> plt.Figure:
    """Q: which produce classes does the model handle worst?"""
    worst = per_class.nsmallest(n, 'f1').sort_values('f1', ascending=False)
    fig, ax = plt.subplots(figsize=(8, 0.35 * n + 1))
    ax.barh(worst['class_name'], worst['f1'])
    # Zoom the axis to the data: with very accurate models every bar would look full on 0-1.
    low = float(worst['f1'].min())
    ax.set_xlim(max(0.0, low - 0.1 * (1 - low) - 0.001), 1)
    for y, value in enumerate(worst['f1']):
        ax.text(value, y, f' {value:.4f}', va='center', fontsize=8)
    ax.set_xlabel('F1-score (axis zoomed to the data range)')
    ax.set_title(title or f'{n} weakest classes (F1)')
    fig.tight_layout()
    return fig


def plot_confused_subset(y_true: Sequence[int], y_pred: Sequence[int],
                         class_names: Sequence[str], pairs: pd.DataFrame,
                         title: str = '') -> plt.Figure:
    """Q: what do the most-confused classes get mistaken for?

    A full matrix over all classes is unreadable, so only classes involved in the
    top confused pairs are shown. Cells are the share of each true class (row)
    predicted as another class; correct predictions (the diagonal) are hidden so
    the mistakes stay visible even when accuracy is very high. Numbers are counts.
    """
    involved = list(dict.fromkeys(list(pairs['true_class']) + list(pairs['predicted_class'])))
    index = {name: i for i, name in enumerate(class_names)}
    ids = [index[name] for name in involved]
    support = np.bincount(np.asarray(y_true), minlength=len(class_names))[ids]
    counts = confusion_matrix(y_true, y_pred, labels=ids)
    np.fill_diagonal(counts, 0)
    matrix = counts / np.maximum(support[:, None], 1)
    size = max(6, 0.45 * len(ids))
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(matrix, cmap='Reds', vmin=0, vmax=max(float(matrix.max()), 1e-9))
    for row, col in zip(*np.nonzero(counts)):
        ax.text(col, row, str(counts[row, col]), ha='center', va='center', fontsize=7)
    ax.set_xticks(range(len(ids)), involved, rotation=90, fontsize=8)
    ax.set_yticks(range(len(ids)), involved, fontsize=8)
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('True class')
    ax.set_title(title or 'Mistakes among the most-confused classes')
    fig.colorbar(image, ax=ax, fraction=0.046, label='share of the true class (diagonal hidden)')
    fig.tight_layout()
    return fig


def plot_model_comparison(summary: pd.DataFrame, metric: str = 'val_macro_f1',
                          error_col: str | None = 'cv_macro_f1_std',
                          title: str = '') -> plt.Figure:
    """Q: which model scores best, and are the differences larger than CV noise?"""
    data = summary.sort_values(metric)
    fig, ax = plt.subplots(figsize=(8, 5))
    errors = data[error_col] if error_col and error_col in data else None
    bars = ax.barh(data['model'], data[metric], xerr=errors, capsize=4)
    ax.bar_label(bars, fmt='%.3f', padding=4, fontsize=8)
    ax.set_xlabel(metric)
    ax.set_xlim(0, 1.05)
    ax.set_title(title or 'Model comparison')
    fig.tight_layout()
    return fig


def plot_accuracy_vs_latency(summary: pd.DataFrame, metric: str = 'val_macro_f1',
                             latency_col: str = 'latency_ms_b1',
                             size_col: str = 'model_size_mb', title: str = '') -> plt.Figure:
    """Q: what is the trade-off between quality and speed (bubble size = model size)?"""
    fig, ax = plt.subplots(figsize=(8, 5))
    sizes = 30 + 300 * summary[size_col] / max(summary[size_col].max(), 1e-9)
    ax.scatter(summary[latency_col], summary[metric], s=sizes, alpha=0.6)
    for _, row in summary.iterrows():
        ax.annotate(row['model'], (row[latency_col], row[metric]),
                    textcoords='offset points', xytext=(6, 4), fontsize=8)
    ax.set_xscale('log')
    ax.set_xlabel('CPU latency per image, batch 1 (ms, log scale)')
    ax.set_ylabel(metric)
    ax.set_title(title or 'Quality vs speed (bubble = model size)')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# 6. Small I/O helpers
# ---------------------------------------------------------------------------


def save_json(data: dict, path: str | Path) -> Path:
    """Write a JSON file (numpy values converted), creating the folder if needed."""
    path = Path(path)
    cfg.ensure_dirs(path.parent)

    def _convert(value):
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        return str(value)

    temporary = path.with_name(f'{path.name}.tmp')
    temporary.write_text(json.dumps(data, indent=2, default=_convert), encoding='utf-8')
    temporary.replace(path)
    return path


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def environment_info() -> dict[str, str]:
    """Library versions and hardware, recorded with every experiment."""
    info = {'python': sys.version.split()[0], 'platform': platform.platform()}
    for module_name in ('numpy', 'pandas', 'sklearn', 'tensorflow', 'skimage', 'cv2'):
        try:
            module = __import__(module_name)
            info[module_name] = getattr(module, '__version__', 'unknown')
        except ImportError:
            info[module_name] = 'not installed'
    try:
        import tensorflow as tf
        info['gpu'] = ', '.join(d.name for d in tf.config.list_physical_devices('GPU')) or 'none'
    except ImportError:
        info['gpu'] = 'unknown'
    return info


def print_metrics(metrics: dict, title: str = 'Metrics') -> None:
    """Readable one-block print of a metrics dict."""
    print(title)
    for key, value in metrics.items():
        print(f'  {key:<22} {value:.4f}' if isinstance(value, float) else f'  {key:<22} {value}')
