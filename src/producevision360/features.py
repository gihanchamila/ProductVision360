"""
ProduceVision360 - classical features (HOG + HSV colour) for the final-evaluation notebooks.

HOG is reused from IT25102112_HOG_Feature_Engineering (grayscale shape features).
The HSV colour histogram is new: it adds the colour information HOG throws away,
which matters for look-alike produce such as red, golden and green apples.

Canonical module: ``producevision360.features``. Archived notebooks may still use the
compatibility shim at ``src/features.py``.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.feature import hog

from . import config as cfg

# ---------------------------------------------------------------------------
# Single-image features
# ---------------------------------------------------------------------------


def hog_from_rgb(rgb: np.ndarray) -> np.ndarray:
    """HOG vector computed exactly as in IT25102112 (grayscale, 100x100, LANCZOS)."""
    gray = Image.fromarray(rgb).convert('L').resize(cfg.HOG_PARAMS['image_size'],
                                                   Image.Resampling.LANCZOS)
    vector = hog(np.asarray(gray, dtype=np.uint8),
                 orientations=cfg.HOG_PARAMS['orientations'],
                 pixels_per_cell=cfg.HOG_PARAMS['pixels_per_cell'],
                 cells_per_block=cfg.HOG_PARAMS['cells_per_block'],
                 block_norm=cfg.HOG_PARAMS['block_norm'],
                 feature_vector=True)
    return vector.astype(np.float32)


def hsv_histogram(rgb: np.ndarray) -> np.ndarray:
    """3-D HSV colour histogram, flattened and normalised to sum to 1 (512 values)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(cfg.HSV_BINS), list(cfg.HSV_RANGES))
    hist = hist.flatten().astype(np.float32)
    return hist / max(float(hist.sum()), 1.0)

# ---------------------------------------------------------------------------
# Feature matrices
# ---------------------------------------------------------------------------


def build_image_features(archive, paths: list[str], include_hog: bool = False,
                         progress: bool = True) -> tuple[np.ndarray | None, np.ndarray]:
    """Read each image once and return (HOG matrix or None, HSV matrix), in the given order.

    HOG is normally reused from the HOG archive; `include_hog=True` recomputes it from
    the images instead (the fallback when the archive does not match the image split).
    """
    hsv_matrix = np.empty((len(paths), cfg.HSV_DIM), dtype=np.float32)
    hog_matrix = np.empty((len(paths), cfg.HOG_DIM), dtype=np.float32) if include_hog else None
    iterator = paths
    if progress:
        from tqdm.auto import tqdm
        iterator = tqdm(paths, desc='HOG + colour' if include_hog else 'HSV colour histograms')
    for row, path in enumerate(iterator):
        rgb = archive.read_rgb(path)
        hsv_matrix[row] = hsv_histogram(rgb)
        if include_hog:
            hog_matrix[row] = hog_from_rgb(rgb)
    return hog_matrix, hsv_matrix


def combine_features(hog_matrix: np.ndarray, hsv_matrix: np.ndarray | None,
                     feature_set: str = cfg.DEFAULT_FEATURE_SET) -> np.ndarray:
    """Model input for a feature set: HOG only, or HOG followed by HSV."""
    if feature_set == cfg.FEATURE_SET_HOG:
        return hog_matrix
    if feature_set == cfg.FEATURE_SET_HOG_HSV:
        return np.hstack([hog_matrix, hsv_matrix])
    raise ValueError(f'Unknown feature set: {feature_set}')

# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------


def save_feature_file(path: Path, hog_matrix: np.ndarray, hsv_matrix: np.ndarray,
                      labels: np.ndarray, paths: list[str], **extra: np.ndarray) -> Path:
    """Store HOG and HSV blocks separately (float16) with labels, paths and extra columns."""
    path = Path(path)
    if not (len(hog_matrix) == len(hsv_matrix) == len(labels) == len(paths)):
        raise ValueError('Feature blocks, labels and paths must have the same number of rows')
    cfg.ensure_dirs(path.parent)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,
                        hog=hog_matrix.astype(cfg.FEATURE_STORAGE_DTYPE),
                        hsv=hsv_matrix.astype(cfg.FEATURE_STORAGE_DTYPE),
                        y=np.asarray(labels, dtype=np.int32),
                        image_relative_path=np.asarray(paths),
                        **{k: np.asarray(v) for k, v in extra.items()})
    temporary.replace(path)
    return path


def load_feature_file(path: Path, feature_set: str = cfg.DEFAULT_FEATURE_SET):
    """Return (X float32, y, meta) where meta holds paths and any extra columns (e.g. fold_id)."""
    with np.load(Path(path), allow_pickle=False) as data:
        y = data['y']
        meta = {k: data[k] for k in data.files if k not in ('hog', 'hsv', 'y')}
        if feature_set == cfg.FEATURE_SET_HOG:
            X = data['hog'].astype(np.float32)
        elif feature_set == cfg.FEATURE_SET_HOG_HSV:
            # Fill the destination block-by-block instead of retaining HOG, HSV,
            # and a third hstack copy simultaneously.
            X = np.empty((len(y), cfg.HOG_DIM + cfg.HSV_DIM), dtype=np.float32)
            X[:, :cfg.HOG_DIM] = data['hog']
            X[:, cfg.HOG_DIM:] = data['hsv']
        else:
            raise ValueError(f'Unknown feature set: {feature_set}')
    return X, y, meta


def materialize_split(archive, frame, hog_index, path: Path,
                      overwrite: bool = False) -> Path:
    """Build one classical feature artifact from an ordered manifest frame.

    This is also used by the final comparison notebook to materialize Test only
    after model selection has been locked.
    """
    path = Path(path)
    paths = frame['image_relative_path'].astype(str).tolist()
    if path.is_file() and not overwrite:
        with np.load(path, allow_pickle=False) as saved:
            saved_paths = saved['image_relative_path'].astype(str)
            matches = np.array_equal(saved_paths, np.asarray(paths))
        if matches:
            print(f'Reusing feature file: {path}')
            return path
        print(f'Feature manifest changed; rebuilding: {path}')
    # Local import avoids a circular dependency at module import time.
    import data
    hog_matrix = data.gather_hog(paths, hog_index)
    _, hsv_matrix = build_image_features(archive, paths, include_hog=False, progress=True)
    extras = {name: frame[name].to_numpy()
              for name in ('fold_id', 'class_rank') if name in frame}
    return save_feature_file(path, hog_matrix, hsv_matrix,
                             frame['encoded_label'].to_numpy(), paths, **extras)


def subset_feature_file(source: Path, destination: Path, wanted_paths,
                        overwrite: bool = False) -> Path:
    """Create a smaller reusable artifact without recomputing HOG or HSV."""
    destination = Path(destination)
    wanted_paths = np.asarray(wanted_paths).astype(str)
    if destination.is_file() and not overwrite:
        with np.load(destination, allow_pickle=False) as saved:
            matches = np.array_equal(saved['image_relative_path'].astype(str), wanted_paths)
        if matches:
            print(f'Reusing feature file: {destination}')
            return destination
        print(f'Feature subset changed; rebuilding: {destination}')
    with np.load(Path(source), allow_pickle=False) as saved:
        source_paths = saved['image_relative_path'].astype(str)
        lookup = {path: index for index, path in enumerate(source_paths)}
        missing = [path for path in wanted_paths if path not in lookup]
        if missing:
            raise KeyError(f'{len(missing)} requested rows are absent from {source}')
        indices = np.asarray([lookup[path] for path in wanted_paths], dtype=int)
        extras = {name: saved[name][indices] for name in saved.files
                  if name not in ('hog', 'hsv', 'y', 'image_relative_path')}
        return save_feature_file(destination, saved['hog'][indices], saved['hsv'][indices],
                                 saved['y'][indices], wanted_paths.tolist(), **extras)
