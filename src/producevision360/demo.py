"""Interactive image-in/top-3-out prototype for the locked ProduceVision360 model."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from . import config as cfg
from . import evaluation as ev
from . import features as feat


def prepare_image(value, size=(224, 224)) -> np.ndarray:
    """Load, orient, RGB-convert, and white-letterbox one uploaded image."""
    if isinstance(value, (str, Path)):
        image = Image.open(value)
    elif isinstance(value, bytes):
        image = Image.open(io.BytesIO(value))
    elif isinstance(value, Image.Image):
        image = value
    elif isinstance(value, np.ndarray):
        image = Image.fromarray(value)
    else:
        raise TypeError(f'Unsupported image input: {type(value).__name__}')
    image = ImageOps.exif_transpose(image).convert('RGB')
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', size, color=(255, 255, 255))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return np.asarray(canvas, dtype=np.uint8)


class SelectedPredictor:
    """Load the immutable selected artifact and expose a common prediction API."""

    def __init__(self):
        if not Path(cfg.FINAL_SELECTION_FILE).is_file():
            raise FileNotFoundError('Run and lock 09_model_comparison.ipynb first')
        decision = ev.load_json(cfg.FINAL_SELECTION_FILE)
        self.spec = cfg.get_model(decision['selected_model_key'])
        summary_path = (cfg.stage_paths(self.spec.stage_key)['evaluation'] /
                        cfg.MODEL_SUMMARY_FILENAME)
        self.summary = ev.load_json(summary_path)
        self.class_names = ev.load_json(cfg.DATASET_INFO_FILE)['class_names']
        self.score_kind = 'probability'
        if self.spec.family == cfg.FAMILY_CLASSICAL:
            import joblib
            path = cfg.stage_paths(self.spec.stage_key)['model'] / cfg.FINAL_MODEL_FILENAME
            self.model = joblib.load(path)
        else:
            import tensorflow as tf
            path = cfg.stage_paths(self.spec.stage_key)['model'] / cfg.CNN_MODEL_FILENAME
            self.model = tf.keras.models.load_model(path, safe_mode=False)

    def _scores(self, rgb: np.ndarray) -> np.ndarray:
        if self.spec.family == cfg.FAMILY_CNN:
            return np.asarray(self.model.predict(rgb[None].astype(np.float32), verbose=0)[0])
        hog = feat.hog_from_rgb(rgb)[None]
        hsv = feat.hsv_histogram(rgb)[None]
        X = feat.combine_features(hog, hsv, self.summary['feature_set'])
        if hasattr(self.model, 'predict_proba'):
            raw = np.asarray(self.model.predict_proba(X)[0])
        else:
            # LinearSVC exposes margins, not calibrated probabilities. Preserve
            # their ranking and label them accurately in the interface.
            raw = np.asarray(self.model.decision_function(X)[0])
            self.score_kind = 'decision margin'
        full = np.full(len(self.class_names), -np.inf, dtype=np.float64)
        full[np.asarray(self.model.classes_, dtype=int)] = raw
        return full

    def predict(self, value, top_k: int = cfg.TOP_K) -> tuple[np.ndarray, pd.DataFrame, dict]:
        started = time.perf_counter()
        rgb = prepare_image(value)
        scores = self._scores(rgb)
        top = np.argsort(scores)[-top_k:][::-1]
        elapsed_ms = 1000 * (time.perf_counter() - started)
        table = pd.DataFrame({
            'rank': np.arange(1, len(top) + 1),
            'class': [self.class_names[int(index)] for index in top],
            'score': [float(scores[index]) for index in top],
        })
        metadata = {'model': self.spec.display_name, 'score_kind': self.score_kind,
                    'end_to_end_latency_ms': elapsed_ms,
                    'warning': 'Prototype prediction; user confirmation is required.'}
        return rgb, table, metadata
