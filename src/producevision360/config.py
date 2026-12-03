"""
ProduceVision360 - central project configuration.

Every value that more than one notebook needs lives here, so a change is made
in exactly one place. Notebooks import this module and never hard-code paths,
file names, seeds or hyperparameter grids.

Usage in a Colab notebook:
    # Run `pip install -e /content/drive/MyDrive/ProduceVision360` first.
    from producevision360 import config as cfg
    spec = cfg.MODELS['mobilenetv2']
    paths = cfg.stage_paths(spec.stage_key)

Sections
    1. Reproducibility
    2. Project and runtime paths
    3. Existing pipeline inputs (from Progress Review I)
    4. Dataset facts used for validation
    5. Classical feature settings (HOG + HSV colour)
    6. Cross-validation and data budgets
    7. CNN settings (embeddings + classifier head)
    8. Model registry: one entry per algorithm, incl. tuning grids
    9. Evaluation, latency and model-selection settings
   10. Helper functions
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 1. Reproducibility
# ---------------------------------------------------------------------------
GROUP_ID = '26-MTR-IT2011-02'
PROJECT_NAME = 'ProduceVision360'
RANDOM_STATE = 42
# New protocol namespace. It prevents artifacts from the earlier, superseded
# workflow (including precomputed Test features) from being silently reused.
WORKFLOW_ID = 'final_evaluation_v2'

# ---------------------------------------------------------------------------
# 2. Project and runtime paths
# ---------------------------------------------------------------------------
# Permanent storage (Google Drive).
DRIVE_ROOT = Path('/content/drive/MyDrive') / PROJECT_NAME
# Fast, temporary storage (Colab local disk). Large archives are unzipped here.
RUNTIME_ROOT = Path('/content') / f'{PROJECT_NAME}_runtime'
PIPELINE_CACHE_DIR = RUNTIME_ROOT / 'sklearn_pipeline_cache'
RUNTIME_CLASSICAL_FEATURES_DIR = RUNTIME_ROOT / 'classical_features'

SRC_DIR = DRIVE_ROOT / 'src' / 'producevision360'
DATA_DIR = DRIVE_ROOT / 'data'
PROCESSED_DIR = DATA_DIR / 'processed'
METADATA_DIR = DATA_DIR / 'metadata'
FINAL_EVALUATION_METADATA_DIR = METADATA_DIR / 'final_evaluation'
CENSUS_METADATA_DIR = FINAL_EVALUATION_METADATA_DIR / '01_census'
RELATIONS_METADATA_DIR = FINAL_EVALUATION_METADATA_DIR / '02_relations'
GROUPS_METADATA_DIR = FINAL_EVALUATION_METADATA_DIR / '03_groups'
SPLITS_METADATA_DIR = FINAL_EVALUATION_METADATA_DIR / '04_splits'
GROUP_RULE_FILE = GROUPS_METADATA_DIR / 'group_rule.json'
GROUP_REPORT_FILE = GROUPS_METADATA_DIR / 'group_report.json'
GROUPS_FILE = GROUPS_METADATA_DIR / 'groups.parquet'
SPLITS_FILE = SPLITS_METADATA_DIR / 'splits.parquet'
SPLIT_PROTOCOL_FILE = SPLITS_METADATA_DIR / 'protocol.json'
FOLD_REPORT_FILE = SPLITS_METADATA_DIR / 'fold_report.json'
FEATURES_DIR = DATA_DIR / 'features' / WORKFLOW_ID
CLASSICAL_FEATURES_DIR = FEATURES_DIR / 'classical'
EMBEDDINGS_DIR = FEATURES_DIR / 'embeddings'

MODELS_DIR = DRIVE_ROOT / 'models' / WORKFLOW_ID
NOTEBOOKS_DIR = DRIVE_ROOT / 'notebooks' / '03_evaluation' / 'archive_v2_frame_level'
RESULTS_DIR = DRIVE_ROOT / 'results'
EVALUATION_DIR = RESULTS_DIR / 'evaluation' / WORKFLOW_ID
LOGS_DIR = RESULTS_DIR / 'logs' / WORKFLOW_ID
EXPERIMENTS_DIR = RESULTS_DIR / 'experiments' / WORKFLOW_ID
EXPERIMENT_LOG_CSV = EXPERIMENTS_DIR / 'experiments.csv'
EXPERIMENT_RUNS_DIR = EXPERIMENTS_DIR / 'runs'

# ---------------------------------------------------------------------------
# 3. Existing pipeline inputs (produced during Progress Review I; never modified)
# ---------------------------------------------------------------------------
# 224x224 RGB images: Training (incl. augmented) / Validation / Test.
IMAGES_ZIP = PROCESSED_DIR / 'ProduceVision360_group_pipeline_images.zip'
# HOG features (grayscale, 4,356 dims) for the same three splits.
HOG_ZIP = PROCESSED_DIR / 'IT25102112_hog_feature_engineering.zip'

# Local (fast) copies on the Colab disk. Images are read straight from the local zip;
# the HOG archive is unzipped because its .npz shards are loaded many times.
RUNTIME_IMAGES_ZIP = RUNTIME_ROOT / IMAGES_ZIP.name
RUNTIME_HOG_DIR = RUNTIME_ROOT / 'hog'

# Files inside the image archive (paths relative to the zip root).
GROUP_REPORT_SUBDIR = Path('_pipeline') / 'ProduceVision360_group_pipeline'
SPLIT_MANIFEST_FILE = GROUP_REPORT_SUBDIR / '02_encoded_split_manifest.csv'
LABEL_MAPPING_FILE = GROUP_REPORT_SUBDIR / '02_label_mapping.json'
LABEL_MAPPING_CSV_FILE = GROUP_REPORT_SUBDIR / '02_label_mapping.csv'
AUGMENTATION_MANIFEST_FILE = GROUP_REPORT_SUBDIR / '04_augmentation_manifest.csv'

# Files inside the HOG archive (relative to RUNTIME_HOG_DIR).
HOG_INDEX_FILE = Path('feature_index.csv')
HOG_SHARDS_SUBDIR = Path('features')
HOG_LABEL_MAPPING_FILE = Path('_pipeline') / 'IT25101958_label_encoding' / 'label_mapping.json'

# ---------------------------------------------------------------------------
# 4. Dataset structure
# ---------------------------------------------------------------------------
# Only names and conventions live here. Facts such as the number of classes and the
# split sizes are read from the dataset itself by notebook 02 and saved to
# DATASET_INFO_FILE, which later notebooks load with data.load_dataset_info().
DATASET_NAME = 'Fruits-360 100x100 (team-assigned snapshot)'
# Fruits-360 is updated over time.  The measured manifest remains authoritative;
# these fields make the exact team snapshot auditable in the report.
DATASET_SOURCE_URL = 'https://github.com/fruits-360/fruits-360-100x100'
DATASET_SNAPSHOT_NOTE = 'Team-downloaded 262-class snapshot; record the archive date/version if known.'
SPLIT_TRAIN = 'Training'
SPLIT_VAL = 'Validation'
SPLIT_TEST = 'Test'
SPLITS = (SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST)
AUGMENTED_FILENAME_MARKER = '__aug_'   # augmented files: <stem>__aug_NNNN.jpg
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')
DATASET_INFO_FILE = FEATURES_DIR / 'dataset_info.json'
IMAGE_SIZE_SAMPLE = 50                 # images opened to measure the stored image size

# ---------------------------------------------------------------------------
# 5. Classical feature settings
# ---------------------------------------------------------------------------
# HOG: must match IT25102112_HOG_Feature_Engineering exactly (features are reused).
HOG_PARAMS = {
    'image_size': (100, 100),
    'orientations': 9,
    'pixels_per_cell': (8, 8),
    'cells_per_block': (2, 2),
    'block_norm': 'L2-Hys',
}
# HOG length follows from the settings above (4,356 for the current values).
_HOG_CELLS = [size // cell for size, cell in zip(HOG_PARAMS['image_size'], HOG_PARAMS['pixels_per_cell'])]
_HOG_BLOCKS = [cells - block + 1 for cells, block in zip(_HOG_CELLS, HOG_PARAMS['cells_per_block'])]
HOG_DIM = (_HOG_BLOCKS[0] * _HOG_BLOCKS[1] * HOG_PARAMS['cells_per_block'][0]
           * HOG_PARAMS['cells_per_block'][1] * HOG_PARAMS['orientations'])

# HSV colour histogram: new, computed from the same 224x224 images.
# OpenCV HSV ranges: H in [0, 180), S and V in [0, 256).
HSV_BINS = (8, 8, 8)
HSV_RANGES = (0, 180, 0, 256, 0, 256)
HSV_DIM = HSV_BINS[0] * HSV_BINS[1] * HSV_BINS[2]   # 512

FEATURE_SET_HOG = 'hog'
FEATURE_SET_HOG_HSV = 'hog_hsv'
DEFAULT_FEATURE_SET = FEATURE_SET_HOG_HSV
CLASSICAL_PREPROCESSING_VARIANTS = (FEATURE_SET_HOG, FEATURE_SET_HOG_HSV)

# Written once by 02_data_and_feature_preparation.ipynb; reused by LR, SVM and RF.
# 'train_subset' = up to FINAL_FIT_IMAGES_PER_CLASS original Training images per class.
# Sequence-spread rows (fold_id >= 0) form the shared blocked CV pool.
TRAIN_SUBSET = 'train_subset'
CV_POOL = 'cv_pool'
CLASSICAL_FEATURE_FILES = {
    CV_POOL: CLASSICAL_FEATURES_DIR / 'cv_pool_features.npz',
    TRAIN_SUBSET: CLASSICAL_FEATURES_DIR / 'train_subset_features.npz',
    SPLIT_VAL: CLASSICAL_FEATURES_DIR / 'validation_features.npz',
    SPLIT_TEST: CLASSICAL_FEATURES_DIR / 'test_features.npz',   # opened only in the comparison notebook
}
FEATURE_STORAGE_DTYPE = 'float16'   # halves Drive usage; converted back to float32 on load
# Image path, label, per-class rank and fold_id (-1 = not in CV pool). The CNN notebooks
# read this file too, so all six models use the same cross-validation folds.
TRAIN_SUBSET_MANIFEST = CLASSICAL_FEATURES_DIR / 'train_subset_manifest.csv'
FEATURES_STAGE_KEY = 'group_data_features'

# Consistency check: recompute HOG from images and compare with the stored HOG features.
HOG_SPOT_CHECK_IMAGES = 20
HOG_SPOT_CHECK_TOLERANCE = 1e-3     # maximum allowed mean absolute difference
# Colour-confusable classes used to illustrate why colour features are needed.
COLOUR_EXAMPLE_CLASSES = ('Apple Red 1', 'Apple Golden 1', 'Apple Granny Smith 1')

# ---------------------------------------------------------------------------
# 6. Cross-validation and data budgets
# ---------------------------------------------------------------------------
N_FOLDS = 5
CV_IMAGES_PER_CLASS = 100          # CV pool: 100 original images per class
CV_STRATEGY = 'per_class_sequence_blocked'  # reduces adjacent-frame leakage; not object-group CV
FINAL_FIT_IMAGES_PER_CLASS = 200   # RAM-safe classical final refit (original images only)
LEARNING_CURVE_SIZES = (50, 100, 200)   # images per class
CV_SCORING = 'f1_macro'
CV_N_JOBS = 1                      # folds run sequentially for resumability and stable RAM
# Models that already use every core internally run their CV folds one at a time
# (nested parallelism would multiply memory use without being faster).
CV_N_JOBS_OVERRIDES = {'linear_svm': 1, 'random_forest': 1}
MODEL_N_JOBS = 2                   # cap internal parallelism to prevent RAM multiplication

# ---------------------------------------------------------------------------
# 7. CNN settings (frozen backbone -> cached embeddings -> trained head)
# ---------------------------------------------------------------------------
EMBED_BATCH_SIZE = 64
CNN_AUGMENTED_IMAGES_PER_CLASS = 100  # balanced RAM/storage cap for final CNN head fit
HEAD_BASELINE = {
    'learning_rate': 1e-3,
    'dropout': 0.2,
    'hidden_units': 0,          # 0 = no extra Dense layer
    'batch_size': 64,
    'max_epochs': 15,
    'early_stopping_patience': 3,
    'optimizer': 'adam',
    'loss': 'sparse_categorical_crossentropy',
}
CNN_PREPROCESSING_VARIANTS = ('imagenet_no_augmentation', 'imagenet_with_augmentation')
FINE_TUNE = {
    'trigger_gap_macro_f1': 0.01,   # fine-tune only if frozen trails the best by > 1 point
    'unfreeze_last_layers': 30,
    'learning_rate': 1e-5,
    'epochs': 3,
}

# ---------------------------------------------------------------------------
# 8. Model registry
# ---------------------------------------------------------------------------
FAMILY_CLASSICAL = 'classical'
FAMILY_CNN = 'cnn'


@dataclass(frozen=True)
class ModelSpec:
    """Everything that identifies one algorithm and its experiment design."""

    key: str                      # short internal name, e.g. 'mobilenetv2'
    display_name: str             # name used in plots and the report
    it_number: str                # owning student
    family: str                   # FAMILY_CLASSICAL or FAMILY_CNN
    experiment_prefix: str        # experiment IDs: <prefix>-001, -002, ...
    baseline_params: dict[str, Any] = field(default_factory=dict)
    search_method: str = 'grid'   # 'grid', 'random' or 'manual'
    search_space: dict[str, Any] = field(default_factory=dict)
    search_iterations: int | None = None   # only for random search
    keras_application: str | None = None   # CNN backbone class in tf.keras.applications
    keras_module: str | None = None        # module holding preprocess_input
    embedding_dim: int | None = None

    @property
    def stage_key(self) -> str:
        return f'{self.it_number}_{self.key}'

    @property
    def notebook_name(self) -> str:
        """Return the archived-v2 notebook filename recorded in experiment logs."""
        filenames = {
            'logistic_regression': 'IT25100025_Logistic_Regression.ipynb',
            'linear_svm': 'IT25102112_Linear_SVM.ipynb',
            'random_forest': 'IT25101896_Random_Forest.ipynb',
            'mobilenetv2': 'IT25101958_MobileNetV2.ipynb',
            'resnet50': 'IT25102050_ResNet50.ipynb',
            'efficientnet_b0': 'IT25100874_EfficientNetB0.ipynb',
        }
        return filenames[self.key]


MODELS: dict[str, ModelSpec] = {
    'logistic_regression': ModelSpec(
        key='logistic_regression',
        display_name='Logistic Regression',
        it_number='IT25100025',
        family=FAMILY_CLASSICAL,
        experiment_prefix='LR',
        # scikit-learn defaults; max_iter raised only so lbfgs can converge.
        baseline_params={'pca__n_components': 256, 'clf__C': 1.0, 'clf__max_iter': 1000},
        search_method='grid',
        search_space={'pca__n_components': [256, 512], 'clf__C': [0.1, 1.0]},
    ),
    'linear_svm': ModelSpec(
    key='linear_svm',
    display_name='Linear SVM',
    it_number='IT25102112',
    family=FAMILY_CLASSICAL,
    experiment_prefix='SVM',

    baseline_params={
        'pca__n_components': 256,
        'clf__estimator__C': 1.0,
        'clf__estimator__max_iter': 5000,
        'clf__estimator__tol': 1e-3,
    },

    search_method='grid',

    search_space={
        'pca__n_components': [256, 512],
        'clf__estimator__C': [0.01, 0.1, 1.0],
    },
),
    'random_forest': ModelSpec(
        key='random_forest',
        display_name='Random Forest',
        it_number='IT25101896',
        family=FAMILY_CLASSICAL,
        experiment_prefix='RF',
        # scikit-learn defaults (unlimited depth, every row per tree, PCA 256) did not finish on free
        # Colab: every tree node stores one value per class, so a default forest needs GBs of RAM.
        # The baseline is therefore computationally constrained (chosen by the user, 7 Oct):
        # fewer PCA dimensions, fewer and shallower trees, each grown on half the rows.
        baseline_params={'pca__n_components': 128, 'clf__n_estimators': 50, 'clf__max_depth': 25,
                         'clf__min_samples_leaf': 2, 'clf__max_features': 'sqrt',
                         'clf__max_samples': 0.5},
        search_method='random',
        # Searched around the constrained baseline; PCA size and rows per tree stay fixed.
        search_space={
            'clf__n_estimators': [50, 100],
            'clf__max_depth': [15, 25, 35],
            'clf__min_samples_leaf': [1, 2, 4],
            'clf__max_features': ['sqrt', 0.1],
        },
        search_iterations=4,
    ),
    'mobilenetv2': ModelSpec(
        key='mobilenetv2',
        display_name='MobileNetV2',
        it_number='IT25101958',
        family=FAMILY_CNN,
        experiment_prefix='MNV2',
        baseline_params=dict(HEAD_BASELINE),
        search_method='manual',
        # Four representative settings: learning rate, dropout, and optional hidden layer.
        search_space={
            'runs': [
                {'learning_rate': 1e-3, 'dropout': 0.2, 'hidden_units': 0},
                {'learning_rate': 1e-3, 'dropout': 0.5, 'hidden_units': 0},
                {'learning_rate': 3e-4, 'dropout': 0.2, 'hidden_units': 0},
                {'learning_rate': 3e-4, 'dropout': 0.5, 'hidden_units': 256},
            ],
        },
        keras_application='MobileNetV2',
        keras_module='mobilenet_v2',
        embedding_dim=1280,
    ),
    'resnet50': ModelSpec(
        key='resnet50',
        display_name='ResNet50',
        it_number='IT25102050',
        family=FAMILY_CNN,
        experiment_prefix='R50',
        baseline_params=dict(HEAD_BASELINE),
        search_method='manual',
        # Independently tuned: each student must compare varieties of their own model.
        search_space={'runs': [
            {'learning_rate': 1e-3, 'dropout': 0.2, 'hidden_units': 0},
            {'learning_rate': 3e-4, 'dropout': 0.5, 'hidden_units': 0},
            {'learning_rate': 3e-4, 'dropout': 0.5, 'hidden_units': 256},
        ]},
        keras_application='ResNet50',
        keras_module='resnet50',
        embedding_dim=2048,
    ),
    'efficientnet_b0': ModelSpec(
        key='efficientnet_b0',
        display_name='EfficientNet-B0',
        it_number='IT25100874',
        family=FAMILY_CNN,
        experiment_prefix='EB0',
        baseline_params=dict(HEAD_BASELINE),
        search_method='manual',
        # Independently tuned: do not inherit another backbone's optimum blindly.
        search_space={'runs': [
            {'learning_rate': 1e-3, 'dropout': 0.2, 'hidden_units': 0},
            {'learning_rate': 3e-4, 'dropout': 0.5, 'hidden_units': 0},
            {'learning_rate': 3e-4, 'dropout': 0.5, 'hidden_units': 256},
        ]},
        keras_application='EfficientNetB0',
        keras_module='efficientnet',
        embedding_dim=1280,
    ),
}

CLASSICAL_MODEL_KEYS = tuple(k for k, m in MODELS.items() if m.family == FAMILY_CLASSICAL)
CNN_MODEL_KEYS = tuple(k for k, m in MODELS.items() if m.family == FAMILY_CNN)
COMPARISON_STAGE_KEY = 'group_model_comparison'

# ---------------------------------------------------------------------------
# 9. Evaluation, latency and model-selection settings
# ---------------------------------------------------------------------------
PRIMARY_METRIC = 'macro_f1'
TOP_K = 3                        # top-3 accuracy (checkout suggestion list)
TOP_CONFUSED_PAIRS = 15
WORST_CLASSES_TO_PLOT = 20

LATENCY_WARMUP_RUNS = 20
LATENCY_TIMED_RUNS = 200
LATENCY_BATCH_SIZES = (1, 64)

SELECTION_TIE_TOLERANCE = 0.005  # within 0.5 macro-F1 points counts as a tie
SELECTION_TIEBREAKERS = ('latency_ms_b1', 'model_size_mb')   # lower is better, in order
FINAL_SELECTION_FILE = EVALUATION_DIR / COMPARISON_STAGE_KEY / 'final_selection.json'
TEST_UNLOCK_FILE = EVALUATION_DIR / COMPARISON_STAGE_KEY / 'test_unlocked.json'
TEST_RESULTS_FILE = EVALUATION_DIR / COMPARISON_STAGE_KEY / 'test_results.csv'

FIGURE_DPI = 200

# Standard file names inside each model's folders (identical for all six models,
# so the comparison notebook can find them).
FINAL_MODEL_FILENAME = 'final_model.joblib'          # classical models, in models/<stage_key>/
CNN_HEAD_FILENAME = 'final_head.keras'
CNN_MODEL_FILENAME = 'final_model.keras'
MODEL_SUMMARY_FILENAME = 'model_summary.json'        # in results/evaluation/<stage_key>/
VALIDATION_PREDICTIONS_FILENAME = 'validation_predictions.npz'
PER_CLASS_REPORT_FILENAME = 'validation_per_class.csv'
CONFUSED_PAIRS_FILENAME = 'validation_confused_pairs.csv'
CV_RESULTS_FILENAME = 'cv_search_results.csv'

# Classical pipeline: StandardScaler -> PCA -> classifier (all refitted inside every CV fold).
PCA_SVD_SOLVER = 'randomized'      # much faster than full SVD for a few hundred components

EXPERIMENT_LOG_COLUMNS = (
    'experiment_id', 'timestamp_utc', 'notebook', 'model', 'it_number', 'stage',
    'feature_set', 'hyperparameters', 'cv_macro_f1_mean', 'cv_macro_f1_std',
    'val_accuracy', 'val_macro_f1', 'val_weighted_f1', 'val_top3_accuracy',
    'train_seconds', 'latency_ms_b1', 'model_size_mb', 'notes',
)

# ---------------------------------------------------------------------------
# 10. Helper functions
# ---------------------------------------------------------------------------


def stage_paths(stage_key: str) -> dict[str, Path]:
    """Return the standard output folders for one notebook (same pattern as Progress Review I)."""
    return {
        'model': MODELS_DIR / stage_key,
        'evaluation': EVALUATION_DIR / stage_key,
        'logs': LOGS_DIR / stage_key,
        'runtime': RUNTIME_ROOT / stage_key,
    }


def embedding_file(model_key: str, split: str) -> Path:
    """Cached CNN embeddings for one backbone and one split."""
    return EMBEDDINGS_DIR / model_key / f'{split.lower()}_embeddings.npz'


def ensure_dirs(*paths: Path) -> None:
    """Create folders if they do not exist (never deletes anything)."""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def ensure_project_dirs() -> None:
    """Create every shared output folder used by the final-evaluation notebooks."""
    ensure_dirs(
        CLASSICAL_FEATURES_DIR, EMBEDDINGS_DIR, MODELS_DIR, NOTEBOOKS_DIR,
        EVALUATION_DIR, LOGS_DIR, EXPERIMENTS_DIR, EXPERIMENT_RUNS_DIR, RUNTIME_ROOT,
    )


def set_seeds(seed: int = RANDOM_STATE) -> None:
    """Seed Python, NumPy and (if installed) TensorFlow for reproducible runs."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def get_model(model_key: str) -> ModelSpec:
    """Look up a model by key with a clear error message."""
    if model_key not in MODELS:
        raise KeyError(f'Unknown model {model_key!r}. Choose one of: {", ".join(MODELS)}')
    return MODELS[model_key]


def check_inputs_exist() -> None:
    """Stop early if a required Progress Review I archive is missing on Drive."""
    missing = [str(p) for p in (IMAGES_ZIP, HOG_ZIP) if not p.is_file()]
    if missing:
        raise FileNotFoundError('Required input archive(s) not found:\n  ' + '\n  '.join(missing))


def validate_config() -> None:
    """Internal consistency checks; runs on import so mistakes surface immediately."""
    assert len(MODELS) == 6, 'Exactly six algorithms are expected'
    it_numbers = [m.it_number for m in MODELS.values()]
    assert len(set(it_numbers)) == len(it_numbers), 'Each IT number must own one algorithm'
    prefixes = [m.experiment_prefix for m in MODELS.values()]
    assert len(set(prefixes)) == len(prefixes), 'Experiment prefixes must be unique'
    for spec in MODELS.values():
        assert spec.family in (FAMILY_CLASSICAL, FAMILY_CNN), spec.key
        if spec.family == FAMILY_CNN:
            assert spec.keras_application and spec.keras_module and spec.embedding_dim, spec.key
        if spec.search_method == 'random':
            assert spec.search_iterations, f'{spec.key}: random search needs search_iterations'


def describe() -> None:
    """Print a short summary for the top of each notebook (evidence of the configuration used)."""
    print(f'{PROJECT_NAME} | group {GROUP_ID} | workflow {WORKFLOW_ID} | seed {RANDOM_STATE}')
    print(f'Drive root : {DRIVE_ROOT}')
    print(f'Images zip : {IMAGES_ZIP.name}')
    print(f'HOG zip    : {HOG_ZIP.name}')
    print(f'CV         : {N_FOLDS}-fold {CV_STRATEGY}, {CV_IMAGES_PER_CLASS} images/class, scoring={CV_SCORING}')
    print('Models:')
    for spec in MODELS.values():
        print(f'  {spec.it_number}  {spec.display_name:<20} {spec.family:<9} '
              f'search={spec.search_method:<6} stage_key={spec.stage_key}')


validate_config()

if __name__ == '__main__':
    describe()
