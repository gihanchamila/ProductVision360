"""
ProduceVision360 - shared data access for the final-evaluation notebooks.

Reads the Progress Review I archives (never modifies them), validates them against
the facts in config.py, and builds the shared training subset and CV folds that
all six models use.

Copy this file to:  MyDrive/ProduceVision360/src/data.py
(the notebook 02_final_evaluation_data_features.ipynb writes it for you).
"""

from __future__ import annotations

import io
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import config as cfg

# ---------------------------------------------------------------------------
# Archive handling
# ---------------------------------------------------------------------------


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream a reproducible archive digest with visible progress."""
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as handle, tqdm(total=path.stat().st_size,
                                         desc=f'Hashing {path.name}',
                                         unit='B', unit_scale=True) as bar:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            bar.update(len(chunk))
    return digest.hexdigest()


def copy_to_runtime(source: Path, destination: Path) -> Path:
    """Copy a large Drive file to fast local Colab disk (skipped if already copied)."""
    source, destination = Path(source), Path(destination)
    if not source.is_file():
        raise FileNotFoundError(f'Input archive not found: {source}')
    if destination.is_file():
        source_stat, destination_stat = source.stat(), destination.stat()
        if (destination_stat.st_size == source_stat.st_size
                and destination_stat.st_mtime_ns == source_stat.st_mtime_ns):
            print(f'Already on local disk: {destination}')
            return destination
        print(f'Refreshing changed local copy: {destination}')
    cfg.ensure_dirs(destination.parent)
    total = source.stat().st_size
    with source.open('rb') as src, destination.open('wb') as dst, tqdm(
            total=total, desc=f'Copying {source.name}', unit='B', unit_scale=True) as bar:
        while True:
            chunk = src.read(8 * 1024 * 1024)
            if not chunk:
                break
            dst.write(chunk)
            bar.update(len(chunk))
    shutil.copystat(source, destination)
    return destination


def extract_to_runtime(archive: Path, destination: Path, marker: str) -> Path:
    """Unzip safely and write a completion sentinel only after all members finish."""
    destination = Path(destination)
    sentinel = destination / f'.{Path(archive).stem}.extract_complete'
    if sentinel.exists() and (destination / marker).exists():
        print(f'Already extracted: {destination}')
        return destination
    cfg.ensure_dirs(destination)
    with zipfile.ZipFile(archive) as zf:
        members = zf.infolist()
        for member in tqdm(members, desc=f'Extracting {Path(archive).name}', unit='file'):
            zf.extract(member, destination)
    if not (destination / marker).exists():
        raise FileNotFoundError(f'{marker} not found after extracting {archive}')
    sentinel.write_text('complete\n', encoding='utf-8')
    return destination


def _normalise(name: str) -> str:
    """Zip member names may start with './' or use backslashes; make them comparable."""
    name = name.replace('\\', '/')
    return name[2:] if name.startswith('./') else name


class ImageArchive:
    """Read-only access to images and reports inside the group-pipeline image zip."""

    def __init__(self, zip_path: Path):
        self.zip_path = Path(zip_path)
        self.zf = zipfile.ZipFile(self.zip_path)
        self.members = {_normalise(n): n for n in self.zf.namelist()}

    def read_bytes(self, relative_path: str | Path) -> bytes:
        key = _normalise(str(Path(relative_path).as_posix()))
        if key not in self.members:
            raise FileNotFoundError(f'{key} not found in {self.zip_path.name}')
        return self.zf.read(self.members[key])

    def read_csv(self, relative_path: str | Path) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(self.read_bytes(relative_path)))

    def read_json(self, relative_path: str | Path) -> dict:
        return json.loads(self.read_bytes(relative_path).decode('utf-8'))

    def read_rgb(self, relative_path: str | Path) -> np.ndarray:
        """Decode one image as an RGB uint8 array of shape (224, 224, 3)."""
        with Image.open(io.BytesIO(self.read_bytes(relative_path))) as image:
            return np.asarray(image.convert('RGB'), dtype=np.uint8)

    def count_images(self, split: str) -> int:
        prefix = f'{split}/'
        return sum(1 for k in self.members if k.startswith(prefix) and k.lower().endswith('.jpg'))

    def close(self) -> None:
        self.zf.close()

# ---------------------------------------------------------------------------
# Manifests and labels
# ---------------------------------------------------------------------------


def load_class_names(archive: ImageArchive) -> list[str]:
    """Class names ordered by encoded label (index i = label i), read from the label mapping."""
    mapping = archive.read_json(cfg.LABEL_MAPPING_FILE)['class_to_index']
    names = [None] * len(mapping)
    for name, index in mapping.items():
        index = int(index)
        if not 0 <= index < len(names) or names[index] is not None:
            raise ValueError(f'Label mapping indices are not 0..{len(names) - 1} without gaps')
        names[index] = name
    return names


def load_split_manifest(archive: ImageArchive) -> pd.DataFrame:
    """All original (non-augmented) images with their split and encoded label."""
    manifest = archive.read_csv(cfg.SPLIT_MANIFEST_FILE)
    required = {'image_relative_path', 'class_name', 'encoded_label', 'pipeline_split'}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f'Split manifest is missing columns: {sorted(missing)}')
    manifest['image_relative_path'] = manifest['image_relative_path'].map(
        lambda p: _normalise(str(p)))
    return manifest


def _is_image(name: str) -> bool:
    return name.lower().endswith(cfg.IMAGE_EXTENSIONS)


def validate_manifest(manifest: pd.DataFrame, class_names: list[str],
                      archive: ImageArchive) -> pd.DataFrame:
    """Consistency checks between the manifest, the label mapping and the image files.

    Nothing is compared with hard-coded numbers: the checks are that every listed image
    exists, every original image file is listed, labels agree with the mapping, every
    class appears in every split, and no augmented file is in the manifest.
    Returns one summary row per split.
    """
    problems = []
    if set(manifest['pipeline_split']) != set(cfg.SPLITS):
        problems.append(f'splits are {sorted(set(manifest["pipeline_split"]))}, expected {cfg.SPLITS}')
    if manifest['image_relative_path'].duplicated().any():
        problems.append('duplicate image paths in the manifest')
    if manifest['image_relative_path'].str.contains(cfg.AUGMENTED_FILENAME_MARKER).any():
        problems.append('augmented images found in the original-image manifest')
    expected_names = manifest['encoded_label'].map(lambda i: class_names[i] if 0 <= i < len(class_names) else None)
    if (expected_names != manifest['class_name']).any():
        problems.append('class names in the manifest disagree with the label mapping')

    listed = set(manifest['image_relative_path'])
    files = {k for k in archive.members if _is_image(k) and k.split('/', 1)[0] in cfg.SPLITS}
    originals = {k for k in files if cfg.AUGMENTED_FILENAME_MARKER not in k}
    if listed - files:
        problems.append(f'{len(listed - files)} manifest images are missing from the zip')
    if originals - listed:
        problems.append(f'{len(originals - listed)} original images in the zip are not in the manifest')

    summary = (manifest.groupby('pipeline_split')
               .agg(images=('image_relative_path', 'size'), classes=('encoded_label', 'nunique'))
               .reindex(list(cfg.SPLITS)))
    incomplete = summary.index[summary['classes'] != len(class_names)].tolist()
    if incomplete:
        problems.append(f'splits missing some classes: {incomplete}')
    if problems:
        raise ValueError('Manifest check failed:\n- ' + '\n- '.join(problems))
    return summary


def measure_image_size(archive: ImageArchive, paths: list[str]) -> list[int]:
    """(height, width, channels) of the stored images; raises if the sample is not uniform."""
    shapes = {archive.read_rgb(p).shape for p in paths}
    if len(shapes) != 1:
        raise ValueError(f'Stored images have different sizes: {sorted(shapes)}')
    return list(shapes.pop())


def describe_dataset(archive: ImageArchive, manifest: pd.DataFrame,
                     class_names: list[str]) -> dict:
    """Dataset facts measured from the archive, for DATASET_INFO_FILE."""
    augmented = [k for k in archive.members
                 if _is_image(k) and cfg.AUGMENTED_FILENAME_MARKER in k]
    sample = manifest['image_relative_path'].sample(
        min(cfg.IMAGE_SIZE_SAMPLE, len(manifest)), random_state=cfg.RANDOM_STATE).tolist()
    return {
        'dataset_name': cfg.DATASET_NAME,
        'dataset_source_url': cfg.DATASET_SOURCE_URL,
        'dataset_snapshot_note': cfg.DATASET_SNAPSHOT_NOTE,
        'source_archive': Path(archive.zip_path).name,
        'num_classes': len(class_names),
        'class_names': class_names,
        'original_images_per_split': {s: int((manifest['pipeline_split'] == s).sum())
                                      for s in cfg.SPLITS},
        'original_images_total': int(len(manifest)),
        'augmented_training_files': len(augmented),
        'image_shape': measure_image_size(archive, sample),
    }


def save_dataset_info(info: dict, path: Path = cfg.DATASET_INFO_FILE) -> Path:
    cfg.ensure_dirs(Path(path).parent)
    Path(path).write_text(json.dumps(info, indent=2))
    return Path(path)


def load_dataset_info(path: Path = cfg.DATASET_INFO_FILE) -> dict:
    """Dataset facts saved by notebook 02 (number of classes, class names, split sizes...)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found. Run 02_final_evaluation_data_features.ipynb first.')
    return json.loads(path.read_text())


def split_frame(manifest: pd.DataFrame, split: str) -> pd.DataFrame:
    """Rows of one split in a stable order (by label, then path)."""
    frame = manifest[manifest['pipeline_split'] == split]
    return frame.sort_values(['encoded_label', 'image_relative_path']).reset_index(drop=True)

# ---------------------------------------------------------------------------
# Shared training subset and cross-validation folds
# ---------------------------------------------------------------------------


def build_train_subset(manifest: pd.DataFrame,
                       per_class: int = cfg.FINAL_FIT_IMAGES_PER_CLASS,
                       cv_per_class: int = cfg.CV_IMAGES_PER_CLASS,
                       n_folds: int = cfg.N_FOLDS,
                       seed: int = cfg.RANDOM_STATE) -> pd.DataFrame:
    """Sample originals and assign deterministic sequence-blocked folds.

    Fruits-360 frames come from short rotation videos. Random frame-level folds
    would put many adjacent near-duplicates on both sides of a split. Reliable
    physical-object IDs are unavailable, so this uses the filename sequence as a
    documented proxy: select CV frames across each class sequence, then hold out
    contiguous sequence blocks. It is stricter than random CV but is not true
    unseen-object group CV.
    """
    train = split_frame(manifest, cfg.SPLIT_TRAIN)
    rng = np.random.default_rng(seed)
    parts = []
    for _, group in train.groupby('encoded_label', sort=True):
        order = rng.permutation(len(group))
        group = group.iloc[order].head(per_class).copy().reset_index(drop=True)
        group['class_rank'] = np.arange(len(group))
        group['fold_id'] = -1
        if len(group) < cv_per_class:
            raise ValueError(f'A class has only {len(group)} images; CV needs {cv_per_class}')
        # Natural filename order keeps 2 before 10 and separates r/r2 rotations.
        def sequence_key(path):
            name = Path(str(path)).name.lower()
            prefix = 2 if name.startswith('r2_') else (1 if name.startswith('r_') else 0)
            numbers = re.findall(r'\d+', name)
            return (prefix, int(numbers[0]) if numbers else -1, name)
        ordered = np.asarray(sorted(range(len(group)),
                                    key=lambda i: sequence_key(group.loc[i, 'image_relative_path'])))
        cv_positions = np.linspace(0, len(ordered) - 1, cv_per_class, dtype=int)
        cv_rows = ordered[cv_positions]
        if len(np.unique(cv_rows)) != cv_per_class:
            raise ValueError('Could not select unique sequence-spread CV frames')
        for fold, held_out in enumerate(np.array_split(cv_rows, n_folds)):
            group.loc[held_out, 'fold_id'] = fold
        parts.append(group)
    subset = pd.concat(parts, ignore_index=True)

    return subset


def cv_pool_mask(fold_ids: np.ndarray) -> np.ndarray:
    """Boolean mask selecting CV-pool rows (fold_id >= 0)."""
    return np.asarray(fold_ids) >= 0


def predefined_folds(fold_ids: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train_idx, val_idx) pairs for scikit-learn's `cv=` argument, from saved fold ids."""
    fold_ids = np.asarray(fold_ids)
    return [(np.where(fold_ids != f)[0], np.where(fold_ids == f)[0])
            for f in sorted(set(fold_ids.tolist()))]

# ---------------------------------------------------------------------------
# Augmented images (Training only) - counted so the report can state what was excluded
# ---------------------------------------------------------------------------


def load_augmentation_manifest(archive: ImageArchive) -> pd.DataFrame:
    return archive.read_csv(cfg.AUGMENTATION_MANIFEST_FILE)

# ---------------------------------------------------------------------------
# HOG archive
# ---------------------------------------------------------------------------


def load_hog_index(hog_dir: Path = cfg.RUNTIME_HOG_DIR) -> pd.DataFrame:
    """Index of every HOG row: split, image path, shard file and row offset."""
    index = pd.read_csv(Path(hog_dir) / cfg.HOG_INDEX_FILE)
    index['image_relative_path'] = index['image_relative_path'].map(lambda p: _normalise(str(p)))
    index['shard'] = index['shard'].map(lambda p: _normalise(str(p)))
    return index


def load_hog_class_names(hog_dir: Path = cfg.RUNTIME_HOG_DIR) -> list[str]:
    mapping = json.loads((Path(hog_dir) / cfg.HOG_LABEL_MAPPING_FILE).read_text())['class_to_index']
    names = [None] * len(mapping)
    for name, index in mapping.items():
        names[int(index)] = name
    return names


def compare_with_hog_index(manifest: pd.DataFrame, hog_index: pd.DataFrame,
                           raise_on_mismatch: bool = True) -> tuple[pd.DataFrame, bool]:
    """Check that the HOG archive covers exactly the same original images and labels.

    The HOG features were produced by the individual-notebook pipeline and the images
    by the group pipeline; both used the same seed, so they should match exactly.
    Returns (per-split report, matches). Raises on mismatch unless told not to.
    """
    hog_original = hog_index[~hog_index['image_relative_path'].str.contains(
        cfg.AUGMENTED_FILENAME_MARKER)]
    rows = []
    for split in cfg.SPLITS:
        images = set(manifest.loc[manifest['pipeline_split'] == split, 'image_relative_path'])
        hogs = set(hog_original.loc[hog_original['split'] == split, 'image_relative_path'])
        rows.append({'split': split, 'image_manifest': len(images), 'hog_index': len(hogs),
                     'in_both': len(images & hogs), 'only_images': len(images - hogs),
                     'only_hog': len(hogs - images)})
    merged = manifest.merge(hog_original[['image_relative_path', 'encoded_label']],
                            on='image_relative_path', suffixes=('', '_hog'))
    label_mismatches = (merged['encoded_label'] != merged['encoded_label_hog']).groupby(
        merged['pipeline_split']).sum()
    report = pd.DataFrame(rows)
    report['label_mismatches'] = report['split'].map(label_mismatches).fillna(0).astype(int)
    matches = bool((report[['only_images', 'only_hog', 'label_mismatches']] == 0).all().all())
    if not matches and raise_on_mismatch:
        raise ValueError('HOG archive and image archive disagree:\n' + report.to_string(index=False))
    return report, matches


def gather_hog(paths: list[str], hog_index: pd.DataFrame,
               hog_dir: Path = cfg.RUNTIME_HOG_DIR) -> np.ndarray:
    """HOG vectors for the given image paths, in the same order, loading each shard once."""
    lookup = hog_index.set_index('image_relative_path')[['shard', 'offset']]
    missing = [p for p in paths if p not in lookup.index]
    if missing:
        raise KeyError(f'{len(missing)} images have no HOG row, e.g. {missing[:3]}')
    wanted = lookup.loc[paths].reset_index()
    wanted['position'] = np.arange(len(paths))
    output = np.empty((len(paths), cfg.HOG_DIM), dtype=np.float32)
    shards_dir = Path(hog_dir) / cfg.HOG_SHARDS_SUBDIR
    grouped = wanted.groupby('shard')
    for shard, rows in tqdm(grouped, total=wanted['shard'].nunique(),
                            desc='Loading HOG shards', unit='shard'):
        with np.load(shards_dir / shard, allow_pickle=False) as data:
            output[rows['position'].to_numpy()] = data['X'][rows['offset'].to_numpy()]
    return output
