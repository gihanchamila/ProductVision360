"""Summary and directory-source coverage for the dataset census."""

import io
from pathlib import Path

from PIL import Image

from producevision360.census import build_summary, census_directory, duplicate_report


def _save_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = io.BytesIO()
    Image.new("RGB", (100, 100), color).save(stream, format="JPEG")
    path.write_bytes(stream.getvalue())


def test_directory_inventory_and_summary_counts(tmp_path: Path) -> None:
    _save_image(tmp_path / "Training" / "Apple" / "1_100.jpg", (255, 0, 0))
    _save_image(tmp_path / "Validation" / "Apple" / "2_100.jpg", (0, 255, 0))
    _save_image(tmp_path / "Test" / "Pear" / "3_100.jpg", (0, 0, 255))

    manifest = census_directory(tmp_path)
    summary = build_summary(manifest, duplicate_report(manifest), tmp_path)

    assert summary["images"] == 3
    assert summary["classes"] == 2
    assert summary["pipeline_partitions"] == {"Training": 1, "Validation": 1, "Test": 1}
    assert summary["class_counts"] == {"Apple": 2, "Pear": 1}
    assert summary["valid_images"] == 3
