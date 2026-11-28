"""Repository path contracts embedded in notebook source cells."""

import re
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def _source(path: Path) -> str:
    notebook = nbformat.read(path, as_version=4)
    return "\n".join(cell.source for cell in notebook.cells)


def test_notebooks_do_not_reference_removed_repository_paths() -> None:
    banned = (
        "notebooks/final_evaluation",
        "notebooks\\final_evaluation",
        "/content/ProductVision360-upload",
    )
    for path in NOTEBOOKS.rglob("*.ipynb"):
        source = _source(path)
        for value in banned:
            assert value not in source, f"{path.relative_to(ROOT)} references {value}"


def test_preprocessing_notebook_metadata_matches_filename() -> None:
    directory = NOTEBOOKS / "02_baseline_preprocessing"
    for path in directory.glob("*.ipynb"):
        matches = re.findall(r"^NOTEBOOK_NAME\s*=\s*['\"]([^'\"]+)", _source(path), re.MULTILINE)
        if matches:
            assert set(matches) == {path.name}, (path.name, matches)


def test_active_grouped_notebooks_have_no_git_push_side_effects() -> None:
    directory = NOTEBOOKS / "03_evaluation" / "grouped_v3"
    for path in directory.glob("*.ipynb"):
        source = _source(path)
        assert "git push" not in source
        assert "git\", \"push" not in source
        assert "remote_url = f\"https://{GITHUB_USERNAME}:{GITHUB_TOKEN}" not in source
