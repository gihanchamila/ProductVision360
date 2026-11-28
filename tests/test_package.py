"""Fast package and repository contract tests."""

from pathlib import Path

import producevision360
from producevision360 import config


ROOT = Path(__file__).resolve().parents[1]


def test_package_exposes_version() -> None:
    assert producevision360.__version__


def test_model_artifacts_use_versioned_workflow_directory() -> None:
    assert config.MODELS_DIR.name == config.WORKFLOW_ID


def test_obsolete_unversioned_model_copy_is_absent() -> None:
    assert not (ROOT / "models" / "IT25100025_logistic_regression").exists()


def test_required_repository_directories_exist() -> None:
    for directory in ("configs", "data", "decisions", "docs", "models", "notebooks", "results"):
        assert (ROOT / directory).is_dir(), directory


def test_registered_model_notebooks_keep_owner_it_numbers() -> None:
    notebook_root = ROOT / "notebooks" / "03_evaluation" / "archive_v2_frame_level"
    for specification in config.MODELS.values():
        assert specification.notebook_name.startswith(specification.it_number)
        assert (notebook_root / specification.notebook_name).is_file()
