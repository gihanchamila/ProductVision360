"""Unit tests for deterministic, dependency-light protocol helpers."""

from producevision360.grouped_protocol import normalise_zip_path


def test_normalise_zip_path_is_platform_independent() -> None:
    assert normalise_zip_path(r"Training\Apple\image.jpg") == "Training/Apple/image.jpg"


def test_normalise_zip_path_removes_redundant_prefixes() -> None:
    assert normalise_zip_path("./Training/Apple/image.jpg") == "Training/Apple/image.jpg"
