"""Synthetic correctness tests for the isolated Phase 1B exact grouping revision."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from producevision360.exact_grouping import (
    component_assignments,
    edge_identity_set,
    enumerate_dhash_candidates,
    graph_diagnostics,
    hamming64_exact,
    normalize_float32_embeddings,
    parse_dhash64,
    prepare_rows,
    verify_cosine_edges,
)
from producevision360.exact_grouping_oracle import brute_force_oracle


def _edges(rows, candidates, embeddings, threshold=0.98):
    return verify_cosine_edges(rows, candidates, embeddings, threshold)


def test_hamming_boundaries_and_highest_bit_are_unsigned() -> None:
    assert parse_dhash64("0000000000000000") == 0
    assert parse_dhash64("8000000000000000") == 1 << 63
    assert parse_dhash64("ffffffffffffffff") == (1 << 64) - 1
    assert hamming64_exact(0, 0) == 0
    assert hamming64_exact(0, 1) == 1
    assert hamming64_exact(0, 3) == 2
    assert hamming64_exact(0, 7) == 3
    assert hamming64_exact(0, "ffffffffffffffff") == 64
    with pytest.raises(ValueError):
        parse_dhash64(-1)
    with pytest.raises(ValueError):
        parse_dhash64(1 << 64)


@pytest.mark.parametrize("backend", ["xor_masks", "blockwise"])
def test_exact_candidates_handle_repeated_hashes_without_duplicates(backend: str) -> None:
    rows = prepare_rows(
        ["c", "a", "d", "b", "other-label"],
        [0, 0, 0, 0, 1],
        ["0", "0", "3", "1", "0"],
    )
    candidates = enumerate_dhash_candidates(rows, 2, backend=backend, block_size=2)
    identities = {
        (rows.row_ids[left], rows.row_ids[right])
        for left, right in zip(candidates.left, candidates.right)
    }
    assert identities == {
        ("a", "b"),
        ("a", "c"),
        ("a", "d"),
        ("b", "c"),
        ("b", "d"),
        ("c", "d"),
    }
    assert len(candidates) == len(identities)
    assert np.all(candidates.left < candidates.right)


@pytest.mark.parametrize("radius", [0, 1, 2, 3, 4])
def test_randomized_candidate_property_matches_bruteforce(radius: int) -> None:
    rng = np.random.default_rng(100 + radius)
    for repetition in range(10):
        count = 25
        row_ids = [f"r{repetition:02d}-{index:02d}" for index in range(count)]
        labels = rng.integers(0, 4, size=count)
        base_hashes = rng.integers(0, 1 << 63, size=count, dtype=np.uint64)
        base_hashes[1::7] = base_hashes[::7][: len(base_hashes[1::7])]
        rows = prepare_rows(row_ids, labels, base_hashes)
        observed = enumerate_dhash_candidates(
            rows,
            radius,
            backend="xor_masks" if radius <= 2 else "blockwise",
            block_size=7,
        )
        observed_ids = {
            (rows.row_ids[left], rows.row_ids[right])
            for left, right in zip(observed.left, observed.right)
        }
        expected = set()
        lookup = {row_id: index for index, row_id in enumerate(row_ids)}
        for left_id, right_id in itertools.combinations(sorted(row_ids), 2):
            left, right = lookup[left_id], lookup[right_id]
            if labels[left] == labels[right] and hamming64_exact(
                base_hashes[left], base_hashes[right]
            ) <= radius:
                expected.add((left_id, right_id))
        assert observed_ids == expected


def test_radius_boundary_is_inclusive() -> None:
    rows = prepare_rows(["a", "b", "c"], [0, 0, 0], [0, 3, 7])
    radius_two = enumerate_dhash_candidates(rows, 2, backend="xor_masks")
    pairs = {
        (rows.row_ids[left], rows.row_ids[right])
        for left, right in zip(radius_two.left, radius_two.right)
    }
    assert pairs == {("a", "b"), ("b", "c")}


def test_cosine_boundary_is_inclusive_without_tolerance_relaxation() -> None:
    rows = prepare_rows(["a", "b", "c"], [0, 0, 0], [0, 0, 0])
    candidates = enumerate_dhash_candidates(rows, 0)
    embeddings = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.98, np.sqrt(1.0 - 0.98**2), 0.0],
            [0.979, 0.0, np.sqrt(1.0 - 0.979**2)],
        ],
        dtype=np.float32,
    )
    edges = _edges(rows, candidates, embeddings)
    identities = edge_identity_set(rows, edges)
    assert ("a", "b") in identities
    assert ("a", "c") not in identities


@pytest.mark.parametrize(
    "invalid",
    [
        np.asarray([[0.0, 0.0]], dtype=np.float32),
        np.asarray([[np.nan, 1.0]], dtype=np.float32),
        np.asarray([[np.inf, 1.0]], dtype=np.float32),
        np.asarray([[1.0, 0.0]], dtype=np.float16),
    ],
)
def test_invalid_decision_embeddings_are_rejected(invalid: np.ndarray) -> None:
    with pytest.raises((TypeError, ValueError)):
        normalize_float32_embeddings(invalid, 1)


def test_connected_component_chaining_is_conservative_and_deterministic() -> None:
    angles = np.deg2rad([0.0, 10.0, 20.0])
    embeddings = np.c_[np.cos(angles), np.sin(angles)].astype(np.float32)
    rows = prepare_rows(["a", "b", "c"], [0, 0, 0], [0, 0, 0])
    candidates = enumerate_dhash_candidates(rows, 0)
    edges = verify_cosine_edges(rows, candidates, embeddings, 0.98)
    assert edge_identity_set(rows, edges) == {("a", "b"), ("b", "c")}
    groups = component_assignments(rows, edges)
    assert len(set(groups)) == 1
    diagnostics = graph_diagnostics(rows, candidates, edges, groups)
    assert diagnostics["bridge_edges"] == 2
    assert diagnostics["maximum_component_size"] == 3


def test_singletons_one_row_classes_and_cross_label_separation() -> None:
    rows = prepare_rows(["x", "y", "z"], [0, 1, 1], [0, 0, 0])
    embeddings = np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    candidates = enumerate_dhash_candidates(rows, 0)
    edges = verify_cosine_edges(rows, candidates, embeddings, 0.98)
    assert edge_identity_set(rows, edges) == {("y", "z")}
    groups = component_assignments(rows, edges)
    assert groups[0] != groups[1] == groups[2]


def test_row_order_does_not_change_edge_or_component_identity() -> None:
    row_ids = ["d", "a", "c", "b"]
    labels = [0, 0, 0, 0]
    hashes = [3, 0, 1, 0]
    embeddings = np.asarray(
        [[0.98, 0.2], [1.0, 0.0], [0.99, 0.1], [1.0, 0.0]], dtype=np.float32
    )

    def result(order):
        ids = [row_ids[index] for index in order]
        ordered_labels = [labels[index] for index in order]
        ordered_hashes = [hashes[index] for index in order]
        rows = prepare_rows(ids, ordered_labels, ordered_hashes)
        candidates = enumerate_dhash_candidates(rows, 2)
        edges = verify_cosine_edges(rows, candidates, embeddings[order], 0.97)
        assignments = component_assignments(rows, edges)
        return edge_identity_set(rows, edges), dict(zip(rows.row_ids, assignments))

    first = result([0, 1, 2, 3])
    second = result([2, 0, 3, 1])
    assert first == second


def test_optimized_edges_and_components_match_independent_oracle() -> None:
    rng = np.random.default_rng(707)
    row_ids = [f"row-{index}" for index in range(40)]
    labels = rng.integers(0, 3, size=40)
    hashes = rng.integers(0, 256, size=40, dtype=np.uint64)
    embeddings = rng.normal(size=(40, 24)).astype(np.float32)
    rows = prepare_rows(row_ids, labels, hashes)
    candidates = enumerate_dhash_candidates(rows, 4, backend="blockwise", block_size=9)
    edges = verify_cosine_edges(rows, candidates, embeddings, -0.2)
    oracle = brute_force_oracle(
        row_ids,
        labels,
        hashes,
        embeddings,
        hamming_radius=4,
        cosine_threshold=-0.2,
    )
    assert edge_identity_set(rows, edges) == set(oracle.edge_identities)
    assignments = component_assignments(rows, edges)
    optimized_components = {
        frozenset(
            row_id
            for row_id, value in zip(rows.row_ids, assignments)
            if value == group
        )
        for group in set(assignments)
    }
    assert optimized_components == {frozenset(component) for component in oracle.components}


def test_duplicate_rows_and_candidate_overflow_are_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate row"):
        prepare_rows(["same", "same"], [0, 0], [0, 0])
    rows = prepare_rows([f"r{i}" for i in range(5)], [0] * 5, [0] * 5)
    with pytest.raises(ResourceWarning):
        enumerate_dhash_candidates(rows, 0, maximum_pairs=5)


def test_float16_roundtrip_can_change_a_registered_boundary_decision() -> None:
    rng = np.random.default_rng(42)
    found = False
    for _ in range(10_000):
        target = 0.98 + rng.uniform(-2e-5, 2e-5)
        left = rng.normal(size=1280)
        left /= np.linalg.norm(left)
        orthogonal = rng.normal(size=1280)
        orthogonal -= (orthogonal @ left) * left
        orthogonal /= np.linalg.norm(orthogonal)
        right = target * left + np.sqrt(1.0 - target * target) * orthogonal
        original = np.asarray([left, right], dtype=np.float32)
        roundtrip = original.astype(np.float16).astype(np.float32)
        normalized_original = normalize_float32_embeddings(original, 2)
        normalized_roundtrip = normalize_float32_embeddings(roundtrip, 2)
        cosine_original = float(
            normalized_original[0].astype(np.float64)
            @ normalized_original[1].astype(np.float64)
        )
        cosine_roundtrip = float(
            normalized_roundtrip[0].astype(np.float64)
            @ normalized_roundtrip[1].astype(np.float64)
        )
        if (cosine_original >= 0.98) != (cosine_roundtrip >= 0.98):
            found = True
            break
    assert found, "Seeded boundary sample did not expose the expected float16 disagreement"


def test_actual_legacy_fixed_k_call_misses_an_exact_edge() -> None:
    pytest.importorskip("sklearn")
    import pandas as pd
    from sklearn.neighbors import NearestNeighbors

    from producevision360.phase1b_grouping_audit import fixed_k_current_semantics

    rng = np.random.default_rng(42)
    count, dimensions = 30, 1280
    base = rng.normal(size=dimensions)
    base /= np.linalg.norm(base)
    embeddings = base + 0.002 * rng.normal(size=(count, dimensions))
    embeddings = normalize_float32_embeddings(embeddings.astype(np.float32), count)
    requested = 6  # production uses configured value five plus one
    _, neighbors = NearestNeighbors(n_neighbors=requested, metric="cosine").fit(
        embeddings
    ).kneighbors()
    directed = {(left, int(right)) for left in range(count) for right in neighbors[left]}
    missing_pair = next(
        (left, right)
        for left, right in itertools.combinations(range(count), 2)
        if float(embeddings[left] @ embeddings[right]) >= 0.98
        and (left, right) not in directed
        and (right, left) not in directed
    )
    hashes = [
        f"{(index + 1) * 0x1111111111111111 & ((1 << 64) - 1):016x}"
        for index in range(count)
    ]
    hashes[missing_pair[0]] = "0000000000000000"
    hashes[missing_pair[1]] = "0000000000000000"
    metadata = pd.DataFrame(
        {
            "row_id": [f"row-{index:02d}" for index in range(count)],
            "image_relative_path": [
                f"Training/Class/image-{index:02d}.jpg" for index in range(count)
            ],
            "encoded_label": 0,
            "dhash": hashes,
        }
    )
    fixed = fixed_k_current_semantics(
        metadata,
        embeddings,
        configured_k=5,
        cosine_threshold=0.98,
        hamming_radius=2,
        call_production=True,
    )
    exact_rows = prepare_rows(metadata.row_id, metadata.encoded_label, metadata.dhash)
    exact_candidates = enumerate_dhash_candidates(exact_rows, 2)
    exact_edges = verify_cosine_edges(exact_rows, exact_candidates, embeddings, 0.98)
    exact_set = edge_identity_set(exact_rows, exact_edges)
    omitted_identity = tuple(
        sorted((metadata.at[missing_pair[0], "row_id"], metadata.at[missing_pair[1], "row_id"]))
    )
    assert fixed.actual_nonself_neighbors == 6
    assert omitted_identity in exact_set
    assert omitted_identity not in fixed.accepted_edges
    assert fixed.production_components is not None
