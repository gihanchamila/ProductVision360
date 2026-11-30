"""Exact, draft proxy-dependency graph construction for grouped-v3 Phase 1B.

This module does not build or publish a canonical manifest.  It provides the
dependency-light algorithmic core required to validate a future grouping revision:

* exact same-label dHash-radius candidate enumeration;
* bounded cosine verification on normalized float32 embeddings;
* deterministic connected components based on stable row identities; and
* graph diagnostics suitable for a bounded scientific audit.

The optimized candidate enumerator is intentionally independent from
``exact_grouping_oracle``.  Agreement with that oracle is a release gate.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np


UINT64_LIMIT = 1 << 64
DEFAULT_AMBIGUITY_BAND = 1e-6


def parse_dhash64(value: object) -> int:
    """Parse one unsigned 64-bit dHash without signed conversion.

    Strings are interpreted as hexadecimal, matching the existing ``U16`` artifacts.
    Integer inputs are accepted only in the inclusive range ``[0, 2**64 - 1]``.
    """

    if isinstance(value, (str, np.str_)):
        text = str(value).strip().lower()
        if text.startswith("0x"):
            text = text[2:]
        if not text or len(text) > 16 or any(char not in "0123456789abcdef" for char in text):
            raise ValueError(f"Invalid unsigned 64-bit hexadecimal dHash: {value!r}")
        parsed = int(text, 16)
    elif isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        parsed = int(value)
    else:
        raise TypeError(f"Unsupported dHash value: {type(value).__name__}")
    if not 0 <= parsed < UINT64_LIMIT:
        raise ValueError(f"dHash is outside the unsigned 64-bit range: {value!r}")
    return parsed


def hamming64_exact(left: object, right: object) -> int:
    """Return the exact Hamming distance between two unsigned 64-bit hashes."""

    return (parse_dhash64(left) ^ parse_dhash64(right)).bit_count()


@dataclass(frozen=True)
class PreparedRows:
    """Canonical row order used by every optimized Phase 1B operation."""

    row_ids: tuple[str, ...]
    labels: np.ndarray
    dhashes: np.ndarray
    original_positions: np.ndarray

    def __post_init__(self) -> None:
        count = len(self.row_ids)
        if self.labels.shape != (count,) or self.dhashes.shape != (count,):
            raise ValueError("Prepared row arrays have inconsistent lengths")
        if self.original_positions.shape != (count,):
            raise ValueError("Prepared original-position array has an inconsistent length")
        if self.dhashes.dtype != np.uint64:
            raise TypeError("Prepared dHashes must use numpy.uint64")

    @property
    def size(self) -> int:
        return len(self.row_ids)


@dataclass(frozen=True)
class CandidatePairs:
    """Canonical undirected candidate pairs indexing ``PreparedRows``."""

    left: np.ndarray
    right: np.ndarray
    hamming: np.ndarray
    backend: str

    def __post_init__(self) -> None:
        size = len(self.left)
        if self.left.shape != (size,) or self.right.shape != (size,):
            raise ValueError("Candidate endpoint arrays have inconsistent lengths")
        if self.hamming.shape != (size,):
            raise ValueError("Candidate Hamming array has an inconsistent length")
        if self.left.dtype != np.int64 or self.right.dtype != np.int64:
            raise TypeError("Candidate endpoints must use int64")
        if np.any(self.left >= self.right):
            raise ValueError("Candidate pairs must be canonical undirected pairs")
        if size > 1:
            key_order = np.lexsort((self.right, self.left))
            if not np.array_equal(key_order, np.arange(size)):
                raise ValueError("Candidate pairs must be deterministically sorted")
            duplicated = (self.left[1:] == self.left[:-1]) & (
                self.right[1:] == self.right[:-1]
            )
            if duplicated.any():
                raise ValueError("Candidate pairs contain duplicates")

    def __len__(self) -> int:
        return len(self.left)


@dataclass(frozen=True)
class AcceptedEdges:
    """Accepted exact graph edges and their numerical decision evidence."""

    left: np.ndarray
    right: np.ndarray
    hamming: np.ndarray
    cosine: np.ndarray
    used_float64_reference: np.ndarray

    def __post_init__(self) -> None:
        size = len(self.left)
        arrays = (
            self.right,
            self.hamming,
            self.cosine,
            self.used_float64_reference,
        )
        if any(array.shape != (size,) for array in arrays):
            raise ValueError("Accepted-edge arrays have inconsistent lengths")
        if np.any(self.left >= self.right):
            raise ValueError("Accepted edges must be canonical undirected pairs")

    def __len__(self) -> int:
        return len(self.left)


def prepare_rows(
    row_ids: Sequence[object],
    labels: Sequence[object],
    dhashes: Sequence[object],
) -> PreparedRows:
    """Validate rows and return a label/identity-sorted canonical representation."""

    count = len(row_ids)
    if len(labels) != count or len(dhashes) != count:
        raise ValueError("row_ids, labels, and dhashes must have identical lengths")
    clean_ids = tuple(str(value) for value in row_ids)
    if any(not value for value in clean_ids):
        raise ValueError("Row identities must be non-empty")
    if len(set(clean_ids)) != count:
        raise ValueError("Duplicate row identities are not allowed")
    try:
        clean_labels = np.asarray([int(value) for value in labels], dtype=np.int64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Encoded labels must be finite integers") from error
    parsed_hashes = np.asarray([parse_dhash64(value) for value in dhashes], dtype=np.uint64)
    order = np.asarray(
        sorted(range(count), key=lambda index: (int(clean_labels[index]), clean_ids[index])),
        dtype=np.int64,
    )
    return PreparedRows(
        row_ids=tuple(clean_ids[index] for index in order),
        labels=clean_labels[order],
        dhashes=parsed_hashes[order],
        original_positions=order,
    )


@lru_cache(maxsize=8)
def _xor_masks(radius: int) -> tuple[int, ...]:
    if not 0 <= radius <= 4:
        raise ValueError("XOR-mask enumeration supports radii from 0 through 4")
    masks = [0]
    bits = range(64)
    for weight in range(1, radius + 1):
        for positions in itertools.combinations(bits, weight):
            mask = 0
            for position in positions:
                mask |= 1 << position
            masks.append(mask)
    return tuple(masks)


def _finalize_pairs(
    left_parts: list[np.ndarray],
    right_parts: list[np.ndarray],
    hamming_parts: list[np.ndarray],
    backend: str,
) -> CandidatePairs:
    if not left_parts:
        empty_i64 = np.empty(0, dtype=np.int64)
        return CandidatePairs(
            empty_i64,
            empty_i64.copy(),
            np.empty(0, dtype=np.uint8),
            backend,
        )
    left = np.concatenate(left_parts).astype(np.int64, copy=False)
    right = np.concatenate(right_parts).astype(np.int64, copy=False)
    hamming = np.concatenate(hamming_parts).astype(np.uint8, copy=False)
    swap = left > right
    if swap.any():
        left[swap], right[swap] = right[swap].copy(), left[swap].copy()
    order = np.lexsort((right, left))
    left, right, hamming = left[order], right[order], hamming[order]
    if len(left) > 1:
        duplicated = (left[1:] == left[:-1]) & (right[1:] == right[:-1])
        if duplicated.any():
            raise AssertionError("Exact candidate backend emitted duplicate pairs")
    return CandidatePairs(left, right, hamming, backend)


def _check_candidate_limit(current: int, added: int, maximum: int | None) -> None:
    if maximum is not None and current + added > maximum:
        raise ResourceWarning(
            f"Candidate-pair limit would be exceeded: {current + added:,} > {maximum:,}"
        )


def _enumerate_mask_candidates(
    rows: PreparedRows,
    radius: int,
    maximum_pairs: int | None,
) -> CandidatePairs:
    masks = _xor_masks(radius)
    left_parts: list[np.ndarray] = []
    right_parts: list[np.ndarray] = []
    hamming_parts: list[np.ndarray] = []
    emitted = 0
    for label in np.unique(rows.labels):
        positions = np.flatnonzero(rows.labels == label).astype(np.int64)
        buckets: dict[int, np.ndarray] = {}
        for value in np.unique(rows.dhashes[positions]):
            numeric = int(value)
            buckets[numeric] = positions[rows.dhashes[positions] == value]
        for hash_value in sorted(buckets):
            source = buckets[hash_value]
            if len(source) > 1:
                local_left, local_right = np.triu_indices(len(source), k=1)
                _check_candidate_limit(emitted, len(local_left), maximum_pairs)
                left_parts.append(source[local_left])
                right_parts.append(source[local_right])
                hamming_parts.append(np.zeros(len(local_left), dtype=np.uint8))
                emitted += len(local_left)
            for mask in masks[1:]:
                other_hash = hash_value ^ mask
                if other_hash <= hash_value or other_hash not in buckets:
                    continue
                target = buckets[other_hash]
                added = len(source) * len(target)
                _check_candidate_limit(emitted, added, maximum_pairs)
                left_parts.append(np.repeat(source, len(target)))
                right_parts.append(np.tile(target, len(source)))
                hamming_parts.append(
                    np.full(added, int(mask).bit_count(), dtype=np.uint8)
                )
                emitted += added
    return _finalize_pairs(left_parts, right_parts, hamming_parts, "xor_masks")


_BYTE_POPCOUNT = np.asarray([value.bit_count() for value in range(256)], dtype=np.uint8)


def _popcount_uint64(values: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(values, dtype=np.uint64)
    byte_view = contiguous.view(np.uint8).reshape(contiguous.shape + (8,))
    return _BYTE_POPCOUNT[byte_view].sum(axis=-1, dtype=np.uint8)


def _enumerate_blockwise_candidates(
    rows: PreparedRows,
    radius: int,
    block_size: int,
    maximum_pairs: int | None,
) -> CandidatePairs:
    if block_size < 1:
        raise ValueError("block_size must be positive")
    left_parts: list[np.ndarray] = []
    right_parts: list[np.ndarray] = []
    hamming_parts: list[np.ndarray] = []
    emitted = 0
    for label in np.unique(rows.labels):
        positions = np.flatnonzero(rows.labels == label).astype(np.int64)
        hashes = rows.dhashes[positions]
        for left_start in range(0, len(positions), block_size):
            left_stop = min(left_start + block_size, len(positions))
            left_hashes = hashes[left_start:left_stop]
            for right_start in range(left_start, len(positions), block_size):
                right_stop = min(right_start + block_size, len(positions))
                xor = left_hashes[:, None] ^ hashes[None, right_start:right_stop]
                distance = _popcount_uint64(xor)
                mask = distance <= radius
                if left_start == right_start:
                    mask &= np.triu(np.ones(mask.shape, dtype=bool), k=1)
                local_left, local_right = np.nonzero(mask)
                if not len(local_left):
                    continue
                added = len(local_left)
                _check_candidate_limit(emitted, added, maximum_pairs)
                left_parts.append(positions[left_start + local_left])
                right_parts.append(positions[right_start + local_right])
                hamming_parts.append(distance[local_left, local_right])
                emitted += added
    return _finalize_pairs(left_parts, right_parts, hamming_parts, "blockwise_hamming")


def enumerate_dhash_candidates(
    rows: PreparedRows,
    radius: int,
    *,
    backend: str = "auto",
    block_size: int = 512,
    maximum_pairs: int | None = None,
    maximum_mask_probes: int = 50_000_000,
) -> CandidatePairs:
    """Enumerate every same-label pair within the configured Hamming radius.

    ``auto`` uses XOR-mask lookup when the radius is at most two and the deterministic
    probe estimate is bounded.  It otherwise uses exact blockwise XOR/popcount.  Radius
    four is deliberately blockwise by default because it has 679,121 radius masks per
    observed hash.
    """

    if not 0 <= int(radius) <= 64:
        raise ValueError("Hamming radius must be between 0 and 64")
    radius = int(radius)
    selected = backend
    if backend == "auto":
        probes = rows.size * sum(math.comb(64, weight) for weight in range(radius + 1))
        selected = "xor_masks" if radius <= 2 and probes <= maximum_mask_probes else "blockwise"
    if selected == "xor_masks":
        if radius > 4:
            raise ValueError("XOR-mask backend is restricted to radius <= 4")
        return _enumerate_mask_candidates(rows, radius, maximum_pairs)
    if selected == "blockwise":
        return _enumerate_blockwise_candidates(rows, radius, block_size, maximum_pairs)
    raise ValueError(f"Unknown exact candidate backend: {backend!r}")


def normalize_float32_embeddings(
    embeddings: np.ndarray,
    expected_rows: int,
    *,
    require_float32: bool = True,
) -> np.ndarray:
    """Validate and L2-normalize stored decision embeddings.

    Norms are evaluated in float64 and the normalized vectors are persisted in float32.
    Casting legacy float16 input is rejected by default because it cannot restore lost
    information.
    """

    matrix = np.asarray(embeddings)
    if matrix.ndim != 2 or matrix.shape[0] != expected_rows or matrix.shape[1] < 1:
        raise ValueError("Embedding matrix has an invalid shape")
    if require_float32 and matrix.dtype != np.float32:
        raise TypeError(f"Decision embeddings must be stored as float32, got {matrix.dtype}")
    if not np.issubdtype(matrix.dtype, np.floating):
        raise TypeError("Embeddings must have a floating dtype")
    if not np.isfinite(matrix).all():
        raise ValueError("Embedding matrix contains nonfinite values")
    float32_matrix = matrix.astype(np.float32, copy=False)
    norms = np.linalg.norm(float32_matrix.astype(np.float64), axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 0.0):
        raise ValueError("Embedding matrix contains zero-norm or invalid rows")
    normalized = (float32_matrix.astype(np.float64) / norms[:, None]).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("Normalized embedding matrix contains nonfinite values")
    return normalized


def verify_cosine_edges(
    rows: PreparedRows,
    candidates: CandidatePairs,
    embeddings_in_input_order: np.ndarray,
    threshold: float,
    *,
    batch_size: int = 65_536,
    ambiguity_band: float = DEFAULT_AMBIGUITY_BAND,
) -> AcceptedEdges:
    """Apply the non-relaxed cosine threshold to exact dHash candidates.

    Fast decisions use float32 dot products.  Values within ``ambiguity_band`` of the
    threshold are recomputed as float64 dot products over the stored normalized float32
    vectors.  Acceptance is always ``similarity >= threshold``; the band never relaxes
    the scientific threshold.
    """

    if not -1.0 <= float(threshold) <= 1.0:
        raise ValueError("Cosine threshold must be between -1 and 1")
    if batch_size < 1 or ambiguity_band < 0:
        raise ValueError("Invalid cosine verification settings")
    matrix = normalize_float32_embeddings(embeddings_in_input_order, rows.size)
    matrix = matrix[rows.original_positions]
    accepted_parts: list[np.ndarray] = []
    cosine = np.empty(len(candidates), dtype=np.float64)
    references = np.zeros(len(candidates), dtype=bool)
    for start in range(0, len(candidates), batch_size):
        stop = min(start + batch_size, len(candidates))
        left = candidates.left[start:stop]
        right = candidates.right[start:stop]
        fast = np.einsum("ij,ij->i", matrix[left], matrix[right], dtype=np.float32)
        values = fast.astype(np.float64)
        ambiguous = np.abs(values - float(threshold)) <= ambiguity_band
        if ambiguous.any():
            values[ambiguous] = np.einsum(
                "ij,ij->i",
                matrix[left[ambiguous]].astype(np.float64),
                matrix[right[ambiguous]].astype(np.float64),
            )
            references[start:stop][ambiguous] = True
        cosine[start:stop] = values
        accepted_parts.append(np.flatnonzero(values >= float(threshold)) + start)
    accepted = (
        np.concatenate(accepted_parts).astype(np.int64, copy=False)
        if accepted_parts
        else np.empty(0, dtype=np.int64)
    )
    return AcceptedEdges(
        left=candidates.left[accepted],
        right=candidates.right[accepted],
        hamming=candidates.hamming[accepted],
        cosine=cosine[accepted],
        used_float64_reference=references[accepted],
    )


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.uint8)

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = int(self.parent[item])
        return item

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def component_assignments(rows: PreparedRows, edges: AcceptedEdges) -> tuple[str, ...]:
    """Return stable proxy-dependency group IDs in canonical row order."""

    if len(edges) and (
        int(edges.left.min()) < 0
        or int(edges.right.max()) >= rows.size
        or np.any(rows.labels[edges.left] != rows.labels[edges.right])
    ):
        raise ValueError("Accepted edge endpoints are invalid or cross labels")
    union = _UnionFind(rows.size)
    for left, right in zip(edges.left, edges.right):
        union.union(int(left), int(right))
    members: dict[int, list[int]] = {}
    for index in range(rows.size):
        members.setdefault(union.find(index), []).append(index)
    identifiers: dict[int, str] = {}
    for root, indices in members.items():
        labels = {int(rows.labels[index]) for index in indices}
        if len(labels) != 1:
            raise AssertionError("Connected component crosses encoded labels")
        payload = "\x1f".join(sorted(rows.row_ids[index] for index in indices)).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()[:16]
        label = labels.pop()
        identifiers[root] = f"class-{label:03d}-proxy-dependency-{digest}"
    return tuple(identifiers[union.find(index)] for index in range(rows.size))


def bridge_edge_indices(
    vertex_count: int, left: np.ndarray, right: np.ndarray
) -> np.ndarray:
    """Return accepted-edge indices that are undirected graph bridges."""

    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(vertex_count)]
    for edge_id, (source, target) in enumerate(zip(left, right)):
        a, b = int(source), int(target)
        adjacency[a].append((b, edge_id))
        adjacency[b].append((a, edge_id))
    discovery = np.full(vertex_count, -1, dtype=np.int64)
    low = np.full(vertex_count, -1, dtype=np.int64)
    parent = np.full(vertex_count, -1, dtype=np.int64)
    parent_edge = np.full(vertex_count, -1, dtype=np.int64)
    timestamp = 0
    bridges: list[int] = []
    for root in range(vertex_count):
        if discovery[root] != -1:
            continue
        discovery[root] = low[root] = timestamp
        timestamp += 1
        stack: list[tuple[int, int]] = [(root, 0)]
        while stack:
            vertex, next_index = stack[-1]
            if next_index < len(adjacency[vertex]):
                neighbor, edge_id = adjacency[vertex][next_index]
                stack[-1] = (vertex, next_index + 1)
                if edge_id == parent_edge[vertex]:
                    continue
                if discovery[neighbor] == -1:
                    parent[neighbor] = vertex
                    parent_edge[neighbor] = edge_id
                    discovery[neighbor] = low[neighbor] = timestamp
                    timestamp += 1
                    stack.append((neighbor, 0))
                else:
                    low[vertex] = min(low[vertex], discovery[neighbor])
            else:
                stack.pop()
                ancestor = int(parent[vertex])
                if ancestor != -1:
                    low[ancestor] = min(low[ancestor], low[vertex])
                    if low[vertex] > discovery[ancestor]:
                        bridges.append(int(parent_edge[vertex]))
    return np.asarray(sorted(bridges), dtype=np.int64)


def graph_diagnostics(
    rows: PreparedRows,
    candidates: CandidatePairs,
    edges: AcceptedEdges,
    groups: Sequence[str],
    *,
    large_component_thresholds: Iterable[int] = (10, 50, 100),
) -> dict[str, object]:
    """Create deterministic graph diagnostics without claiming specimen identity."""

    if len(groups) != rows.size:
        raise ValueError("Group assignment length does not match rows")
    counts: dict[str, int] = {}
    group_label: dict[str, int] = {}
    for label, group in zip(rows.labels, groups):
        counts[group] = counts.get(group, 0) + 1
        previous = group_label.setdefault(group, int(label))
        if previous != int(label):
            raise ValueError("A proxy dependency group crosses labels")
    sizes = np.asarray(sorted(counts.values()), dtype=np.int64)
    groups_per_class: dict[str, int] = {}
    for label in np.unique(rows.labels):
        selected = {group for value, group in zip(rows.labels, groups) if value == label}
        groups_per_class[str(int(label))] = len(selected)
    thresholds = tuple(sorted({int(value) for value in large_component_thresholds}))
    concentration = float(np.square(sizes / max(rows.size, 1)).sum()) if len(sizes) else 0.0
    return {
        "terminology": "similarity-derived proxy dependency groups",
        "vertices": rows.size,
        "candidate_pairs": len(candidates),
        "accepted_edges": len(edges),
        "groups": len(sizes),
        "groups_per_class": groups_per_class,
        "singleton_groups": int((sizes == 1).sum()),
        "singleton_vertex_fraction": float((sizes == 1).sum() / max(rows.size, 1)),
        "component_size_quantiles": {
            str(quantile): float(np.quantile(sizes, quantile))
            for quantile in (0.0, 0.5, 0.9, 0.95, 0.99, 1.0)
        }
        if len(sizes)
        else {},
        "maximum_component_size": int(sizes.max()) if len(sizes) else 0,
        "large_component_counts": {
            str(threshold): int((sizes > threshold).sum()) for threshold in thresholds
        },
        "component_concentration_sum_squared_vertex_shares": concentration,
        "bridge_edges": len(bridge_edge_indices(rows.size, edges.left, edges.right)),
        "ambiguous_edges_recomputed_float64": int(edges.used_float64_reference.sum()),
        "specimen_identity_certified": False,
    }


def edge_identity_set(rows: PreparedRows, edges: AcceptedEdges) -> set[tuple[str, str]]:
    """Return canonical stable edge identities for oracle comparisons."""

    return {
        tuple(sorted((rows.row_ids[int(left)], rows.row_ids[int(right)])))
        for left, right in zip(edges.left, edges.right)
    }
