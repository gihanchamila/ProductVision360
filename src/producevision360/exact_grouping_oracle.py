"""Independent bounded brute-force oracle for Phase 1B exact grouping.

This module deliberately does not call the optimized dHash enumerator, cosine verifier,
or connected-component implementation in :mod:`producevision360.exact_grouping`.
It is intentionally simple and suitable only for preregistered bounded samples.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np


UINT64_LIMIT = 1 << 64


def _parse_hash(value: object) -> int:
    if isinstance(value, (str, np.str_)):
        text = str(value).strip().lower()
        if text.startswith("0x"):
            text = text[2:]
        if not text or len(text) > 16 or any(char not in "0123456789abcdef" for char in text):
            raise ValueError(f"Invalid dHash: {value!r}")
        parsed = int(text, 16)
    elif isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        parsed = int(value)
    else:
        raise TypeError(f"Unsupported dHash type: {type(value).__name__}")
    if not 0 <= parsed < UINT64_LIMIT:
        raise ValueError(f"dHash is outside uint64: {value!r}")
    return parsed


@dataclass(frozen=True)
class OracleResult:
    edge_identities: frozenset[tuple[str, str]]
    components: tuple[tuple[str, ...], ...]
    evaluated_pairs: int
    dhash_candidates: int


def brute_force_oracle(
    row_ids: Sequence[object],
    labels: Sequence[object],
    dhashes: Sequence[object],
    embeddings: np.ndarray,
    *,
    hamming_radius: int,
    cosine_threshold: float,
) -> OracleResult:
    """Evaluate every same-label pair with a float64 reference dot product.

    Input embeddings must be stored as float32.  They are normalized from their stored
    values using float64 norms, then cast back to float32 before the float64 dot product.
    This matches the Phase 1B numerical contract without sharing optimized code.
    """

    count = len(row_ids)
    if len(labels) != count or len(dhashes) != count:
        raise ValueError("Oracle metadata lengths differ")
    identities = tuple(str(value) for value in row_ids)
    if any(not value for value in identities) or len(set(identities)) != count:
        raise ValueError("Oracle row identities must be unique and non-empty")
    numeric_labels = tuple(int(value) for value in labels)
    hashes = tuple(_parse_hash(value) for value in dhashes)
    matrix = np.asarray(embeddings)
    if matrix.dtype != np.float32:
        raise TypeError("Oracle requires stored float32 embeddings")
    if matrix.ndim != 2 or matrix.shape[0] != count or matrix.shape[1] < 1:
        raise ValueError("Oracle embedding shape is invalid")
    if not np.isfinite(matrix).all():
        raise ValueError("Oracle embeddings contain nonfinite values")
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    if np.any(norms <= 0.0) or not np.isfinite(norms).all():
        raise ValueError("Oracle embeddings contain zero-norm rows")
    normalized = (matrix.astype(np.float64) / norms[:, None]).astype(np.float32)

    parent = list(range(count))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            if identities[left_root] > identities[right_root]:
                left_root, right_root = right_root, left_root
            parent[right_root] = left_root

    edges: set[tuple[str, str]] = set()
    evaluated = 0
    candidates = 0
    for left in range(count):
        for right in range(left + 1, count):
            if numeric_labels[left] != numeric_labels[right]:
                continue
            evaluated += 1
            distance = (hashes[left] ^ hashes[right]).bit_count()
            if distance > int(hamming_radius):
                continue
            candidates += 1
            similarity = float(
                np.dot(
                    normalized[left].astype(np.float64),
                    normalized[right].astype(np.float64),
                )
            )
            if similarity >= float(cosine_threshold):
                edge = tuple(sorted((identities[left], identities[right])))
                edges.add(edge)
                union(left, right)

    members: dict[int, list[str]] = {}
    for index, identity in enumerate(identities):
        members.setdefault(find(index), []).append(identity)
    components = tuple(sorted(tuple(sorted(values)) for values in members.values()))
    return OracleResult(frozenset(edges), components, evaluated, candidates)


def stable_oracle_component_ids(result: OracleResult) -> dict[str, str]:
    """Map identities to order-independent oracle component digests."""

    output: dict[str, str] = {}
    for component in result.components:
        payload = "\x1f".join(component).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()[:16]
        for row_id in component:
            output[row_id] = digest
    return output
