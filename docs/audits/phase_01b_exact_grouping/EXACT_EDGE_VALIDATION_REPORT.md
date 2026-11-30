# Phase 1B exact-edge validation report

**Current evidence:** synthetic/local only  
**Real-development evidence:** BLOCKED locally; pending Colab output  
**Scientific approval:** not granted

## Independent oracle

`exact_grouping_oracle.py` validates metadata independently, normalizes stored float32
vectors independently, loops over every same-label pair, applies Python unsigned XOR/
popcount, evaluates a float64 reference dot product over normalized stored-float32
vectors, and builds its own union-find components. It does not import or call the
optimized candidate enumeration, cosine verification, or component implementation.

Validation compares complete stable edge-identity sets and component member sets. The
acceptance requirement is zero missing edges, zero unexpected edges, and zero component
differences.

## Synthetic evidence

The local suite verified:

- Hamming distances 0, 1, 2, 3, and 64, including uint64 highest-bit values;
- repeated hashes, radius boundaries, no self-pairs, and no duplicate pairs;
- randomized candidate equivalence against brute force for radii 0–4;
- optimized edge/component agreement with the independent oracle;
- inclusive cosine boundary and non-relaxed rejection below it;
- rejection of float16, zero-norm, NaN, and infinity inputs;
- conservative A–B–C chaining where A–C fails the direct threshold;
- singleton, one-row-class, identical-embedding, and cross-label separation cases;
- row-order stability and candidate overflow guards;
- deterministic float16 boundary disagreement;
- artifact identity, stale/corrupt artifact, object-array, and Test-path rejection.

All executed synthetic tests passed.

## Production fixed-k regression

The regression creates 30 dense 1,280-dimensional vectors, determines a pair above
cosine 0.98 that is absent from both directed neighbour lists, assigns only that pair a
dHash match, and then calls the actual legacy `similarity_groups()` function. It also
asserts that configuration value 5 yields six non-self neighbour columns.

**Local result:** SKIPPED because scikit-learn is not installed in the current Python
3.13 interpreter. The test is included and must pass in Colab. No abstract replica is
being reported as production evidence.

## Precision validation

A seeded synthetic search found a float16-round-trip threshold disagreement and the
unit test passes. This demonstrates possibility only. The Colab runner separately
embeds the exact same registered images once in true float32, derives float16 round-trip
vectors from those values, and reports error quantiles, maximum error, threshold flips,
edge differences, and component differences. That real-data result is pending.

## Real-data validation status

| Experiment | Status | Required evidence |
| --- | --- | --- |
| Exact dHash-first versus bounded oracle | PENDING COLAB | Complete edge/component agreement |
| Current fixed-k recall grid | PENDING COLAB | k, actual neighbours, missing edges/components |
| Float32 versus float16 round trip | PENDING COLAB | Error/edge/component differences |
| 3x3 threshold graph grid | PENDING COLAB | Exact candidates and graph diagnostics |
| Cross-label diagnostic | PENDING COLAB | Bounded exact pairwise dataset-quality evidence |
| Sequence buffer grid | PENDING COLAB | Reproduced metadata-only counts if columns exist |
| Manual review | PENDING | Two reviewers and adjudication |

## Verification gaps

The runner deterministically samples direct edges, near-threshold rejects, bridge edges,
large-component minimum-cosine endpoints, cross-label candidates, and adjacent-sequence
cross-partition cases into the manual-review template. Exact graph diameter is not yet
implemented; endpoint evidence is exact only for components at most 500 rows and is a
registered deterministic sample above that size. Reviewer decisions remain pending.
These gaps prevent scientific authorization but do not invalidate the implemented exact
same-label edge algorithm.
