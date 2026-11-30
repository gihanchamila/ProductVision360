# Phase 1B exact proxy-grouping implementation report

**Status date:** 2026-11-30  
**Technical implementation status:** CONDITIONAL PASS  
**Scientific protocol authorization:** ADDITIONAL EVIDENCE REQUIRED  
**Activation status:** draft only; no canonical protocol or production marker changed

## Executive summary

Phase 1B implements an isolated, exact correction to the proxy-group edge algorithm.
It enumerates every same-label pair inside a configured dHash radius, verifies only
those pairs with normalized stored-float32 MobileNetV2 embeddings, and creates stable
connected components as proxy dependency groups. A separate brute-force oracle provides
independent bounded verification.

Local synthetic tests pass, but the local interpreter has no scikit-learn and the real
development artifacts are not present. The test that calls the actual legacy
`similarity_groups()` implementation and all bounded real-data experiments are therefore
pending Colab execution. The code is not scientifically authorized by synthetic success.

## Confirmed root cause

`grouped_protocol.similarity_groups()` reads the configuration value 5, adds 1, passes
the resulting 6 to `NearestNeighbors`, and calls `kneighbors()` without query data.
Under sklearn's self-exclusion behaviour this returns up to six non-self neighbours.
The earlier “five-neighbour” description is therefore imprecise, but the scientific
defect is unchanged: a fixed six-neighbour subset is not a complete cosine-radius or
dual-threshold edge set. A qualifying pair can be outside both directed lists.

The exact Colab regression test constructs that condition, calls the production
function, and compares its components with the exact algorithm. It was skipped locally
only because scikit-learn is unavailable.

## Implemented algorithm

1. Validate unique stable row identities, integer labels, and unsigned 64-bit dHashes.
2. Canonically sort rows by `(encoded_label, row_id)`.
3. Enumerate all same-label dHash-near pairs:
   - XOR-mask/hash-bucket enumeration for bounded radii where probe count is safe;
   - exact blockwise uint64 XOR/popcount otherwise, including the radius-4 grid.
4. Reject self-pairs and duplicate undirected pairs; sort endpoints deterministically.
5. Validate finite, non-zero, two-dimensional float32 embeddings and row alignment.
6. Normalize with float64 norms and persist decisions over normalized float32 vectors.
7. Evaluate candidate dot products in batches. Values inside a registered ambiguity
   band are recomputed in float64 over stored float32 vectors. Acceptance remains
   `cosine >= threshold`; the band never relaxes the threshold.
8. Create connected components and IDs from the sorted canonical member identities.
9. Publish bounded graph diagnostics, never specimen identifiers.

## Mathematical correctness

For the conjunction `same label AND Hamming <= r AND cosine >= t`, every accepted edge
must satisfy `Hamming <= r`. Exact Hamming-radius enumeration is therefore a lossless
candidate filter. Applying the non-relaxed cosine predicate to every enumerated pair
returns exactly the registered edge relation, subject to the explicitly documented
floating-point decision contract.

The independent oracle loops over every same-label pair and does not call the optimized
enumerator, verifier, or component implementation. Tests compare canonical edge
identities and component memberships, not merely counts.

## Float32 producer identity

The bounded producer records archive and development-manifest digests, ordered row/path/
label identity, MobileNetV2 architecture, a fingerprint over actual loaded weight
arrays, preprocessing, Pillow interpolation, dHash method, package/environment facts,
float32 computation policy, float32 storage, normalization, source digest, configuration
digest, array schema, and final artifact digest.

It sets the TensorFlow policy to float32, calls the frozen backbone with
`training=False`, stores pickle-free Unicode/numeric NPZ arrays, publishes atomically,
and reopens the completed artifact. It rejects expected-row substitution, object arrays,
legacy float16 decision embeddings, stale identities, corrupt digests, and unsafe paths.
The producer opens only exact registered Training/Validation members and never lists the
ZIP directory.

## Connected components and diagnostics

Connected components are retained as conservative dependency blocks. Transitivity
prevents a dependency chain from being divided across partitions but may combine
endpoints that do not directly meet the threshold. The implementation publishes vertex,
candidate, edge, group, per-class group, singleton, component-quantile, maximum-size,
large-component, concentration, bridge-edge, and numerical-boundary diagnostics.

Exact/sampled endpoint cosine evidence and bridge sampling are implemented as Colab-run
tasks. Exact graph diameter remains pending. No component is described as a physical
specimen.

## Modified and added files

- `src/producevision360/exact_grouping.py`
- `src/producevision360/exact_grouping_oracle.py`
- `src/producevision360/grouping_audit_embeddings.py`
- `src/producevision360/phase1b_grouping_audit.py`
- `configs/grouped_evaluation_v3_exact_phase1b_draft.json`
- `decisions/0003-exact-proxy-grouping-draft.md`
- `notebooks/03_evaluation/grouped_v3/01B_exact_proxy_grouping_bounded_validation.ipynb`
- `tests/test_exact_grouping.py`
- `tests/test_grouping_audit_embeddings.py`
- this Phase 1B audit directory

Existing production source, Notebooks 01–15, manifests, protocols, feature stores,
READY markers, and model code were not changed.

## Compatibility and preserved strengths

The existing MobileNetV2 RGB/BILINEAR/preprocess/pooling design and 64-bit dHash are
preserved. Existing group/split code remains intact. The correction is isolated and
uses only existing project dependencies. Deterministic IDs, same-label separation,
pickle-free arrays, explicit Test guards, versioned outputs, immutable run directories,
hash verification, atomic writes, and connected-component semantics are preserved or
strengthened.

## Remaining limitations

- No real-data oracle, precision, threshold, graph, cross-label, or sequence result has
  been executed locally.
- The current configured sample may hit its preregistered resource gate; this must be
  learned in `--prepare` before numerical execution.
- Manual review is PENDING.
- A bounded sample cannot prove full-population partition feasibility.
- Proxy groups cannot certify specimen or session independence.
- Universal bitwise reproducibility across hardware/backends is not claimed.
- The unmodified free Colab runtime is accepted only by the isolated Phase 1B audit
  envelope recorded in the draft configuration. This does not revise the wider
  production/training dependency contract or resolve that audit finding.
- The bounded producer is atomic but not resumable by shard; interruption requires a
  fresh immutable run ID. A resumable per-class/shard design is deferred to any approved
  full-development implementation.

## Verdict

The safe implementation and independent synthetic validation are complete. Technical
status remains **CONDITIONAL PASS** until the production fixed-k regression and bounded
real-data oracle run pass in the supported Colab environment. Scientific protocol
authorization requires all additional evidence and explicit team approval.
