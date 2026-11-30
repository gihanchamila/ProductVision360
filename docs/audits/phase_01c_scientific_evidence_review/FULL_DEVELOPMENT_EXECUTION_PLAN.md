# Proposed full-development exact-group execution plan

## Status

This is a plan only. Full-development graph construction, manifest publication,
protocol activation, feature regeneration, and model training were not executed.
Execution remains blocked pending manual review, integrity fixes, and explicit team
approval.

## 1. Approval and immutable identity

Before scheduling compute:

1. Resolve the Phase 1B finalization-order defect so the completion marker hashes the
   final `EXECUTED` preregistration bytes.
2. Bind the embedding producer, exact enumerator, oracle, runner, configuration, model
   weights, development manifest, archive, and environment-lock digests into one run
   identity.
3. Complete the corrected two-reviewer blinded package and threshold decision.
4. Approve a new workflow ID and explicit `supersedes` chain. Do not overwrite Decision
   0002, the existing grouped manifest, or Phase 1B.
5. Keep official Test images locked. Full-development means the 138,642 SourceTraining
   rows only.

## 2. Environment

Use one pinned, clean environment inside the production project's declared ranges,
currently Python `>=3.10,<3.13`, TensorFlow `>=2.17,<2.20`, and OpenCV `<5`. Choose exact
versions only after the existing tests and a bounded numerical parity replay pass. The
Phase 1B Python 3.13/TensorFlow 2.21/OpenCV 5 envelope is audit-only and must not silently
widen production requirements.

Record OS, CPU/GPU, TensorFlow/Keras/NumPy/Pillow/OpenCV/sklearn versions, deterministic
settings, mixed-precision policy, device list, and whether TensorFloat-32 is enabled.
Use float32 policy and inference mode. Cross-device bitwise identity is not assumed;
the edge-decision contract and ambiguity handling must be tested on the chosen device.

## 3. Preflight

- Verify the 138,642-row, 262-class development-only manifest and archive hashes.
- Reject any path outside `Training/` or `Validation/` and any official Test marker.
- Compute the exact class-size vector, same-label pair count, dHash bucket sizes,
  repeated-bucket maxima, estimated radius candidate counts, and worst class.
- Check RAM, free disk, temporary-space budget, checkpoint root, and expected raw
  embedding size. The float32 matrix alone is about 676.96 MiB.
- Freeze row order, configuration, thresholds, backend policy, block sizes, and
  resource ceilings before opening numerical results.

## 4. Float32 embedding production

Process deterministic, class-aligned shards rather than one monolithic artifact.
Each shard must contain pickle-free row IDs, paths, labels, dHashes, and normalized
float32 embeddings. Bind archive and manifest identities, exact ordered rows, MobileNetV2
weight-array fingerprint, preprocessing, RGB conversion, resize interpolation, producer
source, environment, dtype, and batch size.

Write to a temporary path, fsync, validate, then atomically publish the shard and marker.
Resume only from independently hash-verified complete shards whose full identity equals
the active run. Never substitute expected identities for stored identities.

## 5. Exact graph construction

Process one class at a time in stable label order:

1. Load and validate that class's float32 shard.
2. Enumerate exact same-label dHash-radius candidates. Use XOR-mask buckets only when
   registered probe and pair limits are safe; otherwise use bounded blockwise uint64
   XOR/popcount.
3. Stream canonical undirected candidates through batched cosine verification.
4. Recompute ambiguity-band values in float64 over stored normalized float32 vectors;
   accept only `cosine >= threshold` without tolerance relaxation.
5. Stream edges to chunked Parquet/Arrow or an equivalent typed, non-pickle format.
6. Record candidate, edge, boundary, runtime, peak RSS, and hash-bucket diagnostics per
   class.
7. Create a class completion marker only after edge chunks and aggregate counts verify.

Avoid retaining global Python tuple sets. Reuse the same exact candidate table across
registered cosine thresholds and reuse radius-subset relationships only through verified
typed data, not assumptions. Do not recompute embeddings for each grid point.

## 6. Checkpointing and failure recovery

Checkpoints are class-level and immutable. A resume controller verifies every input and
output digest, schema, row count, class label, configuration, producer source, and prior
checkpoint chain. Corrupt, partial, mismatched, or unmarked shards are quarantined and
recomputed; they are never silently repaired in place.

Maintain a run ledger with `PENDING`, `RUNNING`, `VERIFIED`, and `FAILED` states. Publish
the final marker only after all 262 class markers verify. Test interruption before and
after temporary writes, marker creation, and ledger updates.

## 7. Independent validation

- Run the independent brute-force oracle on the registered bounded sample and on all
  full classes whose pair count is below a preregistered ceiling.
- For larger classes, use deterministic complete blockwise oracle replays or separately
  implemented partitioned checks; compare full edge identities, not counts.
- Require zero missing, unexpected, and duplicate edges and zero component membership
  differences.
- Recheck unsigned 64-bit handling, row-order determinism, batch/block invariance, and
  threshold-boundary decisions.
- Save final test and lint transcripts. Bind their hashes to the run.

## 8. Full-population graph diagnostics

For every class and globally publish group counts, singleton counts/rates, component
quantiles, largest components, bridge counts, exact diameter where tractable, bounded
diameter otherwise, endpoint similarities, component concentration, and boundary-case
counts. Manually review the approved census/sample of large and bridge-heavy components.
Name outputs `proxy_dependency_group`, never specimen IDs.

Repeat the bounded cross-label dataset-quality diagnostic at an approved scale without
merging labels. Run the filename/frame buffer grid as a secondary sensitivity analysis
and report augmentation descendants that would be removed.

## 9. Partition feasibility and allocation

Before constructing a replacement manifest, verify all 262 classes have at least six
pre-partition groups. After any proposed allocation require at least five Training
groups, one Validation group, one group in every held-out fold, zero group/path overlap,
and full class coverage. Report the preferred targets of ten Training groups and two
held-out groups per class-fold separately.

If justified grouping makes five folds infeasible, reduce folds or report sparse-class
uncertainty. Do not weaken thresholds to make allocation convenient. Allocation is a
separate approved stage after graph review.

## 10. Publication gates

Gate A approves algorithm and numerical identity. Gate B approves threshold and manual
review. Gate C approves the full graph and diagnostics. Gate D approves partition
feasibility and a proposed immutable manifest. Gate E separately approves downstream
indexes/features and model training.

No gate may infer physical-specimen independence. No production READY marker, canonical
manifest, protocol activation, or model run is permitted before its explicit approval.

