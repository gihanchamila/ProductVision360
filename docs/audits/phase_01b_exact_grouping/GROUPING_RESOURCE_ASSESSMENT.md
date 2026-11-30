# Phase 1B grouping resource assessment

## Measured local synthetic run

One seeded synthetic population used 600 rows, 12 equal classes, 128-dimensional
float32 vectors, repeated 16-bit-range values represented as uint64 dHashes, radius 2,
and cosine threshold 0.0. `tracemalloc` measures Python-tracked allocations, not total
native NumPy RSS.

| Method | Candidates | Accepted | Time (s) | Peak traced bytes |
| --- | ---: | ---: | ---: | ---: |
| XOR-mask buckets | 79 | 34 | 1.275254 | 1,300,868 |
| Blockwise XOR/popcount, block 64 | 79 | 34 | 0.004837 | 1,300,652 |
| Independent pairwise oracle | 79 | 34 | 0.258575 | 1,332,088 |

This input has many unique hashes and small classes, so Python mask probing is slower
than vectorized blockwise XOR. It supports the `auto` policy and the requirement to
measure rather than assume mask enumeration is always preferable. It is not a runtime
estimate for Fruits-360.

## Analytical full-population basis

- 138,642 x 1,280 float32 values: approximately 676.96 MiB raw.
- The balanced-distribution lower bound is 36,613,148 within-class pairs. Actual class
  counts are required for the true total; balanced counts must not be used as an estimate.
- A global all-pairs upper bound is 9,610,732,761 and is deliberately loose.
- Radius 2 has 2,081 XOR masks per unique hash; radius 4 has 679,121, making mask lookup
  inappropriate by default for the radius-4 grid.
- A block of 512x512 uint64 XOR values is 2 MiB before boolean/distance temporaries.
  Processing classwise prevents a dense global matrix.
- Edge payload lower bound is about 13 bytes per pair for two int32 endpoints, float32
  cosine, and uint8 Hamming before container/Parquet overhead.

## Bounded Colab gates

The draft preregistration caps the sample at 30,000 rows, same-label oracle work at
12,000,000 pairs, and candidate output at 10,000,000 pairs. The `--prepare` stage computes
the actual selected row/class/pair counts before opening images. If a limit is exceeded,
the run is BLOCKED and the specification must be revised under a new run/config identity
before results are viewed.

## Expected bottlenecks

1. Whole-archive SHA-256 I/O.
2. True float32 MobileNetV2 embedding generation.
3. Python brute-force oracle at the registered pair limit.
4. Radius-4 blockwise Hamming matrices and potentially large repeated-hash buckets.
5. Edge-table and component diagnostics when accepted edges are dense.

## Proposed future full execution

- Restore and verify actual per-class counts first.
- Run per class with 512-row Hamming blocks, reducing if measured RSS requires it.
- Stream canonical candidates/edges to chunked Parquet rather than retaining Python
  tuple sets.
- Checkpoint only after class-level hashes and row counts verify.
- Record input identity in every checkpoint and reject partial/mismatched resumes.
- Preflight RAM, scratch disk, archive digest, environment, and expected pair counts.
- Publish final indexes/markers atomically after an independent replay validation.
- Never reuse bounded-audit completion as production readiness.

Full graph runtime and output size remain unknown until bounded Colab measurements and
actual class/hash distributions are returned.

