# V3 Phase 3A  Relationship Evidence and Proxy Grouping Feasibility

## A. Executive summary

The copied metadata bundle is complete, readable, and internally consistent. The
184,838-row manifest, 733,165-row pair table, 95,281-row lineage table, and 524-row
review table agree with the executed notebook.

The bundle does not yet justify final proxy groups. The primary filename retrieval
compares every image within the same class and rotation marker whose frame indices are
within four. It does not distinguish physical objects or capture sessions. Accepting
all candidates collapses the dataset to 617 components, which demonstrates over-merging
risk rather than providing a grouping solution.

The historical 78.1% / 55.1% result is exactly reproducible. Its meaning is now explicit:
36,097 of 46,196 Test images (78.1388%) have a rotation-prefixed filename; 19,890 of
those (55.1015%) have a Validation image with the same class and rotation marker within
four indices. This is frame-neighborhood overlap, not confirmed same-object identity.

The shortest valid next step is to inspect the existing Drive raw archive for exact
upstream documentation, original-size files, and a recoverable object/session mapping.
Final proxy construction is not approved.

## B. Metadata verification

| Artifact | Rows | Key result |
| --- | ---: | --- |
| manifest.parquet | 184,838 | Unique sample IDs and paths |
| pairs.parquet | 733,165 | Unique canonical pairs |
| duplicates.csv | 6 | Three same-label, within-Training groups |
| review.csv | 524 | All unreviewed |
| lineage.parquet | 95,281 | Unique children; all parents found |

The manifest contains 262 classes: Training 110,913, Validation 27,729, and Test 46,196.
All images are valid 224 by 224 JPEGs. The dataset fingerprint is
ae7de682a4d95198c983e341fc3ebadb149b69a1ad9a908df6de79d6c65e9453, and the processed
archive SHA-256 is
17d422ab81d9364d4dbcf16767323ba4ed2ddda187fcc37cc60e7550ae5bc396.

No discrepancies were found in manifest IDs/paths, pair IDs/endpoints, self-pairs,
canonical orientation, endpoint metadata, exact-hash flags, partition/class flags,
frame distances, dHash ranges, review references, or lineage parent IDs. Rotation is
missing for 40,210 rows; this is filename evidence, not a parse failure.

## C. Relationship analysis

| Method | Pairs |
| --- | ---: |
| Filename neighborhood only | 733,162 |
| Exact byte plus filename neighborhood | 2 |
| Exact byte only | 1 |

There are 412,506 within-partition and 320,659 cross-partition candidates. Partition
pairs are TrainingTraining 296,809; TrainingValidation 148,494; TestTraining 137,703;
TestTest 97,200; TestValidation 34,462; and ValidationValidation 18,497.

Every image participates. Degree has minimum 1, median 8, p99 8, and maximum 11.
Frame-distance counts are 6 at zero, 184,212 at one, 183,597 at two, 182,980 at three,
182,369 at four, and one exact duplicate at 93. dHash has min 0, median 2, p75 4, p90 6,
p95 7, p99 11, and max 32. There are 125,691 dHash-zero pairs but only three exact
byte/decoded-pixel matches, so dHash zero is not duplication.

The rows form 613 class/rotation buckets, with 19 gaps larger than one, four larger than
four, a largest gap of 76, and six repeated indices. The primary graph therefore has
617 components rather than 613.

## D. Historical finding verification

The prior figures reproduce when filename series means same class and same non-null
rotation marker:

- Denominator: all 46,196 Test images.
- Rotation-prefixed Test images: 36,097 / 46,196 = 78.1388%.
- All 36,097 have a Validation image in the same class/rotation bucket.
- 19,890 / 36,097 = 55.1015% have minimum Validation distance at most four.
- Multiple Validation matches are reduced to one Boolean result per Test image.

The 78.1% figure is numerically the fraction with a rotation marker. The 55.1% figure is
valid candidate-overlap evidence, not a confirmed contamination rate.

## E. Research and methodology

Official Fruits-360 documentation says produce was filmed while rotating on a low-speed
motor, r denotes rotation, and r2 denotes another axis. Current original-size
documentation describes object-index-based partitioning. These facts establish frame
dependence, but the current upstream release cannot be projected onto this older
262-class snapshot until the raw archive mapping is verified.

Evidence priority is: exact snapshot object/session metadata; verified acquisition
sequences; exact bytes/pixels; independently calibrated perceptual or embedding evidence;
then human review of boundaries and failure cases.

Sources: [Fruits-360 paper](https://doi.org/10.2478/ausi-2018-0002),
[official original-size documentation](https://github.com/fruits-360/fruits-360-original-size/blob/main/README.md),
[Roberts et al.](https://doi.org/10.1111/ecog.02881),
[Barz and Denzler](https://doi.org/10.3390/jimaging6060041), and
[scikit-learn grouped CV](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data).

## F. Retrieval coverage assessment

The current retriever captures global exact-byte duplicates and same-class,
same-rotation distances zero to four. It misses wider same-rotation relationships,
cross-rotation relationships, separately named sessions, unrelated-filename near
duplicates, and visually related cross-class errors.

| Unscored filename probe | Pairs | Cross-partition | Images |
| --- | ---: | ---: | ---: |
| Same rotation, distance 516 | 2,140,408 | 1,011,315 | 184,838 |
| Cross rotation, distance 04 | 1,258,785 | 653,732 | 176,417 |
| Cross rotation, distance 516 | 3,267,905 | 1,775,776 | 176,674 |

These are retrieval pools, not relationship counts. After source mapping, only a small
stratified sample plus an independent embedding sample is needed.

## G. Calibration status

The saved review has zero labels, covers only 64 classes, has no cross-rotation cases,
and has no independently retrieved filename-unrelated neighbors. It is insufficient.

Sampling was corrected so a 524-row primary sample round-robins across all 262 classes
instead of exhausting its budget lexicographically. The saved unreviewed file was not
overwritten. No dHash or cosine threshold is approved. Any later threshold work must use
disjoint sequence/component-level calibration and validation subsets.

## H. Proxy grouping strategy comparison

| Strategy | Evidence needed | Main risk | Verdict |
| --- | --- | --- | --- |
| Authoritative object/session | Exact raw snapshot mapping | Mapping absent/partial | Preferred |
| Validated sequence | Proven boundaries and review | Sequence is not an object | Fallback |
| Hybrid | Above plus calibrated similarity | Transitive false merges | Only if required |

A physical-object claim is not supportable from current filenames. A class/rotation
component may be called a sequence proxy only after source evidence and boundary review.

## I. Grouping feasibility

| Provisional edge rule | Components | Largest | Class support warning |
| --- | ---: | ---: | --- |
| Exact only | 184,835 | 2 | Almost all singletons |
| dHash = 0 or exact | 116,898 | 64 | Unvalidated |
| dHash at most 1 or exact | 55,470 | 193 | Unvalidated |
| dHash at most 2 or exact | 24,343 | 326 | 1 class has one group |
| dHash at most 4 or exact | 4,614 | 655 | 9 classes have one group |
| All primary candidates | 617 | 656 | 24 have one; 155 have fewer than 3 |

The dHash cutoffs are sensitivity probes, not rules. Under the fully specified primary
graph, 261 of 262 classes have fewer than five groups. It cannot support five-fold
group-aware evaluation across all classes, and 24 classes cannot support any within-class
grouped holdout. Actual feasibility remains unknown until boundaries are validated.

## J. Environment assessment

The saved Colab runtime was 2026.10: Python 3.13.18 and TensorFlow 2.21. The project
declares Python below 3.13 and TensorFlow below 2.20, so editable installation failed.
For metadata/source work, do not install: add src to sys.path and fail only on an actual
missing import. No Python-version assertion is needed.

For later six-model work, select Colab runtime 2026.04 (Python 3.12.13, TensorFlow
2.19.0), which matches the current dependency contract. Do not relax pyproject.toml
without an approved migration. Sources:
[Colab runtimes](https://research.google.com/colaboratory/runtime-version-faq.html) and
[TensorFlow compatibility](https://www.tensorflow.org/install/source#tested_build_configurations).

## K. Modified files and validation

- src/producevision360/relations.py: class-balanced sampling, bundle audit, explicitly
  provisional components, and class support.
- tests/test_relations.py: sampling, integrity, deterministic grouping, transitive-chain,
  and validation tests.
- data/metadata/final_evaluation/relations.json: real-data evidence summary.
- This report.

Commands run locally:

    $env:PYTHONPATH='src'; pytest -q tests/test_relations.py --basetemp=.pytest_tmp_phase3a_2
    $env:PYTHONPATH='src'; pytest -q --basetemp=.pytest_tmp_phase3a_all
    ruff check src/producevision360/relations.py tests/test_relations.py

Result: 11 focused relationship tests passed; all 25 repository tests passed; Ruff
passed. Image decoding beyond saved scores, raw mapping, HOG alignment, and embeddings
were not claimed as run.

## L. Remaining Google Colab tasks

Run only these automatic, non-overwriting cells first.

### Cell 1  setup without installation

    from google.colab import drive
    drive.mount("/content/drive")

    from pathlib import Path
    import hashlib, json, sys, zipfile
    import pandas as pd

    PROJECT = Path("/content/drive/MyDrive/ProduceVision360")
    SOURCE_DIR = PROJECT / "src"
    if str(SOURCE_DIR) not in sys.path:
        sys.path.insert(0, str(SOURCE_DIR))

    from producevision360 import data

    OUTPUT = PROJECT / "data/metadata/final_evaluation"
    PROCESSED = PROJECT / "data/processed/ProduceVision360_group_pipeline_images.zip"
    RAW = PROJECT / "data/raw/fruits.zip"
    required = [
        OUTPUT / "manifest.parquet", OUTPUT / "pairs.parquet",
        OUTPUT / "lineage.parquet", PROCESSED, RAW,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError({"missing": missing})
    manifest = pd.read_parquet(OUTPUT / "manifest.parquet")
    print(sys.version)
    print({"manifest_rows": len(manifest), "raw_archive": str(RAW)})

### Cell 2  raw archive inventory

    def sha256_file(path, chunk_size=8 * 1024 * 1024):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(chunk_size), b""):
                digest.update(chunk)
        return digest.hexdigest()

    with zipfile.ZipFile(RAW) as archive:
        names = [info.filename.replace("\\", "/") for info in archive.infolist()]
        files = [name for name in names if not name.endswith("/")]
        images = [
            name for name in files
            if Path(name).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
        readmes = [
            name for name in files
            if Path(name).name.lower().startswith("readme")
        ]
        roots = pd.Series(
            ["/".join(Path(name).parts[:3]) for name in images]
        ).value_counts()
        readme_previews = {}
        for name in readmes:
            try:
                readme_previews[name] = archive.read(name).decode(
                    "utf-8", errors="replace"
                )[:8000]
            except Exception as error:
                readme_previews[name] = f"<unreadable: {error}>"

    inventory = {
        "schema_version": 1,
        "raw_archive": RAW.name,
        "raw_sha256": sha256_file(RAW),
        "files": len(files),
        "images": len(images),
        "readmes": readmes,
        "image_roots": {str(k): int(v) for k, v in roots.items()},
        "readme_previews": readme_previews,
    }
    target = OUTPUT / "source_inventory.json"
    if target.exists():
        if json.loads(target.read_text(encoding="utf-8")) != inventory:
            raise RuntimeError(f"{target} exists with different content")
    else:
        target.write_text(
            json.dumps(inventory, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    display(roots.head(30))
    print("README files:", readmes)
    print("Saved:", target)

### Cell 3  processed-to-raw mapping probe

    def image_key(value):
        parts = Path(value.replace("\\", "/")).parts
        if len(parts) < 2:
            return None
        class_name = parts[-2].casefold()
        stem = Path(parts[-1]).stem.casefold()
        if stem.endswith("_100"):
            stem = stem[:-4]
        return class_name, stem

    processed_keys = set(
        manifest["source_relative_path"].map(image_key).dropna()
    )
    with zipfile.ZipFile(RAW) as archive:
        raw_images = [
            info.filename.replace("\\", "/")
            for info in archive.infolist()
            if Path(info.filename).suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".bmp"
            }
        ]
    raw_table = pd.DataFrame({"raw_path": raw_images})
    raw_table["key"] = raw_table["raw_path"].map(image_key)
    raw_table["looks_original_size"] = raw_table["raw_path"].str.contains(
        "original", case=False, regex=False
    )
    summary = {
        "processed_keys": len(processed_keys),
        "raw_image_keys": int(raw_table["key"].nunique()),
        "processed_keys_found_anywhere": len(
            processed_keys & set(raw_table["key"])
        ),
        "processed_keys_found_original_size_named_roots": len(
            processed_keys
            & set(raw_table.loc[raw_table["looks_original_size"], "key"])
        ),
        "original_size_named_images": int(
            raw_table["looks_original_size"].sum()
        ),
    }
    target = OUTPUT / "source_mapping_probe.json"
    if target.exists():
        if json.loads(target.read_text(encoding="utf-8")) != summary:
            raise RuntimeError(f"{target} exists with different content")
    else:
        target.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(summary)
    print("Saved:", target)

Return source_inventory.json and source_mapping_probe.json. No manual intervention is
needed. Do not run embeddings or review all 524 pairs yet. If original-size mapping is
present, evaluate its exact rules first. Otherwise, the next approved task is a small
targeted coverage/review pilot. HOG alignment can wait until the group method is approved.

## M. Supervisor requirement compliance

| Requirement | Current status | Completion criterion |
| --- | --- | --- |
| Explain proxy IDs | Provisional helper only | Approved versioned rule |
| Keep related images apart | Overlap shown; no groups | Zero group/duplicate/lineage overlap |
| Preserve balance | Class counts known | Per-fold class/group report |
| Prevent pipeline leakage | Fold-local design retained | Fit learned steps inside grouped folds |
| Compare frame/group results | V2 preserved | Shared grouped V3 comparison |
| Literature support | Official and peer-reviewed sources | Cite exact snapshot and final rule |

## N. Updated roadmap

1. Run the raw inventory/mapping cells.
2. Prefer authoritative mapping; otherwise run a small targeted coverage pilot.
3. Review only boundaries, hard positives/negatives, and ambiguity with disjoint
   calibration and validation sequences.
4. Approve a sequence/hybrid rule and audit transitive components.
5. Measure class-by-group support and select the protocol from actual support.
6. Create one group-disjoint manifest; children inherit parent groups.
7. Map existing HOG/images and recompute only failed mappings.
8. Train all six models under the shared protocol and compare to immutable V2.

## O. Final verdict

1. Existing metadata is internally consistent for its stated evidence.
2. Widespread frame-neighborhood overlap is established; same-object contamination is not.
3. Current retrieval coverage is insufficient.
4. Existing calibration is insufficient.
5. No reliable final grouping rule is established.
6. Physical-object independence is unsupported; sequence independence is a possible fallback.
7. Inspect the exact raw snapshot first; then perform only targeted coverage review.
8. Support for all 262 classes is unknown; the naive graph is infeasible.
9. Prefer authoritative mapping, otherwise validated sequences plus exact duplicates and
   independently calibrated similarity edges.
10. Exact next task: run Cells 13 and return the two JSON outputs.

Ready for final proxy group construction: **no**.
