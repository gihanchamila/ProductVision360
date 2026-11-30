"""Deterministic, blinded manual-review package preparation for Phase 1D.

This module reuses the verified bounded float32 artifact.  It does not generate
embeddings, construct a full-development graph, choose a threshold, or create ratings.
Only exact registered Training/Validation archive members are opened for rendering.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import os
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from PIL import Image

from .exact_grouping import (
    bridge_edge_indices,
    component_assignments,
    enumerate_dhash_candidates,
    hamming64_exact,
    normalize_float32_embeddings,
    prepare_rows,
    verify_cosine_edges,
)
from .grouping_audit_embeddings import canonical_json_sha256, sha256_file
from .phase1b_integrity import atomic_write_json


REVIEW_SCHEMA_VERSION = 1
REVIEW_SEED = 20261201
DEFAULT_REVIEW_PLAN = {
    "schema_version": REVIEW_SCHEMA_VERSION,
    "seed": REVIEW_SEED,
    "primary_cosine": 0.980,
    "primary_dhash_radius": 2,
    "targets": {
        "bridge_edge": 24,
        "direct_accepted_edge": 18,
        "cosine_0975_vs_0980": 12,
        "cosine_0980_vs_0985": 12,
        "dhash_radius_0_vs_2": 12,
        "dhash_radius_2_vs_4": 12,
        "adjacent_sequence": 18,
        "cross_label_candidate": 18,
    },
    "large_component_endpoint_census_threshold": 50,
    "cross_label_eligibility": "different label AND dHash <=2 AND cosine >=0.980",
}
ALLOWED_PREFIXES = ("Training/", "Validation/")
PUBLIC_RESPONSE_FIELDS = (
    "package_id",
    "reviewer_id",
    "pair_id",
    "rating",
    "label_quality_concern",
    "notes",
)


def _stable_rank(seed: int, namespace: str, value: object) -> str:
    return hashlib.sha256(
        f"{seed}\x1f{namespace}\x1f{value}".encode("utf-8")
    ).hexdigest()


def _pair_key(left: object, right: object) -> tuple[str, str]:
    first, second = str(left), str(right)
    if first == second:
        raise ValueError("A review pair cannot contain the same row twice")
    return tuple(sorted((first, second)))


def _safe_development_path(value: object) -> str:
    path = str(value).replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    if path.startswith("/") or ".." in Path(path).parts:
        raise ValueError(f"Unsafe review image path: {value!r}")
    if not path.startswith(ALLOWED_PREFIXES):
        raise ValueError(f"Official Test or non-development path is forbidden: {value!r}")
    return path


def _component_band(size: int) -> str:
    if size <= 10:
        return "01-10"
    if size <= 50:
        return "11-50"
    if size <= 100:
        return "51-100"
    return "101-plus"


def _cosine_band(value: float) -> str:
    if value < 0.975:
        return "below-0975"
    if value < 0.980:
        return "0975-0980"
    if value < 0.985:
        return "0980-0985"
    return "0985-plus"


def _stratified_take(
    records: Iterable[dict[str, Any]],
    target: int,
    *,
    seed: int,
    namespace: str,
    strata: Callable[[dict[str, Any]], tuple[object, ...]],
    excluded_pairs: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        pair = _pair_key(record["left_row_id"], record["right_row_id"])
        if pair not in excluded_pairs:
            unique.setdefault(pair, record)
    buckets: dict[tuple[object, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in unique.values():
        buckets[strata(record)].append(record)
    for key, values in buckets.items():
        values.sort(
            key=lambda record: _stable_rank(
                seed, namespace, _pair_key(record["left_row_id"], record["right_row_id"])
            )
        )
    bucket_order = sorted(
        buckets,
        key=lambda key: _stable_rank(seed, f"{namespace}:bucket", repr(key)),
    )
    selected: list[dict[str, Any]] = []
    while len(selected) < target:
        advanced = False
        for key in bucket_order:
            if buckets[key] and len(selected) < target:
                selected.append(buckets[key].pop(0))
                advanced = True
        if not advanced:
            break
    return selected


def _sequence_records(
    metadata: pd.DataFrame,
    normalized_embeddings: np.ndarray,
) -> list[dict[str, Any]]:
    required = {
        "row_id",
        "sequence_id",
        "frame_number",
        "final_split",
        "encoded_label",
        "dhash",
    }
    if not required.issubset(metadata.columns):
        return []
    usable = metadata.dropna(subset=["frame_number"]).copy()
    usable["frame_number"] = pd.to_numeric(usable["frame_number"], errors="raise").astype(int)
    validation = usable.loc[usable["final_split"].eq("Validation")]
    lookup = {
        key: rows.sort_values("frame_number")
        for key, rows in validation.groupby(["encoded_label", "sequence_id"])
    }
    index_by_id = {
        str(row_id): index for index, row_id in enumerate(metadata["row_id"].astype(str))
    }
    records = []
    for row in usable.loc[usable["final_split"].eq("Training")].itertuples():
        candidates = lookup.get((int(row.encoded_label), row.sequence_id))
        if candidates is None or candidates.empty:
            continue
        distances = (candidates["frame_number"] - int(row.frame_number)).abs()
        nearest = candidates.loc[distances.idxmin()]
        left_id, right_id = str(row.row_id), str(nearest["row_id"])
        left_index, right_index = index_by_id[left_id], index_by_id[right_id]
        records.append(
            {
                "left_row_id": left_id,
                "right_row_id": right_id,
                "label": int(row.encoded_label),
                "cosine_similarity": float(
                    normalized_embeddings[left_index].astype(np.float64)
                    @ normalized_embeddings[right_index].astype(np.float64)
                ),
                "dhash_hamming": hamming64_exact(row.dhash, nearest["dhash"]),
                "frame_distance": int(abs(int(row.frame_number) - int(nearest["frame_number"]))),
                "component_id": "sequence-diagnostic",
                "component_size": 0,
            }
        )
    return records


def select_review_cases(
    metadata: pd.DataFrame,
    embeddings: np.ndarray,
    endpoint_diagnostics: Sequence[Mapping[str, Any]],
    cross_label_cases: Sequence[Mapping[str, Any]],
    *,
    plan: Mapping[str, Any] = DEFAULT_REVIEW_PLAN,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select deterministic, deduplicated, hidden review strata."""

    seed = int(plan["seed"])
    targets = dict(plan["targets"])
    metadata = metadata.reset_index(drop=True).copy()
    required = {"row_id", "image_relative_path", "encoded_label", "dhash"}
    if not required.issubset(metadata.columns):
        raise ValueError(f"Review metadata is missing columns: {sorted(required-set(metadata))}")
    if metadata["row_id"].astype(str).duplicated().any():
        raise ValueError("Review metadata contains duplicate row IDs")
    for path in metadata["image_relative_path"]:
        _safe_development_path(path)
    matrix = np.asarray(embeddings)
    if matrix.dtype != np.float32 or matrix.shape != (len(metadata), 1280):
        raise ValueError("Review selection requires aligned float32 1280-D embeddings")
    normalized = normalize_float32_embeddings(matrix, len(metadata))
    rows = prepare_rows(metadata.row_id, metadata.encoded_label, metadata.dhash)
    canonical = normalized[rows.original_positions]
    candidates_two = enumerate_dhash_candidates(rows, 2, backend="auto")
    candidates_four = enumerate_dhash_candidates(rows, 4, backend="blockwise")
    edges = verify_cosine_edges(rows, candidates_two, matrix, 0.980)
    groups = component_assignments(rows, edges)
    group_sizes = pd.Series(groups).value_counts().to_dict()
    row_group = dict(zip(rows.row_ids, groups))
    metadata_by_id = metadata.set_index(metadata["row_id"].astype(str), drop=False)

    def candidate_records(candidates: Any) -> list[dict[str, Any]]:
        cosines = np.einsum(
            "ij,ij->i",
            canonical[candidates.left].astype(np.float64),
            canonical[candidates.right].astype(np.float64),
        )
        output = []
        for index, (left, right) in enumerate(zip(candidates.left, candidates.right)):
            left_id, right_id = rows.row_ids[int(left)], rows.row_ids[int(right)]
            group = row_group[left_id] if row_group[left_id] == row_group[right_id] else ""
            output.append(
                {
                    "left_row_id": left_id,
                    "right_row_id": right_id,
                    "label": int(rows.labels[int(left)]),
                    "cosine_similarity": float(cosines[index]),
                    "dhash_hamming": int(candidates.hamming[index]),
                    "component_id": group,
                    "component_size": int(group_sizes.get(group, 0)),
                }
            )
        return output

    radius_two = candidate_records(candidates_two)
    radius_four = candidate_records(candidates_four)
    accepted_records = []
    for index, (left, right) in enumerate(zip(edges.left, edges.right)):
        left_id, right_id = rows.row_ids[int(left)], rows.row_ids[int(right)]
        group = row_group[left_id]
        accepted_records.append(
            {
                "left_row_id": left_id,
                "right_row_id": right_id,
                "label": int(rows.labels[int(left)]),
                "cosine_similarity": float(edges.cosine[index]),
                "dhash_hamming": int(edges.hamming[index]),
                "component_id": group,
                "component_size": int(group_sizes[group]),
                "edge_index": index,
            }
        )
    accepted_by_index = {record["edge_index"]: record for record in accepted_records}
    bridge_records = [
        accepted_by_index[index]
        for index in bridge_edge_indices(rows.size, edges.left, edges.right)
    ]

    endpoint_records = []
    census_threshold = int(plan["large_component_endpoint_census_threshold"])
    for value in endpoint_diagnostics:
        if int(value["component_rows"]) <= census_threshold:
            continue
        left_id, right_id = str(value["left_row_id"]), str(value["right_row_id"])
        left = metadata_by_id.loc[left_id]
        right = metadata_by_id.loc[right_id]
        endpoint_records.append(
            {
                "left_row_id": left_id,
                "right_row_id": right_id,
                "label": int(left["encoded_label"]),
                "cosine_similarity": float(value["minimum_endpoint_cosine"]),
                "dhash_hamming": hamming64_exact(left["dhash"], right["dhash"]),
                "component_id": str(value["group_id"]),
                "component_size": int(value["component_rows"]),
            }
        )

    cross_records = []
    for value in cross_label_cases:
        if (
            int(value["dhash_hamming"]) <= 2
            and float(value["cosine_similarity"]) >= 0.980
            and int(value["left_label"]) != int(value["right_label"])
        ):
            cross_records.append(
                {
                    "left_row_id": str(value["left_row_id"]),
                    "right_row_id": str(value["right_row_id"]),
                    "label": f"{value['left_label']}|{value['right_label']}",
                    "cosine_similarity": float(value["cosine_similarity"]),
                    "dhash_hamming": int(value["dhash_hamming"]),
                    "component_id": "cross-label-diagnostic",
                    "component_size": 0,
                }
            )

    pools = {
        "bridge_edge": bridge_records,
        "large_component_endpoint_census": endpoint_records,
        "cosine_0975_vs_0980": [
            record for record in radius_two if 0.975 <= record["cosine_similarity"] < 0.980
        ],
        "cosine_0980_vs_0985": [
            record for record in radius_two if 0.980 <= record["cosine_similarity"] < 0.985
        ],
        "dhash_radius_0_vs_2": [
            record
            for record in radius_two
            if 1 <= record["dhash_hamming"] <= 2 and record["cosine_similarity"] >= 0.980
        ],
        "dhash_radius_2_vs_4": [
            record
            for record in radius_four
            if 3 <= record["dhash_hamming"] <= 4 and record["cosine_similarity"] >= 0.980
        ],
        "adjacent_sequence": _sequence_records(metadata, normalized),
        "cross_label_candidate": cross_records,
        "direct_accepted_edge": accepted_records,
    }
    order = (
        "bridge_edge",
        "large_component_endpoint_census",
        "cosine_0975_vs_0980",
        "cosine_0980_vs_0985",
        "dhash_radius_0_vs_2",
        "dhash_radius_2_vs_4",
        "adjacent_sequence",
        "cross_label_candidate",
        "direct_accepted_edge",
    )
    used: set[tuple[str, str]] = set()
    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for stratum in order:
        if stratum == "large_component_endpoint_census":
            chosen = sorted(
                pools[stratum],
                key=lambda record: (
                    -record["component_size"],
                    _stable_rank(
                        seed,
                        stratum,
                        _pair_key(record["left_row_id"], record["right_row_id"]),
                    ),
                ),
            )
            chosen = [
                record
                for record in chosen
                if _pair_key(record["left_row_id"], record["right_row_id"]) not in used
            ]
        else:
            target = int(targets[stratum])
            chosen = _stratified_take(
                pools[stratum],
                target,
                seed=seed,
                namespace=stratum,
                strata=lambda record: (
                    record["label"],
                    _component_band(int(record["component_size"])),
                    _cosine_band(float(record["cosine_similarity"])),
                    int(record["dhash_hamming"]),
                ),
                excluded_pairs=used,
            )
        for record in chosen:
            pair = _pair_key(record["left_row_id"], record["right_row_id"])
            used.add(pair)
            clean = dict(record)
            clean.pop("edge_index", None)
            clean["hidden_stratum"] = stratum
            clean["component_band"] = _component_band(int(clean["component_size"]))
            clean["cosine_band"] = _cosine_band(float(clean["cosine_similarity"]))
            selected.append(clean)
        counts[stratum] = len(chosen)

    pair_salt = canonical_json_sha256(
        {"seed": seed, "plan": dict(plan), "rows": sorted(metadata.row_id.astype(str))}
    )
    for record in selected:
        left_id, right_id = _pair_key(record["left_row_id"], record["right_row_id"])
        record["left_row_id"], record["right_row_id"] = left_id, right_id
        record["pair_id"] = "pv1d-" + hashlib.sha256(
            f"{pair_salt}\x1f{left_id}\x1f{right_id}".encode("utf-8")
        ).hexdigest()[:20]
        record["left_path"] = _safe_development_path(
            metadata_by_id.loc[left_id, "image_relative_path"]
        )
        record["right_path"] = _safe_development_path(
            metadata_by_id.loc[right_id, "image_relative_path"]
        )
    selected.sort(key=lambda record: record["pair_id"])
    if len({_pair_key(r["left_row_id"], r["right_row_id"]) for r in selected}) != len(selected):
        raise AssertionError("Review selection contains duplicate pairs")
    summary = {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "status": "PREREGISTERED_SELECTION_NOT_RENDERED",
        "plan": dict(plan),
        "eligible_counts": {key: len(value) for key, value in pools.items()},
        "selected_counts": counts,
        "total_selected": len(selected),
        "pair_salt_sha256": hashlib.sha256(pair_salt.encode("ascii")).hexdigest(),
        "human_review_status": "PENDING",
        "threshold_approved": False,
    }
    return selected, summary


def _atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _png_bytes(archive: zipfile.ZipFile, path: str) -> bytes:
    safe_path = _safe_development_path(path)
    try:
        stream = archive.open(safe_path)
    except KeyError as error:
        raise FileNotFoundError(f"Registered development image is absent: {safe_path}") from error
    with stream, Image.open(stream) as source:
        image = source.convert("RGB")
        output = io.BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()


def _review_html(
    package_id: str,
    reviewer_id: str,
    cases: Sequence[Mapping[str, str]],
) -> str:
    public_cases = json.dumps(list(cases), separators=(",", ":"), ensure_ascii=True)
    safe_package = html.escape(package_id)
    safe_reviewer = html.escape(reviewer_id)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ProduceVision360 independent pair review</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1100px;margin:20px auto;padding:0 16px}}
.pair{{border:1px solid #bbb;border-radius:8px;padding:16px;margin:16px 0}}
.images{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
img{{width:100%;height:300px;object-fit:contain;background:#eee}}
label{{display:block;margin:7px 0}} textarea{{width:100%;min-height:55px}}
.status{{position:sticky;top:0;background:white;padding:10px;border-bottom:1px solid #ccc}}
</style></head><body>
<h1>Independent dependency-pair review</h1>
<p>Judge only the visible evidence. Physical specimen identity cannot be established.</p>
<div class="status"><span id="progress">0 / 0 complete</span>
<button id="export" type="button">Validate and export CSV</button></div>
<div id="cases"></div>
<script>
const packageId={json.dumps(package_id)}; const reviewerId={json.dumps(reviewer_id)};
const cases={public_cases};
const labels=["Strong visual evidence of dependency","Plausible dependency","Uncertain",
"Weak evidence of dependency","Apparent distinct visual content"];
const host=document.getElementById("cases");
function escapeHtml(v){{
  const entities={{'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;'}};
  return String(v).replace(/[&<>\"]/g,c=>entities[c]);
}}
for(const item of cases){{const section=document.createElement("section");section.className="pair";
section.dataset.pair=item.pair_id;
let ratings=labels.map((x,i)=>`<label><input type="radio"
  name="r_${{item.pair_id}}" value="${{i+1}}"> ${{escapeHtml(x)}}</label>`).join("");
section.innerHTML=`<h2>Pair ${{escapeHtml(item.pair_id)}}</h2>
  <div class="images"><img src="${{escapeHtml(item.image_a)}}" alt="Image A">
  <img src="${{escapeHtml(item.image_b)}}" alt="Image B"></div>
  <fieldset><legend>Dependency assessment</legend>${{ratings}}</fieldset>
  <label>Potential label-quality concern <select class="quality">
  <option value="">Select...</option><option value="yes">Yes</option>
  <option value="no">No</option><option value="uncertain">Uncertain</option>
  </select></label><label>Optional notes<textarea class="notes"></textarea></label>`;
host.appendChild(section);}}
function rows(){{
  return [...document.querySelectorAll('.pair')].map(s=>{{
    const r=s.querySelector('input:checked');
    return {{package_id:packageId,reviewer_id:reviewerId,pair_id:s.dataset.pair,
      rating:r?r.value:'',label_quality_concern:s.querySelector('.quality').value,
      notes:s.querySelector('.notes').value}};
  }});
}}
function update(){{
  const done=rows().filter(r=>r.rating&&r.label_quality_concern).length;
  document.getElementById('progress').textContent=
    `${{done}} / ${{cases.length}} complete`;
}}
document.addEventListener('change',update); update();
document.getElementById('export').onclick=()=>{{
  const data=rows();
  const missing=data.filter(r=>!r.rating||!r.label_quality_concern);
  if(missing.length){{
    alert(`Complete rating and label-quality flag for all pairs. Missing:
      ${{missing.length}}`);
    return;
  }}
  const quote=v=>'"'+String(v).replaceAll('"','""')+'"';
  const fields=['package_id','reviewer_id','pair_id','rating',
    'label_quality_concern','notes'];
  const csv=[fields.join(','),...data.map(r=>
    fields.map(f=>quote(r[f])).join(','))].join('\r\n')+'\r\n';
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([csv],{{type:'text/csv'}}));
  a.download=`responses_${{reviewerId}}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}};
</script></body></html>"""


def generate_review_package(
    cases: Sequence[Mapping[str, Any]],
    selection_summary: Mapping[str, Any],
    *,
    archive_path: str | Path,
    output_root: str | Path,
    source_artifact_hashes: Mapping[str, str],
    reviewer_ids: Sequence[str] = ("reviewer_1", "reviewer_2"),
) -> dict[str, Any]:
    """Render an immutable coordinator key and two metadata-free reviewer packages."""

    root = Path(output_root)
    if root.exists():
        raise FileExistsError("Review output is immutable; choose a fresh directory")
    root.mkdir(parents=True)
    case_public_ids = sorted(str(case["pair_id"]) for case in cases)
    package_basis = {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "plan": selection_summary["plan"],
        "pair_ids": case_public_ids,
        "source_artifact_hashes": dict(sorted(source_artifact_hashes.items())),
    }
    package_id = "pv360-review-" + canonical_json_sha256(package_basis)[:20]
    preregistration = dict(selection_summary)
    preregistration.update(
        {
            "status": "PREREGISTERED_BEFORE_IMAGE_RENDERING",
            "package_id": package_id,
            "source_artifact_hashes": dict(source_artifact_hashes),
            "reviewer_ids": list(reviewer_ids),
            "official_test_images_accessed": False,
        }
    )
    atomic_write_json(root / "REVIEW_PREREGISTRATION.json", preregistration)

    key_fields = (
        "package_id",
        "pair_id",
        "hidden_stratum",
        "left_row_id",
        "right_row_id",
        "left_path",
        "right_path",
        "label",
        "cosine_similarity",
        "dhash_hamming",
        "component_id",
        "component_size",
        "component_band",
        "cosine_band",
        "frame_distance",
        "bootstrap_cluster_id",
    )
    key_rows = []
    for case in cases:
        record = dict(case)
        record["package_id"] = package_id
        record["bootstrap_cluster_id"] = str(case.get("component_id") or case["pair_id"])
        key_rows.append(record)
    _atomic_write_csv(root / "COORDINATOR_KEY.csv", key_rows, key_fields)

    image_cache: dict[str, bytes] = {}
    with zipfile.ZipFile(Path(archive_path)) as archive:
        for case in cases:
            for row_field, path_field in (
                ("left_row_id", "left_path"),
                ("right_row_id", "right_path"),
            ):
                row_id = str(case[row_field])
                if row_id not in image_cache:
                    image_cache[row_id] = _png_bytes(archive, str(case[path_field]))

    public_hashes: dict[str, str] = {}
    for reviewer_index, reviewer_id in enumerate(reviewer_ids):
        reviewer_root = root / str(reviewer_id)
        assets = reviewer_root / "assets"
        assets.mkdir(parents=True)
        order = sorted(
            cases,
            key=lambda case: _stable_rank(
                int(selection_summary["plan"]["seed"]),
                f"review-order:{reviewer_id}",
                case["pair_id"],
            ),
        )
        public_cases = []
        for case in order:
            swap = int(
                _stable_rank(
                    int(selection_summary["plan"]["seed"]),
                    f"left-right:{reviewer_id}",
                    case["pair_id"],
                )[-1],
                16,
            ) % 2
            row_ids = [str(case["left_row_id"]), str(case["right_row_id"])]
            if swap:
                row_ids.reverse()
            name_a = f"assets/{case['pair_id']}_a.png"
            name_b = f"assets/{case['pair_id']}_b.png"
            (reviewer_root / name_a).write_bytes(image_cache[row_ids[0]])
            (reviewer_root / name_b).write_bytes(image_cache[row_ids[1]])
            public_cases.append(
                {"pair_id": str(case["pair_id"]), "image_a": name_a, "image_b": name_b}
            )
        response_rows = [
            {
                "package_id": package_id,
                "reviewer_id": reviewer_id,
                "pair_id": case["pair_id"],
                "rating": "",
                "label_quality_concern": "",
                "notes": "",
            }
            for case in public_cases
        ]
        _atomic_write_csv(
            reviewer_root / "responses.csv", response_rows, PUBLIC_RESPONSE_FIELDS
        )
        (reviewer_root / "index.html").write_text(
            _review_html(package_id, str(reviewer_id), public_cases),
            encoding="utf-8",
            newline="\n",
        )
        public_manifest = {
            "schema_version": REVIEW_SCHEMA_VERSION,
            "package_id": package_id,
            "reviewer_id": reviewer_id,
            "cases": public_cases,
            "ratings_preselected": False,
            "human_review_status": "PENDING",
        }
        atomic_write_json(reviewer_root / "REVIEW_PACKAGE.json", public_manifest)
        for path in reviewer_root.rglob("*"):
            if path.is_file():
                relative = path.relative_to(root).as_posix()
                public_hashes[relative] = sha256_file(path)

    completion = {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "status": "REVIEW_PACKAGE_READY_HUMAN_REVIEW_PENDING",
        "package_id": package_id,
        "case_count": len(cases),
        "selected_counts": selection_summary["selected_counts"],
        "reviewer_ids": list(reviewer_ids),
        "public_file_hashes": public_hashes,
        "coordinator_key_sha256": sha256_file(root / "COORDINATOR_KEY.csv"),
        "preregistration_sha256": sha256_file(root / "REVIEW_PREREGISTRATION.json"),
        "official_test_images_accessed": False,
        "human_review_status": "PENDING",
        "threshold_approved": False,
    }
    atomic_write_json(root / "REVIEW_PACKAGE_COMPLETE.json", completion)
    return verify_review_package(root)


def verify_review_package(root: str | Path) -> dict[str, Any]:
    """Recompute every terminal review-package hash and reject unlisted files."""

    directory = Path(root)
    completion = json.loads(
        (directory / "REVIEW_PACKAGE_COMPLETE.json").read_text(encoding="utf-8")
    )
    if completion.get("status") != "REVIEW_PACKAGE_READY_HUMAN_REVIEW_PENDING":
        raise ValueError("Review package completion status is invalid")
    if sha256_file(directory / "COORDINATOR_KEY.csv") != completion.get(
        "coordinator_key_sha256"
    ):
        raise ValueError("Review coordinator key digest mismatch")
    if sha256_file(directory / "REVIEW_PREREGISTRATION.json") != completion.get(
        "preregistration_sha256"
    ):
        raise ValueError("Review preregistration digest mismatch")
    expected_public = completion.get("public_file_hashes")
    if not isinstance(expected_public, dict):
        raise ValueError("Review package lacks its public artifact inventory")
    expected_paths = set(expected_public)
    actual_paths = {
        path.relative_to(directory).as_posix()
        for reviewer in completion.get("reviewer_ids", [])
        for path in (directory / str(reviewer)).rglob("*")
        if path.is_file()
    }
    if actual_paths != expected_paths:
        raise ValueError("Review package has missing or unlisted reviewer-facing files")
    for relative, digest in expected_public.items():
        if sha256_file(directory / relative) != digest:
            raise ValueError(f"Review public artifact digest mismatch: {relative}")
    root_files = {path.name for path in directory.iterdir() if path.is_file()}
    if root_files != {
        "COORDINATOR_KEY.csv",
        "REVIEW_PACKAGE_COMPLETE.json",
        "REVIEW_PREREGISTRATION.json",
    }:
        raise ValueError("Review package contains an unexpected root file")
    return completion


def reviewer_package_text(root: str | Path, reviewer_id: str) -> str:
    """Return all reviewer-facing text for metadata-leakage regression tests."""

    directory = Path(root) / reviewer_id
    chunks = [path.name for path in directory.rglob("*")]
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".html", ".json", ".csv"}:
            chunks.append(path.read_text(encoding="utf-8"))
    return "\n".join(chunks)
