"""Adapter: real Flat'n'Fold grasp annotations -> our landmark vocabulary.

Flat'n'Fold (Zhuang, Fan, Ru, Audonnet, Henderson & Aragon-Camarasa, 2024,
arXiv:2409.18297; github.com/cvas-ug/flat-n-fold) is a public CC-BY release:
1,212 human + 887 robot demos, multi-view RGB-D + point clouds + grasp-point
annotations (position + rotation). For ZUPA it is **perception pretraining**
only (cloth masks + landmarks), off the policy critical path.

This module is the *dataset* adapter — it maps Flat'n'Fold's per-grasp
annotations onto the frozen `LANDMARK_NAMES` vocabulary so R1's perception stack
(`zupa.perception`) can train against our contract. Like the BiFold adapter it is
**format-adaptive**: the exact released field names must be verified against the
real drop (the GitHub README + `create_graspvisualize.ipynb`), so we auto-detect
the common shapes and let the caller override with explicit field paths.

NOT in scope here (R1 / `zupa.perception`): decoding multi-view RGB-D to `Obs`,
mask extraction, writing the `obs/` zarr. This adapter stops at normalized
`{garment, landmarks{name: xyz}, meta}` records + a checksum/manifest, which is
what makes the ingest runnable and gated before the 2 TB download lands.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from zupa.interfaces.constants import LANDMARK_NAMES

# Aliases real garment-keypoint datasets use -> our frozen landmark names.
# Extend as the real Flat'n'Fold field names are confirmed against the release.
LANDMARK_ALIASES: dict[str, str] = {
    "collar": "collar", "neck": "collar", "neckline": "collar",
    "left_shoulder": "shoulder_L", "shoulder_left": "shoulder_L", "l_shoulder": "shoulder_L",
    "right_shoulder": "shoulder_R", "shoulder_right": "shoulder_R", "r_shoulder": "shoulder_R",
    "left_cuff": "sleeve_L_cuff", "left_sleeve": "sleeve_L_cuff", "sleeve_left": "sleeve_L_cuff",
    "right_cuff": "sleeve_R_cuff", "right_sleeve": "sleeve_R_cuff", "sleeve_right": "sleeve_R_cuff",
    "left_hem": "hem_L", "hem_left": "hem_L",
    "right_hem": "hem_R", "hem_right": "hem_R",
    "top_left": "corner_TL", "tl": "corner_TL", "corner_tl": "corner_TL",
    "top_right": "corner_TR", "tr": "corner_TR", "corner_tr": "corner_TR",
    "bottom_left": "corner_BL", "bl": "corner_BL", "corner_bl": "corner_BL",
    "bottom_right": "corner_BR", "br": "corner_BR", "corner_br": "corner_BR",
    "center": "centerline", "centre": "centerline", "centerline": "centerline",
}

# Field names real grasp-annotation records commonly carry, tried in order.
COMMON_GRASP_FIELDS: tuple[str, ...] = (
    "grasp_points", "grasps", "keypoints", "landmarks", "annotations", "points",
)
COMMON_GARMENT_FIELDS: tuple[str, ...] = (
    "garment", "garment_id", "object", "category", "cloth", "id", "uid",
)


def _get_path(record: dict, dotted: str) -> Any:
    cur: Any = record
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def canonical_landmark(name: str) -> str | None:
    """Map a raw keypoint name to our vocabulary, or None if unknown."""
    if not isinstance(name, str):
        return None
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    if key in LANDMARK_ALIASES:
        return LANDMARK_ALIASES[key]
    if key in LANDMARK_NAMES:
        return key
    return None


def _xyz(value: Any) -> list[float] | None:
    """Coerce a point to [x, y, z]; accept 2D (z=0) or {x,y,z} dicts."""
    if isinstance(value, dict):
        if all(k in value for k in ("x", "y")):
            return [float(value["x"]), float(value["y"]), float(value.get("z", 0.0))]
        return None
    if isinstance(value, (list, tuple)) and len(value) in (2, 3):
        p = [float(v) for v in value]
        return p if len(p) == 3 else [p[0], p[1], 0.0]
    return None


def normalize_record(
    record: dict,
    index: int = 0,
    grasp_field: str | None = None,
    garment_field: str | None = None,
) -> dict:
    """Normalize one raw Flat'n'Fold record to {garment, landmarks, unmapped, meta}.

    `landmarks` maps our vocabulary -> xyz for every grasp point whose name
    resolves; `unmapped` lists raw names that did not resolve (reported, never
    silently dropped — honesty about perception coverage).
    """
    garment = None
    if garment_field is not None:
        garment = _get_path(record, garment_field)
    else:
        for f in COMMON_GARMENT_FIELDS:
            if record.get(f) is not None:
                garment = record[f]
                break
    garment = str(garment) if garment is not None else f"flatnfold_{index}"

    grasps: Any = None
    if grasp_field is not None:
        grasps = _get_path(record, grasp_field)
    else:
        for f in COMMON_GRASP_FIELDS:
            if record.get(f) is not None:
                grasps = record[f]
                break

    landmarks: dict[str, list[float]] = {}
    unmapped: list[str] = []
    for item in _iter_named_points(grasps):
        raw_name, pt = item
        canon = canonical_landmark(raw_name)
        xyz = _xyz(pt)
        if canon is not None and xyz is not None:
            landmarks[canon] = xyz
        else:
            unmapped.append(str(raw_name))

    return {"garment": garment, "landmarks": landmarks, "unmapped": unmapped, "meta": record}


def _iter_named_points(grasps: Any):
    """Yield (name, point) from the shapes grasp annotations take in the wild."""
    if isinstance(grasps, dict):
        for name, pt in grasps.items():
            yield name, pt
    elif isinstance(grasps, list):
        for i, g in enumerate(grasps):
            if isinstance(g, dict):
                name = g.get("name") or g.get("label") or g.get("landmark") or f"point_{i}"
                pt = g.get("xyz") or g.get("position") or g.get("point") or g.get("pos")
                yield name, pt
            else:
                yield f"point_{i}", g


def _raw_records(path: Path) -> list[dict]:
    """Load raw records from a JSONL file, a JSON file, or a directory."""
    if path.is_dir():
        out: list[dict] = []
        for p in sorted([*path.glob("*.json"), *path.glob("*.jsonl")]):
            out.extend(_raw_records(p))
        return out
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("annotations", "data", "records", "items", "samples"):
            if isinstance(data.get(key), list):
                return data[key]
        if data and all(isinstance(v, dict) for v in data.values()):
            return list(data.values())
    raise ValueError(f"unrecognized Flat'n'Fold JSON shape in {path}")


def load_flatnfold(
    path: Path,
    grasp_field: str | None = None,
    garment_field: str | None = None,
) -> tuple[list[dict], dict]:
    """Load + normalize records. Returns (records, stats).

    Gate (mirrors the BiFold ingest gate): a record "passes" when at least one
    grasp point maps to our vocabulary; stats.map_rate is the share that pass.
    """
    raw = _raw_records(path)
    records = [normalize_record(r, i, grasp_field, garment_field) for i, r in enumerate(raw)]
    mapped = sum(1 for r in records if r["landmarks"])
    total_pts = sum(len(r["landmarks"]) + len(r["unmapped"]) for r in records)
    mapped_pts = sum(len(r["landmarks"]) for r in records)
    stats = {
        "total": len(records),
        "mapped": mapped,
        "unmapped": len(records) - mapped,
        "map_rate": (mapped / len(records)) if records else 0.0,
        "points_total": total_pts,
        "points_mapped": mapped_pts,
        "point_map_rate": (mapped_pts / total_pts) if total_pts else 0.0,
    }
    return records, stats


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file():
                h.update(p.read_bytes())
    elif path.exists():
        h.update(path.read_bytes())
    return h.hexdigest()


__all__ = [
    "COMMON_GARMENT_FIELDS",
    "COMMON_GRASP_FIELDS",
    "LANDMARK_ALIASES",
    "canonical_landmark",
    "load_flatnfold",
    "normalize_record",
    "sha256_of",
]
