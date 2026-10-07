"""Adapter: real BiFold annotations -> normalized {segment, sentence} records.

BiFold (Barbany et al., arXiv:2501.16458, github.com/Barbany/bifold) is related
work, not a drop-in: the docs flag that its exact released modalities and field
names must be verified before use (ZUPA plan [R11]/[S17]). So this adapter is
**format-adaptive** rather than hard-coded — it auto-detects the common text and
segment fields, accepts an explicit (possibly dotted) field path to override,
and tolerates the three shapes real releases tend to take:

- a JSONL file (one record per line),
- a JSON file holding a list, or a dict wrapping one under ``annotations``/``data``,
- a directory of per-sample JSON files.

A record whose text field is itself a list of step instructions is joined with
" then " so the sentence parser's clause splitter handles it. The normalized
record is ``{"segment": <ref>, "sentence": <str>, "meta": <original>}``; the
ingest script feeds ``sentence`` to the parser.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

# Field names real language-annotation datasets commonly use, tried in order.
COMMON_TEXT_FIELDS: tuple[str, ...] = (
    "sentence", "instruction", "instructions", "text", "language",
    "annotation", "caption", "description", "command",
)
COMMON_SEGMENT_FIELDS: tuple[str, ...] = (
    "segment", "video", "clip", "clip_id", "video_id", "episode", "id", "uid", "key",
)


def _get_path(record: dict, dotted: str) -> Any:
    """Resolve a possibly-dotted key path, e.g. 'language.instruction'."""
    cur: Any = record
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _coerce_text(value: Any) -> str | None:
    """A sentence is a string, or a list of step strings joined with ' then '."""
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        joined = " then ".join(v.strip() for v in value if v.strip())
        return joined or None
    return None


def _auto_text(record: dict) -> str | None:
    for field in COMMON_TEXT_FIELDS:
        if field in record:
            text = _coerce_text(record[field])
            if text:
                return text
    return None


def _auto_segment(record: dict, index: int) -> Any:
    for field in COMMON_SEGMENT_FIELDS:
        if field in record and record[field] is not None:
            seg = record[field]
            # Qualify with frame bounds when present, so the segment is unique.
            start = record.get("start") or record.get("start_frame")
            end = record.get("end") or record.get("end_frame")
            if start is not None or end is not None:
                return f"{seg}:{start}-{end}"
            return seg
    return f"bifold_{index}"


def normalize_record(
    record: dict,
    index: int = 0,
    text_field: str | None = None,
    segment_field: str | None = None,
) -> dict | None:
    """Normalize one raw BiFold record. Returns None if no text can be found."""
    if text_field is not None:
        text = _coerce_text(_get_path(record, text_field))
    else:
        text = _auto_text(record)
    if not text:
        return None

    if segment_field is not None:
        segment = _get_path(record, segment_field)
        if segment is None:
            segment = f"bifold_{index}"
    else:
        segment = _auto_segment(record, index)

    return {"segment": segment, "sentence": text, "meta": record}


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
        # dict-of-records: values are the records
        if all(isinstance(v, dict) for v in data.values()):
            return list(data.values())
    raise ValueError(f"unrecognized BiFold JSON shape in {path}")


def load_bifold(
    path: Path,
    text_field: str | None = None,
    segment_field: str | None = None,
) -> tuple[list[dict], int]:
    """Load + normalize BiFold records. Returns (normalized, n_skipped_no_text)."""
    raw = _raw_records(path)
    normalized: list[dict] = []
    skipped = 0
    for i, rec in enumerate(raw):
        norm = normalize_record(rec, i, text_field, segment_field)
        if norm is None:
            skipped += 1
        else:
            normalized.append(norm)
    return normalized, skipped


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file():
                h.update(p.read_bytes())
    else:
        h.update(path.read_bytes())
    return h.hexdigest()


__all__ = [
    "COMMON_SEGMENT_FIELDS",
    "COMMON_TEXT_FIELDS",
    "load_bifold",
    "normalize_record",
    "sha256_of",
]
