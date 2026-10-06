from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
MANIFESTS = DATA / "manifests"


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def file_record(path: Path, source: str, licence: str, url: str, root: Path = RAW) -> dict:
    return {
        "source": source,
        "file": str(path.relative_to(root)),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "licence": licence,
        "url": url,
        "date_obtained": date.today().isoformat(),
    }


def write_manifest(rows: list[dict], name: str) -> pd.DataFrame:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(MANIFESTS / f"{name}.csv", index=False)
    return df


def write_json(obj: dict, name: str) -> None:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / name).write_text(json.dumps(obj, indent=2, sort_keys=True))
