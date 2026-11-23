"""Ingest Flat'n'Fold grasp annotations -> landmark records. Workflow §3.2 row 1.

Pipeline:
  1. load raw Flat'n'Fold records (format-adaptive; see zupa.data.flatnfold),
  2. map each record's grasp points onto the frozen LANDMARK_NAMES vocabulary,
  3. write normalized {garment, landmarks, unmapped} records to data/processed/,
  4. report the map rate — the gate (mirrors BiFold) is >=90% of records mapping
     at least one grasp point to a known landmark,
  5. record source + sha256 + stats in data/manifests/flatnfold.json.

Scope: this is the ingest/landmark-mapping scaffold (R1 / perception lane). It is
runnable BEFORE the ~2 TB download via --self-test. Decoding multi-view RGB-D to
`Obs`, mask extraction, and the `obs/` zarr are the perception stack's job
(zupa.perception), not this script.

Data is never committed (README ground rule 4); only data/manifests/ is.

Usage:
    python scripts/ingest_flatnfold.py --self-test
    python scripts/ingest_flatnfold.py --input data/raw/flatnfold/annotations.json
    python scripts/ingest_flatnfold.py --input data/raw/flatnfold/ \
        --grasp-field annotations.grasps --garment-field category
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # runnable without `pip install -e .`

from zupa.data.flatnfold import load_flatnfold, sha256_of

OUT = REPO_ROOT / "data" / "processed" / "perception" / "flatnfold_landmarks.jsonl"
MANIFEST = REPO_ROOT / "data" / "manifests" / "flatnfold.json"

# A small, in-vocabulary synthetic sample so the pipeline is runnable before the
# real Flat'n'Fold drop. Replace with the real annotations via --input.
_SAMPLE: list[dict] = [
    {"garment": "tshirt_01", "category": "tshirt", "grasps": [
        {"name": "top_left", "xyz": [-0.30, 0.40, 0.0]},
        {"name": "top_right", "xyz": [0.30, 0.40, 0.0]},
        {"name": "collar", "xyz": [0.0, 0.40, 0.0]}]},
    {"garment": "tshirt_02", "category": "tshirt", "grasps": [
        {"name": "left_shoulder", "position": [-0.30, 0.30, 0.0]},
        {"name": "right_shoulder", "position": [0.30, 0.30, 0.0]}]},
    {"garment": "towel_01", "category": "towel", "grasps": {
        "bottom_left": [-0.30, -0.40, 0.0], "bottom_right": [0.30, -0.40, 0.0]}},
    {"garment": "towel_02", "category": "towel", "grasps": [
        {"name": "center", "xyz": [0.0, 0.0, 0.0]},
        {"name": "mystery_tag", "xyz": [0.1, 0.1, 0.0]}]},  # one unmapped on purpose
]


def _write_outputs(records: list[dict], stats: dict, source: str, checksum: str | None) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    manifest = {
        "source": source,
        "sha256": checksum,
        "date_obtained": datetime.now(tz=timezone.utc).date().isoformat(),
        "produced_file": str(OUT.relative_to(REPO_ROOT)),
        "stats": stats,
    }
    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, help="Flat'n'Fold annotations file or directory")
    ap.add_argument("--grasp-field", help="override grasp-list field (dotted path ok)")
    ap.add_argument("--garment-field", help="override garment-id field (dotted path ok)")
    ap.add_argument("--self-test", action="store_true", help="run on the built-in sample")
    args = ap.parse_args()

    checksum: str | None = None
    if args.self_test or args.input is None:
        sample = REPO_ROOT / "data" / "raw" / "flatnfold" / "_sample.jsonl"
        sample.parent.mkdir(parents=True, exist_ok=True)
        sample.write_text("\n".join(json.dumps(r) for r in _SAMPLE))
        records, stats = load_flatnfold(sample, args.grasp_field, args.garment_field)
        source = "sample"
    else:
        if not args.input.exists():
            print(f"ERROR: {args.input} not found. Download first: "
                  f"python scripts/download_flatnfold.py", file=sys.stderr)
            return 2
        records, stats = load_flatnfold(args.input, args.grasp_field, args.garment_field)
        try:
            source = str(args.input.resolve().relative_to(REPO_ROOT))
        except ValueError:
            source = str(args.input)
        checksum = sha256_of(args.input)
        if not records:
            print(f"ERROR: no records parsed from {args.input}. Try --grasp-field.",
                  file=sys.stderr)
            return 2

    gate_pass = stats["map_rate"] >= 0.90
    stats["gate_pass"] = gate_pass
    _write_outputs(records, stats, source, checksum)

    print(f"total={stats['total']} mapped={stats['mapped']} "
          f"unmapped={stats['unmapped']} map_rate={stats['map_rate']:.1%} "
          f"point_map_rate={stats['point_map_rate']:.1%} gate_pass={gate_pass}")
    leftovers = sorted({u for r in records for u in r["unmapped"]})
    if leftovers:
        print(f"  unmapped keypoint names (add to LANDMARK_ALIASES): {leftovers[:20]}")
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
