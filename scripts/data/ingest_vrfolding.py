"""Ingest VR-Folding trajectories -> demo action records. Workflow §3.2 row 2.

Pipeline:
  1. load raw VR-Folding trajectories (format-adaptive, zarr/JSON; see
     zupa.data.vrfolding),
  2. convert each hand trajectory to clipped delta actions in our Action contract
     + a DEMO_FRAMES-subsampled demo representation,
  3. write normalized demo-action records to data/processed/demos/,
  4. report the pass rate — the gate (mirrors BiFold/Flat'n'Fold) is >=90% of
     trajectories yielding at least one valid action,
  5. record source + sha256 + stats in data/manifests/vrfolding.json.

Replaces the Phase-2 NotImplementedError stub (298-71). Runnable BEFORE touching
the 80 GB zarr via --self-test. Decoding garment point clouds to Obs / masks /
landmarks is the perception stack's job (zupa.perception), not this script.

Data is never committed (README ground rule 4); only data/manifests/ is.

Usage:
    python scripts/ingest_vrfolding.py --self-test
    python scripts/ingest_vrfolding.py --input data/raw/vrfolding/
    python scripts/ingest_vrfolding.py --input data/raw/vrfolding/ \
        --frames-field trajectory --pos-field hand_pos --rot-field quat \
        --grip-field pinch
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))  # runnable without `pip install -e .`

from zupa.data.vrfolding import load_vrfolding, sha256_of, write_vrfolding_subset

OUT = REPO_ROOT / "data" / "processed" / "demos" / "vrfolding_demos.jsonl"
MANIFEST = REPO_ROOT / "data" / "manifests" / "vrfolding.json"

# A small synthetic sample (two short fold trajectories) so the pipeline is
# runnable before the real zarr drop. Replace with the real data via --input.
_SAMPLE: list[dict] = [
    {"category": "shirt", "procedure": "fold", "frames": [
        {"pos": [0.0, 0.0, 0.30], "rot": [0, 0, 0], "gripper": 0.0},
        {"pos": [-0.02, 0.03, 0.28], "rot": [0, 0, 0.05], "gripper": 0.0},
        {"pos": [-0.04, 0.05, 0.26], "rot": [0, 0, 0.05], "gripper": 1.0},
        {"pos": [0.00, 0.00, 0.26], "rot": [0, 0, 0.05], "gripper": 1.0},
        {"pos": [0.04, -0.05, 0.28], "rot": [0, 0, 0.0], "gripper": 0.0}]},
    {"category": "pants", "procedure": "fold", "frames": [
        {"pos": [0.1, 0.1, 0.30], "quat": [1, 0, 0, 0], "gripper": False},
        {"pos": [0.08, 0.08, 0.28], "quat": [0.999, 0, 0, 0.044], "gripper": True},
        {"pos": [0.05, 0.05, 0.27], "quat": [0.999, 0, 0, 0.044], "gripper": True}]},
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
    ap.add_argument("--input", type=Path, help="VR-Folding zarr store / JSON file / directory")
    ap.add_argument("--frames-field", help="override per-trajectory frames field")
    ap.add_argument("--pos-field", help="override hand-position field")
    ap.add_argument("--rot-field", help="override hand-rotation field (3-vec or quat)")
    ap.add_argument("--grip-field", help="override gripper field")
    ap.add_argument("--garment-field", help="override garment-id field")
    ap.add_argument("--proc-field", help="override procedure/label field")
    ap.add_argument("--hand", default="right", choices=("left", "right"),
                    help="hand used as the end-effector for the real VR-Folding zarr schema")
    ap.add_argument("--emit-subset", type=Path, metavar="OUT.zarr",
                    help="during a real-zarr run, also write a compact hand_pose+grip-only "
                         "zarr here (drops point clouds/meshes) for cheap re-ingest on Colab")
    ap.add_argument("--self-test", action="store_true", help="run on the built-in sample")
    args = ap.parse_args()

    if args.emit_subset and not (args.input and not args.self_test):
        print("--emit-subset only applies to a real --input zarr run.", file=sys.stderr)
        return 2

    fields = {
        "frames_field": args.frames_field, "pos_field": args.pos_field,
        "rot_field": args.rot_field, "grip_field": args.grip_field,
        "garment_field": args.garment_field, "proc_field": args.proc_field,
    }

    checksum: str | None = None
    if args.self_test or args.input is None:
        sample = REPO_ROOT / "data" / "raw" / "vrfolding" / "_sample.jsonl"
        sample.parent.mkdir(parents=True, exist_ok=True)
        sample.write_text("\n".join(json.dumps(r) for r in _SAMPLE))
        records, stats = load_vrfolding(sample, hand=args.hand, **fields)
        source = "sample"
    else:
        if not args.input.exists():
            print(f"ERROR: {args.input} not found. Download first: "
                  f"python scripts/download_vrfolding.py", file=sys.stderr)
            return 2
        records, stats = load_vrfolding(args.input, hand=args.hand, **fields)
        try:
            source = str(args.input.resolve().relative_to(REPO_ROOT))
        except ValueError:
            source = str(args.input)
        checksum = sha256_of(args.input)
        if not records:
            print(f"ERROR: no trajectories parsed from {args.input}. "
                  f"Try --frames-field / --pos-field.", file=sys.stderr)
            return 2
        if args.emit_subset:
            sub = write_vrfolding_subset(args.input, args.emit_subset)
            size = sum(p.stat().st_size for p in args.emit_subset.rglob("*") if p.is_file())
            print(f"subset: wrote {sub['frames']} frames -> {args.emit_subset} "
                  f"({size / 1e6:.1f} MB). Upload it to HF and re-ingest anywhere.")

    gate_pass = stats["pass_rate"] >= 0.90
    stats["gate_pass"] = gate_pass
    _write_outputs(records, stats, source, checksum)

    print(f"total={stats['total']} passed={stats['passed']} failed={stats['failed']} "
          f"pass_rate={stats['pass_rate']:.1%} actions={stats['actions_total']} "
          f"mean_frames={stats['mean_frames']:.1f} gate_pass={gate_pass}")
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
