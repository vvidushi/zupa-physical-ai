"""Print dataset counts after ingest: episodes, frames, hours of motion.

Reads data/manifests/*.json and, for BiFold, peeks at the raw CSVs to compute
frame spans (the manifest only stores parse stats, not frame counts).

VR-Folding records at 30 Hz (VR headset frame rate); BiFold segments reference
VR-Folding frame indices, so the same rate applies.

    PYTHONPATH=. python scripts/dataset_counts.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = REPO_ROOT / "data" / "manifests"
VR_FPS = 30  # GarmentTracking VR recording rate


def _frame_idx(name: str) -> int:
    """Extract the frame number from a GarmentTracking frame name.

    '02072_Tshirt_000268_000120' -> 120
    """
    return int(name.rstrip().rsplit("_", 1)[-1])


def vrfolding_counts() -> dict:
    manifest = MANIFESTS / "vrfolding.json"
    if not manifest.exists():
        return {}
    m = json.loads(manifest.read_text())
    stats = m.get("stats", {})

    episodes = stats.get("total", 0)
    frames = stats.get("frames_total", 0)
    actions = stats.get("actions_total", 0)
    hours = (frames / VR_FPS) / 3600 if frames else 0.0

    return {
        "source": m.get("source", "?"),
        "episodes": episodes,
        "frames": frames,
        "actions": actions,
        "hours_of_motion": hours,
        "mean_frames_per_episode": stats.get("mean_frames", 0.0),
        "pass_rate": stats.get("pass_rate", 0.0),
        "gate_pass": stats.get("gate_pass", False),
    }


def bifold_counts() -> dict:
    manifest = MANIFESTS / "bifold.json"
    if not manifest.exists():
        return {}
    m = json.loads(manifest.read_text())
    stats = m.get("stats", {})

    episodes = stats.get("total", 0)
    parse_rate = stats.get("parse_rate", 0.0)

    # The manifest stores parse stats, not frame counts.  Compute frame spans
    # from the raw CSVs if they exist (the start/end idx columns encode the
    # GarmentTracking frame number).
    total_frames = 0
    raw_episodes = 0
    garments = set()
    for csv_path in sorted((REPO_ROOT / "data" / "raw" / "bifold").rglob("*.csv")):
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_episodes += 1
                # frame span = max(left_end, right_end) - min(left_start, right_start)
                try:
                    starts = []
                    ends = []
                    for side in ("left", "right"):
                        s = row.get(f"{side}_start_idx", "")
                        e = row.get(f"{side}_end_idx", "")
                        if s:
                            starts.append(_frame_idx(s))
                        if e:
                            ends.append(_frame_idx(e))
                        # extract garment from frame name
                        if s:
                            parts = s.split("_")
                            if len(parts) >= 2:
                                garments.add(parts[1])
                    if starts and ends:
                        total_frames += max(ends) - min(starts)
                except (ValueError, IndexError):
                    pass

    hours = (total_frames / VR_FPS) / 3600 if total_frames else 0.0

    return {
        "source": m.get("source", "?"),
        "episodes_manifest": episodes,
        "episodes_raw_csv": raw_episodes,
        "garment_categories": sorted(garments) if garments else [],
        "frames_from_csv": total_frames,
        "hours_of_motion": hours,
        "mean_frames_per_episode": (total_frames / raw_episodes) if raw_episodes else 0.0,
        "parse_rate": parse_rate,
        "gate_pass": stats.get("gate_pass", False),
    }


def _fmt(val):
    if isinstance(val, float):
        return f"{val:.4f}" if val < 1 else f"{val:.2f}"
    return str(val)


def main() -> None:
    print("=" * 70)
    print("DATASET COUNTS AFTER INGEST")
    print("=" * 70)

    vr = vrfolding_counts()
    if vr:
        print("\n── VR-Folding (GarmentTracking, CVPR 2023) ─────────────────────────")
        sample = vr["source"] == "sample"
        if sample:
            print("  ⚠  self-test sample (not real data)")
        for k, v in vr.items():
            print(f"  {k:30s}  {_fmt(v)}")

    bf = bifold_counts()
    if bf:
        print("\n── BiFold (action annotations on GarmentTracking) ──────────────────")
        sample = bf["source"] == "sample_corpus"
        if sample:
            print("  ⚠  manifest from self-test; CSV counts below are from real data")
        for k, v in bf.items():
            print(f"  {k:30s}  {_fmt(v)}")

    if vr or bf:
        print("\n── Combined ────────────────────────────────────────────────────────")
        total_eps = vr.get("episodes", 0) + bf.get("episodes_raw_csv", 0)
        total_frames = vr.get("frames", 0) + bf.get("frames_from_csv", 0)
        total_hours = vr.get("hours_of_motion", 0) + bf.get("hours_of_motion", 0)
        print(f"  {'total_episodes':30s}  {total_eps}")
        print(f"  {'total_frames':30s}  {total_frames}")
        print(f"  {'total_hours_of_motion':30s}  {total_hours:.2f}")
        print(f"  {'recording_fps':30s}  {VR_FPS}")

    print()


if __name__ == "__main__":
    main()
