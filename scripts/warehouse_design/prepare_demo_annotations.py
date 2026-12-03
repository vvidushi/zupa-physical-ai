"""Prepare a separate, dev-only annotation overlay for a staged warehouse release.

Raw CSVs are expected at <raw-dir>/<take>/bag/tracker_total_zed_modified.csv.
Offsets are calculated from Flat'n'Fold's combined_all_gripper_changes.csv.
The output is deliberately separate from the immutable release and its manifest.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from ditto_baseline.flatnfold.mapping import tracker_offsets
from scipy.spatial.transform import Rotation


def hand_jump_flags(track) -> dict[str, np.ndarray]:
    """Flag destination samples of adjacent fingertip moves above 0.25 m."""
    limit = 0.25
    flags = {"jump_limit_m": np.array(limit)}
    for hand in ("left", "right"):
        delta = np.diff(np.asarray(track[f"{hand}_pos"], dtype=np.float64), axis=0)
        distance = np.linalg.norm(delta, axis=1)
        flags[f"{hand}_jump_indices"] = np.flatnonzero(distance > limit) + 1
        flags[f"{hand}_max_jump_m"] = np.array(distance.max(initial=0.0))
    flags["hand_qc_passed"] = np.array(not any(flags[f"{h}_jump_indices"].size for h in ("left", "right")))
    return flags


def dev_takes(release: Path) -> dict[str, str]:
    members = pq.read_table(release / "catalog/release_member.parquet").to_pylist()
    if any(m["split"] not in ("train", "val") for m in members):
        raise ValueError("release member catalog contains a non-dev split")
    allowed = {m["episode_id"] for m in members}
    episodes = pq.read_table(release / "catalog/episode.parquet").to_pylist()
    result = {}
    for ep in episodes:
        if ep["episode_id"] not in allowed or ep["source_name"] != "flatnfold":
            continue
        group = ep["garment_group"]
        if group and group.startswith("fnf_"):
            take = group[4:]
            if take in result:
                raise ValueError(f"ambiguous take name: {take}")
            result[take] = ep["episode_id"]
    return result


def hand_tracks(csv_path: Path, offsets: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"empty tracker file: {csv_path}")
    times = df["time"].to_numpy(dtype=np.int64)
    t = (times - times[0]).astype(np.float64) / 1e9
    if np.any(np.diff(t) < 0):
        raise ValueError(f"timestamps are not ordered: {csv_path}")
    result = {"t": t}
    result["source_csv_sha256"] = np.array(hashlib.sha256(csv_path.read_bytes()).hexdigest())
    for hand in ("left", "right"):
        positions = [ast.literal_eval(s) for s in df[f"{hand}_pos"]]
        quats = [ast.literal_eval(s) for s in df[f"{hand}_ori"]]
        pos = np.array([[p[k] for k in ("x", "y", "z")] for p in positions], dtype=float)
        quat = np.array([[q[k] for k in ("x", "y", "z", "w")] for q in quats], dtype=float)
        rotation = Rotation.from_quat(quat)
        result[f"{hand}_pos"] = (pos + rotation.apply(offsets[hand])).astype(np.float32)
        result[f"{hand}_rot"] = rotation.as_rotvec().astype(np.float32)
        result[f"{hand}_gripper"] = df[f"{hand}_gripper"].to_numpy(dtype=np.float32)
        result[f"{hand}_offset"] = np.asarray(offsets[hand], dtype=np.float64)
    if not all(np.isfinite(v).all() for v in result.values() if v.dtype.kind != "U"):
        raise ValueError(f"non-finite tracker data: {csv_path}")
    result.update(hand_jump_flags(result))
    return result


def prepare(release: Path, output: Path, landmarks: Path | None = None,
            raw_dir: Path | None = None, grasp_csv: Path | None = None) -> dict:
    if output.resolve() == release.resolve() or release.resolve() in output.resolve().parents:
        raise ValueError("annotations output must be outside the staged release")
    takes = dev_takes(release)
    report = {"landmarks_written": [], "hands_written": [], "hands_flagged": [], "unmatched": [], "unusable": []}
    if landmarks:
        for take, record in json.loads(landmarks.read_text()).items():
            if not record.get("usable", False):
                report["unusable"].append(take)
                continue
            if take not in takes:
                report["unmatched"].append(take)
                continue
            values = {name: {"xyz": xyz, "visible": bool(record.get("visible", {}).get(name, False))}
                      for name, xyz in record["landmarks_world"].items()}
            path = output / "landmarks" / f"{takes[take]}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(path)
            path.write_text(json.dumps(values, indent=2) + "\n")
            report["landmarks_written"].append(take)
    if raw_dir:
        if grasp_csv is None:
            raise ValueError("--grasp-csv is required to derive fingertip positions")
        offsets = tracker_offsets(grasp_csv)
        if any(not np.isfinite(offsets[h]).all() for h in ("left", "right")):
            raise ValueError("could not calculate finite fingertip offsets")
        for csv_path in sorted(raw_dir.glob("*/bag/tracker_total_zed_modified.csv")):
            take = csv_path.parent.parent.name
            if take not in takes:
                report["unmatched"].append(take)
                continue
            track = hand_tracks(csv_path, offsets)
            path = output / "hands" / f"{takes[take]}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(path)
            np.savez_compressed(path, **track)
            report["hands_written"].append(take)
            if not track["hand_qc_passed"].item():
                report["hands_flagged"].append(take)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--landmarks", type=Path)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--grasp-csv", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.release, args.output, args.landmarks, args.raw_dir, args.grasp_csv), indent=2))


if __name__ == "__main__":
    main()
