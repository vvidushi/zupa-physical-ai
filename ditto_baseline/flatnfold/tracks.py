"""Flat'n'Fold human hand tracks -> data/processed/flatnfold/<take>.npz.

Reads only the hand-tracker CSV of each take (tracker_total_zed_modified.csv):
per camera frame, left/right tracker position (m) and a 0/1 gripper. The trackers
sit on the back of the hand; mapping.py moves them to the pinch point.

This is the DITTO experiment's own loader. The team-wide Flat'n'Fold ingest into
the shared schema is scripts/ingest_flatnfold.py (still a Phase 2 stub).

    PYTHONPATH=. python ditto_baseline/flatnfold/tracks.py [raw_dir] [out_dir]
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/flatnfold/human_sstshirt")
OUT = Path("data/processed/flatnfold")


def _xyz(col: pd.Series) -> np.ndarray:
    return np.array([[(d := ast.literal_eval(s))["x"], d["y"], d["z"]] for s in col], float)


def load_take(csv: Path) -> dict[str, np.ndarray]:
    df = pd.read_csv(csv)
    return {
        "t": (df["time"].to_numpy(np.int64) - df["time"].iloc[0]) / 1e9,   # seconds
        "left_pos": _xyz(df["left_pos"]), "left_grip": df["left_gripper"].to_numpy(float),
        "right_pos": _xyz(df["right_pos"]), "right_grip": df["right_gripper"].to_numpy(float),
    }


def grasps(grip: np.ndarray, min_len: int = 2) -> list[tuple[int, int]]:
    """(start, end) frame index of each closed-gripper run."""
    closed = np.concatenate([[0], (grip >= 0.5).astype(int), [0]])
    edges = np.flatnonzero(np.diff(closed))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_len]


def main(raw: Path = RAW, out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for csv in sorted(raw.glob("*/bag/tracker_total_zed_modified.csv")):
        take = csv.parts[-3]
        d = load_take(csv)
        np.savez(out / f"{take}.npz", **d)
        gl, gr = grasps(d["left_grip"]), grasps(d["right_grip"])
        print(f"{take}: {len(d['t'])} frames, {d['t'][-1]:.1f}s, grasps L={len(gl)} R={len(gr)}")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:3]))
