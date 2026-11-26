"""Named t-shirt landmarks from a Flat'n'Fold grasp-point scan of the flat shirt.

The names and their places on the outline match the t-shirt in the simulator
(zupa/envs/garments.py): sleeve cuffs are the far left and right points, hem_L/R the
bottom corners of the body, shoulder_L/R the top of the body's side edges, collar
the top middle (neck hole), centerline the middle of the body. "L" is image-left
when the shirt is seen from above with the collar at the top, as in cam_top.

Frames: scans and hand trackers share one frame (checked: hands sit on the cloth at
each grasp). That frame's table is not axis-aligned, so the table plane is fitted
from the flat-shirt scan itself and everything is expressed in a shirt frame:
    u  left -> right,   v  hem -> collar,   n  table normal, up
The hem side is where both hands grasp at the start of the half fold.

    python ditto_baseline/flatnfold/landmarks.py [--out DIR]
"""
from __future__ import annotations

import argparse
import glob
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ditto_baseline.flatnfold.tracks import grasps, load_take

RAW = Path("data/raw/flatnfold")
NAMES = ("collar", "shoulder_L", "shoulder_R", "sleeve_L_cuff", "sleeve_R_cuff",
         "hem_L", "hem_R", "centerline")
BAND = 0.015          # metres: "near the edge / near this line"
OUTLIER = 0.6         # metres from the median: dropped as not-shirt
PLANE_TOL = 0.015     # metres: a scan point this close to the fitted table plane is flat cloth
SLEEVE_OUT = 0.03     # metres a cuff must stick out past the body edge to count as a visible sleeve
BODY_W = (0.30, 0.60)  # metres: plausible flat body width (hem corner to hem corner) of an adult t-shirt
BODY_H = (0.45, 0.80)  # metres: plausible hem-to-collar height


def load_pcd(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    i = raw.index(b"DATA binary\n") + len(b"DATA binary\n")
    return np.frombuffer(raw[i:], dtype=np.float32).reshape(-1, 4)[:, :3].astype(float)


@dataclass
class ShirtFrame:
    origin: np.ndarray      # (3,) on the table, under the shirt's centroid
    R: np.ndarray           # (3, 3) rows: u (right), v (hem -> collar), n (up)

    def to_shirt(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x) - self.origin) @ self.R.T

    def to_world(self, q: np.ndarray) -> np.ndarray:
        return np.asarray(q) @ self.R + self.origin


@dataclass
class TakeData:
    take: str
    t0: int                                  # first tracker timestamp, ns
    track: dict[str, np.ndarray]             # load_take output
    events: list[tuple[int, int, str]]       # (start, end, "L"/"R"/"L+R"), frame indices
    scans: list[tuple[float, Path]]          # (seconds from t0, file)


def load(take: str, raw: Path = RAW) -> TakeData:
    csv = raw / "human_sstshirt" / take / "bag" / "tracker_total_zed_modified.csv"
    d = load_take(csv)
    t0 = int(pd.read_csv(csv, usecols=["time"])["time"].iloc[0])
    ev = sorted((a, b, h[0].upper()) for h in ("left", "right") for a, b in grasps(d[f"{h}_grip"]))
    merged: list[list] = []
    for a, b, h in ev:                       # same start and end within 3 frames = one two-hand grasp
        if merged and abs(merged[-1][0] - a) <= 3 and abs(merged[-1][1] - b) <= 3:
            merged[-1][2] = "L+R"
        else:
            merged.append([a, b, h])
    scans = sorted(((int(p.stem) - t0) / 1e9, p)
                   for p in map(Path, glob.glob(str(raw / "grasp_clouds" / take / "*.pcd"))))
    return TakeData(take, t0, d, [tuple(m) for m in merged], scans)


def flat_scan(td: TakeData) -> tuple[float, Path]:
    """The last scan before the first one-hand grasp: the shirt laid flat, sides not yet folded."""
    # skip the shake-out: the first one-hand grasp after the opening two-hand grasp
    opening_end = td.events[0][1]
    first_one = next(a for a, b, h in td.events if h != "L+R" and a > opening_end)
    t_first = td.track["t"][first_one]
    before = [s for s in td.scans if s[0] < t_first]
    return before[-1]


def hem_hands(td: TakeData) -> np.ndarray:
    """Mean hand position when both hands grasp for the half fold (they hold the hem)."""
    opening_end = td.events[0][1]
    a = next(a for a, b, h in td.events if h == "L+R" and a > opening_end)
    return (td.track["left_pos"][a] + td.track["right_pos"][a]) / 2


def table_plane(cloud: np.ndarray, iters: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """RANSAC plane through the flat cloth; returns (inlier points, unit normal).

    The masks also catch the demonstrator's arms and dark t-shirt, which pull a
    plain least-squares fit off the table.
    """
    rng = np.random.default_rng(seed)
    c = np.median(cloud, axis=0)
    pts = cloud[np.linalg.norm(cloud - c, axis=1) < OUTLIER]
    best = np.zeros(len(pts), dtype=bool)
    for _ in range(iters):
        a, b, d = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, d - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((pts - a) @ n) < PLANE_TOL
        if inl.sum() > best.sum():
            best = inl
    flat = pts[best]
    _, _, vt = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)
    return flat, vt[2]


def shirt_frame(flat: np.ndarray, n: np.ndarray, hem: np.ndarray, hands: np.ndarray) -> ShirtFrame:
    c = flat.mean(axis=0)
    if np.mean((hands - c) @ n) < 0:          # hands are above the table
        n = -n
    v = c - hem
    v -= (v @ n) * n
    v /= np.linalg.norm(v)
    u = np.cross(v, n)                         # right-handed: u x v = n
    return ShirtFrame(origin=c, R=np.stack([u, v, n]))     # c: centre of the flat shirt, on the table


def extract(cloud: np.ndarray, frame: ShirtFrame) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    """Named landmarks as shirt-frame (u, v, n) points snapped to the nearest scan point, and visibility.

    A sleeve that does not stick out past the body (folded under in some takes) is
    marked not visible, as the simulator does for a hidden landmark.
    """
    q = frame.to_shirt(cloud)
    q = q[np.linalg.norm(q[:, :2] - np.median(q[:, :2], axis=0), axis=1) < OUTLIER]
    u, v = q[:, 0], q[:, 1]

    def snap(pu: float, pv: float) -> np.ndarray:
        return q[np.argmin((u - pu) ** 2 + (v - pv) ** 2)]

    def extreme(mask: np.ndarray, key: np.ndarray, lowest: bool) -> np.ndarray:
        k = key[mask]
        edge = k <= k.min() + BAND if lowest else k >= k.max() - BAND
        return q[mask][edge].mean(axis=0)

    every = np.ones(len(q), dtype=bool)
    lm = {"sleeve_L_cuff": extreme(every, u, lowest=True),
          "sleeve_R_cuff": extreme(every, u, lowest=False)}
    # hem corners: farthest toward bottom-left / bottom-right (a tilted hem has no clean "lowest band";
    # weighting "down" twice as much keeps the sleeves, which stick out sideways higher up, from winning)
    lm["hem_L"] = q[np.argmax(-0.5 * u - v)]
    lm["hem_R"] = q[np.argmax(0.5 * u - v)]
    mid_u = (lm["hem_L"][0] + lm["hem_R"][0]) / 2
    lm["collar"] = extreme(np.abs(u - mid_u) < BAND, v, lowest=False)
    for side in ("L", "R"):                    # top of the body's side edge: above the hem corner, collar height
        lm[f"shoulder_{side}"] = snap(lm[f"hem_{side}"][0], lm["collar"][1])
    lm["centerline"] = snap(mid_u, (lm["hem_L"][1] + lm["collar"][1]) / 2)
    for k in ("sleeve_L_cuff", "sleeve_R_cuff", "hem_L", "hem_R", "shoulder_L", "shoulder_R", "collar"):
        lm[k] = snap(lm[k][0], lm[k][1])
    visible = {k: True for k in lm}
    visible["sleeve_L_cuff"] = (lm["hem_L"][0] - lm["sleeve_L_cuff"][0] > SLEEVE_OUT
                                and lm["sleeve_L_cuff"][1] > lm["centerline"][1])
    visible["sleeve_R_cuff"] = (lm["sleeve_R_cuff"][0] - lm["hem_R"][0] > SLEEVE_OUT
                                and lm["sleeve_R_cuff"][1] > lm["centerline"][1])
    return lm, visible


def take_landmarks(take: str, raw: Path = RAW) -> dict:
    td = load(take, raw)
    t_scan, path = flat_scan(td)
    cloud = load_pcd(path)
    flat, n = table_plane(cloud)
    hands = np.concatenate([td.track["left_pos"], td.track["right_pos"]])
    frame = shirt_frame(flat, n, hem_hands(td), hands)
    lm, visible = extract(flat, frame)
    # handedness check: at the half-fold grasp the right hand must be on the +u side
    opening_end = td.events[0][1]
    a = next(a for a, b, h in td.events if h == "L+R" and a > opening_end)
    du = (frame.to_shirt(td.track["right_pos"][a]) - frame.to_shirt(td.track["left_pos"][a]))[0]
    opening = td.track["t"][td.events[0][1]]
    width = lm["hem_R"][0] - lm["hem_L"][0]
    height = lm["collar"][1] - (lm["hem_L"][1] + lm["hem_R"][1]) / 2
    flat_ok = t_scan > opening                   # taken after the shake-out ended
    return {"take": take, "scan": path.name, "scan_t": t_scan, "frame": frame,
            "cloud": cloud, "flat": flat, "lm_shirt": lm, "visible": visible,
            "flat_scan": flat_ok, "right_hand_du": du,
            "usable": bool(flat_ok and du > 0 and BODY_W[0] <= width <= BODY_W[1]
                           and BODY_H[0] <= height <= BODY_H[1]),
            "lm_world": {k: frame.to_world(p) for k, p in lm.items()}}


def plot(results: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, (len(results) + 1) // 2, figsize=(4.2 * ((len(results) + 1) // 2), 9))
    for ax, r in zip(axes.ravel(), results):
        q = r["frame"].to_shirt(r["flat"])
        ax.scatter(q[::3, 0], q[::3, 1], s=0.3, c="0.6")
        for k, p in r["lm_shirt"].items():
            col = "red" if k.endswith("R") or "_R_" in k else "blue" if k.endswith("L") or "_L_" in k else "black"
            vis = r["visible"][k]
            ax.scatter(p[0], p[1], s=40, facecolors=col if vis else "none", edgecolors=col)
            ax.annotate(k if vis else f"{k} (hidden)", (p[0], p[1]), fontsize=7, xytext=(3, 3),
                        textcoords="offset points")
        flag = "" if r["usable"] else ("  NO FLAT SCAN" if not r["flat_scan"] else "  NOT USABLE")
        ax.set_title(f"{r['take'].replace('z2_daily_sstshirt_', '')}  scan t={r['scan_t']:.1f}s{flag}",
                     fontsize=9, color="black" if r["usable"] else "red")
        ax.set_aspect("equal")
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(-0.5, 0.5)
    for ax in axes.ravel()[len(results):]:
        ax.axis("off")
    fig.suptitle("Flat shirt scans in the shirt frame (collar up, L = blue, R = red)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=80)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("ditto_baseline/results/flatnfold"))
    args = ap.parse_args()
    takes = sorted(p.name for p in (RAW / "human_sstshirt").iterdir() if p.is_dir())
    results = [take_landmarks(t) for t in takes]
    plot(results, args.out / "figures" / "landmarks.png")
    (args.out / "landmarks.json").write_text(json.dumps(
        {r["take"]: {"scan": r["scan"], "scan_t": round(float(r["scan_t"]), 3),
                     "flat_scan": bool(r["flat_scan"]), "usable": r["usable"],
                     "landmarks_world": {k: np.round(p, 4).tolist() for k, p in r["lm_world"].items()},
                     "visible": {k: bool(v) for k, v in r["visible"].items()}}
         for r in results}, indent=1))
    for r in results:
        lm = r["lm_shirt"]
        hidden = [k for k, v in r["visible"].items() if not v]
        print(f"{r['take']}: USABLE {r['usable']}, flat scan {r['flat_scan']}, plane points {len(r['flat'])}/{len(r['cloud'])}, "
              f"body {lm['hem_R'][0] - lm['hem_L'][0]:.2f} m wide, "
              f"{lm['collar'][1] - (lm['hem_L'][1] + lm['hem_R'][1]) / 2:.2f} m tall, "
              f"right hand on +u side: {r['right_hand_du'] > 0} ({r['right_hand_du']:+.2f} m), hidden {hidden}")
    print(f"wrote {args.out}/figures/landmarks.png and {args.out}/landmarks.json")


if __name__ == "__main__":
    main()
