"""Measure the Flat'n'Fold tracker frame: table height and tilt, shirt position, orientation and size."""

import json
from pathlib import Path

import numpy as np
from envs import make_env

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"

ANN = REPO / "data" / "warehouse-annotations-v3"


def body(lm):
    p = {k: np.asarray(v, float) for k, v in lm.items()}
    width = np.linalg.norm(p["hem_R"] - p["hem_L"])
    height = np.linalg.norm(p["collar"] - (p["hem_L"] + p["hem_R"]) / 2)
    return width, height, p["collar"] - (p["hem_L"] + p["hem_R"]) / 2


rows, allpts = [], []
for f in sorted((ANN / "landmarks").glob("*.json")):
    raw = json.loads(f.read_text())
    lm = {k: v["xyz"] for k, v in raw.items()}
    pts = np.array(list(lm.values()))
    allpts.append(pts)
    w, h, up = body(lm)
    ang = np.degrees(
        np.arctan2(-up[2], up[0])
    )  # collar direction in the table plane, after (x,y,z)->(x,-z,y)
    rows.append(
        (f.stem, pts[:, 1].mean(), pts[:, 1].std(), pts[:, 0].mean(), pts[:, 2].mean(), w, h, ang)
    )
    print(
        f"{f.stem}: table y {pts[:, 1].mean():.3f} (spread {pts[:, 1].std() * 100:.1f} cm)  centre x {pts[:, 0].mean():.2f} z {pts[:, 2].mean():.2f}  width {w:.2f} height {h:.2f}  collar dir {ang:.0f} deg"
    )
a = np.array([r[1:] for r in rows])
print(
    f"\nACROSS 17: table y median {np.median(a[:, 0]):.3f} (min {a[:, 0].min():.3f} max {a[:, 0].max():.3f}) | centre x {a[:, 2].mean():.2f}±{a[:, 2].std():.2f} z {a[:, 3].mean():.2f}±{a[:, 3].std():.2f} | width {a[:, 4].mean():.2f}±{a[:, 4].std():.2f} height {a[:, 5].mean():.2f}±{a[:, 5].std():.2f} | collar dir {a[:, 6].mean():.0f}±{a[:, 6].std():.0f} deg"
)
P = np.concatenate(allpts)
c = P.mean(0)
n = np.linalg.svd(P - c)[2][-1]
n *= np.sign(n[1])
print(
    "table plane normal (all landmarks):",
    n.round(3),
    f"tilt from y-axis: {np.degrees(np.arccos(abs(n[1]))):.1f} deg",
)
# fingertip heights at grasp (should be near table)
gy = []
for f in sorted((ANN / "hands").glob("*.npz")):
    z = np.load(f)
    if not bool(z["hand_qc_passed"]):
        continue
    for h in ("left", "right"):
        g = z[f"{h}_gripper"] > 0.5
        on = np.where(np.diff(g.astype(int)) == 1)[0] + 1
        gy += list(z[f"{h}_pos"][on, 1])
gy = np.array(gy)
lo, hi = np.percentile(gy, [10, 90])
print(
    f"fingertip y at grasp onset (QC-passed demos): median {np.median(gy):.3f}, 10-90%: {lo:.3f}..{hi:.3f}, n={len(gy)}"
)
# simulator standard shirt
env = make_env("grid")
for seed in range(3):
    obs = env.reset(procedure_id="fold_tshirt_basic", level="L0", seed=seed)
    lm = {k: v.xyz for k, v in obs.landmarks.items()}
    w, h, up = body(lm)
    pts = np.array(list(lm.values()))
    print(
        f"sim L0 seed {seed}: z {pts[:, 2].mean():.3f}  centre {pts[:, :2].mean(0).round(3)}  width {w:.3f} height {h:.3f} collar dir {np.degrees(np.arctan2(up[1], up[0])):.0f} deg"
    )
