"""What happens in each grasp of the clean human demos (simulator frame)."""

from pathlib import Path

import numpy as np
from interfaces.loaders import load_demo

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"

D = REPO / "data"
KW = {
    "prod_dir": D / "warehouse/releases/prod-v1",
    "annotations_dir": D / "warehouse-annotations-v3",
    "frame": "sim",
}
for e in ["0033", "0041", "0046", "0047", "0062", "0146", "0147"]:
    d = load_demo("fold_tshirt_basic", episode_id=f"ep_flatnfold_{e}", **KW)
    t = d.hands["left"].t
    print(f"== {e}  ({t[-1]:.0f}s)")
    for h in ("left", "right"):
        p, g = d.hands[h].pos, d.hands[h].gripper >= 0.5
        on = np.flatnonzero(np.diff(g.astype(int)) == 1) + 1
        off = np.flatnonzero(np.diff(g.astype(int)) == -1) + 1
        segs = []
        for a in on:
            b = next((x for x in off if x > a), len(g) - 1)
            seg = p[a : b + 1]
            segs.append(
                f"[{t[a]:4.1f}-{t[b]:4.1f}s maxZ {seg[:, 2].max() * 100:3.0f}cm move {np.linalg.norm(seg[-1, :2] - seg[0, :2]) * 100:3.0f}cm]"
            )
        print(f"  {h:5s}", " ".join(segs))
