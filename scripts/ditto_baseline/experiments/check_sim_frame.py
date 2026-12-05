"""Real-data check of load_demo(frame="sim") on the 7 clean human demos."""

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
CLEAN = ["0033", "0041", "0046", "0047", "0062", "0146", "0147"]
print("sim standard shirt: centre (-0.01, 0.06), width 0.257, height 0.475, table z = 0")
for e in CLEAN:
    d = load_demo("fold_tshirt_basic", episode_id=f"ep_flatnfold_{e}", **KW)
    lm = {k: v.xyz for k, v in d.landmarks.items()}
    P = np.array(list(lm.values()))
    w = np.linalg.norm(lm["hem_R"] - lm["hem_L"])
    h = np.linalg.norm(lm["collar"] - (lm["hem_L"] + lm["hem_R"]) / 2)
    hands = np.concatenate([d.hands[k].pos for k in ("left", "right")])
    on = [
        d.hands[k].pos[np.where(np.diff((d.hands[k].gripper > 0.5).astype(int)) == 1)[0] + 1, 2]
        for k in ("left", "right")
    ]
    on = np.concatenate(on)
    steps = max(
        np.linalg.norm(np.diff(d.hands[k].pos, axis=0), axis=1).max() for k in ("left", "right")
    )
    print(
        f"{e}: landmark z {P[:, 2].min() * 100:+.1f}..{P[:, 2].max() * 100:+.1f} cm | centre {P[:, :2].mean(0).round(2)} | "
        f"width {w:.2f} height {h:.2f} | hands z min {hands[:, 2].min() * 100:+.1f} cm, grasp z median {np.median(on) * 100:.1f} cm | "
        f"biggest step {steps * 100:.1f} cm"
    )
