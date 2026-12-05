"""Check the human-hands-v3 demos that have landmarks: QC flags, our own jump recount, length, size."""

from pathlib import Path

import numpy as np
from interfaces.loaders import load_demo

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"

D = REPO / "data"
ANN = D / "warehouse-annotations-v3"
REL = D / "warehouse/releases/prod-v1"
CLEAN = {"0033", "0041", "0046", "0047", "0062", "0146", "0147"}
lms = sorted(p.stem for p in (ANN / "landmarks").glob("*.json"))
print(
    f"{'episode':18s} vidushi_qc our_max_jump  points  secs  span_xyz(m)          grasps_L/R  landmarks  in_7"
)
for ep in lms:
    z = np.load(ANN / "hands" / f"{ep}.npz")
    qc = bool(z["hand_qc_passed"]) if "hand_qc_passed" in z.files else None
    jump = max(
        np.linalg.norm(np.diff(z[f"{h}_pos"], axis=0), axis=1).max() for h in ("left", "right")
    )
    d = load_demo("fold_tshirt_basic", episode_id=ep, prod_dir=REL, annotations_dir=ANN)
    L, R = d.hands["left"], d.hands["right"]
    p = np.concatenate([L.pos, R.pos])
    g = [int((np.diff((h.gripper > 0.5).astype(int)) == 1).sum()) for h in (L, R)]
    vis = sum(lm.visible for lm in d.frames[0].landmarks.values())
    print(
        f"{ep:18s} {qc!s:10s} {jump:8.2f} m  {len(L.t):6d}  {L.t[-1]:4.0f}  {np.ptp(p, 0).round(2)!s:20s} {g[0]:3d}/{g[1]:<3d}     {vis}/{len(d.frames[0].landmarks)}       {'YES' if ep[-4:] in CLEAN else ''}"
    )
print("keys in a v3 hand file:", sorted(np.load(ANN / "hands" / f"{lms[0]}.npz").files))
