import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"
D = REPO / "data"
ANN = D / "warehouse-annotations"
REL = D / "warehouse/releases/prod-v1"
ep = pq.read_table(REL / "catalog/episode.parquet").to_pandas().set_index("episode_id")
lm = json.loads((REPO / "ditto_baseline" / "results" / "landmarks.json").read_text())
print(
    "landmarks.json takes:", len(lm), "| usable:", sum(bool(r.get("usable")) for r in lm.values())
)
print("  usable takes:", [k for k, r in lm.items() if r.get("usable")])
bad = []
for f in sorted((ANN / "hands").glob("*.npz")):
    z = np.load(f)
    worst = 0
    frac = 0
    for h in ("left", "right"):
        p = z[f"{h}_pos"]
        s = np.linalg.norm(np.diff(p, axis=0), axis=1)
        worst = max(worst, s.max())
        frac = max(frac, (s > 0.25).mean())
    if worst > 0.25:
        bad.append((f.stem, round(float(worst), 2), round(float(frac) * 100, 1)))
print(f"hand files with a step > 0.25 m: {len(bad)} of {len(list((ANN / 'hands').glob('*.npz')))}")
for b in bad[:40]:
    print(
        "  ",
        b[0],
        "worst step",
        b[1],
        "m,",
        b[2],
        "% of steps",
        "| release qc_passed:",
        ep.loc[b[0], "qc_passed"] if b[0] in ep.index else "?",
    )
for e in [
    "ep_flatnfold_0035",
    "ep_flatnfold_0037",
    "ep_flatnfold_0038",
    "ep_flatnfold_0039",
    "ep_flatnfold_0040",
]:
    print(
        e,
        "qc_passed",
        ep.loc[e, "qc_passed"],
        "procedure",
        ep.loc[e, "procedure_id"],
        "raw",
        ep.loc[e, "raw_id"],
    )
