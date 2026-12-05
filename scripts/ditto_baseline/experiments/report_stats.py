"""Per-procedure / per-level numbers from the saved results, for the report."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"

R = RESULTS


def load(step, model):
    return list(csv.DictReader(Path(R / step / model / "results.csv").read_text().splitlines()))


rows = load("step2_alignment", "ditto")
print("columns:", list(rows[0]))


def table(step, models, key="procedure", pert=None):
    out = defaultdict(dict)
    for m in models:
        for r in load(step, m):
            if pert is not None and r.get("perturbation", "none") not in (pert,):
                continue
            out[r[key]].setdefault(m, []).append(r["success"] == "True")
    print(f"\n== {step} by {key}" + (f" (perturbation={pert})" if pert else ""))
    print("| " + key + " | " + " | ".join(models) + " |")
    for k in sorted(out):
        print(f"| {k} | " + " | ".join(f"{sum(out[k][m])}/{len(out[k][m])}" for m in models) + " |")


table("step2_alignment", ["ditto", "ditto_no_align", "scripted"])
table("step3b_size_correction", ["ditto", "ditto_scale", "scripted"])
# IoU / landmark error per level for step 2
print("\n== step2 mean IoU and median landmark error by level")
for m in ["ditto", "ditto_no_align", "scripted"]:
    by = defaultdict(list)
    for r in load("step2_alignment", m):
        by[r["level"]].append(
            (
                float(r["final_iou"]),
                float(r["landmark_err_m"]) if r["landmark_err_m"] not in ("", "inf") else np.inf,
            )
        )
    print(
        m,
        {
            lv: (round(np.mean([a for a, _ in v]), 3), round(100 * np.median([b for _, b in v]), 1))
            for lv, v in sorted(by.items())
        },
    )
# step4b per perturbation per procedure
print("\n== step4b by perturbation x procedure (ditto / scripted)")
by = defaultdict(lambda: defaultdict(list))
for m in ["ditto", "scripted"]:
    for r in load("step4b_perturbations_after_fix", m):
        by[(r["perturbation"] or "none", r["procedure"])][m].append(r["success"] == "True")
perts = sorted({k[0] for k in by})
procs = sorted({k[1] for k in by})
print("| procedure | " + " | ".join(perts) + " |")
for p in procs:
    print(
        f"| {p} | "
        + " | ".join(f"{sum(by[(q, p)]['ditto'])}/{sum(by[(q, p)]['scripted'])}" for q in perts)
        + " |"
    )
# human demos: per level IoU for ditto / ditto_scale / ditto_affine
print("\n== human demos: mean IoU by level")
for step, ms in (
    ("step5_human_demos", ["ditto", "ditto_scale", "ditto_simdemo", "scripted"]),
    ("step5b_human_demos_affine", ["ditto_affine", "ditto_affine_simdemo"]),
):
    rs = list(csv.DictReader(Path(R / step / "results.csv").read_text().splitlines()))
    for m in ms:
        sub = [r for r in rs if r["model"] == m]
        print(
            step,
            m,
            {
                lv: round(np.mean([float(r["final_iou"]) for r in sub if r["level"] == lv]), 3)
                for lv in ("L0", "L1", "L2", "L3")
            },
            "max IoU",
            max(float(r["final_iou"]) for r in sub),
            "n",
            len(sub),
        )
