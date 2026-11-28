"""Compare a paper-protocol DITTO run (pairs.jsonl) with Table II of the paper.

Usage: python ditto_baseline/analyze_paper_protocol.py <run>/results/pairs.jsonl

pairs.jsonl is written by evaluate_paper_protocol.py: one record per
(demo, live, method) comparison with both the paper's per-timestep metric
("old_*") and upstream's closest-point metric ("new_*").

Note: trying many aggregations and keeping the closest one is a forking-paths
search. The table printed here is exploratory, not a confirmation.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

PAPER = {  # Table II, Heppert et al. 2024 (arXiv:2403.15203v2): (rotation rad, translation m)
    "loftr_ransac": (0.2226, 0.0387),        # LoFTR, no CNOS (the 298-66 target)
    "cnos_loftr_ransac": (0.2417, 0.0437),   # LoFTR + CNOS
    "flow_ransac": (0.2243, 0.0401),         # RAFT, no CNOS (assumed mapping)
    "cnos_flow_ransac": (0.2288, 0.0441),    # RAFT + CNOS (assumed mapping)
}
HOWS = ["pooled mean", "pooled median", "mean of pair-means", "median of pair-means",
        "mean of task-means", "mean of demo-means"]


def task(path: str) -> str:
    t = path.split("/")[-2]
    return "tennisball_cup" if t.startswith("tennisball_cup") else t


def agg(sel, kr, kt, how):
    def pool(k):
        return [x for r in sel for x in r[k]]

    def pair(k):
        return [float(np.mean(r[k])) for r in sel]
    if how == "pooled mean":
        return np.mean(pool(kr)), np.mean(pool(kt))
    if how == "pooled median":
        return np.median(pool(kr)), np.median(pool(kt))
    if how == "mean of pair-means":
        return np.mean(pair(kr)), np.mean(pair(kt))
    if how == "median of pair-means":
        return np.median(pair(kr)), np.median(pair(kt))
    key = (lambda r: task(r["demo"])) if how == "mean of task-means" else (lambda r: r["demo"])
    groups = collections.defaultdict(list)
    for r in sel:
        groups[key(r)].append(r)
    return (np.mean([np.mean([x for r in v for x in r[kr]]) for v in groups.values()]),
            np.mean([np.mean([x for r in v for x in r[kt]]) for v in groups.values()]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pairs", type=Path)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.pairs.open()]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["method"]].append(r)
    print(f"records: {len(rows)} | comparisons per method: {len(by['loftr_ransac'])}")

    print("\n== LoFTR (no CNOS) by metric and aggregation; paper 0.2226 rad / 0.0387 m ==")
    print(f"{'metric':6s} {'aggregation':22s} {'rot':>7s} {'trans':>7s}   ratio to paper over 4 methods (rot | trans)")
    for metric, (kr, kt) in {"paper": ("old_rot", "old_trans"), "new": ("new_rot", "new_trans")}.items():
        for how in HOWS:
            r, t = agg(by["loftr_ransac"], kr, kt, how)
            rr = np.mean([agg(by[m], kr, kt, how)[0] / p[0] for m, p in PAPER.items()])
            tt = np.mean([agg(by[m], kr, kt, how)[1] / p[1] for m, p in PAPER.items()])
            print(f"{metric:6s} {how:22s} {r:7.4f} {t:7.4f}   {rr:5.2f} | {tt:5.2f}")

    print("\n== paper metric, all four paper methods: pooled MEAN and pooled MEDIAN vs paper ==")
    print(f"{'method':20s} {'mean rot':>8s} {'med rot':>8s} {'paper':>7s} | {'mean tr':>8s} {'med tr':>8s} {'paper':>7s}")
    for m, (pr, pt) in PAPER.items():
        mr, mt = agg(by[m], "old_rot", "old_trans", "pooled mean")
        dr, dt = agg(by[m], "old_rot", "old_trans", "pooled median")
        print(f"{m:20s} {mr:8.4f} {dr:8.4f} {pr:7.4f} | {mt:8.4f} {dt:8.4f} {pt:7.4f}")

    rng = np.random.default_rng(0)
    print("\n== pooled median with 95% bootstrap interval over comparisons ==")
    hits = 0
    for m, (pr, pt) in PAPER.items():
        sel = by[m]
        cells = []
        for key, paper in (("old_rot", pr), ("old_trans", pt)):
            boots = [np.median([x for i in rng.integers(0, len(sel), len(sel)) for x in sel[i][key]])
                     for _ in range(1000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            inside = bool(lo <= paper <= hi)
            hits += int(inside)
            cells.append(f"{np.median([x for r in sel for x in r[key]]):.4f} [{lo:.3f},{hi:.3f}] paper {paper} inside={inside}")
        print(f"{m:20s} rot {cells[0]}\n{'':20s} trans {cells[1]}")
    print(f"paper values inside our 95% interval: {hits} of 8")

    print("\n== LoFTR, paper metric, per task (pooled mean) ==")
    groups = collections.defaultdict(list)
    for r in by["loftr_ransac"]:
        groups[task(r["demo"])].append(r)
    print(f"{'task':28s} {'rot':>7s} {'trans':>7s} {'pairs':>6s}")
    for t, v in sorted(groups.items(), key=lambda kv: -np.mean([x for r in kv[1] for x in r["old_trans"]])):
        print(f"{t:28s} {np.mean([x for r in v for x in r['old_rot']]):7.3f} "
              f"{np.mean([x for r in v for x in r['old_trans']]):7.3f} {len(v):6d}")
    rot = np.array([x for r in by["loftr_ransac"] for x in r["old_rot"]])
    print(f"\nLoFTR paper-metric rotation > 1 rad: {float((rot > 1).mean()):.3f} of timesteps")


if __name__ == "__main__":
    main()
