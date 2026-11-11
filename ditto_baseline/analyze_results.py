"""Break DITTO Table II results down by method, task and error distribution.

Usage: python ditto_baseline/analyze_results.py ditto_baseline/results/<run>/all_results.yaml

Reads a result file produced locally by the authors' evaluation script (their
yaml.dump contains NumPy tags, hence UnsafeLoader; never point this at a
downloaded YAML file).
"""
from __future__ import annotations

import argparse
import collections
import math
from pathlib import Path

import numpy as np
import yaml


def nums(v):
    if isinstance(v, np.ndarray):
        return nums(v.tolist())
    if isinstance(v, (list, tuple)):
        return [x for i in v for x in nums(i)]
    if isinstance(v, (int, float, np.number)) and math.isfinite(float(v)):
        return [float(v)]
    return []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument("--method", default="loftr_ransac")
    args = ap.parse_args()
    with args.results.open() as f:
        runs = yaml.load(f, Loader=yaml.UnsafeLoader)

    methods = sorted({k.split("/")[0] for r in runs.values() for k in r
                      if k.endswith("rotation_error")})
    print(f"== all methods, {len(runs)} episodes ==")
    print(f"{'method':22s} {'rot mean':>9s} {'rot med':>9s} {'trans mean':>11s} {'trans med':>10s} {'n':>6s}")
    for m in methods:
        rot = [x for r in runs.values() for x in nums(r.get(f"{m}/rotation_error", []))]
        tr = [x for r in runs.values() for x in nums(r.get(f"{m}/translation_error", []))]
        print(f"{m:22s} {np.mean(rot):9.4f} {np.median(rot):9.4f} "
              f"{np.mean(tr):11.4f} {np.median(tr):10.4f} {len(rot):6d}")

    m = args.method
    print(f"\n== {m} per task ==")
    by = collections.defaultdict(lambda: ([], []))
    for path, r in runs.items():
        task = "/".join(path.split("/")[-3:-1])
        by[task][0].extend(nums(r.get(f"{m}/rotation_error", [])))
        by[task][1].extend(nums(r.get(f"{m}/translation_error", [])))
    print(f"{'task':50s} {'rot mean':>9s} {'trans mean':>11s} {'n':>6s}")
    for t, (rot, tr) in sorted(by.items(), key=lambda kv: -np.mean(kv[1][0])):
        print(f"{t:50s} {np.mean(rot):9.4f} {np.mean(tr):11.4f} {len(rot):6d}")

    allrot = np.array([x for rot, _ in by.values() for x in rot])
    alltr = np.array([x for _, tr in by.values() for x in tr])
    print(f"\n== {m} distribution ==")
    print("rotation percentiles 10/25/50/75/90/99:", np.round(np.percentile(allrot, [10, 25, 50, 75, 90, 99]), 3))
    print("translation percentiles 10/25/50/75/90/99:", np.round(np.percentile(alltr, [10, 25, 50, 75, 90, 99]), 4))
    print("share of rotation errors > 1.0 rad:", round(float((allrot > 1.0).mean()), 4))
    print("mean rotation excluding > 1.0 rad:", round(float(allrot[allrot <= 1.0].mean()), 4))
    print("mean translation excluding rotation > 1.0 rad:", round(float(alltr[allrot <= 1.0].mean()), 4))


if __name__ == "__main__":
    main()
