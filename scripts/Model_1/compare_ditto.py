"""Paired comparison of a Model 1 v2 run with DITTO on the same matched trials.

Both CSVs come from ``eval.harness.run_trial`` on identical scenes (procedure,
level, scene seed, perturbation), so each trial is a matched pair. Reports
success per condition, the paired table (both / v2 only / DITTO only /
neither), an exact two-sided McNemar test on the discordant pairs, and a
95% bootstrap interval for the difference in success rate (resampling
scenes, so a scene's six conditions stay together).

Usage:
    python scripts/Model_1/compare_ditto.py --v2 runs/m1_v2/v3/matched/correct.csv \
        --ditto ../m1_ditto_results/ditto/results.csv --out runs/m1_v2/v3/matched/vs_ditto.md
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np


def load(path: Path) -> dict[tuple, bool]:
    with open(path, newline="") as f:
        return {(r["procedure"], r["level"], int(r["seed"]), r["perturbation"]): str(r["success"]) == "True"
                for r in csv.DictReader(f)}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot_diff(keys: list[tuple], a: dict, d: dict, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% interval for rate(a) - rate(d), resampling scenes (procedure, level, seed)."""
    by_scene: dict[tuple, list[tuple]] = defaultdict(list)
    for k in keys:
        by_scene[k[:3]].append(k)
    scenes = list(by_scene)
    diffs = np.array([[a[k] - d[k] for k in by_scene[s]] for s in scenes], dtype=object)
    sums = np.array([sum(x) for x in diffs], float)
    counts = np.array([len(x) for x in diffs], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scenes), (n, len(scenes)))
    stats = sums[idx].sum(1) / counts[idx].sum(1)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def block(title: str, keys: list[tuple], a: dict, d: dict) -> list[str]:
    if not keys:
        return []
    sa, sd = sum(a[k] for k in keys), sum(d[k] for k in keys)
    both = sum(a[k] and d[k] for k in keys)
    only_a = sum(a[k] and not d[k] for k in keys)
    only_d = sum(d[k] and not a[k] for k in keys)
    lo, hi = boot_diff(keys, a, d)
    n = len(keys)
    row = (f"| {title} | {100 * sa / n:.1f}% ({sa}/{n}) | {100 * sd / n:.1f}% ({sd}/{n}) | "
           f"{100 * (sa - sd) / n:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | {both} / {only_a} / {only_d} / "
           f"{n - both - only_a - only_d} | {mcnemar_exact(only_a, only_d):.3g} |")
    return [row]


def report(a: dict, d: dict, name: str = "Model 1 v2") -> str:
    keys = sorted(set(a) & set(d))
    missing = len(set(d) - set(a))
    head = ["| Condition | " + name + " | DITTO | Difference, points [95% CI] "
            + "| both / v2 only / DITTO only / neither | McNemar p |", "|---|---|---|---|---|---|"]
    out = [f"# {name} vs DITTO, matched trials", "",
           f"{len(keys)} paired trials" + (f"; {missing} DITTO trials have no {name} pair and are left out" if missing
                                           else "") + ".", "", "## Overall", ""] + head
    un = [k for k in keys if k[3] == "none"]
    pe = [k for k in keys if k[3] != "none"]
    out += block("No disturbance", un, a, d) + block("Scheduled disturbances", pe, a, d) + block("Combined", keys, a, d)
    out += ["", "## By disturbance", ""] + head
    for p in sorted({k[3] for k in keys}):
        out += block(p, [k for k in keys if k[3] == p], a, d)
    out += ["", "## By level, no disturbance", ""] + head
    for lv in sorted({k[1] for k in un}):
        out += block(lv, [k for k in un if k[1] == lv], a, d)
    out += ["", "## By procedure, no disturbance", ""] + head
    for pid in sorted({k[0] for k in un}):
        out += block(pid, [k for k in un if k[0] == pid], a, d)
    out += ["", "## By procedure, all conditions", ""] + head
    for pid in sorted({k[0] for k in keys}):
        out += block(pid, [k for k in keys if k[0] == pid], a, d)
    note = ("Difference intervals resample scenes (10,000 draws). McNemar is exact, two-sided, on discordant "
            "pairs. Small cells (one procedure, 12 trials) have wide intervals: read them as direction, not proof.")
    out += ["", note]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v2", type=Path, required=True)
    p.add_argument("--ditto", type=Path, required=True)
    p.add_argument("--name", default="Model 1 v2")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    text = report(load(a.v2), load(a.ditto), a.name)
    if a.out:
        a.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
