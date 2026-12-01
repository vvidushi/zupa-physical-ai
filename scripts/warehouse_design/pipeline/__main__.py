"""CLI: python -m warehouse_design.pipeline --help"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from warehouse_design.pipeline.run import run_pipeline
from warehouse_design.pipeline.sources import SOURCE_NAMES, make_source

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m warehouse_design.pipeline",
                                 description="Staged, rerunnable warehouse pipeline (local disk).")
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "data" / "processed" / "gpu_warehouse",
                    help="warehouse root (ledger/, curated/, releases/, evaluation/, cache/)")
    ap.add_argument("--cache", type=Path, help="listing cache (default: <root>/cache)")
    ap.add_argument("--sources", nargs="+", choices=SOURCE_NAMES, default=list(SOURCE_NAMES))
    ap.add_argument("--release", default="gpu-v1")
    ap.add_argument("--keyframes", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-batches", type=int, help="stop after this many batches (trial runs)")
    ap.add_argument("--limit", type=int, help="only the first N episodes of each source (trial runs)")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--flatnfold-kinds", nargs="+", choices=("human", "robot"), default=["human", "robot"])
    ap.add_argument("--sim-episodes", type=int, default=1000)
    ap.add_argument("--sim-level", choices=("L0", "L1", "L2", "L3"), default="L2")
    ap.add_argument("--sim-max-steps", type=int, default=200)
    ap.add_argument("--recheck", action="store_true",
                    help="re-fetch known episodes and reprocess only those whose raw bytes changed")
    ap.add_argument("--replace-release", action="store_true",
                    help="rebuild an existing release id whose content changed")
    ap.add_argument("--no-release", action="store_true", help="stage only; don't build the gold release")
    a = ap.parse_args(argv)

    kw = {"flatnfold": {"kinds": a.flatnfold_kinds, "keyframes": a.keyframes, "depth": not a.no_depth},
          "vrfolding": {"keyframes": a.keyframes},
          "agilex": {"keyframes": a.keyframes},
          "sim": {"n_episodes": a.sim_episodes, "level": a.sim_level, "keyframes": a.keyframes,
                  "depth": not a.no_depth, "max_steps": a.sim_max_steps}}
    sources = [make_source(n, **kw[n]) for n in a.sources]
    res = run_pipeline(a.root, sources, a.release, batch_size=a.batch_size, max_batches=a.max_batches,
                       limit=a.limit, keyframes=a.keyframes, recheck=a.recheck,
                       replace_release=a.replace_release, build_release=not a.no_release, cache=a.cache)

    print(f"\n=== run {res.run_id}: {res.status} in {res.seconds}s ===")
    for s, c in sorted(res.counts.items()):
        print(f"  {s:10s} this run: " + ", ".join(f"{k}={c.get(k, 0)}" for k in
                                                ("accepted", "quarantined", "deferred", "unchanged")))
    for s, g in sorted(res.gates.items()):
        print(f"  gate {s:10s} {g['accepted']}/{g['total']} = {g['rate']:.0%} {'PASS' if g['pass'] else 'FAIL'}")
    for st, c in sorted(res.split_counts.items()):
        print(f"  garments {st:24s} " + ", ".join(f"{k}={c.get(k, 0)}" for k in ("train", "val", "test_sealed")))
    print(f"  release: {res.release_status} {res.release_dir or ''}")
    for n in res.notes:
        print(f"  note: {n}")
    if res.quarantined:
        print(f"  quarantined this run ({len(res.quarantined)} reasons), first 10:")
        for rid, why in res.quarantined[:10]:
            print(f"    {rid}: {why}")
    return 0 if res.ok else 2


if __name__ == "__main__":
    sys.exit(main())
