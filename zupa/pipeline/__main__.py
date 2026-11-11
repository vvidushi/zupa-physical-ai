"""python -m zupa.pipeline: run the data pipeline end to end. See zupa/pipeline/__init__.py."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from zupa.pipeline.run import SOURCES, run_pipeline


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ZUPA data pipeline: sources -> DuckDB warehouse")
    ap.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    ap.add_argument("--procedures", nargs="+", help="dev procedures for the simulator (default: all 7)")
    ap.add_argument("--levels", nargs="+", default=["L0", "L1", "L2", "L3"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--vrfolding", type=Path, help="real VR-Folding download (default: data/raw/vrfolding/)")
    ap.add_argument("--flatnfold", type=Path, help="real Flat'n'Fold annotations (default: data/raw/flatnfold/)")
    ap.add_argument("--inject-bad", type=int, default=0, metavar="N",
                    help="demo: corrupt N simulator records in memory to show quarantine")
    ap.add_argument("--fresh", action="store_true", help="start a new warehouse (raw cache is kept)")
    args = ap.parse_args(argv)

    res = run_pipeline(sources=args.sources, procedures=args.procedures, levels=args.levels, seeds=args.seeds,
                       inject=args.inject_bad, fresh=args.fresh,
                       inputs={k: v for k, v in (("vrfolding", args.vrfolding), ("flatnfold", args.flatnfold)) if v})
    print(f"\nrun {res.run_id} finished in {res.seconds}s -> {res.warehouse}")
    for src, g in res.gates.items():
        print(f"  {src:10s} {g['passed']}/{g['total']} passed ({g['rate']:.0%}, {g['origin']}) "
              f"gate {'PASS' if g['pass'] else 'FAIL'}")
    print(f"monitoring report: {res.report}")
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())
