"""Gate 1 (298-60): a random and a scripted policy run end to end through the harness.

Do not start Phase 2 or Phase 3 until this passes. See zupa/eval/gate1.py for
what is checked.

    python scripts/smoke_test.py            # full gate: every dev procedure, L0-L3, all seeds
    python scripts/smoke_test.py --quick    # one seed at L0, no perturbations (about a minute)

Writes results.csv, summary.md and summary.json under runs/gate1/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from zupa.eval.gate1 import run_gate1, write_report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="L0, seed 0, no perturbations")
    ap.add_argument("--procedures", nargs="+", help="dev procedures to run (default: all)")
    ap.add_argument("--backend", choices=("grid", "softgym"), default="grid")
    ap.add_argument("--out", type=Path, default=Path("runs/gate1"))
    args = ap.parse_args(argv)

    quick = {"levels": ["L0"], "seeds": [0], "perturbations": []} if args.quick else {}
    t0 = time.perf_counter()
    res = run_gate1(procedures=args.procedures, backend=args.backend, **quick)
    write_report(res, args.out)

    print(f"\n{len(res.rows)} trials in {time.perf_counter() - t0:.0f}s")
    print(f"scripted success {res.rate('scripted'):.0%}, random success {res.rate('random'):.0%}"
          " (unperturbed)")
    for failure in res.failures:
        print(f"  FAIL {failure}")
    print(f"Gate 1: {'PASS' if res.passed else 'FAIL'} -> {args.out / 'summary.md'}")
    return 0 if res.passed else 1


if __name__ == "__main__":
    sys.exit(main())
