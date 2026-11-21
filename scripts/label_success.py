"""298-77: set and test the success rule on 30 hand-labelled episodes.

Round 1 (absolute rule):
    python scripts/label_success.py make     # run episodes, write the labelling page (a few minutes)
    # open runs/success_rule/label_episodes.html, label all 30, click "Download labels"
    python scripts/label_success.py check --labels ~/Downloads/success_labels.json

Round 2 (pose-aligned rule, thresholds fixed from round 1 before labelling):
    python scripts/label_success.py make --round 2
    # open runs/success_rule/label_episodes_round2.html, label, download
    python scripts/label_success.py check --round 2 --labels ~/Downloads/success_labels_r2.json

`make` writes the episode manifest under data/labels/; `check` copies the labels
next to it and writes the agreement report and a scatter plot under
runs/success_rule/. See zupa/eval/success_rule.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from zupa.eval.success_rule import (
    AGREEMENT_MIN,
    LABELS_PATH,
    LABELS_R2_PATH,
    MANIFEST_PATH,
    MANIFEST_R2_PATH,
    V2_EPS,
    V2_TAU,
    check,
    make,
    make_round2,
    write_check_report,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="run episodes and write the labelling page")
    m.add_argument("--procedures", nargs="+", help="dev procedures (default: all)")
    c = sub.add_parser("check", help="compare hand labels with the success rule")
    c.add_argument("--labels", type=Path, help="labels downloaded from the page")
    for p in (m, c):
        p.add_argument("--round", type=int, choices=(1, 2), default=1)
    ap.add_argument("--out", type=Path, default=Path("runs/success_rule"))
    args = ap.parse_args(argv)
    r2 = args.round == 2
    manifest_path, labels_path = (MANIFEST_R2_PATH, LABELS_R2_PATH) if r2 else (MANIFEST_PATH, LABELS_PATH)

    if args.cmd == "make":
        page = (make_round2 if r2 else make)(args.out, args.procedures)
        print(f"\nwrote {manifest_path}\nlabel the episodes in {page}")
        return 0

    src = args.labels or labels_path
    labels = json.loads(src.read_text())
    if src.resolve() != labels_path.resolve():
        labels_path.write_text(json.dumps(labels, indent=1) + "\n")
    manifest = json.loads(manifest_path.read_text())
    res = check(manifest, labels, V2_TAU, V2_EPS, rule="aligned") if r2 else check(manifest, labels)
    report = write_check_report(res, args.out)
    a = res["current"]
    print(f"{res['rule']} rule: agreement {a.agree}/{a.n} = {a.rate:.0%} at tau={res['tau']}, eps={res['eps']} "
          f"(best over the grid {res['best']:.0%}); {len(res['skipped'])} left out")
    print(f"298-77: {'PASS' if res['passes'] else f'FAIL (< {AGREEMENT_MIN:.0%})'} -> {report}")
    return 0 if res["passes"] else 1


if __name__ == "__main__":
    sys.exit(main())
