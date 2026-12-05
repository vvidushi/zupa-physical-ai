"""DITTO step 2 (alignment) vs DITTO without alignment vs scripted, L0-L3, seeds 0-2, no perturbations.

Run from scripts/:  PYTHONPATH=. python ditto_baseline/experiments/run_step2.py
Takes about 10-20 minutes. Writes results to scripts/ditto_baseline/two_hand_results/.
"""

import collections
import csv
import shutil
from pathlib import Path

from eval.run import combine, resolve, run_eval, write_results

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"

NAME = "step2_alignment"
OUTS = [RESULTS / NAME]

res = run_eval(
    [
        resolve("ditto_baseline.policy:make_policy"),
        resolve("ditto_baseline.policy:make_policy_no_align"),
        resolve("scripted"),
    ],
    levels=["L0", "L1", "L2", "L3"],
    seeds=[0, 1, 2],
    perturbations=[],
    log=lambda s: None,
)
print("record problems:", len(res.failures))
write_results(res, OUTS[0])
combine(OUTS[0])
for out in OUTS[1:]:
    shutil.copytree(OUTS[0], out, dirs_exist_ok=True)
print((OUTS[0] / "summary.md").read_text())

by = collections.defaultdict(list)
for r in csv.DictReader(Path(OUTS[0] / "ditto" / "results.csv").read_text().splitlines()):
    by[r["procedure"]].append(r["success"] == "True")
print("ditto per procedure:", {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by.items())})
