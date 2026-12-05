"""Step 3b: does the extra size-corrected DITTO (ditto_scale) beat the paper version (ditto)?

L0-L3, seeds 0-2, all 7 dev procedures, no perturbations, scripted as the reference.
Run from scripts/:
    PYTHONPATH=. python ditto_baseline/experiments/step3b_size_correction.py
Writes results to scripts/ditto_baseline/two_hand_results/.
"""

import collections
import csv
import shutil
from pathlib import Path

from eval.run import combine, resolve, run_eval, write_results

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"

NAME = "step3b_size_correction"
OUTS = [RESULTS / NAME]

res = run_eval(
    [
        resolve("ditto_baseline.policy:make_policy"),
        resolve("ditto_baseline.policy:make_policy_scale"),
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
for model in ("ditto", "ditto_scale"):
    by = collections.defaultdict(list)
    for r in csv.DictReader(Path(OUTS[0] / model / "results.csv").read_text().splitlines()):
        by[r["procedure"]].append(r["success"] == "True")
    print(model, "per procedure:", {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by.items())})
