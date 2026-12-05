"""DITTO step 1 (no alignment) vs scripted, L0 + L1, seeds 0-2, no perturbations.

Run from scripts/:  PYTHONPATH=. python ditto_baseline/experiments/run_step1.py
Writes results to scripts/ditto_baseline/two_hand_results/.
"""

import shutil
from pathlib import Path

from eval.run import combine, resolve, run_eval, write_results

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"

NAME = "step1_no_alignment"
OUTS = [RESULTS / NAME]

res = run_eval(
    [resolve("ditto_baseline.policy:make_policy_no_align"), resolve("scripted")],
    levels=["L0", "L1"],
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
