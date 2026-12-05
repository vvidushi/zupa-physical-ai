"""Step 4b: re-run of step 4 after Shreya's PR #35 (occlusion no longer settles the cloth; displacement shifts the target).

Uses configs/experiment.yaml exactly: levels L0-L3, seeds 0-2, all 7 dev procedures, and the
5 perturbations (grasp_slip, cloth_displacement, partial_fold_reversal, fabric_bunching,
landmark_occlusion), each injected at step 10 (eval.gate1.PERTURB_AT_STEP), plus the
unperturbed trial for every scene. About 1,000 trials, roughly an hour.

Run from scripts/:
    PYTHONPATH=. python ditto_baseline/experiments/step4_perturbations.py
Writes results to scripts/ditto_baseline/two_hand_results/.
"""

import shutil
import time
from pathlib import Path

from eval.run import combine, resolve, run_eval, write_results

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"

NAME = "step4b_perturbations_after_fix"
OUTS = [RESULTS / NAME]

t0 = time.perf_counter()
res = run_eval(
    [resolve("ditto_baseline.policy:make_policy"), resolve("scripted")],
    log=lambda s: print(s, flush=True),
)  # levels, seeds, perturbations from experiment.yaml
print(f"{len(res.rows)} trials in {(time.perf_counter() - t0) / 60:.0f} min")
print("record problems:", len(res.failures))
for f in res.failures[:10]:
    print("  ", f)
write_results(res, OUTS[0])
combine(OUTS[0])
for out in OUTS[1:]:
    shutil.copytree(OUTS[0], out, dirs_exist_ok=True)
print((OUTS[0] / "summary.md").read_text())
