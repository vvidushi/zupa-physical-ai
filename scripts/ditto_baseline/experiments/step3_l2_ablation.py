"""Step 3: which part of L2 breaks DITTO? Size, stiffness or wrinkles.

L2 = L1 (moved up to 5 cm, turned up to 20 deg) + size +-15% + stiffness +-30% + wrinkles.
Each variant below replays the exact same L2 scenes (same random draws) with one change
switched off, so any difference comes from that change alone. Nothing in the team's code
is edited: the variants exist only inside this script.

Run from scripts/:
    PYTHONPATH=. python ditto_baseline/experiments/step3_l2_ablation.py
Writes results to scripts/ditto_baseline/two_hand_results/.
"""

import dataclasses
import shutil
from pathlib import Path

from envs import cloth_env
from envs.garments import sample_layout as _sample_layout
from envs.garments import scene_seed as _scene_seed
from eval.run import combine, resolve, run_eval, write_results

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"

NAME = "step3_l2_ablation"
OUTS = [RESULTS / NAME]

# variant name -> fields of the L2 layout reset to their L1 (nominal) values
VARIANTS = {
    "L2": {},
    "L2-no_size": {"scale": 1.0},
    "L2-no_stiffness": {"stiffness": 1.0},
    "L2-no_wrinkles": {"crumple": 0.0},
    "L2-move_only": {"scale": 1.0, "stiffness": 1.0, "crumple": 0.0},
}


def scene_seed(procedure_id, level, seed):
    return _scene_seed(procedure_id, "L2" if level in VARIANTS else level, seed)


def sample_layout(level, rng):
    if level not in VARIANTS:
        return _sample_layout(level, rng)
    layout = _sample_layout("L2", rng)  # same random draws as the real L2 scene
    return dataclasses.replace(layout, **VARIANTS[level])


cloth_env.scene_seed = scene_seed
cloth_env.sample_layout = sample_layout

res = run_eval(
    [resolve("ditto_baseline.policy:make_policy"), resolve("scripted")],
    levels=list(VARIANTS),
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
