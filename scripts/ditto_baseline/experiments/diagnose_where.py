"""Where does the human-demo fold end up, compared with the target fold?"""

from pathlib import Path

import numpy as np
from envs import make_env
from envs.scripted import record_demo, template_from_demo
from eval.harness import run_trial
from eval.metrics import mask_iou
from interfaces.loaders import load_demo

from ditto_baseline.policy import make_policy_affine

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"

D = REPO / "data"
KW = {
    "prod_dir": D / "warehouse/releases/prod-v1",
    "annotations_dir": D / "warehouse-annotations-v3",
    "frame": "sim",
}
env = make_env("grid")


def box(m):
    ys, xs = np.nonzero(m)
    return f"rows {ys.min()}-{ys.max()} cols {xs.min()}-{xs.max()} centre ({ys.mean():.0f},{xs.mean():.0f})"


target = template_from_demo(record_demo(env, "fold_tshirt_basic", "L0", 0))
obs = env.reset(procedure_id="fold_tshirt_basic", level="L0", seed=0)
print("flat shirt :", box(obs.garment_mask))
print(
    "target fold:",
    box(target.mask),
    "(image rows grow toward the hem? collar landmark uv:",
    obs.landmarks["collar"].uv.round(0).tolist(),
    "hem_L uv:",
    obs.landmarks["hem_L"].uv.round(0).tolist(),
    ")",
)
for e in ["0033", "0047", "0062", "0146"]:
    d = load_demo("fold_tshirt_basic", episode_id=f"ep_flatnfold_{e}", **KW)
    pol = make_policy_affine(0)
    rec = run_trial(pol, env, d, "fold_tshirt_basic", "L0", 0, target, max_steps=200)
    m = env.observe().garment_mask
    print(f"{e} final  :", box(m), f"IoU {mask_iou(m, target.mask):.2f}")
