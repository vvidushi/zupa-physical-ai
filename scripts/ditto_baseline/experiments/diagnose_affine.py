"""Why is ditto_affine also 0%? IoU of doing nothing, fit quality, grasp hits, final state."""

from pathlib import Path

import numpy as np
from envs import make_env
from envs.cloth_env import hands
from envs.scripted import record_demo, template_from_demo
from eval.metrics import mask_iou, max_landmark_error
from interfaces.loaders import load_demo

from ditto_baseline.geometry import warp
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
target = template_from_demo(record_demo(env, "fold_tshirt_basic", "L0", 0))
obs = env.reset(procedure_id="fold_tshirt_basic", level="L0", seed=0)
print(
    f"do nothing: IoU {mask_iou(obs.garment_mask, target.mask):.3f}, landmark err {max_landmark_error(obs, target) * 100:.0f} cm, "
    f"target mask px {int(target.mask.sum())}, shirt mask px {int(obs.garment_mask.sum())}"
)
for e in ["0062", "0146", "0033"]:
    d = load_demo("fold_tshirt_basic", episode_id=f"ep_flatnfold_{e}", **KW)
    obs = env.reset(procedure_id="fold_tshirt_basic", level="L0", seed=0)
    pol = make_policy_affine(0)
    pol.reset(d)
    a = pol.act(obs)
    r, t = pol.alignment
    hl = {k: v.xyz for k, v in d.landmarks.items() if v.visible}
    res = [
        np.linalg.norm(warp(hl[k], r, t)[:2] - obs.landmarks[k].xyz[:2]) * 100
        for k in hl
        if k in obs.landmarks
    ]
    print(
        f"\n== {e}: fit residual cm median {np.median(res):.1f} max {max(res):.1f}; stretch {np.linalg.svd(r[:2, :2])[1].round(2)}"
    )
    k, prev, hits, miss = 0, np.zeros(2, bool), 0, 0
    while a is not None and k < 200:
        _, _, g = hands(a)
        obs = env.step(a)
        k += 1
        now = g >= 0.5
        for h in np.flatnonzero(now & ~prev):
            n = len(env.sim.held(h))
            hits += n > 0
            miss += n == 0
        prev = now
        a = pol.act(obs)
    x = env.sim.positions()
    print(
        f"   {k} steps, grasps that caught cloth {hits}/{hits + miss}; final IoU {mask_iou(obs.garment_mask, target.mask):.3f}, "
        f"landmark err {max_landmark_error(obs, target) * 100:.0f} cm, mask px {int(obs.garment_mask.sum())}, "
        f"cloth z max {x[:, 2].max():.2f}, visible landmarks {sum(lm.visible for lm in obs.landmarks.values())}/8"
    )
