"""Why does DITTO fail with human demos? One scene, step by step."""

from pathlib import Path

import numpy as np
from envs import make_env
from envs.cloth_env import hands
from interfaces.loaders import load_demo

from ditto_baseline.geometry import warp
from ditto_baseline.policy import make_policy

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"

D = REPO / "data"
KW = {
    "prod_dir": D / "warehouse/releases/prod-v1",
    "annotations_dir": D / "warehouse-annotations-v3",
    "frame": "sim",
}


def handed(lm):
    """+1 if collar is on the left of hem_L->hem_R (counter-clockwise), -1 if mirrored."""
    u = lm["hem_R"][:2] - lm["hem_L"][:2]
    c = lm["collar"][:2] - (lm["hem_L"][:2] + lm["hem_R"][:2]) / 2
    return int(np.sign(u[0] * c[1] - u[1] * c[0]))


env = make_env("grid")
obs = env.reset(procedure_id="fold_tshirt_basic", level="L0", seed=0)
sim_lm = {k: v.xyz for k, v in obs.landmarks.items()}
print(
    "sim handedness",
    handed(sim_lm),
    "| sim landmarks:",
    {k: v[:2].round(2).tolist() for k, v in sim_lm.items()},
)
for e in ["0033", "0062", "0147"]:
    d = load_demo("fold_tshirt_basic", episode_id=f"ep_flatnfold_{e}", **KW)
    hl = {k: v.xyz for k, v in d.landmarks.items() if v.visible}
    pol = make_policy(0)
    obs = env.reset(procedure_id="fold_tshirt_basic", level="L0", seed=0)
    pol.reset(d)
    x0 = env.sim.positions().copy()
    a = pol.act(obs)
    r, t = pol.alignment
    res = {
        k: round(float(np.linalg.norm(warp(hl[k], r, t)[:2] - sim_lm[k][:2])) * 100, 1)
        for k in hl
        if k in sim_lm
    }
    print(
        f"\n== {e}: handedness {handed({k: v.xyz for k, v in d.landmarks.items()})}, inliers {pol.inliers}/{len(hl)}, "
        f"yaw {np.degrees(np.arctan2(r[1, 0], r[0, 0])):.0f} deg, residual cm {res}"
    )
    # replay and watch the cloth
    ee = None
    k = 0
    held_prev = np.zeros(2, bool)
    while a is not None and k < 200:
        _, _, g = hands(a)
        obs = env.step(a)
        k += 1
        held = g >= 0.5
        if not np.array_equal(held, held_prev):
            x = env.sim.positions()
            print(
                f"  step {k:3d} grip {held.astype(int)} hands {env.sim.grippers().round(2).tolist()} "
                f"held particles {[len(env.sim.held(h)) for h in range(2)]} cloth moved {np.linalg.norm((x - x0).mean(0)[:2]) * 100:.0f} cm"
            )
        held_prev = held
        a = pol.act(obs)
    x = env.sim.positions()
    print(
        f"  end after {k} steps: cloth centre moved {np.linalg.norm((x - x0).mean(0)[:2]) * 100:.0f} cm, cloth z max {x[:, 2].max():.2f}"
    )
