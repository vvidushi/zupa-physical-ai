"""In-domain training data for Model 1 v2: scripted expert episodes on the grid backend.

Model 1 v1 was trained on the Azure prod-v1 release (SoftGym two-hand renders and
real Flat'n'Fold keyframes) and scored 0/504 on the matched grid harness. This
module records expert episodes in the harness's own simulator so the policy is
trained where it is evaluated.

Scene hygiene. The matched evaluation uses scene seeds ``experiment.yaml:seeds``
(0, 1, 2) and demo seeds ``seed + DEMO_SEED_OFFSET`` (1000-1002). Training seeds
must avoid both; ``check_seeds`` refuses any overlap. Only development
procedures are allowed (the loader's held-out guard still applies).

Per episode (one ``.npz``), with N actions and N + 1 observations:

    feat   (N+1, 512) float16   frozen ResNet-18 pooled feature of cam_top
    lm     (N+1, 12, 5) float32 landmarks in LANDMARK_NAMES order: xyz, visible, present
    ee     (N+1, 2, 3) float32  dead-reckoned gripper positions (left, right)
    grip   (N+1, 2) float32     gripper command in force before each observation
    t      (N+1,) float32       Obs.t, seconds
    actions (N, 14) float32     expert bimanual actions [L(7), R(7)]
    wp     (N, 2, 3) float32    the waypoint each hand is moving toward at each action

``ee`` is dead-reckoned from GRIPPER_HOME with the same clipping the governor
and the environment apply, which is exactly what the policy can compute at test
time (``Obs`` carries no proprioception).

Usage:
    PYTHONPATH=scripts python scripts/Model_1/grid_data.py --out data/interim/m1_grid \
        --seeds 100-139 --workers 4
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from interfaces.constants import LANDMARK_NAMES, MAX_D_POS
from interfaces.schema import Action, Obs

LM_DIM = 5          # xyz, visible, present
CAMERA = "cam_top"


# --- shared with the policy: what the robot can know about itself --------------

def landmark_array(obs: Obs) -> np.ndarray:
    """(12, 5) landmarks in LANDMARK_NAMES order; absent names are zeros with present=0."""
    out = np.zeros((len(LANDMARK_NAMES), LM_DIM), np.float32)
    for k, name in enumerate(LANDMARK_NAMES):
        lm = obs.landmarks.get(name)
        if lm is not None:
            out[k, :3] = lm.xyz
            out[k, 3] = float(lm.visible)
            out[k, 4] = 1.0
    return out


def advance_ee(ee: np.ndarray, action: Action) -> np.ndarray:
    """Dead-reckon both grippers through one action, clipping as governor + env do."""
    from envs.cloth_env import WORKSPACE_HI, WORKSPACE_LO  # local: keep import light
    out = ee.copy()
    for h, d in enumerate((action.d_pos, action.right_d_pos)):
        d = np.clip(np.asarray(d, float), -MAX_D_POS, MAX_D_POS)     # governor, per axis
        n = float(np.linalg.norm(d))
        if n > MAX_D_POS:                                             # env, per norm
            d = d * (MAX_D_POS / n)
        out[h] = np.clip(out[h] + d, WORKSPACE_LO, WORKSPACE_HI)
    return out


def action_vec(a: Action) -> np.ndarray:
    return np.concatenate([a.d_pos, a.d_rot, [a.gripper], a.right_d_pos, a.right_d_rot,
                           [a.right_gripper]]).astype(np.float32)


# --- generation ------------------------------------------------------------------

def eval_seeds() -> set[int]:
    from eval.gate1 import DEMO_SEED_OFFSET, load_experiment
    seeds = set(load_experiment()["seeds"])
    return seeds | {s + DEMO_SEED_OFFSET for s in seeds}


def check_seeds(seeds: list[int]) -> None:
    bad = sorted(set(seeds) & eval_seeds())
    if bad:
        raise ValueError(f"training seeds {bad} overlap the matched evaluation scenes/demos")


def record_episode(env, encoder, procedure_id: str, level: str, seed: int,
                   dart: float = 0.0) -> dict:
    """One expert episode. With ``dart`` > 0 (metres), each executed move gets Gaussian
    noise while the label stays the expert's clean command, and the expert is told
    where its gripper really went, so later labels are corrections back on course
    (DART, Laskey et al. 2017). Gripper commands are never perturbed."""
    from envs.cloth_env import GRIPPER_HOME
    from envs.scripted import PickPlacePolicy
    from interfaces.schema import Demo

    obs = env.reset(procedure_id=procedure_id, level=level, seed=seed)
    expert = PickPlacePolicy()
    expert.reset(Demo(procedure_id=procedure_id, take=0, frames=[], source="softgym"))
    ee = GRIPPER_HOME.astype(np.float64).copy()
    grip = np.zeros(2, np.float32)
    rng = np.random.default_rng(seed * 7919 + 17)
    rgb, lm, ees, grips, ts, acts, wps = [], [], [], [], [], [], []

    def keep(o: Obs) -> None:
        rgb.append(o.rgb[CAMERA])
        lm.append(landmark_array(o))
        ees.append(ee.astype(np.float32))
        grips.append(grip.copy())
        ts.append(o.t)

    keep(obs)
    for _ in range(200):
        a = expert.act(obs)
        if a is None:
            break
        acts.append(action_vec(a))
        # the waypoint each hand is heading for (the expert steps clip(waypoint - ee));
        # a gripper-only step, or an idle hand, holds position
        if np.any(a.d_pos) or np.any(a.right_d_pos):
            tg = expert._queue[0][0]
            wps.append(np.stack([ee[h] if tg[h] is None else tg[h] for h in range(2)]).astype(np.float32))
        else:
            wps.append(ee.astype(np.float32))
        executed = a
        if dart > 0 and (np.any(a.d_pos) or np.any(a.right_d_pos)):
            # noise scales with the move (full sigma on a full 5 cm step), so the
            # expert's final millimetre corrections still converge
            size = np.array([np.linalg.norm(a.d_pos), np.linalg.norm(a.right_d_pos)]) / MAX_D_POS
            # and only on an open hand: noise while carrying cloth ruins the fold
            # in a way no correction can undo
            open_hand = np.array([a.gripper < 0.5 and grip[0] < 0.5, a.right_gripper < 0.5 and grip[1] < 0.5])
            noise = rng.normal(0.0, dart, (2, 3)) * (size * open_hand)[:, None]
            executed = Action(d_pos=np.asarray(a.d_pos) + noise[0], d_rot=a.d_rot, gripper=a.gripper,
                              right_d_pos=np.asarray(a.right_d_pos) + noise[1],
                              right_d_rot=a.right_d_rot, right_gripper=a.right_gripper)
        obs = env.step(executed)
        new_ee = advance_ee(ee, executed)
        if executed is not a:            # the expert dead-reckons: tell it where it really is
            expert._ee = expert._ee + (new_ee - advance_ee(ee, a))
        ee = new_ee
        grip = np.array([a.gripper >= 0.5, a.right_gripper >= 0.5], np.float32)
        keep(obs)

    feats = []
    for i in range(0, len(rgb), 64):
        feats.append(encoder.encode_rgb(np.stack(rgb[i:i + 64])).cpu().numpy())
    return {
        "feat": np.concatenate(feats).astype(np.float16), "lm": np.stack(lm),
        "ee": np.stack(ees), "grip": np.stack(grips), "t": np.array(ts, np.float32),
        "actions": np.stack(acts) if acts else np.zeros((0, 14), np.float32),
        "wp": np.stack(wps) if wps else np.zeros((0, 2, 3), np.float32),
    }


def _worker(jobs: list[tuple[str, str, int]], out: str, dart: float = 0.0) -> int:
    import torch
    torch.set_num_threads(1)
    from envs import make_env
    from interfaces.encoder import DemoEncoder

    env, enc, n = make_env("grid"), DemoEncoder("resnet18", pretrained=True), 0
    for pid, level, seed in jobs:
        path = Path(out) / f"{pid}__{level}__{seed}.npz"
        if path.exists():
            continue
        ep = record_episode(env, enc, pid, level, seed, dart=dart)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, procedure=pid, level=level, seed=seed, **ep)
        os.replace(tmp, path)
        n += 1
    env.close()
    return n


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main(argv: list[str] | None = None) -> int:
    from interfaces.loaders import dev_procedures
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", default="100-119")
    p.add_argument("--levels", nargs="+", default=["L0", "L1", "L2", "L3"])
    p.add_argument("--procedures", nargs="+", default=None)
    p.add_argument("--dart", type=float, default=0.0, help="metres of execution noise (0 = clean expert)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = p.parse_args(argv)

    seeds = parse_seeds(a.seeds)
    check_seeds(seeds)
    procs = a.procedures or dev_procedures()
    if not set(procs) <= set(dev_procedures()):
        raise ValueError("only development procedures may be used for training")
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(pid, lv, s) for pid in procs for lv in a.levels for s in seeds]
    shards = [jobs[i::a.workers] for i in range(a.workers)]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_worker, sh, str(a.out), a.dart) for sh in shards if sh]
        done = sum(f.result() for f in as_completed(futs))
    print(f"recorded {done} new episodes; {len(list(a.out.glob('*.npz')))} in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
