"""Corrective training data for Model 1 v2: the expert takes over from the policy's own states.

Behaviour cloning only ever sees the expert's states. Once the policy drifts
(a sloppy first fold, a re-grasp after the fold is finished, a disturbance) it
is somewhere the expert never was, and errors compound. This is the standard
remedy (DAgger, Ross et al. 2011, in its expert-takeover form):

  1. Roll out the current policy on a training scene, sometimes with one of the
     harness's scheduled disturbances.
  2. Pick moments where both hands are open (so nothing is mid-carry).
  3. Replay the policy's actions to that moment, then let the scripted expert
     finish the procedure from that cloth state. Which fold steps remain is read
     from the cloth (a step is done when its grasp point lies within ``TOL`` of
     its place point); a finished cloth gives an empty episode whose only label
     is "done".
  4. Keep the episode only if the expert's finish passes the success rule, so
     every kept label is a demonstrated way out of that state.

Everything here is offline training on development procedures and training
seeds; test-time behaviour is unchanged (zero weight updates). Simulator truth
(true landmark positions, the success rule) is used only to pick and filter
training data, never by the policy.

Usage:
    PYTHONPATH=scripts python scripts/Model_1/takeover.py --checkpoint runs/m1_v2/v3/best.pt \
        --out data/interim/m1_takeover --seeds 100-124,130-189 --workers 6
"""
from __future__ import annotations

import argparse
import hashlib
import os
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from Model_1.grid_data import (
    CAMERA,
    action_vec,
    advance_ee,
    check_seeds,
    landmark_array,
    parse_seeds,
)

# Per fold step: the largest xy distance between grasp and place points left by the
# expert's own completed step (12 runs: L0-L3 x seeds 100, 107, 114), plus 1 cm.
# A step is accepted as done only within this tolerance, so a sloppy fold is redone.
STEP_TOL = {
    "fold_towel_half": (0.023,),
    "fold_towel_quarters": (0.028, 0.066),
    "fold_napkin_triangle": (0.067,),
    "fold_pants_half": (0.083,),
    "fold_tshirt_basic": (0.041, 0.042, 0.22),
    "fold_tshirt_sleeves_in": (0.046, 0.046),
    "fold_longsleeve_basic": (0.063, 0.059, 0.181),
}


def remaining_steps(procedure_id: str, obs, cycles: np.ndarray) -> list:
    """Fold steps still to do (training-data selection only; reads true landmark positions).

    Step i is done when the policy's own release counts say it got that far AND its
    grasp and place points ended within ``STEP_TOL``. The first step that fails
    either test, and everything after it, remains."""
    from envs.scripted import FOLD_SCRIPTS
    script = list(FOLD_SCRIPTS[procedure_id])

    def point(names):
        return np.mean([obs.landmarks[n].xyz for n in names], axis=0)

    need = np.zeros(2)
    for i, step in enumerate(script):
        need = need + np.array([move is not None for move in step], float)
        attempted = bool((np.asarray(cycles) >= need).all())
        placed = all(move is None or np.linalg.norm((point(move[0]) - point(move[1]))[:2]) <= STEP_TOL[procedure_id][i]
                     for move in step)
        if not (attempted and placed):
            return script[i:]
    return []


def _mask_hash(obs) -> str:
    return hashlib.sha1(np.ascontiguousarray(obs.garment_mask).tobytes()).hexdigest()


def _expert_finish(env, expert, obs, ee0: np.ndarray, k: int, pert, tmpl):
    """Run the expert from step ``k`` to the end, recording what ``grid_data`` records.

    Returns the final observation, the (possibly shifted) target and the episode arrays."""
    from eval.metrics import shift_template

    ee, grip = ee0.astype(np.float64).copy(), np.zeros(2, np.float32)
    rec = {key: [] for key in ("rgb", "lm", "ee", "grip", "t", "actions", "wp")}

    def keep(o, ee_now, grip_now):
        rec["rgb"].append(o.rgb[CAMERA])
        rec["lm"].append(landmark_array(o))
        rec["ee"].append(ee_now.astype(np.float32))
        rec["grip"].append(grip_now.copy())
        rec["t"].append(o.t)

    keep(obs, ee, grip)
    for step in range(k, 200):
        if pert is not None and step == pert.at_step and step != k:
            obs = env.inject(pert)
            if np.any(getattr(env, "last_shift", 0)):
                tmpl = shift_template(tmpl, env.last_shift, obs)
        a = expert.act(obs)
        if a is None:
            break
        rec["actions"].append(action_vec(a))
        if np.any(a.d_pos) or np.any(a.right_d_pos):
            tg = expert._queue[0][0]
            rec["wp"].append(np.stack([ee[h] if tg[h] is None else tg[h] for h in range(2)]).astype(np.float32))
        else:
            rec["wp"].append(ee.astype(np.float32))
        obs = env.step(a)
        ee = advance_ee(ee, a)
        grip = np.array([a.gripper >= 0.5, a.right_gripper >= 0.5], np.float32)
        keep(obs, ee, grip)
    out = {"rgb": rec["rgb"], "lm": np.stack(rec["lm"]), "ee": np.stack(rec["ee"]), "grip": np.stack(rec["grip"]),
           "t": np.array(rec["t"], np.float32),
           "actions": np.stack(rec["actions"]) if rec["actions"] else np.zeros((0, 14), np.float32),
           "wp": np.stack(rec["wp"]) if rec["wp"] else np.zeros((0, 2, 3), np.float32)}
    return obs, tmpl, out


def collect_scene(env, policy, procedure_id: str, level: str, seed: int, rng: np.random.Generator,
                  n_take: int = 2, perturb_p: float = 0.5, stats: dict | None = None) -> list[dict]:
    from envs.scripted import PickPlacePolicy, record_demo, template_from_demo
    from eval.gate1 import DEMO_SEED_OFFSET, load_experiment
    from eval.harness import govern_bimanual_action
    from eval.metrics import shift_template, success
    from interfaces.schema import Demo, Perturbation

    target = template_from_demo(record_demo(env, procedure_id, level, seed))
    demo = record_demo(env, procedure_id, level, seed + DEMO_SEED_OFFSET)
    pert = None
    if rng.random() < perturb_p:
        kinds = load_experiment()["perturbations"]
        pert = Perturbation(kind=str(rng.choice(kinds)), at_step=int(rng.integers(5, 40)))

    # 1. the policy's own rollout
    obs = env.reset(procedure_id=procedure_id, level=level, seed=seed)
    policy.reset(demo)
    actions, states, hashes = [], [], []
    for i in range(200):
        if pert is not None and i == pert.at_step:
            obs = env.inject(pert)
        states.append((policy._ee.copy(), policy._grip.copy(), policy._cycles.copy()))
        hashes.append(_mask_hash(obs))
        a = policy.act(obs)
        if a is None:
            break                                          # the last entry is already the end state
        a = govern_bimanual_action(a)
        actions.append(a)
        obs = env.step(a)
    else:
        states.append((policy._ee.copy(), policy._grip.copy(), policy._cycles.copy()))
        hashes.append(_mask_hash(obs))
    assert len(states) == len(actions) + 1

    # 2. takeover points: both hands open; always include where the policy ended
    open_idx = [k for k in range(1, len(states)) if (states[k][1] < 0.5).all()]
    picks = set(rng.choice(open_idx, size=min(n_take, len(open_idx)), replace=False).tolist()) if open_idx else set()
    if (states[-1][1] < 0.5).all():
        picks.add(len(states) - 1)

    stats = {} if stats is None else stats

    def note(key):
        stats[key] = stats.get(key, 0) + 1

    out = []
    for k in sorted(picks):
        # 3. replay to k, then the expert finishes
        tmpl = target
        obs = env.reset(procedure_id=procedure_id, level=level, seed=seed)
        for i in range(k):
            if pert is not None and i == pert.at_step:
                obs = env.inject(pert)
                if np.any(getattr(env, "last_shift", 0)):
                    tmpl = shift_template(tmpl, env.last_shift, obs)
            obs = env.step(actions[i])
        if pert is not None and k == pert.at_step:
            obs = env.inject(pert)
            if np.any(getattr(env, "last_shift", 0)):
                tmpl = shift_template(tmpl, env.last_shift, obs)
        if k < len(hashes) - 1 and _mask_hash(obs) != hashes[k] and not (pert is not None and k == pert.at_step):
            note("replay_diverged")                        # the simulator is not deterministic here
            continue
        ee0, _, cyc0 = states[k]
        expert = PickPlacePolicy()
        expert.reset(Demo(procedure_id=procedure_id, take=0, frames=[], source="softgym"))
        expert._steps = remaining_steps(procedure_id, obs, cyc0)
        expert._ee = ee0.astype(np.float64).copy()
        obs, tmpl, rec = _expert_finish(env, expert, obs, ee0, k, pert, tmpl)
        # 4. keep only finishes that pass the success rule
        if not success(obs, tmpl):
            note("expert_failed")
            continue
        note("kept")
        out.append({"k": k, **rec,
                    "cycles0": np.asarray(cyc0, np.float32),
                    "perturbation": "none" if pert is None else pert.kind})
    return out


def _worker(jobs: list[tuple[str, str, int]], ckpt: str, out: str, n_take: int, perturb_p: float) -> tuple[int, int]:
    import torch
    torch.set_num_threads(1)
    from envs import make_env

    from Model_1.act_v2 import load_v2

    policy = load_v2(ckpt, device="cpu")
    if not (policy.head.cfg.use_progress and policy.head.cfg.lm_memory):
        raise ValueError("takeover data needs a checkpoint trained with landmark memory and the progress counter")
    from envs.cloth_env import ClothEnv
    from envs.render import REFERENCE_CAM, default_cameras
    # only the reference camera is read (encoder, mask, landmarks): skip rendering the others
    env = make_env("grid")
    env = ClothEnv(sim=env.sim, cameras={k: v for k, v in default_cameras().items() if k == REFERENCE_CAM})
    scenes, kept = 0, 0
    for pid, level, seed in jobs:
        marker = Path(out) / f".done__{pid}__{level}__{seed}"
        if marker.exists():
            continue
        rng = np.random.default_rng([seed, zlib.crc32(f"{pid}|{level}".encode())])
        for ep in collect_scene(env, policy, pid, level, seed, rng, n_take, perturb_p):
            rgb = ep.pop("rgb")
            feats = [policy.encoder.encode_rgb(np.stack(rgb[i:i + 64])).cpu().numpy() for i in range(0, len(rgb), 64)]
            path = Path(out) / f"{pid}__{level}__{seed}__k{ep['k']}.npz"
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, procedure=pid, level=level, seed=seed, kind="takeover",
                                feat=np.concatenate(feats).astype(np.float16), **ep)
            os.replace(tmp, path)
            kept += 1
        marker.touch()
        scenes += 1
    env.close()
    return scenes, kept


def main(argv: list[str] | None = None) -> int:
    from interfaces.loaders import dev_procedures
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="the policy whose states are corrected")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", default="100-124,130-189")
    p.add_argument("--levels", nargs="+", default=["L0", "L1", "L2", "L3"])
    p.add_argument("--procedures", nargs="+", default=None)
    p.add_argument("--takeovers", type=int, default=2, help="random takeover points per rollout (+ the end state)")
    p.add_argument("--perturb-p", type=float, default=0.5, help="share of rollouts with one scheduled disturbance")
    p.add_argument("--val-seeds", default="125-129", help="refused: kept for model selection")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = p.parse_args(argv)

    seeds = parse_seeds(a.seeds)
    check_seeds(seeds)
    if set(seeds) & set(parse_seeds(a.val_seeds)):
        raise ValueError("takeover seeds overlap the validation seeds")
    procs = a.procedures or dev_procedures()
    if not set(procs) <= set(dev_procedures()):
        raise ValueError("only development procedures may be used for training")
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(pid, lv, s) for pid in procs for lv in a.levels for s in seeds]
    shards = [jobs[i::a.workers] for i in range(a.workers)]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_worker, sh, a.checkpoint, str(a.out), a.takeovers, a.perturb_p) for sh in shards if sh]
        res = [f.result() for f in as_completed(futs)]
    print(f"scenes {sum(r[0] for r in res)}, kept takeover episodes {sum(r[1] for r in res)}; "
          f"{len(list(a.out.glob('*.npz')))} in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
