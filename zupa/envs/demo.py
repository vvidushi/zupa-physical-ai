"""Phase 1.3 done-check: ``python -m zupa.envs.demo --garment towel`` renders and steps.

Runs the scripted fold for one garment, prints what happened, and writes a
video (cam_top | cam_front) plus first/last frames under ``runs/env_demo/``.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from zupa.envs.cloth_env import ClothEnv
from zupa.envs.grid_sim import GridClothSim
from zupa.envs.scripted import PickPlacePolicy
from zupa.eval.metrics import mask_iou
from zupa.interfaces.schema import Demo

DEMO_PROCEDURE = {
    "towel": "fold_towel_half",
    "napkin": "fold_napkin_triangle",
    "tshirt": "fold_tshirt_basic",
    "longsleeve": "fold_longsleeve_basic",
    "pants": "fold_pants_half",
}


def _frame(obs) -> np.ndarray:
    top, front = obs.rgb["cam_top"], obs.rgb["cam_front"]
    both = np.concatenate([top, front], axis=1)
    return cv2.cvtColor(cv2.resize(both, None, fx=0.5, fy=0.5), cv2.COLOR_RGB2BGR)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--garment", choices=sorted(DEMO_PROCEDURE), default="towel")
    ap.add_argument("--backend", choices=("grid", "softgym"), default="grid")
    ap.add_argument("--level", choices=("L0", "L1", "L2", "L3"), default="L0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("runs/env_demo"))
    args = ap.parse_args(argv)

    if args.backend == "softgym":
        from zupa.envs.softgym_sim import SoftGymClothSim
        sim = SoftGymClothSim()
    else:
        sim = GridClothSim()
    env = ClothEnv(sim)
    pid = DEMO_PROCEDURE[args.garment]

    obs = env.reset(procedure_id=pid, level=args.level, seed=args.seed)
    start = obs
    policy = PickPlacePolicy()
    policy.reset(Demo(procedure_id=pid, take=0, frames=[], source="softgym"))

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.garment}_{args.backend}_{args.level}_s{args.seed}"
    video = cv2.VideoWriter(str(args.out / f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                            10, (640, 240))
    video.write(_frame(obs))

    def gap(src, dst):
        pts = {n: lm.xyz for n, lm in obs.landmarks.items()}
        return float(np.linalg.norm(np.mean([pts[n] for n in src], axis=0)
                                    - np.mean([pts[n] for n in dst], axis=0)))

    t0 = time.perf_counter()
    steps, gaps, closed = 0, [], False
    for steps in range(1, args.max_steps + 1):
        action = policy.act(obs)
        if action is None:
            steps -= 1
            break
        obs = env.step(action)
        video.write(_frame(obs))
        if closed and action.gripper < 0.5:   # just released: how close did the fold land?
            gaps.append(gap(*policy.scripts[pid][len(gaps)]))
        closed = action.gripper >= 0.5
    elapsed = time.perf_counter() - t0
    video.release()
    cv2.imwrite(str(args.out / f"{stem}_first.png"), _frame(start))
    cv2.imwrite(str(args.out / f"{stem}_last.png"), _frame(obs))

    area0, area1 = int(start.garment_mask.sum()), int(obs.garment_mask.sum())
    print(f"{pid} [{args.backend}, {args.level}, seed {args.seed}]: "
          f"{steps} steps in {elapsed:.1f}s ({1000 * elapsed / max(steps, 1):.0f} ms/step)")
    print(f"  particles: {len(env.sim.positions())}   "
          f"top-view area: {area0} -> {area1} px ({area1 / max(area0, 1):.0%})   "
          f"IoU(start, end): {mask_iou(start.garment_mask, obs.garment_mask):.2f}")
    for (src, dst), g in zip(policy.scripts[pid], gaps):
        print(f"  {'+'.join(src):>24} -> {'+'.join(dst):<20} gap at release {100 * g:4.1f} cm")
    hidden = sorted(n for n, lm in obs.landmarks.items() if not lm.visible)
    print(f"  hidden landmarks: {', '.join(hidden) or 'none'}")
    print(f"  wrote {args.out / stem}.mp4 and _first/_last.png")
    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
