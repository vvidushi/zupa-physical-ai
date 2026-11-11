"""The 4-step t-shirt fold seen in the Flat'n'Fold human takes, scripted in the simulator.

Own experiment (298-81), NOT one of the frozen procedures in configs/splits.yaml:
it runs on the t-shirt of ``fold_tshirt_basic`` but uses its own fold script, so
its numbers are never mixed into the official comparison.

Human takes (sstshirt, steps after the shake-out):
  1. one side in        2. the other side in
  3. hem up to the collar (both hands)
  4. the folded rectangle in half sideways (both hands)
The simulator has one pinch point, so the two-hand folds grasp the middle of the
edge, as the scripted ``fold_tshirt_basic`` already does.

    python ditto_baseline/flatnfold/sim_fold4.py [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from zupa.envs import make_env
from zupa.envs.scripted import PickPlacePolicy
from zupa.eval.metrics import FoldTemplate
from zupa.interfaces.constants import DEMO_FRAMES
from zupa.interfaces.schema import Demo, Level

PROCEDURE = "fold_tshirt_basic"          # picks the t-shirt garment; the script below replaces its fold
FOLD_NAMED = (
    (("sleeve_L_cuff",), ("centerline",)),                      # 1. left side in
    (("sleeve_R_cuff",), ("centerline",)),                      # 2. right side in
    (("hem_L", "hem_R"), ("shoulder_L", "shoulder_R")),         # 3. hem up to the collar
)
N_FOLDS = len(FOLD_NAMED) + 1                                   # 4. in half sideways (Fold4Policy)
EDGE_BAND = 0.02     # metres: particles this close to the extreme are "the edge"


class Fold4Policy(PickPlacePolicy):
    """Folds 1-3 from named landmarks; fold 4 from the folded cloth's own shape.

    After fold 3 the named landmarks sit in a crumpled stack, so they no longer mark
    the left and right sides. Fold 4 instead grasps the middle of the cloth's left edge
    and places it on the right edge, read from the simulator's particles. That is
    allowed here because this policy only builds the success target (evaluator side),
    never a policy under test.
    """

    def __init__(self, env, steps: int = N_FOLDS, side: str = "L"):
        super().__init__({PROCEDURE: FOLD_NAMED[: min(steps, len(FOLD_NAMED))]})
        self.env, self.do_side, self.side = env, steps > len(FOLD_NAMED), side

    def reset(self, demo: Demo) -> None:
        super().reset(demo)
        self._right = None

    def act(self, obs):
        if self._right is None:          # shirt's left->right axis, from the flat start
            v = obs.landmarks["sleeve_R_cuff"].xyz[:2] - obs.landmarks["sleeve_L_cuff"].xyz[:2]
            self._right = v / np.linalg.norm(v)
        action = super().act(obs)
        if action is None and self.do_side:
            self.do_side = False
            x = self.env.sim.positions()
            s = x[:, :2] @ self._right
            lo = x[s <= s.min() + EDGE_BAND]
            hi = x[s >= s.max() - EDGE_BAND]
            src, dst = (lo, hi) if self.side == "L" else (hi, lo)
            self._plan(np.r_[src[:, :2].mean(0), src[:, 2].max()], np.r_[dst[:, :2].mean(0), 0.0])
            action = super().act(obs)
        return action


def run_fold(env, level: Level, seed: int, steps: int = N_FOLDS, max_steps: int = 400):
    """Run the first ``steps`` folds; return every observation and the frame index after each fold."""
    obs = env.reset(procedure_id=PROCEDURE, level=level, seed=seed)
    policy = Fold4Policy(env, steps)
    policy.reset(Demo(procedure_id=PROCEDURE, take=0, frames=[], source="sim_fold4"))
    frames, ends = [obs], []
    started = 0
    for _ in range(max_steps):
        before = (len(policy._pairs), policy.do_side)
        action = policy.act(obs)
        if action is None:
            break
        if (len(policy._pairs), policy.do_side) != before:   # a new fold was planned
            if started:
                ends.append(len(frames) - 1)       # so the previous one ended at the last frame
            started += 1
        obs = env.step(action)
        frames.append(obs)
    ends.append(len(frames) - 1)
    return frames, ends


def record_demo4(env, level: Level, seed: int) -> Demo:
    frames, _ = run_fold(env, level, seed)
    idx = np.linspace(0, len(frames) - 1, DEMO_FRAMES).round().astype(int)
    return Demo(procedure_id=PROCEDURE, take=seed, frames=[frames[i] for i in idx], source="sim_fold4")


def template4(env, level: Level, seed: int) -> FoldTemplate:
    """Success target: the 4-step fold's final state on that exact scene (as Gate 1 does)."""
    last = run_fold(env, level, seed)[0][-1]
    return FoldTemplate(procedure_id=PROCEDURE, mask=last.garment_mask.copy(),
                        landmarks={n: lm.xyz.copy() for n, lm in last.landmarks.items()})


def contact_sheet(env, cases: list[tuple[Level, int]], out: Path) -> None:
    """cam_top after each fold, one row per (level, seed)."""
    w, h = 320, 240
    sheet = Image.new("RGB", (w * (N_FOLDS + 1), (h + 18) * len(cases)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (level, seed) in enumerate(cases):
        frames, ends = run_fold(env, level, seed)
        shots = [0, *ends]
        for c, k in enumerate(shots[: N_FOLDS + 1]):
            im = Image.fromarray(frames[k].rgb["cam_top"]).resize((w, h))
            sheet.paste(im, (c * w, r * (h + 18) + 18))
            label = "start" if c == 0 else f"after fold {c}"
            area = int(frames[k].garment_mask.sum())
            draw.text((c * w + 4, r * (h + 18) + 3), f"{level} seed {seed}: {label}  mask px {area}", fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("ditto_baseline/results/flatnfold/figures/sim_fold4.png"))
    args = ap.parse_args()
    env = make_env("grid")
    contact_sheet(env, [("L0", 0), ("L1", 1), ("L2", 2), ("L3", 0)], args.out)
    env.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
