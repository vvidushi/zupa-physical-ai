"""Two grippers in the grid simulator, for the Flat'n'Fold two-hand experiment (option A).

Own experiment (298-81). Nothing here changes the shared simulator, the Action
schema or the harness: the other four conditions still use one gripper, so numbers
from this file are not comparable with theirs. The team's target architecture plans
two tools (ActionProposalV2: (2, 3) translations, (2,) grasp states); this is a
working prototype of that.

  TwoGripperSim   GridClothSim with a left and a right pinch point
  TwoHandEnv      ClothEnv whose step2 takes one Action per hand
  TwoHandRunner   drives both hands through waypoint lists in lockstep
  Fold4TwoHand    the 4-step human fold, scripted with two hands (success target)

    python ditto_baseline/flatnfold/two_hand.py [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from zupa.envs.cloth_env import (
    ACTION_DT,
    GRIPPER_HOME,
    WORKSPACE_HI,
    WORKSPACE_LO,
    ClothEnv,
    _check_action,
    _clip_norm,
)
from zupa.envs.grid_sim import GridClothSim
from zupa.eval.metrics import FoldTemplate
from zupa.interfaces.constants import MAX_D_POS
from zupa.interfaces.schema import Action, Level, Obs

PROCEDURE = "fold_tshirt_basic"
HANDS = ("left", "right")
HOME_SEP = 0.15                                    # each hand starts this far left / right of GRIPPER_HOME
HOMES = np.stack([GRIPPER_HOME + [-HOME_SEP, 0, 0], GRIPPER_HOME + [HOME_SEP, 0, 0]])
LIFT = 0.08
PLACE_Z = 0.01
ARC_POINTS = 9
REACH_TOL = 1e-3
EDGE_BAND = 0.02


# --- simulator -----------------------------------------------------------------------

class TwoGripperSim(GridClothSim):
    """GridClothSim with two pinch points. Each hand holds its own particles; a particle
    already held by one hand is not taken by the other."""
    name = "grid2"

    def load(self, mesh, rest, stiffness, gripper) -> None:
        super().load(mesh, rest, stiffness, gripper)
        self._gs = HOMES.copy()
        self._cur = self._gs.copy()
        self._hk = [np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)]
        self._ok = [np.zeros((0, 3)), np.zeros((0, 3))]
        self._sync()

    def _sync(self) -> None:
        self._held = np.concatenate(self._hk)
        if len(self._held):              # long-range attachments over everything held, as in the base class
            rest_d = np.linalg.norm(self._rest[:, None, :] - self._rest[None, self._held, :], axis=2)
            nearest = rest_d.argmin(axis=1)
            self._anchor = self._held[nearest]
            self._tether = rest_d[np.arange(len(rest_d)), nearest]

    def grippers(self) -> np.ndarray:
        return self._gs.copy()

    def gripper(self) -> np.ndarray:     # ClothEnv draws one gripper; draw the left one
        return self._gs[0].copy()

    def grasp_hand(self, k: int) -> int:
        d = np.linalg.norm(self._x - self._gs[k], axis=1)
        idx = np.flatnonzero(d <= self.grasp_radius)
        idx = np.setdiff1d(idx, self._hk[1 - k])
        self._hk[k], self._ok[k] = idx, self._x[idx] - self._gs[k]
        self._sync()
        return len(idx)

    def release_hand(self, k: int) -> None:
        self._hk[k], self._ok[k] = np.zeros(0, dtype=np.int64), np.zeros((0, 3))
        self._sync()

    def release(self) -> None:           # grasp_slip perturbation: both hands lose the cloth
        for k in (0, 1):
            self.release_hand(k)

    def move_grippers(self, to: np.ndarray) -> None:
        start, to = self._gs.copy(), np.asarray(to, dtype=float)
        for s in range(1, self.substeps + 1):
            self._cur = start + (to - start) * s / self.substeps
            self._substep(None)
        self._gs = to.copy()
        self._cur = self._gs.copy()

    def _substep(self, g) -> None:       # base _substep pins held particles to g + offsets; give it absolutes
        self._offsets = (np.concatenate([self._cur[k] + self._ok[k] for k in (0, 1)])
                         if len(self._held) else np.zeros((0, 3)))
        super()._substep(np.zeros(3))


class TwoHandEnv(ClothEnv):
    """ClothEnv with two grippers. ``step2((left, right))`` takes one Action per hand,
    each checked and clipped exactly like ClothEnv.step."""

    def __init__(self):
        super().__init__(sim=TwoGripperSim())

    def reset(self, procedure_id: str, level: Level = "L0", seed: int = 0) -> Obs:
        obs = super().reset(procedure_id, level, seed)
        self._closed2 = [False, False]
        return obs

    def step(self, action: Action) -> Obs:
        raise TypeError("TwoHandEnv takes one Action per hand: use step2((left, right))")

    def step2(self, actions: tuple[Action, Action]) -> Obs:
        targets = self.sim.grippers()
        for k, a in enumerate(actions):
            _check_action(a)
            closed = float(a.gripper) >= 0.5
            if closed and not self._closed2[k]:
                self.sim.grasp_hand(k)
            elif not closed and self._closed2[k]:
                self.sim.release_hand(k)
            self._closed2[k] = closed
            targets[k] = np.clip(targets[k] + _clip_norm(a.d_pos, MAX_D_POS), WORKSPACE_LO, WORKSPACE_HI)
        self._closed = any(self._closed2)
        self.sim.move_grippers(targets)
        self.t += ACTION_DT
        self._occluded = {k: n - 1 for k, n in self._occluded.items() if n > 1}
        return self.observe()


# --- driving both hands --------------------------------------------------------------

Waypoint = tuple  # (target xyz | None for a gripper-only step | "hold", grip)


def fold_path(src: np.ndarray, dst: np.ndarray) -> list[Waypoint]:
    """Approach, grasp, swing over the hinge midway between src and dst, place, release, retreat
    (the same motion as the scripted single-gripper fold in zupa.envs.scripted)."""
    up = np.array([0.0, 0.0, LIFT])
    mid = (src + dst) / 2
    radius = np.linalg.norm(dst[:2] - src[:2]) / 2
    arc = [mid + (src - mid) * np.cos(a) + np.array([0, 0, max(radius * np.sin(a), PLACE_Z)])
           for a in np.linspace(0, np.pi, ARC_POINTS)[1:]]
    return [(src + up, 0.0), (src, 0.0), (None, 1.0), *((p, 1.0) for p in arc),
            (dst + np.array([0, 0, PLACE_Z]), 1.0), (None, 0.0), (dst + up, 0.0)]


def hold(n: int) -> list[Waypoint]:
    return [("hold", 0.0)] * n


class TwoHandRunner:
    """Moves both hands through equal-length waypoint lists in lockstep: a waypoint
    index advances only when both hands have reached theirs. Dead-reckons each hand
    from HOMES, the way the single-gripper policies dead-reckon from GRIPPER_HOME."""

    def __init__(self):
        self.ee = HOMES.copy()
        self.grip = [0.0, 0.0]
        self.queue: list[tuple[Waypoint, Waypoint]] = []

    def load(self, left: list[Waypoint], right: list[Waypoint]) -> None:
        if len(left) != len(right):
            raise ValueError("both hands need the same number of waypoints")
        self.queue = list(zip(left, right))

    def next_actions(self) -> tuple[Action, Action] | None:
        while self.queue:
            wps = self.queue[0]
            if all(t is None or (isinstance(t, str)) for t, _ in wps) and any(t is None for t, _ in wps):
                for k, (t, g) in enumerate(wps):          # gripper-only step for one or both hands
                    if t is None:
                        self.grip[k] = g
                self.queue.pop(0)
                return self._actions(np.zeros((2, 3)))
            deltas = np.zeros((2, 3))
            for k, (t, g) in enumerate(wps):
                if isinstance(t, np.ndarray):
                    deltas[k] = t - self.ee[k]
                    self.grip[k] = g
            if np.all(np.linalg.norm(deltas, axis=1) <= REACH_TOL):
                self.queue.pop(0)
                continue
            steps = np.array([_clip_norm(d, MAX_D_POS) for d in deltas])
            self.ee += steps
            return self._actions(steps)
        return None

    def _actions(self, steps: np.ndarray) -> tuple[Action, Action]:
        return tuple(Action(d_pos=steps[k], d_rot=np.zeros(3), gripper=self.grip[k]) for k in (0, 1))


# --- the 4-step human fold with two hands (success target) ------------------------------

class Fold4TwoHand:
    """Scripted two-hand version of the fold seen in the human takes:
      1. left hand: left side in      2. right hand: right side in
      3. both: hem corners up onto the shoulders
      4. both: the stack's left edge (top and bottom) onto its right edge
    Folds 1-3 read named landmarks (last seen if hidden). Fold 4 reads the folded
    stack's edges from the simulator's particles: allowed here because this builds
    the success target (evaluator side), never a policy under test."""

    def __init__(self, env: TwoHandEnv, steps: int = 4):
        self.env, self.steps = env, steps

    def run(self, level: Level, seed: int, max_steps: int = 600) -> tuple[list[Obs], list[int]]:
        obs = self.env.reset(PROCEDURE, level, seed)
        seen = {n: np.asarray(lm.xyz, float) for n, lm in obs.landmarks.items()}
        right = seen["sleeve_R_cuff"][:2] - seen["sleeve_L_cuff"][:2]
        right /= np.linalg.norm(right)
        up = np.array([-right[1], right[0]])
        runner, frames, ends = TwoHandRunner(), [obs], []

        def p(*names):
            return np.mean([seen[n] for n in names], axis=0)

        for fold in range(self.steps):
            if fold == 0:
                left_wp = fold_path(p("sleeve_L_cuff"), p("centerline"))
                runner.load(left_wp, hold(len(left_wp)))
            elif fold == 1:
                right_wp = fold_path(p("sleeve_R_cuff"), p("centerline"))
                runner.load(hold(len(right_wp)), right_wp)
            elif fold == 2:
                runner.load(fold_path(p("hem_L"), p("shoulder_L")), fold_path(p("hem_R"), p("shoulder_R")))
            else:
                x = self.env.sim.positions()
                s, t = x[:, :2] @ right, x[:, :2] @ up
                lo, hi = s <= s.min() + EDGE_BAND, s >= s.max() - EDGE_BAND
                runner.load(fold_path(_corner(x, t, lo, True), _corner(x, t, hi, True) * [1, 1, 0]),
                            fold_path(_corner(x, t, lo, False), _corner(x, t, hi, False) * [1, 1, 0]))
            for _ in range(max_steps):
                acts = runner.next_actions()
                if acts is None:
                    break
                obs = self.env.step2(acts)
                frames.append(obs)
                for n, lm in obs.landmarks.items():
                    if lm.visible:
                        seen[n] = np.asarray(lm.xyz, float)
            ends.append(len(frames) - 1)
        return frames, ends


CORNER_INSET = 0.02  # metres: grasp this far in from a stack corner, so the pinch takes every layer


def _corner(x: np.ndarray, t: np.ndarray, band: np.ndarray, top: bool) -> np.ndarray:
    """Top (or bottom) end of an edge band of the folded stack, moved CORNER_INSET toward the
    stack's centre, at the stack's top surface there."""
    i = np.flatnonzero(band)[np.argmax(t[band]) if top else np.argmin(t[band])]
    to_c = x[:, :2].mean(axis=0) - x[i, :2]
    xy = x[i, :2] + CORNER_INSET * to_c / np.linalg.norm(to_c)
    near = np.linalg.norm(x[:, :2] - xy, axis=1) < 0.015
    return np.r_[xy, x[near, 2].max() if near.any() else x[i, 2]]


def template4_two_hand(env: TwoHandEnv, level: Level, seed: int) -> FoldTemplate:
    last = Fold4TwoHand(env).run(level, seed)[0][-1]
    return FoldTemplate(procedure_id=PROCEDURE, mask=last.garment_mask.copy(),
                        landmarks={n: lm.xyz.copy() for n, lm in last.landmarks.items()})


def contact_sheet(env: TwoHandEnv, cases: list[tuple[Level, int]], out: Path) -> None:
    w, h = 320, 240
    sheet = Image.new("RGB", (w * 5, (h + 18) * len(cases)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (level, seed) in enumerate(cases):
        frames, ends = Fold4TwoHand(env).run(level, seed)
        for c, k in enumerate([0, *ends]):
            sheet.paste(Image.fromarray(frames[k].rgb["cam_top"]).resize((w, h)), (c * w, r * (h + 18) + 18))
            label = "start" if c == 0 else f"after fold {c}"
            draw.text((c * w + 4, r * (h + 18) + 3),
                      f"{level} seed {seed}: {label}  mask px {int(frames[k].garment_mask.sum())}", fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("ditto_baseline/results/flatnfold/figures/two_hand_fold4.png"))
    args = ap.parse_args()
    env = TwoHandEnv()
    contact_sheet(env, [("L0", 0), ("L1", 1), ("L2", 2), ("L3", 0)], args.out)
    env.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
