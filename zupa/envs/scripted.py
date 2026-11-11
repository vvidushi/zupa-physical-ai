"""Scripted pick-and-place folds: the Gate 1 "scripted policy" and the expert
behind SoftGym episode generation (WORKFLOW 2.4, dev procedures only).

Each procedure is a sequence of (grasp landmark, place landmark) pairs. The
policy reads landmark positions from ``Obs`` and dead-reckons its own
end-effector position from ``GRIPPER_HOME``, the same way Model 3 does.
"""
from __future__ import annotations

import numpy as np

from zupa.envs.cloth_env import GRIPPER_HOME, ClothEnv
from zupa.eval.metrics import FoldTemplate
from zupa.interfaces.constants import DEMO_FRAMES, MAX_D_POS
from zupa.interfaces.schema import Action, Demo, Level, Obs
from zupa.models.base import ZeroUpdatePolicy
from zupa.skills.primitives import clip_step

Point = tuple[str, ...]   # landmarks whose mean is the grasp / place point

# One gripper cannot fold an edge by its corners without dragging the far
# corner (the edge is shorter than the diagonal it would have to span), so an
# edge fold pinches the middle of the edge; the corners follow loosely.
TL, TR, BL, BR = "corner_TL", "corner_TR", "corner_BL", "corner_BR"
_SLEEVES_IN = (
    (("sleeve_L_cuff",), ("centerline",)), (("sleeve_R_cuff",), ("centerline",)),
)
_BODY_UP = ((("collar",), ("hem_L", "hem_R")),)   # the shoulder midpoint is the neck hole
FOLD_SCRIPTS: dict[str, tuple[tuple[Point, Point], ...]] = {
    "fold_towel_half": (((TL, TR), (BL, BR)),),
    "fold_towel_quarters": (((TL, TR), (BL, BR)), ((BR,), (BL,))),
    "fold_napkin_triangle": (((TL,), (BR,)),),
    "fold_tshirt_basic": _SLEEVES_IN + _BODY_UP,
    "fold_tshirt_sleeves_in": _SLEEVES_IN,
    "fold_longsleeve_basic": _SLEEVES_IN + _BODY_UP,
    "fold_pants_half": (((TL, TR), ("hem_L", "hem_R")),),
}

LIFT = 0.08         # approach / retreat height above the cloth, metres
PLACE_Z = 0.01      # release height above the place landmark
ARC_POINTS = 9      # waypoints on the fold arc
REACH_TOL = 1e-3


class PickPlacePolicy(ZeroUpdatePolicy):
    name = "scripted"

    def __init__(self, scripts: dict[str, tuple[tuple[Point, Point], ...]] | None = None):
        self.scripts = FOLD_SCRIPTS if scripts is None else scripts

    def reset(self, demo: Demo) -> None:
        self._pairs = list(self.scripts[demo.procedure_id])
        self._ee = GRIPPER_HOME.copy()
        self._queue: list[tuple[np.ndarray | None, float]] = []
        self._seen: dict[str, np.ndarray] = {}

    def _see(self, obs: Obs) -> None:
        """Track each landmark: current position if visible, else where it was last seen."""
        for name, lm in obs.landmarks.items():
            if lm.visible or name not in self._seen:
                self._seen[name] = np.asarray(lm.xyz, dtype=float)

    def _point(self, names: Point) -> np.ndarray:
        return np.mean([self._seen[n] for n in names], axis=0)

    def _plan(self, src: np.ndarray, dst: np.ndarray) -> None:
        """Approach, grasp, swing over the fold hinge on a half circle, release.

        A straight lift-and-carry stretches the flap past its length and drags
        the whole garment; the arc keeps the grasped point at a fixed distance
        from the hinge midway between src and dst.
        """
        up = np.array([0.0, 0.0, LIFT])
        mid = (src + dst) / 2
        radius = np.linalg.norm(dst[:2] - src[:2]) / 2
        arc = [
            mid + (src - mid) * np.cos(a) + np.array([0, 0, max(radius * np.sin(a), PLACE_Z)])
            for a in np.linspace(0, np.pi, ARC_POINTS)[1:]
        ]
        self._queue = [
            (src + up, 0.0), (src, 0.0), (None, 1.0),             # approach, descend, close
            *((p, 1.0) for p in arc),                             # swing over the hinge
            (dst + np.array([0, 0, PLACE_Z]), 1.0), (None, 0.0),  # set down, open
            (dst + up, 0.0),                                      # retreat
        ]

    def act(self, obs: Obs) -> Action | None:
        self._see(obs)
        while True:
            if not self._queue:
                if not self._pairs:
                    return None
                src, dst = self._pairs.pop(0)
                self._plan(self._point(src), self._point(dst))
            target, grip = self._queue[0]
            if target is None:                       # a gripper-only step
                self._queue.pop(0)
                return Action(d_pos=np.zeros(3), d_rot=np.zeros(3), gripper=grip)
            delta = target - self._ee
            if np.linalg.norm(delta) <= REACH_TOL:
                self._queue.pop(0)
                continue
            step = clip_step(delta, MAX_D_POS)
            self._ee = self._ee + step
            return Action(d_pos=step, d_rot=np.zeros(3), gripper=grip)


class RandomPolicy(ZeroUpdatePolicy):
    """Gate 1's other end-to-end check: uniform random actions within the limits."""
    name = "random"

    def __init__(self, seed: int = 0, max_steps: int = 50):
        self._seed, self._max = seed, max_steps

    def reset(self, demo: Demo) -> None:
        self._rng = np.random.default_rng(self._seed)
        self._n = 0

    def act(self, obs: Obs) -> Action | None:
        if self._n >= self._max:
            return None
        self._n += 1
        return Action(
            d_pos=clip_step(self._rng.uniform(-MAX_D_POS, MAX_D_POS, 3), MAX_D_POS),
            d_rot=np.zeros(3),
            gripper=float(self._rng.random() < 0.5),
        )


# --- one-shot demos and fold templates ----------------------------------------
# Adapted from Zoheb's scripts/demo_fold.py (298-88): record the scripted fold as
# the single demonstration, and build the success template from its last frame.


def record_demo(env: ClothEnv, procedure_id: str, level: Level = "L0", seed: int = 0,
                max_steps: int = 200) -> Demo:
    """Run the scripted fold and keep ``DEMO_FRAMES`` evenly spaced frames as the Demo.

    The first frame is the start state and the last is the folded result, which
    ``template_from_demo`` turns into the success target.
    """
    obs = env.reset(procedure_id=procedure_id, level=level, seed=seed)
    policy = PickPlacePolicy()
    policy.reset(Demo(procedure_id=procedure_id, take=0, frames=[], source="softgym"))
    frames = [obs]
    hand = [env.sim.gripper().copy()]
    grip = [0.0]
    for _ in range(max_steps):
        action = policy.act(obs)
        if action is None:
            break
        obs = env.step(action)
        frames.append(obs)
        hand.append(env.sim.gripper().copy())
        grip.append(float(action.gripper >= 0.5))
    idx = np.linspace(0, len(frames) - 1, DEMO_FRAMES).round().astype(int)
    return Demo(procedure_id=procedure_id, take=seed, frames=[frames[i] for i in idx],
                source="softgym", hand_pos=np.array(hand)[idx], hand_grip=np.array(grip)[idx])


def template_from_demo(demo: Demo) -> FoldTemplate:
    """The canonical target state: the demo's final mask and landmark positions."""
    last = demo.frames[-1]
    return FoldTemplate(
        procedure_id=demo.procedure_id,
        mask=last.garment_mask.copy(),
        landmarks={n: lm.xyz.copy() for n, lm in last.landmarks.items()},
    )
