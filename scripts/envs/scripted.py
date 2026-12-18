"""Scripted pick-and-place folds: the Gate 1 "scripted policy" and the expert
behind SoftGym episode generation (WORKFLOW 2.4, dev procedures only).

Each procedure is a sequence of fold steps. A step gives each hand (left,
right) a (grasp landmarks, place landmarks) move, or None to keep that hand
still, and both hands run their moves together. The policy reads landmark
positions from ``Obs`` and dead-reckons both end-effector positions from
``GRIPPER_HOME``, the same way Model 3 does.
"""
from __future__ import annotations

import numpy as np
from eval.metrics import FoldTemplate
from interfaces.base import ZeroUpdatePolicy
from interfaces.constants import DEMO_FRAMES, MAX_D_POS
from interfaces.schema import Action, Demo, HandTrack, Level, Obs
from skills.primitives import clip_step

from envs.cloth_env import GRIPPER_HOME, ClothEnv, bimanual, hands

Point = tuple[str, ...]           # landmarks whose mean is the grasp / place point
Move = tuple[Point, Point]        # (grasp, place) for one hand
FoldStep = tuple[Move | None, Move | None]   # (left hand, right hand); None = idle

# Edge folds hold both corners of the edge, one per hand, the way a person
# folds a towel or a T-shirt body. Sleeves go in one at a time: pulling both
# toward the centre at once drags the whole shirt inward.
TL, TR, BL, BR = "corner_TL", "corner_TR", "corner_BL", "corner_BR"
_SLEEVES_IN: tuple[FoldStep, ...] = (
    ((("sleeve_L_cuff",), ("centerline",)), None),
    (None, (("sleeve_R_cuff",), ("centerline",))),
)
# The shoulders sit under the folded sleeves by now, so each hand pinches
# between the collar and its shoulder, which stays on the top layer.
_BODY_UP: tuple[FoldStep, ...] = (
    ((("collar", "shoulder_L"), ("hem_L",)), (("collar", "shoulder_R"), ("hem_R",))),
)
FOLD_SCRIPTS: dict[str, tuple[FoldStep, ...]] = {
    "fold_towel_half": ((((TL,), (BL,)), ((TR,), (BR,))),),
    "fold_towel_quarters": ((((TL,), (BL,)), ((TR,), (BR,))), (None, ((BR,), (BL,)))),
    "fold_napkin_triangle": ((((TL,), (BR,)), None),),
    "fold_tshirt_basic": _SLEEVES_IN + _BODY_UP,
    "fold_tshirt_sleeves_in": _SLEEVES_IN,
    "fold_longsleeve_basic": _SLEEVES_IN + _BODY_UP,
    "fold_pants_half": ((((TL,), ("hem_L",)), ((TR,), ("hem_R",))),),
}

# --- the folds a human demo shows (eval.fold_labels), as scripted steps -------------------------
# A human demo's answer key is the scripted robot doing the demo's own folds on the test garment,
# not the procedure's script (DITTO report 7.4: all 7 Flat'n'Fold T-shirt takes fold hem-up).
# "waist_L"/"waist_R" are not landmarks: each is that side's hem corner moved by the hem-midpoint
# -> centerline vector (``_DERIVED``). After a hem-up fold the hem corners sit on the shoulders and
# the waist points on the fold edge's side, so a sideways fold can hold each side at two heights.
_HEM_UP: tuple[FoldStep, ...] = (
    ((("hem_L",), ("shoulder_L",)), (("hem_R",), ("shoulder_R",))),
)
HUMAN_FOLD_STEPS: dict[str, tuple[FoldStep, ...]] = {
    "side_in_L": _SLEEVES_IN[:1],
    "side_in_R": _SLEEVES_IN[1:],
    "half_up": _HEM_UP,
    "half_down": _BODY_UP,
    "sideways_LR": (((("hem_L",), ("hem_R",)), (("waist_L",), ("waist_R",))),),
    "sideways_RL": (((("hem_R",), ("hem_L",)), (("waist_R",), ("waist_L",))),),
}


def _waist(side: str):
    return lambda seen: seen[f"hem_{side}"] + seen["centerline"] - (seen["hem_L"] + seen["hem_R"]) / 2


_DERIVED = {"waist_L": _waist("L"), "waist_R": _waist("R")}


# A collar-down fold after a hem-up fold folds the folded body in half again: the hem corners
# now lie on the shoulders, so both layers there go onto the waist points, the folded body's middle.
_HALF_DOWN_AGAIN: tuple[FoldStep, ...] = (
    ((("hem_L",), ("waist_L",)), (("hem_R",), ("waist_R",))),
)


def script_from_labels(labels: list[str]) -> tuple[FoldStep, ...]:
    """The scripted steps for a demo's fold labels (``eval.fold_labels``), in the demo's order."""
    if not labels:
        raise ValueError("the demo shows no fold")
    unknown = sorted(set(labels) - set(HUMAN_FOLD_STEPS))
    if unknown:
        raise ValueError(f"no scripted step for fold labels {unknown}")
    steps: list[FoldStep] = []
    for i, lab in enumerate(labels):
        again = lab == "half_down" and "half_up" in labels[:i]
        steps += _HALF_DOWN_AGAIN if again else HUMAN_FOLD_STEPS[lab]
    return tuple(steps)

LIFT = 0.08         # approach / retreat height above the cloth, metres
PLACE_Z = 0.01      # release height above the place landmark
ARC_POINTS = 9      # waypoints on the fold arc
REACH_TOL = 1e-3


class PickPlacePolicy(ZeroUpdatePolicy):
    name = "scripted"

    def __init__(self, scripts: dict[str, tuple[FoldStep, ...]] | None = None):
        self.scripts = FOLD_SCRIPTS if scripts is None else scripts

    def reset(self, demo: Demo) -> None:
        self._steps = list(self.scripts[demo.procedure_id])
        self._ee = GRIPPER_HOME.copy()     # (2, 3): left, right
        self._queue: list[tuple[list[np.ndarray | None], np.ndarray]] = []
        self._seen: dict[str, np.ndarray] = {}

    def _see(self, obs: Obs) -> None:
        """Track each landmark: current position if visible, else where it was last seen."""
        for name, lm in obs.landmarks.items():
            if lm.visible or name not in self._seen:
                self._seen[name] = np.asarray(lm.xyz, dtype=float)

    def _point(self, names: Point) -> np.ndarray:
        return np.mean([_DERIVED[n](self._seen) if n in _DERIVED else self._seen[n]
                        for n in names], axis=0)

    def _waypoints(self, src: np.ndarray, dst: np.ndarray) -> list[tuple[np.ndarray | None, float]]:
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
        return [
            (src + up, 0.0), (src, 0.0), (None, 1.0),             # approach, descend, close
            *((p, 1.0) for p in arc),                             # swing over the hinge
            (dst + np.array([0, 0, PLACE_Z]), 1.0), (None, 0.0),  # set down, open
            (dst + up, 0.0),                                      # retreat
        ]

    def _plan(self, step: FoldStep) -> None:
        """Both hands' waypoints in lockstep; an idle hand stays where it is, open.

        Every move has the same waypoint pattern, so the hands close and open
        on the same action.
        """
        per_hand = [
            self._waypoints(self._point(move[0]), self._point(move[1])) if move else None
            for move in step
        ]
        template = next(w for w in per_hand if w is not None)
        for h, w in enumerate(per_hand):
            if w is None:
                per_hand[h] = [(None if t is None else self._ee[h].copy(), 0.0) for t, _ in template]
        self._queue = [
            ([per_hand[0][k][0], per_hand[1][k][0]], np.array([per_hand[0][k][1], per_hand[1][k][1]]))
            for k in range(len(template))
        ]

    def act(self, obs: Obs) -> Action | None:
        self._see(obs)
        while True:
            if not self._queue:
                if not self._steps:
                    return None
                self._plan(self._steps.pop(0))
            targets, grips = self._queue[0]
            if all(t is None for t in targets):      # a gripper-only step
                self._queue.pop(0)
                return bimanual(np.zeros((2, 3)), grips)
            delta = np.stack([np.zeros(3) if t is None else t - ee
                              for t, ee in zip(targets, self._ee)])
            if (np.linalg.norm(delta, axis=1) <= REACH_TOL).all():
                self._queue.pop(0)
                continue
            step = np.stack([clip_step(d, MAX_D_POS) for d in delta])
            self._ee = self._ee + step
            return bimanual(step, grips)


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
        return bimanual(
            np.stack([clip_step(self._rng.uniform(-MAX_D_POS, MAX_D_POS, 3), MAX_D_POS)
                      for _ in range(2)]),
            (self._rng.random(2) < 0.5).astype(float),
        )


# --- one-shot demos and fold templates ----------------------------------------
# Adapted from Zoheb's scripts/demo_fold.py (298-88): record the scripted fold as
# the single demonstration, and build the success template from its last frame.


def record_demo(env: ClothEnv, procedure_id: str, level: Level = "L0", seed: int = 0,
                max_steps: int = 200, script: tuple[FoldStep, ...] | None = None) -> Demo:
    """Run the scripted fold and keep ``DEMO_FRAMES`` evenly spaced frames as the Demo.

    The first frame is the start state and the last is the folded result, which
    ``template_from_demo`` turns into the success target. ``Demo.hands`` keeps
    both hands' paths at every step, not only at the kept frames. ``script``
    replaces the procedure's own fold steps (a human demo's folds, ``script_from_labels``).
    """
    obs = env.reset(procedure_id=procedure_id, level=level, seed=seed)
    policy = PickPlacePolicy(None if script is None else {procedure_id: script})
    policy.reset(Demo(procedure_id=procedure_id, take=0, frames=[], source="softgym"))
    frames = [obs]
    t, pos, rot, grip = [obs.t], [env.sim.grippers().copy()], [np.zeros((2, 3))], [np.zeros(2)]
    for _ in range(max_steps):
        action = policy.act(obs)
        if action is None:
            break
        obs = env.step(action)
        frames.append(obs)
        _, d_rot, g = hands(action)
        t.append(obs.t)
        pos.append(env.sim.grippers().copy())
        rot.append(rot[-1] + d_rot)     # a pinch point has no orientation: the commanded total
        grip.append(g)
    idx = np.linspace(0, len(frames) - 1, DEMO_FRAMES).round().astype(int)
    pos, rot, grip = np.stack(pos), np.stack(rot), np.stack(grip)
    tracks = {name: HandTrack(t=np.array(t), pos=pos[:, i], rot=rot[:, i], gripper=grip[:, i])
              for i, name in enumerate(("left", "right"))}
    return Demo(procedure_id=procedure_id, take=seed, frames=[frames[i] for i in idx],
                source="softgym", hands=tracks)


def template_from_demo(demo: Demo) -> FoldTemplate:
    """The canonical target state: the demo's final mask and landmark positions."""
    last = demo.frames[-1]
    return FoldTemplate(
        procedure_id=demo.procedure_id,
        mask=last.garment_mask.copy(),
        landmarks={n: lm.xyz.copy() for n, lm in last.landmarks.items()},
        landmark_uv={n: lm.uv.copy() for n, lm in last.landmarks.items()},
        visible={n: bool(lm.visible) for n, lm in last.landmarks.items()},
    )
