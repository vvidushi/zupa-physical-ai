"""Embodiment grounding: DSL args -> robot-frame targets -> Action deltas. §4.3.4.

This is the step that makes Model 3's cross-embodiment claim testable. A DSL op
names *semantic* targets (``corner_TL``, ``fold_line_0``); grounding turns those
names into metric points using the current observation's landmarks, then into a
clipped end-effector delta the shared `Action` can carry.

Deliberate scope (298A prototype; refined in 298B):
- **Position only.** ``d_rot`` is left zero — orientation control for folding is
  298B work. Documented so it is a choice, not an oversight.
- **Fold lines proxy to the centerline landmark.** ``fold_line_N`` is not a
  landmark in `Obs`; until the fold-line geometry is derived we resolve it to the
  ``centerline`` point when visible, else report it unresolved.
- **Occlusion is honest.** A landmark with ``visible=False`` resolves to ``None``;
  the caller decides what to do (the prototype skips; 298B re-detects/waits).
"""
from __future__ import annotations

import numpy as np

from zupa.interfaces.constants import FOLD_LINE_PREFIX, MAX_D_POS
from zupa.interfaces.schema import Obs
from zupa.models.m3_hier.dsl import Fold, Grasp, Operation, Release, Smooth


def resolve_point(name: str, obs: Obs) -> np.ndarray | None:
    """Resolve a DSL landmark/fold-line name to a world-frame point, or None.

    Returns None when the target is occluded or cannot yet be grounded.
    """
    lm = obs.landmarks.get(name)
    if lm is not None:
        return np.asarray(lm.xyz, dtype=float) if lm.visible else None

    if name.startswith(FOLD_LINE_PREFIX):
        # Fold lines are not landmarks; proxy to the centerline point for now.
        cl = obs.landmarks.get("centerline")
        if cl is not None and cl.visible:
            return np.asarray(cl.xyz, dtype=float)
    return None


def op_target(op: Operation, obs: Obs) -> np.ndarray | None:
    """The world-frame point an op drives the end-effector toward.

    ``Release`` has no motion target (returns None). ``Smooth`` over the whole
    garment targets the centroid of the visible landmarks.
    """
    if isinstance(op, Grasp):
        return resolve_point(op.landmark, obs)
    if isinstance(op, Fold):
        return resolve_point(op.dst, obs)
    if isinstance(op, Smooth):
        if op.region == "garment":
            return _visible_centroid(obs)
        return resolve_point(op.region, obs)
    if isinstance(op, Release):
        return None
    return None  # pragma: no cover


def _visible_centroid(obs: Obs) -> np.ndarray | None:
    pts = [np.asarray(lm.xyz, dtype=float) for lm in obs.landmarks.values() if lm.visible]
    if not pts:
        return None
    return np.mean(pts, axis=0)


def clip_step(delta: np.ndarray, max_norm: float = MAX_D_POS) -> np.ndarray:
    """Clip a desired displacement to the per-step translation limit."""
    delta = np.asarray(delta, dtype=float)
    n = float(np.linalg.norm(delta))
    if n <= max_norm or n == 0.0:
        return delta
    return delta * (max_norm / n)


# Terminal gripper command once an op's target is reached. 0 = open, 1 = closed.
_TERMINAL_GRIPPER: dict[type, float] = {
    Grasp: 1.0,    # close on the garment
    Fold: 1.0,     # keep holding through the fold
    Smooth: 0.0,   # open hand to press flat
    Release: 0.0,  # let go
}


def terminal_gripper(op: Operation) -> float:
    return _TERMINAL_GRIPPER[type(op)]


__all__ = ["resolve_point", "op_target", "clip_step", "terminal_gripper"]
