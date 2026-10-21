"""The skill library — the four manipulation primitives. WORKFLOW §2.5.

The 7-primitive wishlist was cut to **four**: ``grasp``, ``fold``, ``smooth``,
``release`` (WORKFLOW §2.5). ``pull`` / ``align`` / ``regrasp`` are not new
verbs — they are *compositions* of these four (see ``COMPOSITIONS``), or 298B
work. Keeping the verb set minimal is what lets the DSL grammar stay small and
the Model-3 comparison stay honest.

This package is **DSL-agnostic on purpose**: a skill takes primitive arguments
(a landmark name, a hand), not a DSL node. Model 3 binds DSL ops to skills in
``zupa.models.m3_hier.grounding``; other consumers can drive the same skills
however they like. Each skill exposes:

- ``target(obs)`` — the world-frame point to drive the end-effector toward, or
  ``None`` when there is no motion (release) or the point is not groundable
  (occluded landmark, fold line without a centerline).
- ``terminal_gripper`` — the gripper command once the target is reached
  (0 = open, 1 = closed).

Geometry (``resolve_point``, ``visible_centroid``, ``clip_step``) lives here so
the library is self-contained and depends only on the data contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from zupa.interfaces.constants import FOLD_LINE_PREFIX, MAX_D_POS
from zupa.interfaces.schema import Obs

Hand = str  # "L" | "R"; constrained upstream by the DSL


# --- geometry ---------------------------------------------------------------


def resolve_point(name: str, obs: Obs) -> np.ndarray | None:
    """Resolve a landmark / fold-line name to a world-frame point, or None.

    None means 'not groundable right now': an occluded landmark, or a fold line
    with no visible centerline to proxy to. The caller decides how to react.
    """
    lm = obs.landmarks.get(name)
    if lm is not None:
        return np.asarray(lm.xyz, dtype=float) if lm.visible else None

    if name.startswith(FOLD_LINE_PREFIX):
        cl = obs.landmarks.get("centerline")
        if cl is not None and cl.visible:
            return np.asarray(cl.xyz, dtype=float)
    return None


def visible_centroid(obs: Obs) -> np.ndarray | None:
    """Centroid of the visible landmarks — the 'whole garment' target."""
    pts = [np.asarray(lm.xyz, dtype=float) for lm in obs.landmarks.values() if lm.visible]
    return np.mean(pts, axis=0) if pts else None


def clip_step(delta: np.ndarray, max_norm: float = MAX_D_POS) -> np.ndarray:
    """Clip a desired displacement to the per-step translation limit."""
    delta = np.asarray(delta, dtype=float)
    n = float(np.linalg.norm(delta))
    if n <= max_norm or n == 0.0:
        return delta
    return delta * (max_norm / n)


# --- the four primitives ----------------------------------------------------


@dataclass(frozen=True)
class GraspSkill:
    """Close the ``hand`` gripper on the garment at ``landmark``."""
    landmark: str
    hand: Hand
    name: ClassVar[str] = "grasp"
    terminal_gripper: ClassVar[float] = 1.0  # close on contact

    def target(self, obs: Obs) -> np.ndarray | None:
        return resolve_point(self.landmark, obs)


@dataclass(frozen=True)
class FoldSkill:
    """Carry the held point to ``dst`` (a landmark or a fold line)."""
    src: str
    dst: str
    name: ClassVar[str] = "fold"
    terminal_gripper: ClassVar[float] = 1.0  # keep holding through the fold

    def target(self, obs: Obs) -> np.ndarray | None:
        return resolve_point(self.dst, obs)


@dataclass(frozen=True)
class SmoothSkill:
    """Flatten wrinkles over ``region`` (a landmark or the whole garment)."""
    region: str
    name: ClassVar[str] = "smooth"
    terminal_gripper: ClassVar[float] = 0.0  # open hand to press flat

    def target(self, obs: Obs) -> np.ndarray | None:
        if self.region == "garment":
            return visible_centroid(obs)
        return resolve_point(self.region, obs)


@dataclass(frozen=True)
class ReleaseSkill:
    """Open the ``hand`` gripper. No motion target."""
    hand: Hand
    name: ClassVar[str] = "release"
    terminal_gripper: ClassVar[float] = 0.0  # let go

    def target(self, obs: Obs) -> np.ndarray | None:
        return None


Skill = GraspSkill | FoldSkill | SmoothSkill | ReleaseSkill

PRIMITIVES: tuple[str, ...] = ("grasp", "fold", "smooth", "release")

# The three cut verbs, expressed as ordered compositions of the four primitives
# (WORKFLOW §2.5). Documentation + a binding other layers can expand, not new
# grammar: the DSL never gains these as operators.
COMPOSITIONS: dict[str, tuple[str, ...]] = {
    "regrasp": ("release", "grasp"),          # let go, re-acquire
    "pull": ("grasp", "fold"),                # grab a point and move it
    "align": ("grasp", "fold", "smooth"),     # place then flatten to a line
}


__all__ = [
    "COMPOSITIONS",
    "PRIMITIVES",
    "FoldSkill",
    "GraspSkill",
    "Hand",
    "ReleaseSkill",
    "Skill",
    "SmoothSkill",
    "clip_step",
    "resolve_point",
    "visible_centroid",
]
