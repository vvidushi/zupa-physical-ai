"""Embodiment grounding: bind DSL ops to skill primitives. §4.3.4.

The geometry and the four primitives live in the shared `zupa.skills` library;
this module is the Model-3-specific binding that says *which skill executes
which DSL op*. Keeping the binding here (not in `zupa.skills`) is what keeps the
skill library reusable by other models and decoupled from the DSL.

Scope (298A prototype; refined in 298B): position-only (``d_rot`` left zero by
the policy), fold lines proxied to the centerline, occluded landmarks reported
as unresolved — all documented in `zupa.skills.primitives`.
"""
from __future__ import annotations

from zupa.models.m3_hier.dsl import Fold, Grasp, Operation, Release, Smooth
from zupa.skills import FoldSkill, GraspSkill, ReleaseSkill, Skill, SmoothSkill, clip_step

__all__ = ["clip_step", "skill_for"]


def skill_for(op: Operation) -> Skill:
    """Map a DSL operation to the skill primitive that executes it."""
    if isinstance(op, Grasp):
        return GraspSkill(landmark=op.landmark, hand=op.hand)
    if isinstance(op, Fold):
        return FoldSkill(src=op.src, dst=op.dst)
    if isinstance(op, Smooth):
        return SmoothSkill(region=op.region)
    if isinstance(op, Release):
        return ReleaseSkill(hand=op.hand)
    raise TypeError(f"no skill bound for op {op!r}")  # pragma: no cover
