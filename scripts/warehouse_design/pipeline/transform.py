"""Split oversized end-effector steps into equal sub-steps (team decision, 2026-11-30).

Real hand and robot recordings at 13-30 Hz often move more than the action contract's
+/-0.05 m / +/-0.15 rad per step. Instead of clipping (which changes the path) or
quarantining every real episode, each such step is divided into the fewest equal
sub-steps that fit the bounds:

* positions and time are interpolated linearly;
* rotation uses equal increments of the step's own rotation vector, so the
  sub-steps compose exactly to the recorded rotation (``d_rot = R[t+1] R[t]^-1``);
* the gripper keeps its previous value until the last sub-step, so every action's
  gripper still equals the next state's gripper.

The recorded path, its end points and its timing are unchanged. A single step longer
than ``GLITCH_M`` is not physical motion (a tracker jump); it is left as it is and the
episode is quarantined by the ``glitch`` check.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from interfaces.constants import MAX_D_POS, MAX_D_ROT
from scipy.spatial.transform import Rotation
from warehouse_design.pipeline.common import EE_SPACES, Episode

GLITCH_M = 0.25                # one step longer than this is a tracker jump, not motion
_ARMS = ((slice(0, 3), slice(3, 6), 6), (slice(7, 10), slice(10, 13), 13))   # pos, rot, grip in actions
_STATE_ARMS = ((slice(0, 3), slice(3, 6), 6), (slice(7, 10), slice(10, 13), 13))


def max_step_m(actions: np.ndarray) -> float:
    if len(actions) == 0:
        return 0.0
    return float(max(np.linalg.norm(actions[:, p], axis=1).max() for p, _, _ in _ARMS))


def n_parts(actions: np.ndarray) -> np.ndarray:
    """Sub-steps needed per step so every component fits the bounds (1 = unchanged)."""
    need = np.ones(len(actions), dtype=np.int64)
    for pos, rot, _ in _ARMS:
        need = np.maximum(need, np.ceil(np.abs(actions[:, pos]).max(axis=1) / MAX_D_POS - 1e-9))
        need = np.maximum(need, np.ceil(np.abs(actions[:, rot]).max(axis=1) / MAX_D_ROT - 1e-9))
    return need.astype(np.int64)


def subdivide(ep: Episode) -> Episode:
    """The episode with oversized steps split; non-EE spaces and glitchy episodes unchanged."""
    if ep.action_space not in EE_SPACES or len(ep.actions) == 0 \
            or not (np.isfinite(ep.states).all() and np.isfinite(ep.actions).all()):
        return ep
    raw_max = max_step_m(ep.actions)
    meta = {**ep.meta, "max_raw_step_m": raw_max, "n_raw_actions": len(ep.actions)}
    if raw_max > GLITCH_M:
        return replace(ep, meta={**meta, "n_split_steps": 0})
    parts = n_parts(ep.actions)
    if (parts == 1).all():
        return replace(ep, meta={**meta, "n_split_steps": 0},
                       extras={**ep.extras, "source_step": np.arange(len(ep.actions), dtype=np.int32)})

    s, a = ep.states.astype(np.float64), ep.actions.astype(np.float64)
    new_s, new_a, src = [s[0]], [], []
    for t, k in enumerate(parts):
        k = int(k)
        if k == 1:
            new_s.append(s[t + 1])
            new_a.append(a[t])
            src.append(t)
            continue
        for j in range(1, k + 1):
            f = j / k
            act = np.empty(14)
            if j == k:
                st = s[t + 1].copy()                           # land exactly on the recorded state
            else:
                st = s[t] + f * (s[t + 1] - s[t])              # positions and time
            for (sp, sr, sg), (ap, ar, ag) in zip(_STATE_ARMS, _ARMS):
                act[ap] = a[t, ap] / k                         # k equal parts sum to the recorded step
                act[ar] = a[t, ar] / k
                act[ag] = a[t, ag] if j == k else s[t, sg]
                if j < k:
                    st[sr] = (Rotation.from_rotvec(f * a[t, ar]) * Rotation.from_rotvec(s[t, sr])).as_rotvec()
                    st[sg] = s[t, sg]
            new_s.append(st)
            new_a.append(act)
            src.append(t)
    states = np.asarray(new_s, np.float32)
    actions = np.asarray(new_a, np.float32)
    fps = ep.fps * len(actions) / len(ep.actions)     # mean rate after splitting; 0 stays unknown
    return replace(ep, states=states, actions=actions, fps=fps,
                   extras={**ep.extras, "source_step": np.asarray(src, np.int32)},
                   meta={**meta, "n_split_steps": int((parts > 1).sum()), "raw_fps": ep.fps})
