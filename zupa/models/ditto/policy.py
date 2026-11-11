"""Published baseline: DITTO (Heppert, Argus, Welschehold, Brox & Valada, 2024). Reproduce Table II (LoFTR, no CNOS: 0.2226 rad / 0.0387 m) on rigid objects FIRST, then transfer to garments.

Owner: R2 · Workflow phase: Phase 3

Zero-update, one-shot: ``reset`` reads the demonstration, the first ``act`` aligns
the demo scene to the live scene, and the demonstrated carry is replayed there.

  1. demo -> segments: the path of the part the human moved (``trajectory.py``)
  2. demo frame 0 vs live scene -> one rigid motion, RANSAC + least squares
     (``geometry.py``), the same step DITTO runs on its image correspondences
  3. warp every segment by that motion and drive the end-effector through it:
     approach, descend, close, follow the warped path, open, retreat

Differences from the paper, so the numbers are not read as a DITTO reproduction:
  * correspondences are the 3D garment landmarks every condition receives, not
    LoFTR/RAFT matches on RGB (untextured simulated cloth gives them nothing to
    match, and the CNOS re-detection has no mask to refine here);
  * the motion replayed is the demonstrator's hand track (``Demo.hand_pos`` /
    ``hand_grip``); only when a demo has no hand track is the held part inferred
    from landmark motion;
  * the warp is computed once and replayed open-loop, as in the paper.

Experiment code, results and the report live in ``ditto_baseline/`` (REPORT.md).
"""
from __future__ import annotations

import numpy as np

from zupa.envs.cloth_env import GRIPPER_HOME
from zupa.interfaces.constants import MAX_D_POS
from zupa.interfaces.schema import Action, Demo, Obs
from zupa.models.base import ZeroUpdatePolicy
from zupa.models.ditto.geometry import ransac_rigid, warp
from zupa.models.ditto.trajectory import Segment, demo_landmarks, extract_segments
from zupa.skills.primitives import clip_step

LIFT = 0.08          # approach / retreat height above the first and last point, metres
REACH_TOL = 1e-3
MIN_Z = 0.005        # never command the pinch point into the table


class DittoBaseline(ZeroUpdatePolicy):
    name = "ditto"

    def __init__(self, *, yaw_only: bool = True, seed: int = 0):
        self.yaw_only = yaw_only
        self.seed = seed
        self.alignment: tuple[np.ndarray, np.ndarray] | None = None
        self.inliers = 0

    def reset(self, demo: Demo) -> None:
        self._demo_lm = demo_landmarks(demo)
        self._segments: list[Segment] = extract_segments(demo)
        self._ee = GRIPPER_HOME.copy()
        self._queue: list[tuple[np.ndarray | None, float]] | None = None
        self.alignment = None
        self.inliers = 0

    # -- first live observation: align, warp, plan ----------------------------
    def _align(self, obs: Obs) -> None:
        ref = self._demo_lm[0] if self._demo_lm else {}
        common = [n for n, lm in obs.landmarks.items() if lm.visible and n in ref]
        if not common:
            self.alignment = (np.eye(3), np.zeros(3))
            return
        src = np.array([ref[n] for n in common])
        dst = np.array([obs.landmarks[n].xyz for n in common], float)
        r, t, inl = ransac_rigid(src, dst, yaw_only=self.yaw_only, seed=self.seed)
        self.alignment, self.inliers = (r, t), int(inl.sum())

    def _plan(self) -> list[tuple[np.ndarray | None, float]]:
        r, t = self.alignment
        up = np.array([0.0, 0.0, LIFT])
        queue: list[tuple[np.ndarray | None, float]] = []
        for seg in self._segments:
            path = warp(seg.points, r, t)
            path[:, 2] = np.maximum(path[:, 2], MIN_Z)
            # Sampling 11 frames can catch the hand already lifted when it first reads as
            # closed; the grasp itself happens on the cloth, so close at table height.
            path[0, 2] = MIN_Z
            queue += [(path[0] + up, 0.0), (path[0], 0.0), (None, 1.0)]       # approach, descend, close
            queue += [(p, 1.0) for p in path[1:]]                              # carry along the warped path
            queue += [(None, 0.0), (path[-1] + up, 0.0)]                       # open, retreat
        return queue

    def act(self, obs: Obs) -> Action | None:
        if self._queue is None:
            self._align(obs)
            self._queue = self._plan()
        while self._queue:
            target, grip = self._queue[0]
            if target is None:                                   # gripper-only step
                self._queue.pop(0)
                return Action(d_pos=np.zeros(3), d_rot=np.zeros(3), gripper=grip)
            delta = target - self._ee
            if np.linalg.norm(delta) <= REACH_TOL:
                self._queue.pop(0)
                continue
            step = clip_step(delta, MAX_D_POS)
            self._ee = self._ee + step
            return Action(d_pos=step, d_rot=np.zeros(3), gripper=grip)
        return None
