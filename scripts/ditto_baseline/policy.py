"""Published baseline: DITTO (Heppert, Argus, Welschehold, Brox & Valada, 2024), adapted to two-hand cloth folding.

Owner: R2 · Workflow phase: Phase 3

DITTO learns nothing. It takes the demonstrator's hand paths, moves them to fit the
live scene, and replays them open loop:

  1. ``reset(demo)`` reads both hands' paths from ``Demo.hands`` (position and
     gripper at every recorded step, not only at the 11 camera frames).
  2. The first ``act(obs)`` plans the whole replay. It fits one rigid motion (yaw about
     z + translation in the table plane) from the demo shirt's landmarks in the first
     demo frame to the landmarks visible in the live scene, with RANSAC
     (``geometry.ransac_rigid``), and warps both hand paths by it. Heights are kept
     from the demo: the shirt lies on the same table. ``align=False`` skips the fit
     and replays the paths as recorded (step 1, kept for comparison).
  3. Every ``act(obs)`` moves both hands one step (at most ``MAX_D_POS`` each)
     toward the next recorded point, and opens or closes each gripper where the
     demonstrator did. It returns ``None`` when the path is finished.

Human demos (``load_demo(..., frame="sim")``) need four things a simulator demo already
has. DITTO does them for every demo; a simulator demo comes out unchanged:

  * Fold only. A Flat'n'Fold take starts by lifting the crumpled shirt 0.5-0.7 m and
    shaking it out, then flattens and folds it. The live shirt is already flat, and the
    demo's landmarks describe the flattened shirt, so for a Flat'n'Fold demo ``reset``
    skips everything up to the release after the last grasp that lifts above
    ``SHAKE_OUT_HEIGHT`` (``points_skipped``). Other demos are never cut: the
    simulator's pants fold legitimately arcs up to 0.40 m.
  * Grip where the hand is. The simulator closes or opens a gripper before moving, so
    the hand first reaches the point where the demonstrator's grip changed, then the
    grip changes on the spot.
  * Grasp on the cloth. Human fingertips close 1-7 cm above the table, but the gripper
    only catches cloth within 2 cm, so each grasp point is lowered to ``GRASP_HEIGHT``.
    Every point is kept inside the simulator's workspace (never below the table).
  * Fit the action budget. A human track has 200-1,000 samples, one action each at
    least. If the replay would need more than ``max_actions``, the path is thinned
    (Ramer-Douglas-Peucker on both hands together, with the smallest tolerance that
    fits), always keeping every grasp and release point. ``points_total``,
    ``points_kept``, ``thin_tol`` and ``planned_actions`` record what was done.

Not the paper's pipeline: correspondences will be garment landmarks, not LoFTR/RAFT
matches on RGB, and the replayed motion is the demonstrator's hand path. The Table II
reproduction (rigid objects, authors' code) is in ``ditto_baseline/README.md``.

Four versions, one class (why each exists, and results: ``VERSIONS.md``):

  ``make_policy``           "ditto"           move + turn, as in the paper. The official baseline.
  ``make_policy_scale``     "ditto_scale"     EXTRA: also fits the garment's size. Not in the paper.
  ``make_policy_affine``    "ditto_affine"    EXTRA: also stretches width and length separately
                                              (a garment of another shape). Not in the paper.
  ``make_policy_no_align``  "ditto_no_align"  EXTRA: no fit at all; shows what the fit is worth.
"""
from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from envs.cloth_env import GRIPPER_HOME, WORKSPACE_HI, WORKSPACE_LO, bimanual
from interfaces.base import ZeroUpdatePolicy
from interfaces.constants import MAX_D_POS
from interfaces.schema import Action, Demo, Obs
from skills.primitives import clip_step

from ditto_baseline.geometry import fit_affine_plane, plane_scale, ransac_rigid, warp

HANDS = ("left", "right")
REACH_TOL = 1e-3     # metres: a waypoint counts as reached within this distance
GRIP_CLOSED = 0.5    # gripper values at or above this are closed, as in ClothEnv
GRASP_HEIGHT = 0.01  # metres: grasp points above this are lowered to it (grid sim grasp radius 0.02)
MAX_ACTIONS = 200    # configs/experiment.yaml max_steps, the same for every model
SHAKE_OUT_HEIGHT = 0.30   # metres: in a Flat'n'Fold take, a grasp lifted above this is the shake-out
THIN_TOLS = (0.0, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1)   # metres

Waypoint = tuple[np.ndarray, np.ndarray]   # target positions (2, 3), grippers (2,); left first


def _rdp_keep(points: np.ndarray, tol: float) -> np.ndarray:
    """Ramer-Douglas-Peucker: mask of the points to keep so that no dropped point lies
    farther than ``tol`` from the straight line between its kept neighbours."""
    keep = np.zeros(len(points), dtype=bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = points[b] - points[a]
        rel = points[a + 1:b] - points[a]
        u = np.clip(rel @ seg / max(seg @ seg, 1e-12), 0.0, 1.0)
        dist = np.linalg.norm(rel - u[:, None] * seg, axis=1)
        i = int(np.argmax(dist))
        if dist[i] > tol:
            keep[a + 1 + i] = True
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return keep


def _after_shake_out(pos: np.ndarray, grip: np.ndarray) -> int:
    """Index of the first sample after the shake-out: the sample where the last grasp
    that lifted above SHAKE_OUT_HEIGHT was released (0 when there was none)."""
    closed = grip >= GRIP_CLOSED
    start = 0
    for h in range(closed.shape[1]):
        c = np.r_[False, closed[:, h], False].astype(int)
        for a, b in zip(np.flatnonzero(np.diff(c) == 1), np.flatnonzero(np.diff(c) == -1), strict=True):
            if pos[a:b, h, 2].max() > SHAKE_OUT_HEIGHT:
                start = max(start, min(b, len(pos) - 1))
    return start


def _actions_needed(queue: list[Waypoint], start: np.ndarray) -> int:
    """Actions ``act`` will spend on ``queue``: steps of at most MAX_D_POS per hand, plus
    one on-the-spot action per grip change."""
    ee, closed, n = start, np.zeros(2, dtype=bool), 0
    for target, grip in queue:
        dist = float(np.linalg.norm(target - ee, axis=1).max())
        n += math.ceil(max(dist - REACH_TOL, 0.0) / MAX_D_POS)
        new = grip >= GRIP_CLOSED
        n += int(dist <= REACH_TOL and not np.array_equal(new, closed))
        ee, closed = target, new
    return n


class DittoBaseline(ZeroUpdatePolicy):
    name = "ditto"

    def __init__(self, seed: int = 0, align: bool = True, scale: bool = False,
                 affine: bool = False, max_actions: int = MAX_ACTIONS):
        """``align=False``: replay the recorded path as is. ``scale=True`` (extra, not in
        the paper): the fit also estimates the garment's size in the table plane.
        ``affine=True`` (extra, not in the paper): the fit also stretches width and length
        separately, for a demo garment of a different shape (least squares, all landmarks)."""
        self.seed = seed
        self.align = align
        self.scale = scale
        self.affine = affine
        self.max_actions = max_actions
        self.alignment: tuple[np.ndarray, np.ndarray] = (np.eye(3), np.zeros(3))
        self.inliers = 0
        self.points_total = self.points_kept = self.planned_actions = self.points_skipped = 0
        self.thin_tol = 0.0

    @property
    def size_factor(self) -> float:
        """Live garment size / demo garment size, as fitted (1.0 unless ``scale``)."""
        return plane_scale(self.alignment[0])

    def reset(self, demo: Demo) -> None:
        if demo.hands is None or any(h not in demo.hands for h in HANDS):
            raise ValueError("DITTO needs Demo.hands with 'left' and 'right' tracks")
        left, right = (demo.hands[h] for h in HANDS)
        if len(left.t) != len(right.t) or not np.allclose(left.t, right.t):
            raise ValueError("DITTO needs both hand tracks sampled at the same times")
        pos = np.stack([left.pos, right.pos], axis=1).astype(float)      # (T, 2, 3)
        grip = np.stack([left.gripper, right.gripper], axis=1).astype(float)   # (T, 2)
        # Only Flat'n'Fold takes start with a shake-out; simulator folds can lift as high
        # (the pants fold arcs up to 0.40 m), so they are never cut.
        start = _after_shake_out(pos, grip) if demo.source == "flatnfold" else 0
        self.points_skipped = start
        self._pos, self._grip = pos[start:], grip[start:]
        self._demo_lm = ({n: np.asarray(lm.xyz, float) for n, lm in demo.frames[0].landmarks.items()
                          if lm.visible} if demo.frames else {})
        self._ee = GRIPPER_HOME.copy()       # dead-reckoned hand positions, as every policy does
        self._closed = np.zeros(2, dtype=bool)
        self._queue: list[Waypoint] | None = None
        self.alignment, self.inliers = (np.eye(3), np.zeros(3)), 0
        self.points_total = self.points_kept = self.planned_actions = 0
        self.thin_tol = 0.0

    def _align(self, obs: Obs) -> tuple[np.ndarray, np.ndarray]:
        """Motion (R, t) taking the demo shirt onto the live shirt, from shared landmarks:
        yaw + translation, plus one size factor in the table plane when ``scale``.

        Only landmarks visible in both scenes are used. With none in common, the
        identity is returned and the replay falls back to the recorded path.
        """
        common = [n for n, lm in obs.landmarks.items() if lm.visible and n in self._demo_lm]
        if not common:
            return np.eye(3), np.zeros(3)
        src = np.array([self._demo_lm[n] for n in common])
        dst = np.array([obs.landmarks[n].xyz for n in common], dtype=float)
        if self.affine and len(common) >= 3:
            self.inliers = len(common)
            return fit_affine_plane(src, dst)
        r, t, inliers = ransac_rigid(src, dst, yaw_only=True, with_scale=self.scale, seed=self.seed)
        t = t.copy()
        t[2] = 0.0                           # same table: keep the demo's heights
        self.inliers = int(inliers.sum())
        return r, t

    def _plan(self, obs: Obs) -> list[Waypoint]:
        """The replay: the recorded steps after the first (the start pose), with both
        hands' paths warped onto the live shirt, grasps on the cloth, inside the
        workspace, and thinned only if needed to fit ``max_actions``."""
        if self.align:
            self.alignment = self._align(obs)
        r, t = self.alignment
        pos = warp(self._pos.reshape(-1, 3), r, t).reshape(self._pos.shape)
        pos[..., 2] = self._pos[..., 2]      # same table: heights are never moved or scaled
        grip = np.clip(self._grip, 0.0, 1.0)
        closed = grip >= GRIP_CLOSED
        grasp = np.zeros_like(closed)
        grasp[1:] = closed[1:] & ~closed[:-1]
        pos[..., 2] = np.where(grasp, np.minimum(pos[..., 2], GRASP_HEIGHT), pos[..., 2])
        pos = np.clip(pos, WORKSPACE_LO, WORKSPACE_HI)

        # Grasp and release points split the path; thinning never drops them.
        anchors = np.zeros(len(pos), dtype=bool)
        anchors[[1, -1]] = True
        anchors[1:] |= (closed[1:] != closed[:-1]).any(axis=1)
        idx = np.arange(1, len(pos))
        for tol in THIN_TOLS:
            keep = anchors.copy()
            if tol > 0:
                cuts = np.flatnonzero(anchors)
                for a, b in pairwise(cuts):
                    keep[a:b + 1] |= _rdp_keep(pos[a:b + 1].reshape(b + 1 - a, 6), tol)
            else:
                keep[1:] = True
            idx = np.flatnonzero(keep[1:]) + 1
            queue = self._queue_from(pos, grip, idx)
            if _actions_needed(queue, GRIPPER_HOME) <= self.max_actions:
                break
        self.points_total, self.points_kept, self.thin_tol = len(pos) - 1, len(idx), tol
        self.planned_actions = _actions_needed(queue, GRIPPER_HOME)
        return queue

    @staticmethod
    def _queue_from(pos: np.ndarray, grip: np.ndarray, idx: np.ndarray) -> list[Waypoint]:
        """Waypoints for the kept steps. Where a grip changes, the hand first reaches the
        point with the old grip, then the grip changes on the spot (the simulator grips
        before it moves)."""
        queue: list[Waypoint] = []
        prev = np.zeros(2)
        for i in idx:
            if not np.array_equal(grip[i] >= GRIP_CLOSED, prev >= GRIP_CLOSED):
                queue.append((pos[i], prev))
            queue.append((pos[i], grip[i]))
            prev = grip[i]
        return queue

    def act(self, obs: Obs) -> Action | None:
        if self._queue is None:
            self._queue = self._plan(obs)
        while self._queue:
            target, grip = self._queue[0]
            delta = target - self._ee
            reached = bool((np.linalg.norm(delta, axis=1) <= REACH_TOL).all())
            closed = grip >= GRIP_CLOSED
            if reached and np.array_equal(closed, self._closed):
                self._queue.pop(0)
                continue
            step = np.stack([clip_step(d, MAX_D_POS) for d in delta])
            self._ee = self._ee + step
            self._closed = closed
            if reached:                      # a gripper-only step: nothing left to move
                self._queue.pop(0)
            return bimanual(step, grip)
        return None


def make_policy(seed: int = 0) -> DittoBaseline:
    """Factory for ``python -m eval.run --policy ditto_baseline.policy:make_policy``."""
    return DittoBaseline(seed=seed)


def make_policy_scale(seed: int = 0) -> DittoBaseline:
    """EXTRA version (not in the paper): the fit also corrects the garment's size. See VERSIONS.md."""
    policy = DittoBaseline(seed=seed, scale=True)
    policy.name = "ditto_scale"
    return policy


def make_policy_affine(seed: int = 0) -> DittoBaseline:
    """EXTRA version (not in the paper): the fit also stretches width and length separately,
    for a demo garment of a different shape, e.g. a human demo's shirt. See VERSIONS.md."""
    policy = DittoBaseline(seed=seed, affine=True)
    policy.name = "ditto_affine"
    return policy


def make_policy_no_align(seed: int = 0) -> DittoBaseline:
    """EXTRA version, for comparison: replay the recorded path without aligning it."""
    policy = DittoBaseline(seed=seed, align=False)
    policy.name = "ditto_no_align"
    return policy
