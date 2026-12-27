"""Model 1 v7: the demonstrator's hand path, aligned onto the live scene, as pointer targets.

Why. On validation (seeds 125-129) DITTO and Model 1 v6 fail on different scenes. When
the live garment is a moved and turned copy of the demo garment (L0/L1), DITTO's replay
of the demo hand path is exact and v6's learned waypoints land 3-8 cm off. When size,
stiffness and wrinkles change (L2/L3), the rigid replay misses and v6's landmark
pointer does better. v7 gives the policy both: the aligned path's key points become
extra pointer targets next to the landmarks, and the policy learns when to follow the
path and when to point at landmarks instead.

What is computed, once per trial, from the first observation:
  1. ``DittoBaseline._plan``: DITTO's own code. One rigid motion (yaw + table-plane
     translation, RANSAC over the landmarks visible in both scenes) takes the demo's
     first frame onto the live scene, and both hands' recorded paths are warped by it,
     with grasps lowered onto the cloth and every point kept inside the workspace.
  2. ``key_points``: the warped path's corners. Every grasp and release point is kept;
     between them, Ramer-Douglas-Peucker keeps the points where the path turns, with the
     smallest tolerance that leaves at most ``PLAN_MAX`` points.
  3. ``fit_error``: RMS distance between the warped demo landmarks and the live ones.
     Small when the scene is a moved copy of the demo; large when the garment changed
     size or shape, which is when the path should not be trusted.

Zero-update rule: all of this reads only ``Demo`` (frames and ``hands``) and the live
observation, inside one trial; nothing is trained, retrieved or remembered across trials.
Disclosure: v7 reads ``Demo.hands`` and reuses DITTO's alignment step, so its comparison
with DITTO measures what learning adds on top of retargeting, not learning instead of it.
"""
from __future__ import annotations

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
from ditto_baseline.geometry import warp
from ditto_baseline.policy import GRIP_CLOSED, DittoBaseline, _rdp_keep
from interfaces.constants import LANDMARK_NAMES

PLAN_MAX = 48        # key points kept per trial (covers 95-100% of the expert's L0/L1 targets)
PLAN_DIM = 17        # per key point: see plan_tokens
POS_SCALE = 0.3      # as act_v2.POS_SCALE
FIT_SCALE = 0.03     # metres: the success rule's landmark tolerance
RDP_TOLS = (0.002, 0.004, 0.006, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08)


def _landmark_dict(lm: np.ndarray) -> dict:
    """(12, 5) landmark array -> {name: object with .xyz and .visible} (present ones only)."""
    return {n: SimpleNamespace(xyz=lm[k, :3].astype(float), visible=bool(lm[k, 3] > 0.5))
            for k, n in enumerate(LANDMARK_NAMES) if lm[k, 4] > 0.5}


def demo_from_arrays(ee: np.ndarray, grip: np.ndarray, t: np.ndarray, lm0: np.ndarray) -> SimpleNamespace:
    """A ``Demo`` stand-in built from a recorded expert episode (``grid_data`` arrays), with
    exactly what ``record_demo`` puts in ``Demo.hands`` and the first frame's landmarks."""
    hands = {name: SimpleNamespace(t=np.asarray(t, float), pos=np.asarray(ee[:, h], float),
                                   gripper=np.asarray(grip[:, h], float))
             for h, name in enumerate(("left", "right"))}
    return SimpleNamespace(hands=hands, source="softgym",
                           frames=[SimpleNamespace(landmarks=_landmark_dict(lm0))])


def aligned_plan(demo, live_landmarks: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """DITTO's plan for this demo and live scene: waypoints (Q, 2, 3), grippers (Q, 2),
    and the alignment's RMS landmark error in metres (nan when nothing could be fitted)."""
    pol = DittoBaseline(seed=0)
    pol.reset(demo)
    queue = pol._plan(SimpleNamespace(landmarks=live_landmarks))
    if not queue:
        return np.zeros((0, 2, 3)), np.zeros((0, 2)), float("nan")
    pos = np.stack([q[0] for q in queue]).astype(float)
    grip = np.stack([q[1] for q in queue]).astype(float)
    common = [n for n, lm in live_landmarks.items() if lm.visible and n in pol._demo_lm]
    if not common:
        return pos, grip, float("nan")
    r, t = pol.alignment
    src = warp(np.array([pol._demo_lm[n] for n in common]), r, t)
    dst = np.array([live_landmarks[n].xyz for n in common], float)
    err = float(np.sqrt((np.linalg.norm((src - dst)[:, :2], axis=1) ** 2).mean()))
    return pos, grip, err


def key_points(pos: np.ndarray, grip: np.ndarray, max_n: int = PLAN_MAX
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The plan's corners: (P, 2, 3) points, (P, 2) gripper after each, (P,) grasp/release flag.

    Grasp and release points (and the first and last point) are always kept; between
    them the path is thinned with the smallest tolerance that fits ``max_n``. If the
    anchors alone are too many, the last ``max_n`` are dropped (never happens in the
    grid procedures, which have at most a few grasps)."""
    if len(pos) == 0:
        return np.zeros((0, 2, 3)), np.zeros((0, 2)), np.zeros(0, bool)
    closed = grip >= GRIP_CLOSED
    anchor = np.zeros(len(pos), bool)
    anchor[[0, -1]] = True
    anchor[1:] |= (closed[1:] != closed[:-1]).any(axis=1)
    anchor[:-1] |= (closed[1:] != closed[:-1]).any(axis=1)     # the point reached before a grip change
    flat = pos.reshape(len(pos), 6)
    keep = anchor
    for tol in RDP_TOLS:
        keep = anchor.copy()
        cuts = np.flatnonzero(anchor)
        for a, b in pairwise(cuts):
            if b - a >= 2:
                keep[a:b + 1] |= _rdp_keep(flat[a:b + 1], tol)
        # a grip change on the spot repeats a position: keep one entry per (position, grip)
        idx = np.flatnonzero(keep)
        dup = np.zeros(len(idx), bool)
        dup[:-1] = (np.abs(pos[idx[1:]] - pos[idx[:-1]]).max(axis=(1, 2)) < 1e-6) & \
                   (closed[idx[1:]] == closed[idx[:-1]]).all(axis=1)
        keep[idx[dup]] = False
        if keep.sum() <= max_n:
            break
    idx = np.flatnonzero(keep)[:max_n]
    changes = np.zeros(len(pos), bool)
    changes[1:] = (closed[1:] != closed[:-1]).any(axis=1)
    return pos[idx], np.clip(grip[idx], 0, 1), changes[idx]


def plan_tokens(kp: np.ndarray, kg: np.ndarray, kc: np.ndarray, fit_err: float,
                ee: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(PLAN_MAX, PLAN_DIM) tokens and a (PLAN_MAX,) validity mask.

    Per key point: both hands' positions (6), each relative to that hand's current
    gripper (6), the grippers after it (2), its order (1), whether a grip changes there
    (1), and the alignment's fit error (1, in units of the 3 cm success tolerance)."""
    tok = np.zeros((PLAN_MAX, PLAN_DIM), np.float32)
    mask = np.zeros(PLAN_MAX, bool)
    n = min(len(kp), PLAN_MAX)
    if n == 0:
        return tok, mask
    fe = 10.0 if not np.isfinite(fit_err) else min(fit_err / FIT_SCALE, 10.0)
    kp = kp[:n]
    tok[:n, 0:6] = kp.reshape(n, 6) / POS_SCALE
    tok[:n, 6:12] = (kp - ee[None]).reshape(n, 6) / POS_SCALE
    tok[:n, 12:14] = kg[:n]
    tok[:n, 14] = np.arange(n) / PLAN_MAX
    tok[:n, 15] = kc[:n]
    tok[:n, 16] = fe
    mask[:n] = True
    return tok, mask


def plan_for_episode(demo_ep: dict, live_lm0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Training: the key points a policy would see when ``demo_ep`` (a grid_data episode)
    is the demonstration and the live scene's first landmarks are ``live_lm0``."""
    demo = demo_from_arrays(demo_ep["ee"], demo_ep["grip"], demo_ep["t"], demo_ep["lm"][0])
    pos, grip, err = aligned_plan(demo, _landmark_dict(live_lm0))
    kp, kg, kc = key_points(pos, grip)
    return kp.astype(np.float32), kg.astype(np.float32), kc, err


def plan_for_trial(demo, obs) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Test time: the same, from the harness's ``Demo`` and the trial's first ``Obs``."""
    pos, grip, err = aligned_plan(demo, obs.landmarks)
    kp, kg, kc = key_points(pos, grip)
    return kp.astype(np.float32), kg.astype(np.float32), kc, err


FOLLOW_TOL = 0.002     # metres: an expert target "is" a demo key point within this distance
FOLLOW_SHARE = 0.9     # share of an episode's targets that must be key points to label it "follow"


def follow_share(kp: np.ndarray, wp: np.ndarray, ee: np.ndarray, tol: float = FOLLOW_TOL) -> float:
    """v8 training label: the share of the expert's steps whose targets are the aligned demo's key
    points (an idle hand, whose target is where it already is, agrees). On training pairs this is
    0.91 on average at L0/L1 and 0.07-0.09 at L2/L3, where the garment's size and shape differ."""
    if len(wp) == 0 or len(kp) == 0:
        return 0.0
    ok = np.ones(len(wp), bool)
    for h in range(2):
        idle = np.linalg.norm(wp[:, h] - ee[:len(wp), h], axis=1) < 1e-4
        near = np.linalg.norm(wp[:, h][:, None] - kp[None, :, h], axis=-1).min(1) < tol
        ok &= idle | near
    return float(ok.mean())
