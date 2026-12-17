"""Which folds a demo performs, read from its hand tracks (sleeves in, half folds, sideways).

Used to build the answer key for a human demo: the scripted robot performs the same folds on
the test garment (``envs.scripted.script_from_labels``), so a model that folds the way the demo
shows is scored against that fold, not against the procedure's own script (DITTO report 7.4).

Each grasp after the shake-out is read in the demo shirt's body frame, normalised so the body
spans about -0.5..0.5 (a: hem_L side -> hem_R side, b: hem -> collar). The rules are those of
``ditto_baseline/flatnfold/segments.py`` plus ``half_down`` and the sideways direction:

  side_in_L / side_in_R    one hand, starts out on that side, ends nearer the middle
  half_up                  both hands, from the hem side toward the collar
  half_down                both hands, from the collar side toward the hem
  sideways_LR / _RL        both hands cross the centre line, from the L side / from the R side
  tiny, off_shirt, other   not a fold (patting, sliding the shirt, smoothing): dropped
"""
from __future__ import annotations

import numpy as np
from interfaces.schema import Demo

GRIP_CLOSED = 0.5         # gripper values at or above this are closed, as in ClothEnv
SHAKE_OUT_HEIGHT = 0.30   # metres: in a Flat'n'Fold take, a grasp lifted above this is the shake-out
TINY_M = 0.04             # no hand moved more than this: not a fold
OFF_A, OFF_B = 1.3, 0.9   # |a| / |b| beyond these (body-normalised) is off the shirt
SIDE_START = 0.25         # a one-hand side-in starts at least this far out
INWARD = 0.15             # ... and ends at least this much nearer the middle
TRAVEL = 0.3              # a two-hand fold moves the hands at least this far (normalised)
FOLDS = ("side_in_L", "side_in_R", "half_up", "half_down", "sideways_LR", "sideways_RL")


def after_shake_out(pos: np.ndarray, grip: np.ndarray) -> int:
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


def body_frame(landmarks: dict[str, np.ndarray]):
    """(xy -> normalised (a, b) in the shirt's body, whether the L/R landmark names are mirrored)."""
    p = {k: np.asarray(v, float)[:2] for k, v in landmarks.items()}
    u = (p["hem_R"] - p["hem_L"]) + (p["shoulder_R"] - p["shoulder_L"])
    u /= np.linalg.norm(u)
    v = np.array([-u[1], u[0]])
    mirrored = bool((p["collar"] - (p["hem_L"] + p["hem_R"]) / 2) @ v < 0)
    origin = (p["hem_L"] + p["hem_R"] + p["shoulder_L"] + p["shoulder_R"]) / 4
    width = float((p["hem_R"] - p["hem_L"]) @ u)
    height = float((p["collar"] - (p["hem_L"] + p["hem_R"]) / 2) @ v)

    def to_ab(xy: np.ndarray) -> np.ndarray:
        d = np.asarray(xy, float)[:2] - origin
        return np.array([d @ u / width, d @ v / height])

    return to_ab, mirrored


def label(ab0: list[np.ndarray], ab1: list[np.ndarray], moved: float) -> str:
    """One grasp's label from each closed hand's start and end point (a, b)."""
    if moved < TINY_M:
        return "tiny"
    if any(abs(a) > OFF_A or abs(b) > OFF_B for a, b in (*ab0, *ab1)):
        return "off_shirt"
    if len(ab0) == 1:
        a0, a1 = ab0[0][0], ab1[0][0]
        if abs(a0) > SIDE_START and abs(a1) < abs(a0) - INWARD:
            return "side_in_L" if a0 < 0 else "side_in_R"
        return "other"
    s, e = np.mean(ab0, axis=0), np.mean(ab1, axis=0)
    if s[1] < -0.2 and e[1] - s[1] > TRAVEL:
        return "half_up"
    if s[1] > 0.2 and s[1] - e[1] > TRAVEL:
        return "half_down"
    if abs(e[0] - s[0]) > TRAVEL and np.sign(s[0]) != np.sign(e[0]):
        return "sideways_LR" if s[0] < 0 else "sideways_RL"
    return "other"


def grasp_labels(demo: Demo) -> list[str]:
    """Every grasp's label, in order. The shake-out is skipped for Flat'n'Fold takes only."""
    if not demo.hands or not demo.frames:
        raise ValueError(f"{demo.procedure_id} take {demo.take}: the demo has no hand tracks")
    pos = np.stack([demo.hands[h].pos for h in ("left", "right")], axis=1).astype(float)
    grip = np.stack([demo.hands[h].gripper for h in ("left", "right")], axis=1).astype(float)
    start = after_shake_out(pos, grip) if demo.source == "flatnfold" else 0
    pos, closed = pos[start:], grip[start:] >= GRIP_CLOSED
    to_ab, mirrored = body_frame({k: lm.xyz for k, lm in demo.frames[0].landmarks.items()})
    if mirrored:
        raise ValueError(f"{demo.procedure_id} take {demo.take}: L/R landmark names are mirrored")
    edges = np.flatnonzero(np.diff(np.r_[0, closed.any(axis=1).astype(int), 0]))
    out = []
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        ab0, ab1, moved = [], [], 0.0
        for h in (0, 1):
            on = a + np.flatnonzero(closed[a:b, h])
            if len(on) == 0:
                continue
            p0, p1 = pos[on[0], h], pos[on[-1], h]
            ab0.append(to_ab(p0))
            ab1.append(to_ab(p1))
            moved = max(moved, float(np.linalg.norm(p1[:2] - p0[:2])))
        out.append(label(ab0, ab1, moved))
    return out


def fold_labels(demo: Demo) -> list[str]:
    """The demo's folds in order, without the grasps that are not folds."""
    return [g for g in grasp_labels(demo) if g in FOLDS]
