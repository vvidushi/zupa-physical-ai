"""Turn a ``Demo`` into DITTO's input: the path of the object the human moved.

DITTO tracks the hand-held object through the demonstration. The shared ``Demo``
carries no hand pose, only garment landmarks per frame, so the held object is
recovered from them: a run of frames in which landmarks travel is one
manipulation, and the landmarks that travel the most are the held part.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from zupa.interfaces.schema import Demo

MOVE_TOL = 0.01          # metres a landmark must travel between frames to count as moving
HELD_FRACTION = 0.5      # landmarks that travelled >= this share of the maximum are "held"


@dataclass
class Segment:
    """One grasp -> carry -> release, as world-frame points in the demo scene."""
    points: np.ndarray        # (K, 3) held-part centroid at each frame of the run
    names: tuple[str, ...]    # landmarks that make up the held part


def demo_landmarks(demo: Demo) -> list[dict[str, np.ndarray]]:
    return [{n: np.asarray(lm.xyz, float) for n, lm in f.landmarks.items()} for f in demo.frames]


def hand_segments(demo: Demo) -> list[Segment]:
    """Each run of closed-gripper frames is one grasp -> carry -> release of the hand itself."""
    closed = np.asarray(demo.hand_grip) >= 0.5
    pos = np.asarray(demo.hand_pos, float)
    segments: list[Segment] = []
    k = 0
    while k < len(closed):
        if not closed[k]:
            k += 1
            continue
        j = k
        while j < len(closed) and closed[j]:
            j += 1
        if j - k >= 2:                     # a single closed frame carries nothing
            segments.append(Segment(points=pos[k:j], names=("hand",)))
        k = j
    return segments


def extract_segments(demo: Demo, move_tol: float = MOVE_TOL,
                     held_fraction: float = HELD_FRACTION) -> list[Segment]:
    """The hand track if the demo has one, else the landmark-motion proxy."""
    if demo.hand_pos is not None and demo.hand_grip is not None:
        return hand_segments(demo)
    return _landmark_segments(demo, move_tol, held_fraction)


def _landmark_segments(demo: Demo, move_tol: float, held_fraction: float) -> list[Segment]:
    frames = demo_landmarks(demo)
    if len(frames) < 2:
        return []
    names = sorted(set.intersection(*(set(f) for f in frames)))
    if not names:
        return []
    xyz = np.stack([[f[n] for n in names] for f in frames])          # (T, N, 3)
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=2)               # (T-1, N)
    moving = step.max(axis=1) > move_tol

    segments: list[Segment] = []
    k = 0
    while k < len(moving):
        if not moving[k]:
            k += 1
            continue
        j = k
        while j < len(moving) and moving[j]:
            j += 1
        # frames k .. j form one manipulation
        travelled = step[k:j].sum(axis=0)
        held = travelled >= held_fraction * travelled.max()
        pts = xyz[k:j + 1][:, held].mean(axis=1)
        segments.append(Segment(points=pts, names=tuple(n for n, h in zip(names, held) if h)))
        k = j
    return segments
