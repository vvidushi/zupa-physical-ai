"""Flat'n'Fold tracker frame -> simulator frame. Opt-in through ``load_demo(..., frame="sim")``.

Raw Flat'n'Fold tracker frame: metres, y up, table at y ~ -1.266 m, flat shirt centred near
x = 0.09, z = -0.84. Simulator frame: metres, z up, table at z = 0, standard T-shirt centred
near (-0.01, 0.06).

One fixed transform, the same for every episode::

    p_sim = SCALE * R @ (p_raw - RAW_ORIGIN) + SIM_ORIGIN

R
    Proper rotation (x, y, z) -> (x, -z, y): tracker up (+y) becomes simulator up (+z).
RAW_ORIGIN
    Mean flat-shirt centre on the table, from the 17 landmark takes of ``human-hands-v3``
    (table height: median landmark y; table tilt measured at 1.1 degrees, so not corrected).
SIM_ORIGIN
    Centre of the simulator's standard T-shirt (``fold_tshirt_basic``, L0), on the table.
SCALE
    Square root of the shirt-area ratio (width x hem-to-collar height): simulator standard
    T-shirt 0.257 x 0.475 m over the mean human shirt 0.43 x 0.57 m. One factor for all three
    axes, so shapes and angles are preserved.

Positions (points and displacements) are scaled; rotations are not. Absolute orientations
(rotation vectors of world-from-hand rotations O) become ``R O``. World-frame rotation
deltas, as the release stores them (``q[t+1] * q[t]^-1``), become ``R dR R^T``, i.e. their
rotation vectors turn with R.

This does not fit the shirt of any particular test scene: each take's shirt pose and size
still differ from the simulator's (pose spread and per-take size are left to each model).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

R_RAW_TO_SIM = np.array([[1.0, 0.0, 0.0],
                         [0.0, 0.0, -1.0],
                         [0.0, 1.0, 0.0]])
TABLE_Y_RAW = -1.266
RAW_ORIGIN = np.array([0.09, TABLE_Y_RAW, -0.84])
SIM_ORIGIN = np.array([-0.01, 0.06, 0.0])
SCALE = 0.71

FRAMES = ("raw", "sim")
SIM_FRAME_SOURCES = ("softgym",)          # already recorded in the simulator frame
TRACKER_FRAME_SOURCES = ("flatnfold",)    # converted by this module


def points_to_sim(p: np.ndarray) -> np.ndarray:
    """Positions (..., 3) in the tracker frame -> simulator frame."""
    return SCALE * (np.asarray(p, dtype=float) - RAW_ORIGIN) @ R_RAW_TO_SIM.T + SIM_ORIGIN


def points_to_raw(p: np.ndarray) -> np.ndarray:
    """Inverse of :func:`points_to_sim`."""
    return (np.asarray(p, dtype=float) - SIM_ORIGIN) / SCALE @ R_RAW_TO_SIM + RAW_ORIGIN


def displacements_to_sim(d: np.ndarray) -> np.ndarray:
    """Position deltas (..., 3): rotated and scaled, never shifted."""
    return SCALE * np.asarray(d, dtype=float) @ R_RAW_TO_SIM.T


def orientations_to_sim(rotvec: np.ndarray) -> np.ndarray:
    """Absolute orientations as rotation vectors (..., 3): O -> R O. Not scaled."""
    rv = np.asarray(rotvec, dtype=float)
    out = (Rotation.from_matrix(R_RAW_TO_SIM) * Rotation.from_rotvec(rv.reshape(-1, 3))).as_rotvec()
    return out.reshape(rv.shape)


def rotation_deltas_to_sim(rotvec: np.ndarray) -> np.ndarray:
    """World-frame rotation deltas as rotation vectors (..., 3): dR -> R dR R^T. Not scaled."""
    return np.asarray(rotvec, dtype=float) @ R_RAW_TO_SIM.T


def states_to_sim(states: np.ndarray) -> np.ndarray:
    """(T, 15) ``[L pos3 rot3 grip, R pos3 rot3 grip, t]`` -> simulator frame (grippers, t kept)."""
    out = np.array(states, dtype=np.float32, copy=True)
    for o in (0, 7):
        out[:, o:o + 3] = points_to_sim(states[:, o:o + 3])
        out[:, o + 3:o + 6] = orientations_to_sim(states[:, o + 3:o + 6])
    return out


def actions_to_sim(actions: np.ndarray) -> np.ndarray:
    """(T-1, 14) ``[L d_pos3 d_rot3 grip, R ...]`` -> simulator frame (grippers kept)."""
    out = np.array(actions, dtype=np.float32, copy=True)
    for o in (0, 7):
        out[:, o:o + 3] = displacements_to_sim(actions[:, o:o + 3])
        out[:, o + 3:o + 6] = rotation_deltas_to_sim(actions[:, o + 3:o + 6])
    return out
