"""Rigid-alignment geometry for DITTO: the part that needs no learned weights.

DITTO (Heppert et al., 2024) finds correspondences between the demonstration
scene and the live scene, fits a rigid motion to them with RANSAC + least
squares, and applies that motion to the demonstrated object trajectory. This
module is the RANSAC + least-squares step, in numpy, over 3D point pairs.

Table-top garments only move in the plane, so the fit is yaw about z plus a 3D
translation (``yaw_only=True``). A free 3D rotation fitted to near-coplanar
points tilts the whole trajectory off the table on small noise.
"""
from __future__ import annotations

import numpy as np

RANSAC_ITERS = 100
INLIER_TOL = 0.03       # metres; same scale as SUCCESS_LANDMARK_EPS


def fit_rigid(src: np.ndarray, dst: np.ndarray, yaw_only: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares R, t with ``dst ~= src @ R.T + t`` (Kabsch). Needs >= 1 pair."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - cs, dst - cd
    if yaw_only:
        h = a[:, :2].T @ b[:, :2]
        theta = np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1]) if np.linalg.norm(h) > 1e-12 else 0.0
        c, s = np.cos(theta), np.sin(theta)
        r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    else:
        u, _, vt = np.linalg.svd(a.T @ b)
        d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
        r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, cd - r @ cs


def ransac_rigid(src: np.ndarray, dst: np.ndarray, *, yaw_only: bool = True,
                 iters: int = RANSAC_ITERS, tol: float = INLIER_TOL,
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robust rigid fit. Returns ``(R, t, inlier_mask)``.

    Seeded, so the same correspondences always give the same alignment; the
    harness needs a trial to be reproducible.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    n = len(src)
    if n == 0:
        raise ValueError("need at least one correspondence")
    if n < 3:
        r, t = fit_rigid(src, dst, yaw_only)
        return r, t, np.ones(n, dtype=bool)

    rng = np.random.default_rng(seed)
    best = np.zeros(n, dtype=bool)
    best_err = np.inf
    for _ in range(iters):
        pick = rng.choice(n, size=3, replace=False)
        r, t = fit_rigid(src[pick], dst[pick], yaw_only)
        err = np.linalg.norm(src @ r.T + t - dst, axis=1)
        inl = err < tol
        score = err[inl].sum() - 1e3 * inl.sum()      # more inliers first, then lower error
        if inl.sum() >= best.sum() and (inl.sum() > best.sum() or score < best_err):
            best, best_err = inl, score
    if best.sum() < 2:
        best = np.ones(n, dtype=bool)                 # nothing agrees: fall back to all pairs
    r, t = fit_rigid(src[best], dst[best], yaw_only)
    return r, t, best


def warp(points: np.ndarray, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.asarray(points, float) @ r.T + t
