"""Rigid-alignment geometry for DITTO: the part that needs no learned weights.

DITTO (Heppert et al., 2024) finds correspondences between the demonstration
scene and the live scene, fits a rigid motion to them with RANSAC + least
squares, and applies that motion to the demonstrated object trajectory. This
module is the RANSAC + least-squares step, in numpy, over 3D point pairs.

Table-top garments only move in the plane, so the fit is yaw about z plus a 3D
translation (``yaw_only=True``). A free 3D rotation fitted to near-coplanar
points tilts the whole trajectory off the table on small noise.

``with_scale=True`` (extra, not in the paper) also fits one size factor in the
table plane (a 2D similarity, Umeyama 1991), for garments of a different size.
Heights are never scaled. See ``VERSIONS.md``.
"""
from __future__ import annotations

import numpy as np

RANSAC_ITERS = 100
INLIER_TOL = 0.03       # metres; same scale as SUCCESS_LANDMARK_EPS


def fit_rigid(src: np.ndarray, dst: np.ndarray, yaw_only: bool = True,
              with_scale: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares R, t with ``dst ~= src @ R.T + t`` (Kabsch). Needs >= 1 pair.

    With ``with_scale`` (yaw-only fits), the x-y block of ``R`` also carries one
    size factor ``k``: the transform is yaw + uniform scale in the table plane.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - cs, dst - cd
    if yaw_only:
        h = a[:, :2].T @ b[:, :2]
        theta = np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1]) if np.linalg.norm(h) > 1e-12 else 0.0
        c, s = np.cos(theta), np.sin(theta)
        k = 1.0
        spread = float((a[:, :2] ** 2).sum())
        if with_scale and spread > 1e-12:
            k = float(c * (h[0, 0] + h[1, 1]) + s * (h[0, 1] - h[1, 0])) / spread
        r = np.array([[k * c, -k * s, 0.0], [k * s, k * c, 0.0], [0.0, 0.0, 1.0]])
    else:
        if with_scale:
            raise ValueError("with_scale needs yaw_only=True")
        u, _, vt = np.linalg.svd(a.T @ b)
        d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
        r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, cd - r @ cs


def ransac_rigid(src: np.ndarray, dst: np.ndarray, *, yaw_only: bool = True,
                 with_scale: bool = False, iters: int = RANSAC_ITERS, tol: float = INLIER_TOL,
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robust rigid (or, with ``with_scale``, similarity) fit. Returns ``(R, t, inlier_mask)``.

    Seeded, so the same correspondences always give the same alignment; the
    harness needs a trial to be reproducible.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    n = len(src)
    if n == 0:
        raise ValueError("need at least one correspondence")
    if n < 3:
        r, t = fit_rigid(src, dst, yaw_only, with_scale and n >= 2)
        return r, t, np.ones(n, dtype=bool)

    rng = np.random.default_rng(seed)
    best = np.zeros(n, dtype=bool)
    best_err = np.inf
    for _ in range(iters):
        pick = rng.choice(n, size=3, replace=False)
        r, t = fit_rigid(src[pick], dst[pick], yaw_only, with_scale)
        err = np.linalg.norm(src @ r.T + t - dst, axis=1)
        inl = err < tol
        score = err[inl].sum() - 1e3 * inl.sum()      # more inliers first, then lower error
        if inl.sum() >= best.sum() and (inl.sum() > best.sum() or score < best_err):
            best, best_err = inl, score
    if best.sum() < 2:
        best = np.ones(n, dtype=bool)                 # nothing agrees: fall back to all pairs
    r, t = fit_rigid(src[best], dst[best], yaw_only, with_scale)
    return r, t, best


def warp(points: np.ndarray, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.asarray(points, float) @ r.T + t


def plane_scale(r: np.ndarray) -> float:
    """The size factor in the table plane: 1.0 for a rigid fit, the scale of a similarity
    fit, and the area ratio's square root for an affine fit."""
    return float(np.sqrt(abs(np.linalg.det(r[:2, :2]))))


def fit_affine_plane(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """EXTRA (not in the paper): least-squares affine map in the table plane, src -> dst.

    Turn, shift and a separate stretch in each direction (plus shear), fitted to all
    point pairs; heights are left alone (row and column 2 of ``r`` are the identity, and
    ``t[2] = 0``). Needs at least 3 pairs not on one line. Returns ``(r, t)`` for ``warp``.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 3:
        raise ValueError("an affine fit needs at least 3 point pairs")
    x = np.c_[src[:, :2], np.ones(len(src))]
    sol, *_ = np.linalg.lstsq(x, dst[:, :2], rcond=None)        # (3, 2): [A^T; t]
    r, t = np.eye(3), np.zeros(3)
    r[:2, :2], t[:2] = sol[:2].T, sol[2]
    return r, t
