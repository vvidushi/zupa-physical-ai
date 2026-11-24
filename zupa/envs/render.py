"""Cameras and a small rasteriser shared by every backend. Phase 1.3.

Both backends render through this module from particle positions, so the
grid and SoftGym envs produce identical camera geometry and mask semantics.
Conventions:
  * world frame: metres, z up, table plane z = 0;
  * ``cam_T`` is the camera pose in the world (camera -> world), OpenCV axes
    (x right, y down, z forward);
  * depth is distance along the optical axis, 0 where the ray misses the table.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
from scipy.spatial import cKDTree

from zupa.interfaces.constants import CAMERA_IDS, IMAGE_HW

REFERENCE_CAM = "cam_top"   # garment_mask and Landmark.uv are in this camera

TABLE_RGB = (196, 186, 170)
BACKGROUND_RGB = (60, 60, 64)
_DEPTH_BINS = 64


@dataclass(frozen=True)
class Camera:
    K: np.ndarray          # (3, 3)
    T: np.ndarray          # (4, 4) camera -> world

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) -> pixel coords (N, 2) and depth (N,)."""
        R, c = self.T[:3, :3], self.T[:3, 3]
        cam = np.einsum("ni,ij->nj", pts - c, R)   # @ trips spurious macOS BLAS warnings
        z = cam[:, 2]
        safe = np.where(z > 1e-6, z, 1e-6)
        uv = (cam[:, :2] / safe[:, None]) * np.diag(self.K)[:2] + self.K[:2, 2]
        return uv, z

    @cached_property
    def table(self) -> tuple[np.ndarray, np.ndarray]:
        """Background image and depth: the table plane, and a dark backdrop past it."""
        return _table(self)


def look_at(eye, target, up) -> np.ndarray:
    eye, target, up = (np.asarray(a, dtype=float) for a in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = eye
    return T


def default_cameras(focal: float = 500.0) -> dict[str, Camera]:
    h, w = IMAGE_HW
    K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])
    poses = {
        "cam_top": look_at([0, 0, 1.0], [0, 0, 0], [0, 1, 0]),
        "cam_front": look_at([0, -0.9, 0.6], [0, 0, 0], [0, 0, 1]),
        "cam_side": look_at([0.9, 0, 0.6], [0, 0, 0], [0, 0, 1]),
    }
    assert set(poses) == set(CAMERA_IDS)
    return {cid: Camera(K=K.copy(), T=poses[cid]) for cid in CAMERA_IDS}


def _table(cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    h, w = IMAGE_HW
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays = np.stack([(u - cam.K[0, 2]) / cam.K[0, 0], (v - cam.K[1, 2]) / cam.K[1, 1],
                     np.ones_like(u)], axis=-1) @ cam.T[:3, :3].T
    eye_z = cam.T[2, 3]
    hits = rays[..., 2] < -1e-6
    depth = np.where(hits, -eye_z / np.where(hits, rays[..., 2], -1.0), 0.0).astype(np.float32)
    rgb = np.empty((h, w, 3), np.uint8)
    rgb[:] = BACKGROUND_RGB
    rgb[hits] = TABLE_RGB
    return rgb, depth


def render(
    cam: Camera,
    x: np.ndarray,
    tris: np.ndarray,
    color: tuple[int, int, int],
    grippers: np.ndarray | None = None,
    grippers_closed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Painter's-algorithm render -> (rgb uint8, depth float32, mask uint8).

    ``grippers`` is (2, 3), left then right; a closed gripper is drawn red."""
    rgb, depth = (a.copy() for a in cam.table)
    mask = np.zeros(IMAGE_HW, np.uint8)

    uv, z = cam.project(x)
    tz = z[tris]
    tris = tris[(tz > 1e-3).all(axis=1)]
    if len(tris):
        corners = x[tris]
        n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        shade = 0.55 + 0.45 * np.abs(n[:, 2]) / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
        tri_depth = z[tris].mean(axis=1)
        order = np.argsort(-tri_depth)                       # far first
        pts = np.round(uv[tris[order]] * 16).astype(np.int32)  # 4-bit sub-pixel
        base = np.asarray(color, dtype=float)
        for chunk in np.array_split(np.arange(len(order)), min(_DEPTH_BINS, len(order))):
            levels = np.round(shade[order[chunk]] * 8) / 8
            d = float(tri_depth[order[chunk]].mean())
            for level in np.unique(levels):
                polys = list(pts[chunk[levels == level]])
                c = tuple(int(v) for v in np.clip(base * level, 0, 255))
                cv2.fillPoly(rgb, polys, c, lineType=cv2.LINE_AA, shift=4)
                cv2.fillPoly(depth, polys, d, shift=4)
                cv2.fillPoly(mask, polys, 1, shift=4)

    if grippers is not None:
        closed = np.zeros(len(grippers), bool) if grippers_closed is None else grippers_closed
        guv, gz = cam.project(np.asarray(grippers).reshape(-1, 3))
        for (gu, gv), z, c in zip(guv, gz, closed):
            if z > 1e-3:
                r = max(3, round(float(0.012 * cam.K[0, 0] / z)))
                ring = (220, 40, 40) if c else (240, 240, 240)
                cv2.circle(rgb, (int(gu), int(gv)), r, ring, -1, cv2.LINE_AA)
    return rgb, depth, mask


def top_visibility(x: np.ndarray, rest: np.ndarray, spacing: float,
                   thickness: float) -> np.ndarray:
    """True where no other layer of cloth lies over a particle, seen from above.

    Valid for the top-down reference camera only. Particles that are
    neighbours in the flat layout never occlude each other.
    """
    visible = np.ones(len(x), dtype=bool)
    pairs = cKDTree(x[:, :2]).query_pairs(r=0.8 * spacing, output_type="ndarray")
    if len(pairs) == 0:
        return visible
    a, b = pairs[:, 0], pairs[:, 1]
    far = np.linalg.norm(rest[a] - rest[b], axis=1) > 2.5 * spacing
    a, b = a[far], b[far]
    dz = x[a, 2] - x[b, 2]
    visible[b[dz > 0.5 * thickness]] = False
    visible[a[dz < -0.5 * thickness]] = False
    return visible
