"""Classical garment mask and landmark pilot.

The functions in this module are intentionally deterministic and have no
training or dataset side effects.  They provide a useful baseline while the
Flat'n'Fold access and FoldDemo-60 consent questions remain open.
"""
from __future__ import annotations

import numpy as np

from zupa.interfaces.constants import LANDMARK_NAMES
from zupa.interfaces.schema import Landmark, Obs


def segment_garment(rgb: np.ndarray, background: np.ndarray | None = None) -> np.ndarray:
    """Return a uint8 foreground mask from an RGB image.

    If ``background`` is omitted, the median colour of a 5-pixel border is
    used.  This is suitable for the clean tabletop pilot images and is
    deliberately conservative: an empty result is returned rather than
    fabricating a mask.
    """
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("rgb must have shape (H, W, 3)")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("rgb must have non-empty height and width")
    if not np.all(np.isfinite(image)):
        raise ValueError("rgb must contain only finite values")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    h, w, _ = image.shape
    border = max(1, min(5, h // 20, w // 20))
    if background is None:
        pixels = np.concatenate(
            (image[:border].reshape(-1, 3), image[-border:].reshape(-1, 3),
             image[:, :border].reshape(-1, 3), image[:, -border:].reshape(-1, 3)),
            axis=0,
        )
        bg = np.median(pixels, axis=0)
    else:
        bg = np.asarray(background, dtype=np.float32)
        if bg.shape != (3,):
            raise ValueError("background must have shape (3,)")

    distance = np.linalg.norm(image.astype(np.float32) - bg, axis=-1)
    # A fixed floor handles uniform synthetic backgrounds; the adaptive term
    # remains useful for mild lighting variation.
    threshold = max(18.0, float(np.percentile(distance, 75)) * 0.35)
    mask = distance > threshold

    # Drop isolated pixels without requiring OpenCV/scipy at import time.
    if h >= 3 and w >= 3:
        padded_mask = np.pad(mask, 1, mode="constant", constant_values=False)
        neighbours = sum(
            padded_mask[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            for dy in (-1, 0, 1) for dx in (-1, 0, 1)
            if (dy, dx) != (0, 0)
        )
        mask &= (neighbours >= 2) | (distance > threshold * 1.8)
    return (mask.astype(np.uint8) * 255)


def _pixel_xyz(uv: np.ndarray, depth: np.ndarray | None,
               cam_K: np.ndarray | None, cam_T: np.ndarray | None) -> np.ndarray:
    u, v = uv
    if depth is None:
        xyz_cam = np.array([u, v, 0.0], dtype=np.float32)
    else:
        vi, ui = round(v), round(u)
        vi = np.clip(vi, 0, depth.shape[0] - 1)
        ui = np.clip(ui, 0, depth.shape[1] - 1)
        z = float(depth[vi, ui])
        if not np.isfinite(z) or z <= 0:
            z = 0.0
        if cam_K is None or z == 0.0:
            xyz_cam = np.array([u, v, z], dtype=np.float32)
        else:
            fx, fy = float(cam_K[0, 0]), float(cam_K[1, 1])
            cx, cy = float(cam_K[0, 2]), float(cam_K[1, 2])
            xyz_cam = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float32)
    if cam_T is None:
        return xyz_cam
    homogeneous = np.r_[xyz_cam, 1.0]
    return (np.asarray(cam_T, dtype=np.float32) @ homogeneous)[:3]


def detect_landmarks(mask: np.ndarray, depth: np.ndarray | None = None,
                     cam_K: np.ndarray | None = None,
                     cam_T: np.ndarray | None = None) -> dict[str, Landmark]:
    """Estimate the frozen 12 garment landmarks from the mask bounding box.

    Points outside the mask are retained with ``visible=False`` and zero
    confidence, which makes occlusion explicit for downstream consumers.
    """
    binary = np.asarray(mask).astype(bool)
    if binary.ndim != 2:
        raise ValueError("mask must have shape (H, W)")
    if binary.shape[0] == 0 or binary.shape[1] == 0:
        raise ValueError("mask must have non-empty height and width")

    if depth is not None:
        depth = np.asarray(depth)
        if depth.ndim != 2 or depth.shape != binary.shape:
            raise ValueError("depth must have shape (H, W) matching mask")
    if cam_K is not None:
        cam_K = np.asarray(cam_K)
        if cam_K.shape != (3, 3):
            raise ValueError("cam_K must have shape (3, 3)")
        fx, fy = cam_K[0, 0], cam_K[1, 1]
        if not np.all(np.isfinite(cam_K)) or fx == 0 or fy == 0:
            raise ValueError("cam_K must be finite with non-zero focal lengths")
    if cam_T is not None:
        cam_T = np.asarray(cam_T)
        if cam_T.shape != (4, 4) or not np.all(np.isfinite(cam_T)):
            raise ValueError("cam_T must be a finite (4, 4) matrix")

    ys, xs = np.where(binary)
    if len(xs) == 0:
        x0 = y0 = 0.0
        x1, y1 = binary.shape[1] - 1.0, binary.shape[0] - 1.0
    else:
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
    width, height = x1 - x0, y1 - y0
    points = {
        "collar": (x0 + .50 * width, y0 + .16 * height),
        "shoulder_L": (x0 + .25 * width, y0 + .25 * height),
        "shoulder_R": (x0 + .75 * width, y0 + .25 * height),
        "sleeve_L_cuff": (x0 + .05 * width, y0 + .40 * height),
        "sleeve_R_cuff": (x0 + .95 * width, y0 + .40 * height),
        "hem_L": (x0 + .30 * width, y0 + .92 * height),
        "hem_R": (x0 + .70 * width, y0 + .92 * height),
        "corner_TL": (x0, y0), "corner_TR": (x1, y0),
        "corner_BL": (x0, y1), "corner_BR": (x1, y1),
        "centerline": (x0 + .50 * width, y0 + .55 * height),
    }
    landmarks: dict[str, Landmark] = {}
    for name in LANDMARK_NAMES:
        uv = np.array(points[name], dtype=np.float32)
        ui = int(np.clip(np.rint(uv[0]), 0, binary.shape[1] - 1))
        vi = int(np.clip(np.rint(uv[1]), 0, binary.shape[0] - 1))
        visible = bool(binary[vi, ui])
        landmarks[name] = Landmark(
            xyz=_pixel_xyz(uv, depth, cam_K, cam_T),
            uv=uv,
            visible=visible,
            confidence=1.0 if visible else 0.0,
        )
    return landmarks


def perceive(rgb: np.ndarray, depth: np.ndarray | None = None,
             cam_K: np.ndarray | None = None, cam_T: np.ndarray | None = None,
             t: float = 0.0, camera_id: str = "cam_front") -> Obs:
    """Run the pilot and return one shared-contract observation."""
    raw_image = np.asarray(rgb)
    mask = segment_garment(raw_image)
    # Clip before casting: direct float-to-uint8 conversion wraps out-of-range
    # values and would make the stored RGB disagree with the segmented image.
    image = np.clip(raw_image, 0, 255).astype(np.uint8)
    h, w = mask.shape
    K = np.asarray(cam_K if cam_K is not None else
                   [[500.0, 0.0, w / 2], [0.0, 500.0, h / 2], [0.0, 0.0, 1.0]], dtype=np.float32)
    T = np.asarray(cam_T if cam_T is not None else np.eye(4), dtype=np.float32)
    depth_map = (np.asarray(depth, dtype=np.float32) if depth is not None
                 else np.zeros((h, w), dtype=np.float32))
    return Obs(
        rgb={camera_id: image}, depth={camera_id: depth_map},
        cam_K={camera_id: K}, cam_T={camera_id: T}, garment_mask=mask,
        landmarks=detect_landmarks(mask, depth_map, K, T), t=float(t),
    )
