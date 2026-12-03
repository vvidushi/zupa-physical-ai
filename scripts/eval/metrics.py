"""Evaluation metrics, including the programmatic success function.

Phase 1.2 of the workflow. This is the hidden landmine of the project: "did
the fold succeed?" must be a FUNCTION, or 1,000 trials are impossible.

BEFORE USING THIS IN ANGER:
  1. build a FoldTemplate per procedure from the demo's final frame
  2. choose SUCCESS_IOU_TAU and SUCCESS_LANDMARK_EPS
  3. hand-label 30 episodes and require >=90% agreement
  4. if agreement is poor, fix the function BEFORE collecting data
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from interfaces.constants import SUCCESS_IOU_TAU, SUCCESS_LANDMARK_EPS
from interfaces.schema import Obs


@dataclass
class FoldTemplate:
    """Canonical target state for a procedure, built from the demo's last frame."""
    procedure_id: str
    mask: np.ndarray                      # (H, W) uint8
    landmarks: dict[str, np.ndarray]      # name -> (3,) xyz
    landmark_uv: dict[str, np.ndarray] | None = None   # name -> (2,) pixels in the mask's camera
    visible: dict[str, bool] | None = None


def shift_template(template: FoldTemplate, shift: np.ndarray, obs: Obs) -> FoldTemplate:
    """The same target, moved by ``shift`` (metres, world frame) across the table.

    Used after cloth_displacement: once the cloth is pushed, the right fold
    ends where the pushed cloth is, not where the unpushed one would have.
    The top camera looks straight down, so a move along the table is one
    pixel offset for the whole mask.
    """
    shift = np.asarray(shift, dtype=float)
    K, T = obs.cam_K[REFERENCE_CAM], obs.cam_T[REFERENCE_CAM]
    p = np.mean(list(template.landmarks.values()), axis=0)
    cam = (np.stack([p, p + shift]) - T[:3, 3]) @ T[:3, :3]
    uv = cam[:, :2] / cam[:, 2:3] * np.diag(K)[:2]
    du = uv[1] - uv[0]
    h, w = template.mask.shape
    mask = cv2.warpAffine(template.mask, np.float32([[1, 0, du[0]], [0, 1, du[1]]]), (w, h),
                          flags=cv2.INTER_NEAREST, borderValue=0)
    return FoldTemplate(
        procedure_id=template.procedure_id,
        mask=mask,
        landmarks={n: xyz + shift for n, xyz in template.landmarks.items()},
        landmark_uv=None if template.landmark_uv is None
        else {n: uv_ + du for n, uv_ in template.landmark_uv.items()},
        visible=template.visible,
    )


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(a, b).sum() / union)


def max_landmark_error(obs: Obs, template: FoldTemplate) -> float:
    """Worst-case visible-landmark displacement, in metres.

    Occluded landmarks are skipped rather than counted as zero error -- a
    model must not be rewarded for hiding the landmarks it got wrong.
    """
    errs = [
        float(np.linalg.norm(obs.landmarks[name].xyz - target))
        for name, target in template.landmarks.items()
        if name in obs.landmarks and obs.landmarks[name].visible
    ]
    return max(errs) if errs else float("inf")


def success(
    final: Obs,
    template: FoldTemplate,
    tau: float = SUCCESS_IOU_TAU,
    eps: float = SUCCESS_LANDMARK_EPS,
) -> bool:
    shape_ok = mask_iou(final.garment_mask, template.mask) >= tau
    if template.visible is not None and not any(template.visible.values()):
        # The target itself hides every landmark (a two-hand towel quarter fold
        # stacks all four corners), so the shape is all that can be checked.
        return shape_ok
    return shape_ok and max_landmark_error(final, template) <= eps


# --- pose-aligned rule (298-77, round 2) ---------------------------------------
# Round 1 of the hand-labelling study showed the rule above fails correct folds
# that sit somewhere else on the table, and that one landmark visible in the
# result but hidden in the target dominates the max error. The target for a
# held-out procedure comes from a demo of a *different* scene, so the rule has
# to judge the fold's shape, not its position. These functions first align the
# result to the target (rotation + translation in the top view), then compare.

REFERENCE_CAM = "cam_top"        # garment_mask and Landmark.uv are in this camera
ALIGN_MAX_DEG = 30.0
ALIGN_STEP_DEG = 2.0


def align_mask(mask: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray]:
    """Best IoU over rotations about the mask centroid after matching centroids.

    Returns the IoU and the 2x3 pixel transform that achieved it.
    """
    m = np.asarray(mask, dtype=np.uint8)
    t = np.asarray(target, dtype=bool)
    if not m.any() or not t.any():
        return 0.0, np.eye(2, 3)
    (cy, cx), (ty, tx) = np.argwhere(m).mean(axis=0), np.argwhere(t).mean(axis=0)
    h, w = m.shape
    best_iou, best = -1.0, np.eye(2, 3)
    for deg in np.arange(-ALIGN_MAX_DEG, ALIGN_MAX_DEG + 1e-9, ALIGN_STEP_DEG):
        M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(deg), 1.0)
        M[:, 2] += (tx - cx, ty - cy)
        iou = mask_iou(cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST), t)
        if iou > best_iou:
            best_iou, best = iou, M
    return best_iou, best


def metres_per_pixel(obs: Obs) -> float:
    """Ground sampling distance of the top-down reference camera at table height."""
    return float(obs.cam_T[REFERENCE_CAM][2, 3] / obs.cam_K[REFERENCE_CAM][0, 0])


def aligned_landmark_error(obs: Obs, template: FoldTemplate, M: np.ndarray) -> float:
    """Worst error (m) over landmarks visible in BOTH the result and the target, after alignment.

    Fewer than two shared landmarks means the fold can't be checked: that is a
    failure (inf), never a free pass.
    """
    if template.landmark_uv is None or template.visible is None:
        raise ValueError("aligned_landmark_error needs a template with landmark_uv and visible")
    names = [n for n, lm in obs.landmarks.items()
             if lm.visible and template.visible.get(n) and n in template.landmark_uv]
    if len(names) < 2:
        return float("inf")
    uv = np.array([obs.landmarks[n].uv for n in names], dtype=float)
    moved = uv @ M[:, :2].T + M[:, 2]
    target = np.array([template.landmark_uv[n] for n in names], dtype=float)
    return float(np.linalg.norm(moved - target, axis=1).max() * metres_per_pixel(obs))


def success_aligned(
    final: Obs,
    template: FoldTemplate,
    tau: float = SUCCESS_IOU_TAU,
    eps: float = SUCCESS_LANDMARK_EPS,
) -> bool:
    iou, M = align_mask(final.garment_mask, template.mask)
    return iou >= tau and aligned_landmark_error(final, template, M) <= eps
