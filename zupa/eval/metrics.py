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

import numpy as np

from zupa.interfaces.constants import SUCCESS_IOU_TAU, SUCCESS_LANDMARK_EPS
from zupa.interfaces.schema import Obs


@dataclass
class FoldTemplate:
    """Canonical target state for a procedure, built from the demo's last frame."""
    procedure_id: str
    mask: np.ndarray                      # (H, W) uint8
    landmarks: dict[str, np.ndarray]      # name -> (3,) xyz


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
    return mask_iou(final.garment_mask, template.mask) >= tau and \
        max_landmark_error(final, template) <= eps
