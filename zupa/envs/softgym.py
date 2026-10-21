"""A gym-style, dependency-light SoftGym-compatible environment pilot.

This adapter keeps the public reset/step/inject/render surface needed by the
evaluation harness.  It uses a deterministic cloth proxy when the external
SoftGym/PyFlex runtime is unavailable, so interface and Gate 1 work can be
tested on any machine.  It is not a physics result.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from zupa.interfaces.constants import IMAGE_HW, LANDMARK_NAMES, MAX_D_POS, MAX_D_ROT
from zupa.interfaces.schema import Action, Landmark, Obs, Perturbation


@dataclass
class _State:
    center: np.ndarray
    size: np.ndarray
    t: float = 0.0


class GarmentEnv:
    """Deterministic garment scene exposing the shared ``Obs``/``Action`` API."""

    def __init__(self, garment: str = "towel", image_hw: tuple[int, int] = IMAGE_HW):
        if garment not in {"towel", "tshirt", "long_sleeve"}:
            raise ValueError("garment must be towel, tshirt, or long_sleeve")
        self.garment = garment
        self.image_hw = image_hw
        self._rng = np.random.default_rng(0)
        self._state = _State(np.array([0.0, 0.0, 0.0], dtype=np.float32),
                             np.array([0.55, 0.40], dtype=np.float32))
        self._procedure_id = ""
        self._level = "L0"

    def reset(self, procedure_id: str = "fold_towel", level: str = "L0", seed: int = 0) -> Obs:
        self._rng = np.random.default_rng(seed)
        self._procedure_id, self._level = procedure_id, level
        jitter = self._rng.uniform(-0.02, 0.02, size=2).astype(np.float32)
        self._state = _State(np.r_[jitter, 0.0], np.array([0.55, 0.40], dtype=np.float32))
        return self._observation()

    def step(self, action: Action) -> Obs:
        if not isinstance(action, Action):
            raise TypeError("action must be an Action")
        d_pos = np.clip(np.asarray(action.d_pos, dtype=np.float32), -MAX_D_POS, MAX_D_POS)
        d_rot = np.clip(np.asarray(action.d_rot, dtype=np.float32), -MAX_D_ROT, MAX_D_ROT)
        if d_pos.shape != (3,) or d_rot.shape != (3,):
            raise ValueError("d_pos and d_rot must have shape (3,)")
        if not 0.0 <= float(action.gripper) <= 1.0:
            raise ValueError("gripper must be in [0, 1]")
        self._state.center += d_pos
        self._state.center[2] = np.clip(self._state.center[2] + d_rot[1] * 0.01, -0.05, 0.05)
        self._state.t += 0.1
        return self._observation()

    def inject(self, perturbation: Perturbation) -> Obs:
        if perturbation.kind == "cloth_displacement":
            self._state.center[:2] += self._rng.normal(0, 0.03 * perturbation.magnitude, 2)
        elif perturbation.kind == "fabric_bunching":
            self._state.size *= max(0.5, 1.0 - 0.15 * perturbation.magnitude)
        elif perturbation.kind == "partial_fold_reversal":
            self._state.center[0] *= -1
        return self._observation()

    def render(self) -> np.ndarray:
        return self._observation().rgb["cam_front"]

    def _observation(self) -> Obs:
        h, w = self.image_hw
        yy, xx = np.mgrid[:h, :w]
        cx = int(w / 2 + self._state.center[0] * 260)
        cy = int(h / 2 + self._state.center[1] * 260)
        half_w = max(2, int(self._state.size[0] * 260))
        half_h = max(2, int(self._state.size[1] * 260))
        mask = ((abs(xx - cx) <= half_w) & (abs(yy - cy) <= half_h)).astype(np.uint8) * 255
        rgb = np.zeros((h, w, 3), dtype=np.uint8) + np.array([210, 215, 220], dtype=np.uint8)
        rgb[mask.astype(bool)] = np.array([190, 90, 55], dtype=np.uint8)
        depth = np.ones((h, w), dtype=np.float32)
        K = np.array([[500.0, 0.0, w / 2], [0.0, 500.0, h / 2], [0.0, 0.0, 1.0]], dtype=np.float32)
        T = np.eye(4, dtype=np.float32)
        landmarks = self._landmarks(cx, cy, half_w, half_h, depth, K)
        return Obs(rgb={"cam_front": rgb}, depth={"cam_front": depth},
                   cam_K={"cam_front": K}, cam_T={"cam_front": T},
                   garment_mask=mask, landmarks=landmarks, t=self._state.t)

    def _landmarks(self, cx: int, cy: int, half_w: int, half_h: int,
                   depth: np.ndarray, K: np.ndarray) -> dict[str, Landmark]:
        points = {
            "collar": (cx, cy - .68 * half_h), "shoulder_L": (cx - .5 * half_w, cy - .5 * half_h),
            "shoulder_R": (cx + .5 * half_w, cy - .5 * half_h),
            "sleeve_L_cuff": (cx - 1.0 * half_w, cy - .25 * half_h),
            "sleeve_R_cuff": (cx + 1.0 * half_w, cy - .25 * half_h),
            "hem_L": (cx - .55 * half_w, cy + .9 * half_h),
            "hem_R": (cx + .55 * half_w, cy + .9 * half_h),
            "corner_TL": (cx - half_w, cy - half_h), "corner_TR": (cx + half_w, cy - half_h),
            "corner_BL": (cx - half_w, cy + half_h), "corner_BR": (cx + half_w, cy + half_h),
            "centerline": (cx, cy),
        }
        landmarks = {}
        for name in LANDMARK_NAMES:
            u, v = points[name]
            xyz = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0], dtype=np.float32)
            landmarks[name] = Landmark(xyz=xyz, uv=np.array([u, v], dtype=np.float32),
                                       visible=True, confidence=1.0)
        return landmarks


SoftGymEnv = GarmentEnv
