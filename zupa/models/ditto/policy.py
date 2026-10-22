"""DITTO LoFTR trajectory transfer adapted to ZUPA's action interface.

The published rigid-object Table II evaluation is run separately with the
authors' code. This adapter aligns a demonstration's first frame with the live
scene, then transfers a tracked landmark path. Landmark motion is a cloth
reference, not the paper's hand-pose trajectory.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from zupa.interfaces.constants import MAX_D_POS
from zupa.interfaces.schema import Action, Demo, Obs
from zupa.models.base import ZeroUpdatePolicy

WarpFunction = Callable[[Obs, Obs, str], np.ndarray]


def _xyz_image(obs: Obs, camera_id: str) -> np.ndarray:
    """Back-project depth to world-frame XYZ for the upstream DITTO step."""
    depth = np.asarray(obs.depth[camera_id], dtype=float)
    k = np.asarray(obs.cam_K[camera_id], dtype=float)
    world_from_camera = np.asarray(obs.cam_T[camera_id], dtype=float)
    if depth.ndim != 2 or k.shape != (3, 3) or world_from_camera.shape != (4, 4):
        raise ValueError("DITTO needs depth (H,W), intrinsics (3,3), and extrinsics (4,4)")
    if k[0, 0] == 0 or k[1, 1] == 0:
        raise ValueError("Camera focal lengths must be nonzero")
    rows, cols = np.indices(depth.shape)
    points = np.stack(((cols - k[0, 2]) * depth / k[0, 0],
                       (rows - k[1, 2]) * depth / k[1, 1], depth), axis=-1)
    xyz = points @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]
    xyz[~np.isfinite(depth) | (depth <= 0)] = np.nan
    return xyz


def official_loftr_warp(demo_start: Obs, live_start: Obs, camera_id: str) -> np.ndarray:
    """Run the authors' LoFTR/no-CNOS rigid transform on two RGB-D frames."""
    try:
        from DITTO.tracking_3D import Step3DMethod
    except ImportError as exc:
        raise RuntimeError(
            "Official DITTO is unavailable. Run ditto_baseline/setup_linux.sh "
            "on a Linux NVIDIA GPU machine."
        ) from exc

    for obs in (demo_start, live_start):
        if camera_id not in obs.rgb or camera_id not in obs.depth:
            raise ValueError(f"Camera {camera_id!r} is missing from an observation")
        if np.asarray(obs.rgb[camera_id]).shape[:2] != np.asarray(obs.depth[camera_id]).shape:
            raise ValueError("RGB and depth must have matching image dimensions")
    mask = np.asarray(demo_start.garment_mask, dtype=bool)
    if mask.shape != np.asarray(demo_start.depth[camera_id]).shape or not mask.any():
        raise ValueError("Demo mask must be nonempty and match selected depth")
    transform = np.asarray(
        Step3DMethod.loftr_ransac(
            np.asarray(demo_start.rgb[camera_id]),
            np.asarray(live_start.rgb[camera_id]),
            _xyz_image(demo_start, camera_id),
            _xyz_image(live_start, camera_id),
            mask,
        ),
        dtype=float,
    )
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("DITTO returned an invalid rigid transform")
    return transform


def _demo_landmark_path(demo: Demo) -> np.ndarray:
    """Choose the visible landmark with the most movement through the demo."""
    if len(demo.frames) < 2:
        raise ValueError("DITTO transfer needs at least two demonstration frames")
    common = set(demo.frames[0].landmarks)
    for frame in demo.frames[1:]:
        common &= set(frame.landmarks)
    paths: list[np.ndarray] = []
    for name in sorted(common):
        points = [frame.landmarks[name] for frame in demo.frames]
        if all(point.visible for point in points):
            path = np.asarray([point.xyz for point in points], dtype=float)
            if path.shape == (len(demo.frames), 3) and np.isfinite(path).all():
                paths.append(path)
    if not paths:
        raise ValueError("No landmark has valid XYZ in every demo frame")
    return max(paths, key=lambda path: float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()))


class DittoBaseline(ZeroUpdatePolicy):
    """One-grasp cloth reference using official DITTO alignment.

    The shared Obs has no gripper pose, so this controller tracks its commanded
    position by dead reckoning after a measured world-frame starting position.
    Use a bounded simulator adapter until proprioception is available.
    """

    name = "ditto"

    def __init__(
        self,
        *,
        camera_id: str = "cam_top",
        initial_ee_pos: np.ndarray | None = None,
        reach_tol: float = 0.01,
        warp: WarpFunction = official_loftr_warp,
    ) -> None:
        if initial_ee_pos is None:
            raise ValueError("Set initial_ee_pos from the simulator's world-frame gripper pose")
        home = np.asarray(initial_ee_pos, dtype=float)
        if home.shape != (3,) or not np.isfinite(home).all():
            raise ValueError("initial_ee_pos must contain three finite world-frame coordinates")
        if reach_tol <= 0 or not np.isfinite(reach_tol):
            raise ValueError("reach_tol must be a positive finite number")
        self.camera_id = camera_id
        self._home = home.copy()
        self.reach_tol = reach_tol
        self.warp = warp
        self._demo: Demo | None = None
        self._path = np.empty((0, 3))
        self._ee_pos = home.copy()
        self._phase = "done"
        self._index = 0

    def reset(self, demo: Demo) -> None:
        self._path = _demo_landmark_path(demo)
        self._demo = demo
        self._ee_pos = self._home.copy()
        self._phase = "align"
        self._index = 0

    def act(self, obs: Obs) -> Action | None:
        if self._phase == "done":
            return None
        if self._phase == "align":
            assert self._demo is not None
            transform = np.asarray(
                self.warp(self._demo.frames[0], obs, self.camera_id), dtype=float
            )
            if transform.shape != (4, 4) or not np.isfinite(transform).all():
                raise ValueError("DITTO warp must return a finite 4x4 transform")
            self._path = self._path @ transform[:3, :3].T + transform[:3, 3]
            self._phase = "approach"

        if self._phase == "approach":
            action = self._move_to(self._path[0], gripper=0.0)
            if action is not None:
                return action
            self._phase = "grasp"

        if self._phase == "grasp":
            self._phase = "follow"
            self._index = 1
            return self._action(np.zeros(3), gripper=1.0)

        if self._phase == "follow":
            while self._index < len(self._path):
                action = self._move_to(self._path[self._index], gripper=1.0)
                if action is not None:
                    return action
                self._index += 1
            self._phase = "release"

        self._phase = "done"
        return self._action(np.zeros(3), gripper=0.0)

    def _move_to(self, target: np.ndarray, *, gripper: float) -> Action | None:
        delta = target - self._ee_pos
        distance = float(np.linalg.norm(delta))
        if distance <= self.reach_tol:
            return None
        step = delta * min(1.0, MAX_D_POS / distance)
        self._ee_pos += step
        return self._action(step, gripper=gripper)

    @staticmethod
    def _action(step: np.ndarray, *, gripper: float) -> Action:
        return Action(d_pos=step.copy(), d_rot=np.zeros(3), gripper=gripper)
