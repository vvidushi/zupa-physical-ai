"""The garment environment the harness drives. Phase 1.3.

``ClothEnv`` exposes exactly what ``zupa.eval.harness.run_trial`` calls:

    obs = env.reset(procedure_id=..., level=..., seed=...)
    obs = env.step(action)
    obs = env.inject(perturbation)

and nothing reaches a policy except ``Obs`` (images, masks, landmarks). The
physics lives in a swappable backend: ``GridClothSim`` (numpy, runs anywhere)
or ``SoftGymClothSim`` (FleX, Linux + NVIDIA GPU). Cameras, masks, landmarks,
scene variation and perturbations are shared, so the two backends are
interchangeable from the harness's point of view.

The gripper is a single pinch point. It starts every episode at
``GRIPPER_HOME``; policies that dead-reckon their end-effector position (Model 3)
must use the same home.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from zupa.envs.garments import (
    ClothMesh,
    GarmentSpec,
    build_mesh,
    garment_for_procedure,
    place,
    sample_layout,
    scene_seed,
)
from zupa.envs.grid_sim import GridClothSim
from zupa.envs.render import REFERENCE_CAM, Camera, default_cameras, render, top_visibility
from zupa.interfaces.constants import IMAGE_HW, MAX_D_POS, MAX_D_ROT
from zupa.interfaces.schema import Action, Landmark, Level, Obs, Perturbation

GRIPPER_HOME = np.array([0.0, 0.0, 0.12])
WORKSPACE_LO = np.array([-0.6, -0.6, 0.0])
WORKSPACE_HI = np.array([0.6, 0.6, 0.4])
ACTION_DT = 0.1           # seconds of simulated time per action
SETTLE_STEPS = 10         # actions' worth of settling after reset
OCCLUSION_STEPS = 10      # how long landmark_occlusion hides a landmark


class ClothSim(Protocol):
    """What ``ClothEnv`` needs from a physics backend. Positions are world frame, z up."""

    name: str
    spacing: float
    thickness: float

    def load(self, mesh: ClothMesh, rest: np.ndarray, stiffness: float,
             gripper: np.ndarray) -> None: ...
    def positions(self) -> np.ndarray: ...
    def set_positions(self, x: np.ndarray) -> None: ...
    def gripper(self) -> np.ndarray: ...
    def held(self) -> np.ndarray: ...
    def grasp(self) -> int: ...
    def release(self) -> None: ...
    def move_gripper(self, to: np.ndarray) -> None: ...
    def settle(self, n: int = 1) -> None: ...


def _check_action(action: Action) -> None:
    """Reject malformed actions loudly instead of clipping them into something plausible."""
    if not isinstance(action, Action):
        raise TypeError(f"expected an Action, got {type(action).__name__}")
    if np.shape(action.d_pos) != (3,) or np.shape(action.d_rot) != (3,):
        raise ValueError("Action.d_pos and Action.d_rot must have shape (3,)")
    if not (np.isfinite(action.d_pos).all() and np.isfinite(action.d_rot).all()):
        raise ValueError("Action contains NaN or inf")
    if not 0.0 <= float(action.gripper) <= 1.0:
        raise ValueError(f"Action.gripper must be in [0, 1], got {action.gripper}")


def _clip_norm(v: np.ndarray, limit: float) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v if n <= limit else v * (limit / n)


class ClothEnv:
    def __init__(self, sim: ClothSim | None = None, cameras: dict[str, Camera] | None = None):
        self.sim = sim if sim is not None else GridClothSim()
        self.cameras = cameras if cameras is not None else default_cameras()
        self.garment: GarmentSpec | None = None
        self.mesh: ClothMesh | None = None

    # --- harness API ---------------------------------------------------------

    def reset(self, procedure_id: str, level: Level = "L0", seed: int = 0) -> Obs:
        self._rng = np.random.default_rng(scene_seed(procedure_id, level, seed))
        self.procedure_id = procedure_id
        self.garment = garment_for_procedure(procedure_id)
        layout = sample_layout(level, self._rng)
        self.mesh = build_mesh(self.garment, self.sim.spacing, layout.scale)
        self._rest = place(self.mesh.rest, layout)
        self.sim.load(self.mesh, self._rest, layout.stiffness, GRIPPER_HOME)

        if layout.crumple > 0:          # a few squeezed-and-lifted patches -> wrinkles
            x = self.sim.positions()
            for _ in range(3):
                self._bunch(x, np.ones(len(x), dtype=bool), squeeze=0.25, lift=layout.crumple)
            self.sim.set_positions(x)
        self.sim.settle(SETTLE_STEPS)

        self._closed = False
        self._occluded: dict[str, int] = {}
        self.t = 0.0
        return self.observe()

    def step(self, action: Action) -> Obs:
        _check_action(action)
        d_pos = _clip_norm(action.d_pos, MAX_D_POS)
        _clip_norm(action.d_rot, MAX_D_ROT)   # a pinch point has no orientation to apply
        closed = float(action.gripper) >= 0.5

        if closed and not self._closed:
            self.sim.grasp()
        elif not closed and self._closed:
            self.sim.release()
        self._closed = closed

        target = np.clip(self.sim.gripper() + d_pos, WORKSPACE_LO, WORKSPACE_HI)
        self.sim.move_gripper(target)
        self.t += ACTION_DT
        self._occluded = {k: n - 1 for k, n in self._occluded.items() if n > 1}
        return self.observe()

    def inject(self, perturbation: Perturbation) -> Obs:
        """Apply a controlled disturbance (Phase 8), seeded by the trial's scene seed."""
        mag = perturbation.magnitude
        x = self.sim.positions()
        free = np.ones(len(x), dtype=bool)
        free[self.sim.held()] = False

        if perturbation.kind == "grasp_slip":
            self.sim.release()            # gripper stays closed but holds nothing
        elif perturbation.kind == "cloth_displacement":
            angle = self._rng.uniform(0, 2 * np.pi)
            x[free, :2] += 0.05 * mag * np.array([np.cos(angle), np.sin(angle)])
            self.sim.set_positions(x)
        elif perturbation.kind == "partial_fold_reversal":
            flap = free & (x[:, 2] > 0.75 * self.sim.thickness)
            x[flap] += 0.5 * min(mag, 1.0) * (self._rest[flap] - x[flap])
            self.sim.set_positions(x)
        elif perturbation.kind == "fabric_bunching":
            self._bunch(x, free, squeeze=0.4 * min(mag, 1.0), lift=0.03 * min(mag, 1.0))
            self.sim.set_positions(x)
        elif perturbation.kind == "landmark_occlusion":
            name = str(self._rng.choice(sorted(self.mesh.landmark_idx)))
            self._occluded[name] = max(1, round(OCCLUSION_STEPS * mag))
        else:
            raise ValueError(f"Unknown perturbation {perturbation.kind!r}")

        self.sim.settle(2)
        return self.observe()

    def _bunch(self, x: np.ndarray, movable: np.ndarray, squeeze: float, lift: float,
               radius: float = 0.08) -> None:
        """Squeeze a random patch toward its centre and lift it, in place, so it buckles."""
        c = x[self._rng.integers(len(x)), :2]
        near = movable & (np.linalg.norm(x[:, :2] - c, axis=1) < radius)
        x[near, :2] = c + (x[near, :2] - c) * (1 - squeeze)
        x[near, 2] += lift * self._rng.random(int(near.sum()))

    # --- observation ---------------------------------------------------------

    def observe(self) -> Obs:
        x = self.sim.positions()
        g = self.sim.gripper()
        rgb, depth, cam_K, cam_T, mask = {}, {}, {}, {}, None
        for cid, cam in self.cameras.items():
            rgb[cid], depth[cid], m = render(
                cam, x, self.mesh.tris, self.garment.color, g, self._closed)
            cam_K[cid], cam_T[cid] = cam.K.copy(), cam.T.copy()
            if cid == REFERENCE_CAM:
                mask = m

        ref = self.cameras[REFERENCE_CAM]
        idx = np.array(list(self.mesh.landmark_idx.values()))
        uv, _ = ref.project(x[idx])
        h, w = IMAGE_HW
        in_frame = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        vis = top_visibility(x, self._rest, self.sim.spacing, self.sim.thickness)[idx] & in_frame
        landmarks = {
            name: Landmark(
                xyz=x[i].copy(), uv=uv[k].copy(),
                visible=bool(vis[k]) and name not in self._occluded,
            )
            for k, (name, i) in enumerate(self.mesh.landmark_idx.items())
        }
        return Obs(rgb=rgb, depth=depth, cam_K=cam_K, cam_T=cam_T,
                   garment_mask=mask, landmarks=landmarks, t=self.t)

    def close(self) -> None:
        close = getattr(self.sim, "close", None)
        if close is not None:
            close()
