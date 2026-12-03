"""The garment environment the harness drives. Phase 1.3.

``ClothEnv`` exposes exactly what ``eval.harness.run_trial`` calls:

    obs = env.reset(procedure_id=..., level=..., seed=...)
    obs = env.step(action)
    obs = env.inject(perturbation)

and nothing reaches a policy except ``Obs`` (images, masks, landmarks). The
physics lives in a swappable backend: ``GridClothSim`` (numpy, runs anywhere)
or ``SoftGymClothSim`` (FleX, Linux + NVIDIA GPU). Cameras, masks, landmarks,
scene variation and perturbations are shared, so the two backends are
interchangeable from the harness's point of view.

There are two grippers, left and right, each a pinch point. ``Action``'s
``d_pos``/``d_rot``/``gripper`` drive the left hand and ``right_*`` the right
(``bimanual`` builds one from per-hand arrays). They start every episode at
``GRIPPER_HOME`` (left at -x, right at +x); policies that dead-reckon their
end-effector positions (Model 3) must use the same homes.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
from interfaces.constants import IMAGE_HW, MAX_D_POS
from interfaces.schema import Action, Landmark, Level, Obs, Perturbation

from envs.garments import (
    ClothMesh,
    GarmentSpec,
    build_mesh,
    garment_for_procedure,
    place,
    sample_layout,
    scene_seed,
)
from envs.grid_sim import GridClothSim
from envs.render import REFERENCE_CAM, Camera, default_cameras, render, top_visibility

GRIPPER_HOME = np.array([[-0.15, 0.0, 0.12],    # left hand
                         [0.15, 0.0, 0.12]])    # right hand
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
             grippers: np.ndarray) -> None: ...
    def positions(self) -> np.ndarray: ...
    def set_positions(self, x: np.ndarray) -> None: ...
    def grippers(self) -> np.ndarray: ...                      # (2, 3)
    def held(self, hand: int | None = None) -> np.ndarray: ...
    def grasp(self, hand: int) -> int: ...
    def release(self, hand: int) -> None: ...
    def move_grippers(self, to: np.ndarray) -> None: ...       # (2, 3)
    def settle(self, n: int = 1) -> None: ...


def bimanual(d_pos: np.ndarray, gripper: np.ndarray, d_rot: np.ndarray | None = None) -> Action:
    """Build an ``Action`` from per-hand arrays: ``d_pos``/``d_rot`` (2, 3), ``gripper`` (2,), left first."""
    d_pos = np.asarray(d_pos, dtype=float).reshape(2, 3)
    d_rot = np.zeros((2, 3)) if d_rot is None else np.asarray(d_rot, dtype=float).reshape(2, 3)
    g = np.asarray(gripper, dtype=float).reshape(2)
    return Action(d_pos=d_pos[0], d_rot=d_rot[0], gripper=float(g[0]),
                  right_d_pos=d_pos[1], right_d_rot=d_rot[1], right_gripper=float(g[1]))


def hands(action: Action) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An ``Action`` as per-hand arrays: d_pos (2, 3), d_rot (2, 3), gripper (2,), left first."""
    return (np.stack([np.asarray(action.d_pos, float), np.asarray(action.right_d_pos, float)]),
            np.stack([np.asarray(action.d_rot, float), np.asarray(action.right_d_rot, float)]),
            np.array([action.gripper, action.right_gripper], dtype=float))


def _check_action(action: Action) -> None:
    """Reject malformed actions loudly instead of clipping them into something plausible."""
    if not isinstance(action, Action):
        raise TypeError(f"expected an Action, got {type(action).__name__}")
    for name in ("d_pos", "d_rot", "right_d_pos", "right_d_rot"):
        if np.shape(getattr(action, name)) != (3,):
            raise ValueError(f"Action.{name} must have shape (3,)")
    for name in ("gripper", "right_gripper"):
        if np.ndim(getattr(action, name)) != 0:
            raise ValueError(f"Action.{name} must be a single number")
    d_pos, d_rot, g = hands(action)
    if not (np.isfinite(d_pos).all() and np.isfinite(d_rot).all() and np.isfinite(g).all()):
        raise ValueError("Action contains NaN or inf")
    if not ((g >= 0.0) & (g <= 1.0)).all():
        raise ValueError(f"Action grippers must be in [0, 1], got {g.tolist()}")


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

        self._closed = np.zeros(2, dtype=bool)
        self._occluded: dict[str, int] = {}
        self.t = 0.0
        return self.observe()

    def step(self, action: Action) -> Obs:
        _check_action(action)
        d_pos, _, grippers = hands(action)
        d_pos = np.stack([_clip_norm(d, MAX_D_POS) for d in d_pos])
        # a pinch point has no orientation to apply, so d_rot is validated and dropped
        closed = grippers >= 0.5

        for hand in range(2):
            if closed[hand] and not self._closed[hand]:
                self.sim.grasp(hand)
            elif not closed[hand] and self._closed[hand]:
                self.sim.release(hand)
        self._closed = closed

        target = np.clip(self.sim.grippers() + d_pos, WORKSPACE_LO, WORKSPACE_HI)
        self.sim.move_grippers(target)
        self.t += ACTION_DT
        self._occluded = {k: n - 1 for k, n in self._occluded.items() if n > 1}
        return self.observe()

    def inject(self, perturbation: Perturbation) -> Obs:
        """Apply a controlled disturbance (Phase 8), seeded by the trial's scene seed."""
        mag = perturbation.magnitude
        x = self.sim.positions()
        free = np.ones(len(x), dtype=bool)
        free[self.sim.held()] = False
        self.last_shift = np.zeros(3)     # how far the cloth was pushed; the harness moves the target with it

        if perturbation.kind == "landmark_occlusion":
            # Only what the camera reports changes: no settle, so the cloth stays where it was.
            name = str(self._rng.choice(sorted(self.mesh.landmark_idx)))
            self._occluded[name] = max(1, round(OCCLUSION_STEPS * mag))
            return self.observe()
        if perturbation.kind == "grasp_slip":
            for hand in range(2):         # grippers stay closed but hold nothing
                self.sim.release(hand)
        elif perturbation.kind == "cloth_displacement":
            angle = self._rng.uniform(0, 2 * np.pi)
            self.last_shift = 0.05 * mag * np.array([np.cos(angle), np.sin(angle), 0.0])
            x[free, :2] += self.last_shift[:2]
            self.sim.set_positions(x)
        elif perturbation.kind == "partial_fold_reversal":
            flap = free & (x[:, 2] > 0.75 * self.sim.thickness)
            x[flap] += 0.5 * min(mag, 1.0) * (self._rest[flap] - x[flap])
            self.sim.set_positions(x)
        elif perturbation.kind == "fabric_bunching":
            self._bunch(x, free, squeeze=0.4 * min(mag, 1.0), lift=0.03 * min(mag, 1.0))
            self.sim.set_positions(x)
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
        g = self.sim.grippers()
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
