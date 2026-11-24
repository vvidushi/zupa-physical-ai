"""SoftGym / FleX backend. Phase 1.3. Needs Linux + an NVIDIA GPU (headless EGL).

Run inside the SoftGym container with ``softgym`` and ``pyflex`` importable.
This adapter drives SoftGym's ``ClothFold`` scene with two pickers (left, right) and hands
particle positions back to ``ClothEnv``, which renders, finds landmarks and
injects perturbations exactly as it does for the grid backend.

Frames: SoftGym is y-up; ZUPA is z-up. ``_to_zupa`` / ``_to_flex`` convert
(x, y, z)_zupa = (x, -z, y)_flex, which keeps the frame right-handed.

Scope: ClothFold builds a rectangular particle grid, so towel and napkin
procedures run here. T-shirt, long-sleeve and pants need garment meshes
(ClothFlatten + a mesh set) and raise until those are added.

NOTE: written against SoftGym's ClothFold / Picker API but not yet run on the
GPU box. Expect to adjust attribute names on first bring-up.
"""
from __future__ import annotations

import math

import numpy as np

from zupa.envs.garments import ClothMesh


def _to_flex(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def _to_zupa(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], axis=-1)


class SoftGymClothSim:
    name = "softgym"

    def __init__(self, env_kwargs: dict | None = None, settle_flex_steps: int = 5):
        try:
            import pyflex
            from softgym.registered_env import SOFTGYM_ENVS, env_arg_dict
        except ImportError as e:   # pragma: no cover - depends on the GPU box
            raise ImportError(
                "SoftGymClothSim needs softgym + pyflex (Linux, NVIDIA GPU). Run inside the "
                "SoftGym container, or use the grid backend: ClothEnv(GridClothSim())."
            ) from e
        self._pyflex = pyflex
        kwargs = dict(env_arg_dict["ClothFold"])
        kwargs.update(headless=True, render=False, num_picker=2, action_mode="picker",
                      observation_mode="key_point", use_cached_states=False,
                      save_cached_states=False, num_variations=1)
        kwargs.update(env_kwargs or {})
        self._env = SOFTGYM_ENVS["ClothFold"](**kwargs)
        self.spacing = float(getattr(self._env, "cloth_particle_radius", 0.00625))
        self.thickness = self.spacing
        self._settle = settle_flex_steps
        high = np.asarray(self._env.action_space.high[:3], dtype=float)
        repeat = int(getattr(self._env, "action_repeat", 1))
        self._max_move = float(high.min()) * repeat   # metres per raw env.step
        self._pick = np.zeros(2, dtype=bool)

    # --- scene ---------------------------------------------------------------

    def load(self, mesh: ClothMesh, rest: np.ndarray, stiffness: float,
             grippers: np.ndarray) -> None:
        if not mesh.is_rectangular:
            raise NotImplementedError(
                "SoftGym backend supports rectangular cloth (towel, napkin) only for now.")
        ny, nx = mesh.grid_index.shape
        config = self._env.get_default_config()
        config["ClothSize"] = [nx, ny]
        if "ClothStiff" in config:
            config["ClothStiff"] = [s * stiffness for s in config["ClothStiff"]]
        self._env.reset(config=config, initial_state=None)
        self._n = nx * ny
        self.set_positions(rest)
        self._pick = np.zeros(2, dtype=bool)
        self.move_grippers(grippers)

    def positions(self) -> np.ndarray:
        p = self._pyflex.get_positions().reshape(-1, 4)[: self._n, :3]
        return _to_zupa(p)

    def set_positions(self, x: np.ndarray) -> None:
        p = self._pyflex.get_positions().reshape(-1, 4)
        p[: self._n, :3] = _to_flex(x)
        self._pyflex.set_positions(p.ravel())
        self._pyflex.set_velocities(np.zeros(self._n * 3))
        for _ in range(self._settle):
            self._pyflex.step()

    def grippers(self) -> np.ndarray:
        return _to_zupa(np.asarray(self._env.action_tool._get_pos()[0])[:2])

    def held(self, hand: int | None = None) -> np.ndarray:
        picked = getattr(self._env.action_tool, "picked_particles", None) or [None, None]
        hands = range(2) if hand is None else (hand,)
        return np.array([i for h in hands for i in np.ravel(picked[h] if h < len(picked) else [])
                         if i is not None and 0 <= i < self._n], dtype=np.int64)

    # --- grippers ------------------------------------------------------------

    def grasp(self, hand: int) -> int:
        self._pick[hand] = True
        self._raw_step(np.zeros((2, 3)))
        return len(self.held(hand))

    def release(self, hand: int) -> None:
        self._pick[hand] = False
        self._raw_step(np.zeros((2, 3)))

    def move_grippers(self, to: np.ndarray) -> None:
        delta = _to_flex(np.asarray(to, dtype=float).reshape(2, 3) - self.grippers())
        n = max(1, math.ceil(float(np.abs(delta).max()) / self._max_move))
        for _ in range(n):
            self._raw_step(delta / n)

    def settle(self, n: int = 1) -> None:
        for _ in range(n):
            self._raw_step(np.zeros((2, 3)))

    def _raw_step(self, delta_flex: np.ndarray) -> None:
        """One SoftGym step: per picker [dx, dy, dz, pick], left picker first."""
        repeat = int(getattr(self._env, "action_repeat", 1))
        action = np.concatenate([delta_flex / repeat, self._pick[:, None].astype(float)], axis=1)
        self._env.step(action.ravel())

    def close(self) -> None:
        close = getattr(self._env, "close", None)
        if close is not None:
            close()
