"""Pure-numpy cloth: the backend that runs anywhere (laptops, CI). Phase 1.3.

Position-based dynamics on the garment's particle grid: gravity, distance
constraints (stretch, shear, bend), a table at z = 0 with friction, and a
one-sided layering rule so a folded flap rests on top of the cloth beneath it.
It is a stand-in for FleX, not a replacement: good enough to exercise the
harness, the policies and the success function end to end, not to report
numbers from. Main results come from ``SoftGymClothSim``.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from zupa.envs.garments import ClothMesh

GRAVITY = np.array([0.0, 0.0, -9.81])


class GridClothSim:
    name = "grid"

    def __init__(
        self,
        spacing: float = 0.015,
        thickness: float = 0.004,
        dt: float = 0.0125,
        substeps: int = 8,
        iterations: int = 12,
        grasp_radius: float = 0.02,
        damping: float = 0.98,
        friction: float = 0.6,
        static_slip: float = 5e-4,
    ):
        self.spacing = spacing
        self.thickness = thickness
        self.dt = dt
        self.substeps = substeps
        self.iterations = iterations
        self.grasp_radius = grasp_radius
        self.damping = damping
        self.friction = friction
        self.static_slip = static_slip   # metres per substep below which resting cloth sticks

    # --- scene ---------------------------------------------------------------

    def load(self, mesh: ClothMesh, rest: np.ndarray, stiffness: float,
             gripper: np.ndarray) -> None:
        self._rest = rest.copy()
        self._x = rest.copy()
        self._v = np.zeros_like(rest)
        self._i, self._j = mesh.edges[:, 0], mesh.edges[:, 1]
        self._L0 = np.linalg.norm(rest[self._j] - rest[self._i], axis=1)
        self._k = np.clip(mesh.edge_k * stiffness, 0.0, 1.0)
        self._deg = np.maximum(
            np.bincount(mesh.edges.ravel(), minlength=len(rest)), 1).astype(float)
        self._g = np.asarray(gripper, dtype=float).copy()
        self._held = np.zeros(0, dtype=np.int64)
        self._offsets = np.zeros((0, 3))

    def positions(self) -> np.ndarray:
        return self._x.copy()

    def set_positions(self, x: np.ndarray) -> None:
        self._x = np.asarray(x, dtype=float).copy()
        self._v = np.zeros_like(self._x)

    def gripper(self) -> np.ndarray:
        return self._g.copy()

    def held(self) -> np.ndarray:
        return self._held.copy()

    # --- gripper -------------------------------------------------------------

    def grasp(self) -> int:
        """Pinch every particle within ``grasp_radius`` of the gripper tip."""
        d = np.linalg.norm(self._x - self._g, axis=1)
        self._held = np.flatnonzero(d <= self.grasp_radius)
        self._offsets = self._x[self._held] - self._g
        if len(self._held):
            # Long-range attachments (Kim et al. 2012): no particle may end up
            # farther from the pinch than it is across the flat garment.
            rest_d = np.linalg.norm(
                self._rest[:, None, :] - self._rest[None, self._held, :], axis=2)
            nearest = rest_d.argmin(axis=1)
            self._anchor = self._held[nearest]
            self._tether = rest_d[np.arange(len(rest_d)), nearest]
        return len(self._held)

    def release(self) -> None:
        self._held = np.zeros(0, dtype=np.int64)
        self._offsets = np.zeros((0, 3))

    def move_gripper(self, to: np.ndarray) -> None:
        start = self._g.copy()
        to = np.asarray(to, dtype=float)
        for s in range(1, self.substeps + 1):
            self._substep(start + (to - start) * s / self.substeps)
        self._g = to.copy()

    def settle(self, n: int = 1) -> None:
        for _ in range(n * self.substeps):
            self._substep(self._g)

    # --- dynamics ------------------------------------------------------------

    def _substep(self, g: np.ndarray) -> None:
        x, v, dt = self._x, self._v, self.dt
        inv_mass = np.ones(len(x))
        inv_mass[self._held] = 0.0

        v = (v + GRAVITY * dt) * self.damping
        p = x + v * dt
        p[self._held] = g + self._offsets

        for _ in range(self.iterations):
            self._solve_edges(p, inv_mass)
            if len(self._held):
                self._solve_tethers(p, inv_mass > 0)
        self._layer(p, inv_mass > 0)
        np.maximum(p[:, 2], 0.0, out=p[:, 2])

        # Friction acts on the position update, so the constraint solve cannot
        # slide resting cloth across the table either.
        on_table = (p[:, 2] <= 1e-4) & (inv_mass > 0)
        slide = (p - x)[on_table, :2] * (1.0 - self.friction)
        stuck = np.linalg.norm(slide, axis=1) < self.static_slip   # static friction
        slide[stuck] = 0.0
        p[on_table, :2] = x[on_table, :2] + slide
        self._x, self._v = p, (p - x) / dt

    def _solve_edges(self, p: np.ndarray, w: np.ndarray) -> None:
        i, j = self._i, self._j
        d = p[j] - p[i]
        length = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        wi, wj = w[i], w[j]
        ws = np.maximum(wi + wj, 1e-9)
        c = (((length - self._L0) / length) * self._k)[:, None] * d
        ci, cj = c * (wi / ws)[:, None], -c * (wj / ws)[:, None]
        n = len(p)
        for axis in range(3):
            delta = np.bincount(i, ci[:, axis], n) + np.bincount(j, cj[:, axis], n)
            p[:, axis] += 1.5 * delta / self._deg

    def _solve_tethers(self, p: np.ndarray, free: np.ndarray) -> None:
        d = p - p[self._anchor]
        length = np.linalg.norm(d, axis=1)
        over = free & (length > self._tether)
        scale = self._tether[over] / length[over]
        p[over] = p[self._anchor[over]] + d[over] * scale[:, None]

    def _layer(self, p: np.ndarray, free: np.ndarray) -> None:
        """Keep overlapping, non-adjacent particles one thickness apart in z.

        Which particle is on top is decided by the heights *before* this
        substep, so a flap landing on the cloth stays above it.
        """
        pairs = cKDTree(p[:, :2]).query_pairs(r=0.8 * self.spacing, output_type="ndarray")
        if len(pairs) == 0:
            return
        a, b = pairs[:, 0], pairs[:, 1]
        far = np.linalg.norm(self._rest[a] - self._rest[b], axis=1) > 2.5 * self.spacing
        a, b = a[far], b[far]
        close = np.abs(p[a, 2] - p[b, 2]) < self.thickness
        a, b = a[close], b[close]
        a_on_top = self._x[a, 2] >= self._x[b, 2]
        hi = np.where(a_on_top, a, b)
        lo = np.where(a_on_top, b, a)
        movable = free[hi]
        np.maximum.at(p[:, 2], hi[movable], p[lo[movable], 2] + self.thickness)
