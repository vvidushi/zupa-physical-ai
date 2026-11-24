"""Garment shapes, procedure -> garment mapping, and per-level scene variation. Phase 1.3.

Every garment is a flat 2-D outline on the table, meshed as a particle grid. The
outline is described in normalised (u, v) coordinates: u runs left -> right and
v runs bottom -> top as seen from ``cam_top``, so ``corner_TL`` is (0, 1). "L"
and "R" in landmark names mean image-left / image-right in that view.

Matched trials: ``scene_seed(procedure_id, level, seed)`` is the only source of
randomness for the initial state, so every condition faces an identical scene.
"""
from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from zupa.interfaces.constants import LANDMARK_NAMES
from zupa.interfaces.schema import Level

Region = Callable[[np.ndarray, np.ndarray], np.ndarray]

_EPS = 1e-6  # grid coordinates are floats; keep box edges inclusive


def _box(u0: float, u1: float, v0: float, v1: float) -> Region:
    return lambda u, v: (u >= u0 - _EPS) & (u <= u1 + _EPS) & (v >= v0 - _EPS) & (v <= v1 + _EPS)


def _union(*regions: Region) -> Region:
    return lambda u, v: np.logical_or.reduce([r(u, v) for r in regions])


def _minus(keep: Region, cut: Region) -> Region:
    return lambda u, v: keep(u, v) & ~cut(u, v)


@dataclass(frozen=True)
class GarmentSpec:
    kind: str
    size: tuple[float, float]               # (width, height) in metres, flat
    color: tuple[int, int, int]             # RGB
    region: Region
    landmarks: dict[str, tuple[float, float]] = field(default_factory=dict)  # name -> (u, v)


_RECT_LANDMARKS = {
    "corner_TL": (0.0, 1.0), "corner_TR": (1.0, 1.0),
    "corner_BL": (0.0, 0.0), "corner_BR": (1.0, 0.0),
    "centerline": (0.5, 0.5),
}

GARMENTS: dict[str, GarmentSpec] = {
    "towel": GarmentSpec(
        "towel", (0.40, 0.30), (70, 130, 180), _box(0, 1, 0, 1), dict(_RECT_LANDMARKS),
    ),
    "napkin": GarmentSpec(
        "napkin", (0.30, 0.30), (225, 220, 200), _box(0, 1, 0, 1), dict(_RECT_LANDMARKS),
    ),
    "tshirt": GarmentSpec(
        "tshirt", (0.56, 0.52), (200, 60, 60),
        _minus(
            _union(_box(0.25, 0.75, 0, 1), _box(0.02, 0.30, 0.72, 1), _box(0.70, 0.98, 0.72, 1)),
            _box(0.40, 0.60, 0.92, 1),
        ),
        {
            "collar": (0.5, 0.92),
            "shoulder_L": (0.27, 1.0), "shoulder_R": (0.73, 1.0),
            "sleeve_L_cuff": (0.02, 0.80), "sleeve_R_cuff": (0.98, 0.80),
            "hem_L": (0.25, 0.0), "hem_R": (0.75, 0.0),
            "centerline": (0.5, 0.5),
        },
    ),
    "longsleeve": GarmentSpec(
        "longsleeve", (0.66, 0.60), (60, 140, 90),
        _minus(
            _union(
                _box(0.28, 0.72, 0, 1),
                _box(0.12, 0.32, 0.78, 1), _box(0.68, 0.88, 0.78, 1),        # upper arms
                _box(0.04, 0.20, 0.10, 0.95), _box(0.80, 0.96, 0.10, 0.95),  # forearms
            ),
            _box(0.42, 0.58, 0.92, 1),
        ),
        {
            "collar": (0.5, 0.92),
            "shoulder_L": (0.30, 1.0), "shoulder_R": (0.70, 1.0),
            "sleeve_L_cuff": (0.12, 0.10), "sleeve_R_cuff": (0.88, 0.10),
            "hem_L": (0.28, 0.0), "hem_R": (0.72, 0.0),
            "centerline": (0.5, 0.5),
        },
    ),
    "pants": GarmentSpec(
        "pants", (0.44, 0.80), (60, 70, 120),
        _union(_box(0, 1, 0.80, 1), _box(0, 0.47, 0, 0.85), _box(0.53, 1, 0, 0.85)),
        {
            "corner_TL": (0.0, 1.0), "corner_TR": (1.0, 1.0),
            "corner_BL": (0.0, 0.0), "corner_BR": (1.0, 0.0),
            "hem_L": (0.24, 0.0), "hem_R": (0.76, 0.0),
            "centerline": (0.5, 0.9),
        },
    ),
}

assert all(n in LANDMARK_NAMES for g in GARMENTS.values() for n in g.landmarks)

# Checked in order: "tshirt" must win over "shirt", "longsleeve" over everything.
_PROCEDURE_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("longsleeve", "longsleeve"),
    ("hoodie", "longsleeve"),
    ("tshirt", "tshirt"),
    ("shirt", "longsleeve"),
    ("pants", "pants"),
    ("napkin", "napkin"),
    ("towel", "towel"),
)


def garment_for_procedure(procedure_id: str) -> GarmentSpec:
    for keyword, kind in _PROCEDURE_KEYWORDS:
        if keyword in procedure_id:
            return GARMENTS[kind]
    raise KeyError(f"No garment known for procedure {procedure_id!r}")


# --- meshing ----------------------------------------------------------------

SHEAR_K = 0.8
BEND_K = 0.05


@dataclass(frozen=True)
class ClothMesh:
    """A garment meshed as a particle grid lying flat at z = 0, centred on the origin."""
    rest: np.ndarray                  # (N, 3)
    grid_index: np.ndarray            # (ny, nx) particle index, -1 outside the garment
    edges: np.ndarray                 # (E, 2) distance constraints
    edge_k: np.ndarray                # (E,) relative stiffness
    tris: np.ndarray                  # (T, 3) for rendering
    landmark_idx: dict[str, int]
    spacing: float

    @property
    def is_rectangular(self) -> bool:
        return bool((self.grid_index >= 0).all())


def _grid_pairs(grid: np.ndarray, dr: int, dc: int) -> np.ndarray:
    ny, nx = grid.shape
    a = grid[0:ny - dr, max(0, -dc):nx - max(0, dc)].ravel()
    b = grid[dr:ny, max(0, dc):nx - max(0, -dc)].ravel()
    keep = (a >= 0) & (b >= 0)
    return np.stack([a[keep], b[keep]], axis=1)


def build_mesh(spec: GarmentSpec, spacing: float, scale: float = 1.0) -> ClothMesh:
    width, height = spec.size[0] * scale, spec.size[1] * scale
    nx = max(2, round(width / spacing) + 1)
    ny = max(2, round(height / spacing) + 1)
    u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny))
    inside = spec.region(u, v)

    grid = np.full((ny, nx), -1, dtype=np.int64)
    grid[inside] = np.arange(int(inside.sum()))
    uv = np.stack([u[inside], v[inside]], axis=1)
    rest = np.zeros((len(uv), 3))
    rest[:, 0] = (uv[:, 0] - 0.5) * width
    rest[:, 1] = (uv[:, 1] - 0.5) * height

    edges, edge_k = [], []
    for dr, dc, k in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, SHEAR_K), (1, -1, SHEAR_K),
                      (0, 2, BEND_K), (2, 0, BEND_K)):
        e = _grid_pairs(grid, dr, dc)
        edges.append(e)
        edge_k.append(np.full(len(e), k))

    a, b = grid[:-1, :-1], grid[:-1, 1:]
    c, d = grid[1:, :-1], grid[1:, 1:]
    full = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    a, b, c, d = a[full], b[full], c[full], d[full]
    tris = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])

    metric = np.array([width, height])
    landmark_idx = {
        name: int(np.argmin(np.linalg.norm((uv - np.asarray(t)) * metric, axis=1)))
        for name, t in spec.landmarks.items()
    }
    return ClothMesh(
        rest=rest, grid_index=grid, edges=np.concatenate(edges), edge_k=np.concatenate(edge_k),
        tris=tris, landmark_idx=landmark_idx, spacing=spacing,
    )


# --- per-level scene variation ----------------------------------------------
# PROVISIONAL until checked against the L0-L3 protocol: L0 is the nominal scene,
# L1 varies pose, L2 also varies garment size, stiffness and initial wrinkles.
# L3 (procedural generalisation) differs in *procedure*, not scene, so it
# samples scenes exactly like L2.

@dataclass(frozen=True)
class SceneLayout:
    offset: np.ndarray    # (2,) metres
    yaw: float            # radians about +z
    scale: float
    stiffness: float      # multiplier on edge stiffness
    crumple: float        # amplitude of initial wrinkles, metres


_LEVEL_RANGES: dict[str, tuple[float, float, float, float, float]] = {
    #      offset  yaw(deg) scale  stiffness crumple
    "L0": (0.01, 3.0, 0.0, 0.0, 0.0),
    "L1": (0.05, 20.0, 0.0, 0.0, 0.0),
    "L2": (0.05, 20.0, 0.15, 0.3, 0.03),
    "L3": (0.05, 20.0, 0.15, 0.3, 0.03),
}


def scene_seed(procedure_id: str, level: Level, seed: int) -> int:
    """Stable across processes and machines, unlike ``hash()``."""
    return zlib.crc32(f"{procedure_id}|{level}|{seed}".encode())


def sample_layout(level: Level, rng: np.random.Generator) -> SceneLayout:
    offset, yaw, scale, stiffness, crumple = _LEVEL_RANGES[level]
    return SceneLayout(
        offset=rng.uniform(-offset, offset, size=2),
        yaw=float(np.deg2rad(rng.uniform(-yaw, yaw))),
        scale=float(1.0 + rng.uniform(-scale, scale)),
        stiffness=float(1.0 + rng.uniform(-stiffness, stiffness)),
        crumple=float(crumple),
    )


def place(rest: np.ndarray, layout: SceneLayout) -> np.ndarray:
    c, s = np.cos(layout.yaw), np.sin(layout.yaw)
    out = rest.copy()
    out[:, 0] = c * rest[:, 0] - s * rest[:, 1] + layout.offset[0]
    out[:, 1] = s * rest[:, 0] + c * rest[:, 1] + layout.offset[1]
    return out
