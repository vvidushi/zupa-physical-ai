"""Garment simulation exposing ``Obs`` / ``Action``. Phase 1.3.

One env for the whole team. Get it with ``make_env()``; see README.md here.
"""
from __future__ import annotations

from zupa.envs.cloth_env import GRIPPER_HOME, ClothEnv, bimanual, hands
from zupa.envs.garments import GARMENTS, garment_for_procedure
from zupa.envs.grid_sim import GridClothSim
from zupa.envs.render import REFERENCE_CAM

BACKENDS = ("grid", "softgym")


def make_env(backend: str = "grid", **sim_kwargs) -> ClothEnv:
    """The single way to build the garment env.

    ``grid`` runs anywhere (laptops, CI). ``softgym`` needs Linux + an NVIDIA GPU
    with softgym/pyflex installed. Both return the same ``ClothEnv`` API.
    """
    if backend == "grid":
        return ClothEnv(GridClothSim(**sim_kwargs))
    if backend == "softgym":
        from zupa.envs.softgym_sim import SoftGymClothSim
        return ClothEnv(SoftGymClothSim(**sim_kwargs))
    raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")


__all__ = [
    "BACKENDS",
    "GARMENTS",
    "GRIPPER_HOME",
    "REFERENCE_CAM",
    "ClothEnv",
    "GridClothSim",
    "bimanual",
    "garment_for_procedure",
    "hands",
    "make_env",
]
