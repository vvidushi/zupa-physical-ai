"""Command-line smoke demo: ``python -m zupa.envs.demo --garment towel``."""
from __future__ import annotations

import argparse

import numpy as np

from zupa.envs.softgym import GarmentEnv
from zupa.interfaces.schema import Action


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--garment", choices=("towel", "tshirt", "long_sleeve"), default="towel")
    args = parser.parse_args()
    env = GarmentEnv(args.garment)
    env.reset(seed=0)
    action = Action(d_pos=np.zeros(3), d_rot=np.zeros(3), gripper=0.0)
    next_obs = env.step(action)
    print(f"garment={args.garment} shape={next_obs.garment_mask.shape} "
          f"mask_pixels={int(next_obs.garment_mask.astype(bool).sum())} "
          f"landmarks={len(next_obs.landmarks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
