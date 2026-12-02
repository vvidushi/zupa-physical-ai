"""Simulator episodes: the scripted bimanual expert in the repo's cloth simulator.

Same rollout as ``build_prod_from_raw._gen_softgym_chunk`` (procedure = seed mod 3, the
``grid`` backend, 14-D bimanual actions), plus a completion flag so an expert that
does not finish is quarantined.

Garment groups: at L0/L1 every seed of a procedure uses the identical garment (only the
pose varies), so all of them form one group per procedure. From L2 the garment's
size, stiffness and wrinkles are sampled per seed, so each seed is its own garment.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from warehouse_design.pipeline.common import Episode, Unit, keyframe_index, sha256_bytes

PROCEDURES = ("fold_napkin_triangle", "fold_towel_half", "fold_tshirt_basic")
GARMENT_VARIES = ("L2", "L3")


class SimSource:
    name = "sim"
    has_rgb = True
    max_workers = 1               # one simulator instance, not thread-safe

    def __init__(self, n_episodes: int = 1000, level: str = "L2", keyframes: int = 16,
                 depth: bool = True, max_steps: int = 200, procedures=PROCEDURES):
        self.n, self.level, self.keyframes, self.depth = n_episodes, level, keyframes, depth
        self.max_steps, self.procedures = max_steps, tuple(procedures)
        self._env = None

    def _group(self, proc: str, seed: int) -> str:
        if self.level in GARMENT_VARIES:
            return f"sim|{proc}|{self.level}-s{seed:05d}"
        return f"sim|{proc}|nominal"

    def units(self, cache: Path) -> list[Unit]:
        out = []
        for i in range(self.n):
            proc = self.procedures[i % len(self.procedures)]
            out.append(Unit(
                record_id=f"sim/{proc}/{self.level}/s{i:05d}", source=self.name, sub_source="sim",
                procedure_id=proc, garment_group=self._group(proc, i),
                raw_uri=f"sim://grid/{proc}/{self.level}/seed={i}/steps={self.max_steps}",
                ref={"seed": i},
            ))
        return out

    def fetch(self, unit: Unit) -> Episode:
        from envs import make_env
        from envs.scripted import PickPlacePolicy
        from interfaces.schema import Demo

        if self._env is None:
            self._env = make_env()
        env, seed = self._env, unit.ref["seed"]
        obs = env.reset(procedure_id=unit.procedure_id, level=self.level, seed=seed)
        pol = PickPlacePolicy()
        pol.reset(Demo(procedure_id=unit.procedure_id, take=seed, frames=[obs], source="softgym"))

        pose = np.zeros(14, np.float32)          # accumulated [L pos, L rot, L g, R pos, R rot, R g]
        states, acts, frames, completed = [], [], [obs], False
        for _ in range(self.max_steps):
            act = pol.act(obs)
            if act is None:
                completed = True
                break
            states.append(np.r_[pose, obs.t].astype(np.float32))
            a = np.r_[act.d_pos, act.d_rot, act.gripper,
                      act.right_d_pos, act.right_d_rot, act.right_gripper].astype(np.float32)
            acts.append(a)
            pose[0:6] += a[0:6]
            pose[7:13] += a[7:13]
            pose[6], pose[13] = a[6], a[13]
            obs = env.step(act)
            frames.append(obs)
        else:
            completed = pol.act(obs) is None
        states.append(np.r_[pose, obs.t].astype(np.float32))
        states_a = np.stack(states)
        actions = np.stack(acts) if acts else np.zeros((0, 14), np.float32)

        idx = keyframe_index(len(frames), self.keyframes)
        rgb = np.stack([_rgb(frames[i]) for i in idx]) if frames[0].rgb else None
        depth = (np.stack([_depth(frames[i]) for i in idx])
                 if self.depth and frames[0].depth else None)
        dt = float(frames[1].t - frames[0].t) if len(frames) > 1 else 0.0
        return Episode(
            states=states_a, actions=actions, fps=1.0 / dt if dt > 0 else 10.0,
            action_space="bimanual_ee_14d", backend="grid",
            raw_sha256=sha256_bytes(states_a.tobytes() + actions.tobytes()),
            raw_bytes=int(states_a.nbytes + actions.nbytes), rgb=rgb, depth=depth,
            meta={"completed": completed, "max_steps": self.max_steps,
                  "outcome_tag": "success" if completed else "incomplete"},
        )


def _rgb(o) -> np.ndarray:
    from warehouse_design.pipeline.sources._util import resize_rgb
    return resize_rgb(next(iter(o.rgb.values())))


def _depth(o) -> np.ndarray:
    import cv2
    d = np.clip(next(iter(o.depth.values())) * 1000.0, 0, 65535).astype(np.uint16)
    return cv2.resize(d, (224, 224), interpolation=cv2.INTER_NEAREST)
