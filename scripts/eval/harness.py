"""The evaluation harness with 2-hand (14-D bimanual) safety governor.

Two reasons:
  1. matched trials require that (procedure_id, level, seed) fully determine
     the initial state, so all five conditions face an identical scene;
  2. every policy action (Left [0:7] + Right [7:14]) passes through the same
     14-D safety governor before reaching the environment.
"""
from __future__ import annotations

import time
from typing import Protocol

import numpy as np

from eval.metrics import FoldTemplate, mask_iou, max_landmark_error, shift_template, success
from interfaces.constants import MAX_D_POS, MAX_D_ROT
from interfaces.schema import Action, Demo, Level, Obs, Perturbation, Step, TrialRecord


class Policy(Protocol):
    """Every condition implements exactly this. Baseline included."""

    name: str

    def reset(self, demo: Demo) -> None:
        """Receive the one-shot demonstration. NO GRADIENT UPDATES HERE."""
        ...

    def act(self, obs: Obs):
        """Return an Action, or None when the policy declares itself done."""
        ...


def govern_bimanual_action(action: Action) -> Action:
    """Enforce 2-hand 14-D safety bounds on both Left [0:7] and Right [7:14] arms."""
    l_pos = np.asarray(action.d_pos, dtype=np.float32)
    l_rot = np.asarray(action.d_rot, dtype=np.float32)
    r_pos = np.asarray(action.right_d_pos, dtype=np.float32)
    r_rot = np.asarray(action.right_d_rot, dtype=np.float32)
    if not (
        np.isfinite(l_pos).all()
        and np.isfinite(l_rot).all()
        and np.isfinite(r_pos).all()
        and np.isfinite(r_rot).all()
        and np.isfinite(action.gripper)
        and np.isfinite(action.right_gripper)
    ):
        raise ValueError("Non-finite 14-D bimanual action rejected by safety governor")
    return Action(
        d_pos=np.clip(l_pos, -MAX_D_POS, MAX_D_POS),
        d_rot=np.clip(l_rot, -MAX_D_ROT, MAX_D_ROT),
        gripper=float(np.clip(action.gripper, 0.0, 1.0)),
        right_d_pos=np.clip(r_pos, -MAX_D_POS, MAX_D_POS),
        right_d_rot=np.clip(r_rot, -MAX_D_ROT, MAX_D_ROT),
        right_gripper=float(np.clip(action.right_gripper, 0.0, 1.0)),
    )


def run_trial(
    policy: Policy,
    env,
    demo: Demo,
    procedure_id: str,
    level: Level,
    seed: int,
    template: FoldTemplate,
    perturbation: Perturbation | None = None,
    max_steps: int = 200,
) -> TrialRecord:
    rec = TrialRecord(
        model_name=policy.name,
        procedure_id=procedure_id,
        level=level,
        seed=seed,
        perturbation=perturbation,
    )

    obs = env.reset(procedure_id=procedure_id, level=level, seed=seed)
    policy.reset(demo)

    t0 = time.perf_counter()
    for i in range(max_steps):
        if perturbation is not None and i == perturbation.at_step:
            obs = env.inject(perturbation)
            if np.any(getattr(env, "last_shift", 0)):   # cloth pushed: the target moves with it
                template = shift_template(template, env.last_shift, obs)

        action = policy.act(obs)
        if action is None:
            break

        safe_action = govern_bimanual_action(action)
        rec.steps.append(Step(obs=obs, action=safe_action))
        obs = env.step(safe_action)

    rec.wall_time_s = time.perf_counter() - t0
    rec.action_count = len(rec.steps)
    rec.final_iou = mask_iou(obs.garment_mask, template.mask)
    rec.landmark_error = max_landmark_error(obs, template)
    rec.success = success(obs, template)
    return rec
