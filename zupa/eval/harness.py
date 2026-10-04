"""The evaluation harness. Built BEFORE the models, deliberately.

Two reasons:
  1. matched trials require that (procedure_id, level, seed) fully determine
     the initial state, so all five conditions face an identical scene;
  2. writing eval first makes it structurally hard to tune against your own
     test set.
"""
from __future__ import annotations

import time
from typing import Optional, Protocol

from zupa.eval.metrics import FoldTemplate, mask_iou, max_landmark_error, success
from zupa.interfaces.schema import Demo, Level, Obs, Perturbation, Step, TrialRecord


class Policy(Protocol):
    """Every condition implements exactly this. Baseline included."""

    name: str

    def reset(self, demo: Demo) -> None:
        """Receive the one-shot demonstration. NO GRADIENT UPDATES HERE."""
        ...

    def act(self, obs: Obs):
        """Return an Action, or None when the policy declares itself done."""
        ...


def run_trial(
    policy: Policy,
    env,
    demo: Demo,
    procedure_id: str,
    level: Level,
    seed: int,
    template: FoldTemplate,
    perturbation: Optional[Perturbation] = None,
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

        action = policy.act(obs)
        if action is None:
            break

        rec.steps.append(Step(obs=obs, action=action))
        obs = env.step(action)

    rec.wall_time_s = time.perf_counter() - t0
    rec.action_count = len(rec.steps)
    rec.final_iou = mask_iou(obs.garment_mask, template.mask)
    rec.landmark_error = max_landmark_error(obs, template)
    rec.success = success(obs, template)
    return rec
