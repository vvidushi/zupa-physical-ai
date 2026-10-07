"""Model 3: VLM -> subgoal DSL -> skill policy. The DSL grammar is this project's most defensible original contribution.

Owner: R4 (Stream E) · Workflow phase: Phase 4.3

The loop:
  reset(demo)  -- an emitter turns the single demo into a DSL program (subgoals).
                  NO gradient update: the program is produced by forward
                  inference (VLM) or a fixture (scripted). This is what keeps
                  Model 3 zero-update.
  act(obs)     -- execute the current subgoal as an end-effector delta, grounded
                  in the live landmarks (see grounding.py). One subgoal at a time;
                  advance when its target is reached; return None when the plan is
                  exhausted.

The controller carries its own commanded end-effector position by dead reckoning
(the shared `Obs` deliberately has no proprioception), so grounding is just
``target - ee_pos`` clipped to the per-step limit.
"""
from __future__ import annotations

import numpy as np

from zupa.interfaces.constants import MAX_D_POS
from zupa.interfaces.schema import Action, Demo, Obs
from zupa.models.base import ZeroUpdatePolicy
from zupa.models.m3_hier.dsl import DSLProgram, Operation
from zupa.models.m3_hier.emitter import ScriptedSubgoalEmitter, SubgoalEmitter
from zupa.models.m3_hier.grounding import clip_step, skill_for


class HierarchicalDSLPolicy(ZeroUpdatePolicy):
    name = "m3_hier"

    def __init__(
        self,
        emitter: SubgoalEmitter | None = None,
        *,
        reach_tol: float = 0.02,
        home: np.ndarray | None = None,
    ):
        # Default to an empty scripted emitter so construction never needs the
        # VLM checkpoint; a real run passes a VLMSubgoalEmitter or a populated
        # ScriptedSubgoalEmitter.
        self.emitter: SubgoalEmitter = emitter or ScriptedSubgoalEmitter({})
        self.reach_tol = reach_tol
        self._home = np.zeros(3) if home is None else np.asarray(home, dtype=float)

        self._ops: list[Operation] = []
        self._idx = 0
        self._ee_pos = self._home.copy()
        self._gripper = 0.0  # open

    # -- zero-update: condition on the demo, never train on it ----------------
    def reset(self, demo: Demo) -> None:
        program: DSLProgram = self.emitter.emit(demo)
        program.validate()  # emitters must produce in-vocabulary DSL
        self._ops = list(program.operations)
        self._idx = 0
        self._ee_pos = self._home.copy()
        self._gripper = 0.0

    @property
    def plan(self) -> tuple[Operation, ...]:
        """The emitted subgoal sequence (read-only), for inspection/plots."""
        return tuple(self._ops)

    # -- execute one subgoal step --------------------------------------------
    def act(self, obs: Obs) -> Action | None:
        if self._idx >= len(self._ops):
            return None  # plan complete

        op = self._ops[self._idx]
        skill = skill_for(op)
        target = skill.target(obs)

        # No-motion skill (release) or an unresolvable target (occluded / not yet
        # groundable): apply the terminal gripper and advance. The prototype
        # skips unresolved motion targets; 298B adds re-detection / waiting.
        if target is None:
            self._gripper = skill.terminal_gripper
            self._advance()
            return Action(d_pos=np.zeros(3), d_rot=np.zeros(3), gripper=self._gripper)

        delta = target - self._ee_pos
        if float(np.linalg.norm(delta)) <= self.reach_tol:
            # Reached: apply the terminal gripper and advance; emit a settle step.
            self._gripper = skill.terminal_gripper
            self._advance()
            return Action(d_pos=np.zeros(3), d_rot=np.zeros(3), gripper=self._gripper)

        step = clip_step(delta, MAX_D_POS)
        self._ee_pos = self._ee_pos + step
        return Action(d_pos=step, d_rot=np.zeros(3), gripper=self._gripper)

    def _advance(self) -> None:
        self._idx += 1


__all__ = ["HierarchicalDSLPolicy"]
