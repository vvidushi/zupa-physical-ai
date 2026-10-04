"""Model 4: cloth forward model + MPC + discrepancy-triggered recovery. Report 1-step and 5-step prediction error early; it decides whether MPC is viable at all.

Owner: R5 · Workflow phase: Phase 4.4
"""
from __future__ import annotations

from typing import Optional

from zupa.interfaces.schema import Action, Demo, Obs
from zupa.models.base import ZeroUpdatePolicy


class ClothWorldModelMPC(ZeroUpdatePolicy):
    name = "m4_wm"

    def reset(self, demo: Demo) -> None:
        raise NotImplementedError("Phase 4.4")

    def act(self, obs: Obs) -> Optional[Action]:
        raise NotImplementedError("Phase 4.4")
