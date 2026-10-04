"""Model 1: demo-conditioned ACT/SmolVLA. Direct action-chunk prediction. The only model that must be COMPLETE by end of 298A.

Owner: R2 · Workflow phase: Phase 4.1
"""
from __future__ import annotations

from typing import Optional

from zupa.interfaces.schema import Action, Demo, Obs
from zupa.models.base import ZeroUpdatePolicy


class DemoConditionedACT(ZeroUpdatePolicy):
    name = "m1_act"

    def reset(self, demo: Demo) -> None:
        raise NotImplementedError("Phase 4.1")

    def act(self, obs: Obs) -> Optional[Action]:
        raise NotImplementedError("Phase 4.1")
