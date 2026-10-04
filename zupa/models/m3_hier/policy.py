"""Model 3: VLM -> subgoal DSL -> skill policy. The DSL grammar is this project's most defensible original contribution.

Owner: R4 · Workflow phase: Phase 4.3
"""
from __future__ import annotations

from typing import Optional

from zupa.interfaces.schema import Action, Demo, Obs
from zupa.models.base import ZeroUpdatePolicy


class HierarchicalDSLPolicy(ZeroUpdatePolicy):
    name = "m3_hier"

    def reset(self, demo: Demo) -> None:
        raise NotImplementedError("Phase 4.3")

    def act(self, obs: Obs) -> Optional[Action]:
        raise NotImplementedError("Phase 4.3")
