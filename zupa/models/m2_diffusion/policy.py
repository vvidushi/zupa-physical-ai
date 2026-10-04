"""Model 2: demo-conditioned Diffusion Policy. Reuses Model 1's encoder and conditioning VERBATIM -- only the action head differs. Decide best-of-1 vs best-of-K before training.

Owner: R3 · Workflow phase: Phase 4.2
"""
from __future__ import annotations

from typing import Optional

from zupa.interfaces.schema import Action, Demo, Obs
from zupa.models.base import ZeroUpdatePolicy


class DemoConditionedDiffusion(ZeroUpdatePolicy):
    name = "m2_diffusion"

    def reset(self, demo: Demo) -> None:
        raise NotImplementedError("Phase 4.2")

    def act(self, obs: Obs) -> Optional[Action]:
        raise NotImplementedError("Phase 4.2")
