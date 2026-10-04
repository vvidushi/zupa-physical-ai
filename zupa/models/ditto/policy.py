"""Published baseline: DITTO (Heppert, Argus, Welschehold, Brox & Valada, 2024). Reproduce Table II (LoFTR, no CNOS: 0.2226 rad / 0.0387 m) on rigid objects FIRST, then transfer to garments.

Owner: R2 · Workflow phase: Phase 3
"""
from __future__ import annotations

from typing import Optional

from zupa.interfaces.schema import Action, Demo, Obs
from zupa.models.base import ZeroUpdatePolicy


class DittoBaseline(ZeroUpdatePolicy):
    name = "ditto"

    def reset(self, demo: Demo) -> None:
        raise NotImplementedError("Phase 3")

    def act(self, obs: Obs) -> Optional[Action]:
        raise NotImplementedError("Phase 3")
