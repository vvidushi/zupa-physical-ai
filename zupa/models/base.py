"""Base class every condition inherits, baseline included.

The zero-update constraint lives here: `reset` receives the demonstration and
must not perform a gradient step, a fine-tune, or an adapter fit.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from zupa.interfaces.schema import Action, Demo, Obs


class ZeroUpdatePolicy(ABC):
    name: str = "unnamed"

    @abstractmethod
    def reset(self, demo: Demo) -> None:
        """Condition on the single demonstration. No weight updates."""

    @abstractmethod
    def act(self, obs: Obs) -> Optional[Action]:
        """Return the next action, or None when finished."""

    def replan_count(self) -> int:
        """Overridden by Model 4; 0 for open-loop conditions."""
        return 0
