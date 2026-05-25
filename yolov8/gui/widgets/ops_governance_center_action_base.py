"""Shared callable lookup for governance center action mixins."""

from __future__ import annotations

import sys
from typing import Callable


class OpsGovernanceCallableMixin:
    """Resolve action dependencies from the owning page module first."""

    def _governance_callable(self, name: str, fallback: Callable) -> Callable:
        module = sys.modules.get(self.__class__.__module__)
        return getattr(module, name, fallback)


__all__ = ["OpsGovernanceCallableMixin"]
