"""Validated, screen-aware geometry settings for the main window."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _required_positive_int(config: Any, key: str) -> int:
    value = config.get(key, None)
    if isinstance(value, bool):
        raise ValueError(f"Window geometry config must be a positive integer: {key}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Window geometry config is missing or invalid: {key}") from exc
    if parsed <= 0:
        raise ValueError(f"Window geometry config must be greater than zero: {key}")
    return parsed


@dataclass(frozen=True)
class WindowGeometrySettings:
    """Initial and minimum main-window dimensions loaded from unified config."""

    width: int
    height: int
    min_width: int
    min_height: int

    @classmethod
    def from_config(cls, config: Any) -> "WindowGeometrySettings":
        settings = cls(
            width=_required_positive_int(config, "gui.window_width"),
            height=_required_positive_int(config, "gui.window_height"),
            min_width=_required_positive_int(config, "gui.window_min_width"),
            min_height=_required_positive_int(config, "gui.window_min_height"),
        )
        if settings.min_width > settings.width or settings.min_height > settings.height:
            raise ValueError("Window minimum dimensions cannot exceed the initial dimensions")
        return settings

    def fit_to_available(self, available_width: int, available_height: int) -> tuple[int, int]:
        """Clamp the initial size to the screen while preserving configured minimums."""
        width = max(self.min_width, min(self.width, max(1, int(available_width))))
        height = max(self.min_height, min(self.height, max(1, int(available_height))))
        return width, height


__all__ = ["WindowGeometrySettings"]
