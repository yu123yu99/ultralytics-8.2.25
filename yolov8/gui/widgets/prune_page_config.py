"""Strict runtime configuration for the structural-pruning page."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


_MISSING = object()


def _required(config: Any, key: str) -> Any:
    getter = getattr(config, "get", None)
    if not callable(getter):
        raise ValueError("prune page config must provide get()")
    try:
        value = getter(key, default=_MISSING)
    except TypeError:
        value = getter(key, _MISSING)
    if value is _MISSING:
        raise KeyError(f"missing required config: {key}")
    return value


@dataclass(frozen=True)
class PrunePageConfig:
    """Validated dialog and thread lifecycle settings."""

    model_dialog_initial_dir: str
    dataset_dialog_initial_dir: str
    shutdown_timeout_ms: int

    def __post_init__(self) -> None:
        for field_name in (
            "model_dialog_initial_dir",
            "dataset_dialog_initial_dir",
        ):
            value = str(getattr(self, field_name) or "").strip()
            if not value:
                raise ValueError(f"prune_page.{field_name} must not be empty")
            object.__setattr__(self, field_name, value)
        if isinstance(self.shutdown_timeout_ms, bool) or not isinstance(
            self.shutdown_timeout_ms,
            int,
        ):
            raise ValueError("prune_page.shutdown_timeout_ms must be an integer")
        if self.shutdown_timeout_ms <= 0:
            raise ValueError("prune_page.shutdown_timeout_ms must be positive")


def load_prune_page_config(config: Any) -> PrunePageConfig:
    """Load the pruning-page contract from unified configuration."""
    return PrunePageConfig(
        model_dialog_initial_dir=_required(
            config,
            "prune_page.model_dialog_initial_dir",
        ),
        dataset_dialog_initial_dir=_required(
            config,
            "prune_page.dataset_dialog_initial_dir",
        ),
        shutdown_timeout_ms=_required(
            config,
            "prune_page.shutdown_timeout_ms",
        ),
    )


__all__ = ["PrunePageConfig", "load_prune_page_config"]
