"""Explicit capability gate for scene-specialized fine-tuning."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


class SpecializedTrainerUnavailableError(RuntimeError):
    """Raised when the specialized trainer is requested before implementation."""


@dataclass(frozen=True)
class SpecializedTrainerStatus:
    available: bool
    reason: str
    mitigation: str


class SpecializedTrainer:
    """Scene-specialized fine-tuning capability descriptor.

    The previous implementation only logged that training had started. That
    made the feature look usable while no training job was actually scheduled.
    This class now fails explicitly so callers and UI capability matrices can
    show the feature as unavailable instead of silently pretending success.
    """

    def __init__(self, config: Any | None = None) -> None:
        self.config = config
        self.logger = logging.getLogger(__name__)

    def capability_status(self) -> SpecializedTrainerStatus:
        return SpecializedTrainerStatus(
            available=False,
            reason="scene-specialized fine-tuning pipeline is not wired to a production trainer",
            mitigation="use incremental training or the standard training workflow until this capability is implemented",
        )

    def is_available(self) -> bool:
        return self.capability_status().available

    def start_training(self, config_path: str | None = None) -> None:
        status = self.capability_status()
        self.logger.warning(
            "Specialized trainer unavailable: %s; mitigation=%s; config_path=%s",
            status.reason,
            status.mitigation,
            config_path,
        )
        raise SpecializedTrainerUnavailableError(status.reason)


specialized_trainer = SpecializedTrainer()

__all__ = [
    "SpecializedTrainer",
    "SpecializedTrainerStatus",
    "SpecializedTrainerUnavailableError",
    "specialized_trainer",
]
