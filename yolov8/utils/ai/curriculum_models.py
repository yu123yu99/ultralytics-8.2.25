"""Data contracts shared by curriculum analysis and planning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SampleDifficulty:
    """Difficulty evidence for one analyzed training sample."""

    image_path: str
    label_path: str
    difficulty_score: float
    factors: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)


__all__ = ["SampleDifficulty"]
