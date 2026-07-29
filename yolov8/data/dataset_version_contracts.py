"""Shared contracts for semantic dataset versioning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DatasetVersion:
    version_id: str
    name: str
    description: str
    created_at: str
    images_count: int
    labels_count: int
    classes: list[str]
    train_count: int
    val_count: int
    test_count: int
    dataset_hash: str
    snapshot_path: str
    metadata: dict[str, Any] = field(default_factory=dict)


class DatasetVersionCancelled(RuntimeError):
    """Raised when semantic version creation or recovery is cancelled."""


__all__ = ["DatasetVersion", "DatasetVersionCancelled"]
