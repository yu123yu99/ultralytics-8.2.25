"""Shared immutable value types for coordination runtimes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


HPOTaskStatus = Literal["assigned", "completed", "failed", "cancelled", "timed_out"]


@dataclass
class HPOTask:
    task_id: str
    node_id: str
    params: dict[str, Any]
    assigned_at: float
    status: HPOTaskStatus = "assigned"
    completed_at: float | None = None
    score: float | None = None
    error: str | None = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "node_id": self.node_id,
            "params": dict(self.params),
            "assigned_at": self.assigned_at,
            "status": self.status,
            "completed_at": self.completed_at,
            "score": self.score,
            "error": self.error,
        }


@dataclass(frozen=True)
class CrossViewConflict:
    target_id: str
    camera_ids: tuple[str, str]
    field: str
    values: tuple[Any, Any]
    detected_at: float

    def snapshot(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "camera_ids": self.camera_ids,
            "field": self.field,
            "values": self.values,
            "detected_at": self.detected_at,
        }


__all__ = ["CrossViewConflict", "HPOTask", "HPOTaskStatus"]
