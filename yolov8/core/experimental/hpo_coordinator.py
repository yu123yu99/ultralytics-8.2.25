"""Distributed HPO task assignment and result coordination."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

from yolov8.core.experimental.coordination_config import load_coordination_settings
from yolov8.core.experimental.coordination_types import HPOTask
from yolov8.utils.common.event_bus import event_bus


TaskDispatcher = Callable[[str, dict[str, Any]], None]


class HPOCoordinator:
    """Assign parameter batches to nodes and track every terminal outcome."""

    def __init__(
        self,
        *,
        cfg: Any = None,
        bus: Any = None,
        dispatcher: TaskDispatcher | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._settings = load_coordination_settings(cfg).hpo
        self._bus = bus if bus is not None else event_bus
        self._dispatcher = dispatcher
        self._clock = clock if clock is not None else time.monotonic
        self._lock = threading.RLock()
        self._search_sequence = 0
        self._completion_published = False

        self.running_tasks: dict[str, dict[str, Any]] = {}
        self.tasks: dict[str, HPOTask] = {}
        self._node_queues: dict[str, list[str]] = {}
        self._current_task_ids: list[str] = []
        self.is_searching = False

    @staticmethod
    def _normalize_nodes(nodes: Sequence[str]) -> tuple[str, ...]:
        if isinstance(nodes, (str, bytes)) or not isinstance(nodes, Sequence):
            raise TypeError("nodes must be a sequence of node identifiers")
        normalized = tuple(node.strip() for node in nodes if isinstance(node, str) and node.strip())
        if len(normalized) != len(nodes) or not normalized:
            raise ValueError("nodes must contain only non-empty strings")
        if len(set(normalized)) != len(normalized):
            raise ValueError("nodes must not contain duplicates")
        return normalized

    @staticmethod
    def _normalize_batches(param_batches: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
        if isinstance(param_batches, (str, bytes)) or not isinstance(param_batches, Sequence):
            raise TypeError("param_batches must be a sequence of mappings")
        batches: list[dict[str, Any]] = []
        for batch in param_batches:
            if not isinstance(batch, Mapping) or not batch:
                raise ValueError("every parameter batch must be a non-empty mapping")
            batches.append(deepcopy(dict(batch)))
        if not batches:
            raise ValueError("param_batches must not be empty")
        return tuple(batches)

    def distribute_search(
        self,
        nodes: Sequence[str],
        param_batches: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Assign every batch round-robin and dispatch an executable task event."""
        normalized_nodes = self._normalize_nodes(nodes)
        normalized_batches = self._normalize_batches(param_batches)
        with self._lock:
            if self.is_searching:
                raise RuntimeError("an HPO search is already active")
            self._search_sequence += 1
            search_id = f"hpo_search_{self._search_sequence}"
            self._completion_published = False
            self.is_searching = True
            self._node_queues = {node_id: [] for node_id in normalized_nodes}
            self._current_task_ids = []

            assignments: list[dict[str, Any]] = []
            assigned_at = self._clock()
            for index, params in enumerate(normalized_batches, start=1):
                node_id = normalized_nodes[(index - 1) % len(normalized_nodes)]
                task_id = f"{search_id}_task_{index}"
                task = HPOTask(
                    task_id=task_id,
                    node_id=node_id,
                    params=params,
                    assigned_at=assigned_at,
                )
                self.tasks[task_id] = task
                self._current_task_ids.append(task_id)
                self._node_queues[node_id].append(task_id)
                assignments.append(task.snapshot())

        self._bus.publish(
            "HPO_STATUS",
            {
                "action": "search_start",
                "search_id": search_id,
                "node_count": len(normalized_nodes),
                "task_count": len(assignments),
            },
            sender="HPOCoordinator",
        )
        for assignment in assignments:
            self._dispatch_assignment(assignment)
        self._publish_completion_if_ready()
        return deepcopy(assignments)

    def _dispatch_assignment(self, assignment: dict[str, Any]) -> None:
        try:
            if self._dispatcher is not None:
                self._dispatcher(assignment["node_id"], deepcopy(assignment))
            self._bus.publish(
                "HPO_TASK_ASSIGNED",
                deepcopy(assignment),
                sender="HPOCoordinator",
            )
        except Exception as exc:
            self.on_node_failure(
                assignment["node_id"],
                str(exc),
                task_id=assignment["task_id"],
            )

    def _resolve_task_locked(self, node_id: str, task_id: str | None) -> HPOTask:
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError("node_id must be a non-empty string")
        normalized_node_id = node_id.strip()
        if task_id is not None:
            task = self.tasks.get(task_id)
            if task is None:
                raise KeyError(f"unknown HPO task: {task_id}")
            if task.node_id != normalized_node_id:
                raise ValueError("task is assigned to a different node")
            if task.status != "assigned":
                raise RuntimeError(f"task is already terminal: {task.status}")
            return task

        for queued_task_id in self._node_queues.get(normalized_node_id, []):
            task = self.tasks[queued_task_id]
            if task.status == "assigned":
                return task
        raise KeyError(f"node has no assigned HPO task: {normalized_node_id}")

    @staticmethod
    def _normalize_score(score: Any) -> float:
        if isinstance(score, bool):
            raise ValueError("score must be a finite number")
        try:
            value = float(score)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("score must be a finite number") from exc
        if not math.isfinite(value):
            raise ValueError("score must be a finite number")
        return value

    def on_node_result(
        self,
        node_id: str,
        score: float,
        params: Mapping[str, Any],
        *,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Complete one assigned task, preserving the legacy node result map."""
        if not isinstance(params, Mapping):
            raise TypeError("params must be a mapping")
        score_value = self._normalize_score(score)
        completed_at = self._clock()
        with self._lock:
            task = self._resolve_task_locked(node_id, task_id)
            task.status = "completed"
            task.score = score_value
            task.completed_at = completed_at
            task.params = deepcopy(dict(params))
            result = task.snapshot()
            self.running_tasks[task.node_id] = {
                "task_id": task.task_id,
                "score": score_value,
                "params": deepcopy(task.params),
                "status": task.status,
            }

        self._bus.publish(
            "HPO_METRICS_SYNC",
            {
                "node_id": task.node_id,
                "task_id": task.task_id,
                "current_best": score_value,
                "params": deepcopy(task.params),
            },
            sender="HPOCoordinator",
        )
        self._publish_completion_if_ready()
        return result

    def on_node_failure(
        self,
        node_id: str,
        error: str,
        *,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(error, str) or not error.strip():
            raise ValueError("error must be a non-empty string")
        with self._lock:
            task = self._resolve_task_locked(node_id, task_id)
            task.status = "failed"
            task.error = error.strip()
            task.completed_at = self._clock()
            result = task.snapshot()
            self.running_tasks[task.node_id] = {
                "task_id": task.task_id,
                "status": task.status,
                "error": task.error,
                "params": deepcopy(task.params),
            }

        self._bus.publish("HPO_TASK_FAILED", deepcopy(result), sender="HPOCoordinator")
        self._publish_completion_if_ready()
        return result

    def expire_timed_out_tasks(self) -> list[str]:
        now = self._clock()
        expired: list[dict[str, Any]] = []
        with self._lock:
            for task_id in self._current_task_ids:
                task = self.tasks.get(task_id)
                if task is None:
                    continue
                if (
                    task.status == "assigned"
                    and now - task.assigned_at >= self._settings.task_timeout_seconds
                ):
                    task.status = "timed_out"
                    task.error = "task timeout"
                    task.completed_at = now
                    expired.append(task.snapshot())
        for task in expired:
            self._bus.publish("HPO_TASK_TIMEOUT", task, sender="HPOCoordinator")
        self._publish_completion_if_ready()
        return [task["task_id"] for task in expired]

    def _completion_payload_locked(self) -> dict[str, Any] | None:
        current_tasks = [
            self.tasks[task_id]
            for task_id in self._current_task_ids
            if task_id in self.tasks
        ]
        if not self.is_searching or any(task.status == "assigned" for task in current_tasks):
            return None
        self.is_searching = False
        completed = [task for task in current_tasks if task.status == "completed"]
        best = max(completed, key=lambda task: float(task.score)) if completed else None
        return {
            "action": "search_completed",
            "task_count": len(current_tasks),
            "completed_count": len(completed),
            "failed_count": sum(task.status == "failed" for task in current_tasks),
            "timed_out_count": sum(task.status == "timed_out" for task in current_tasks),
            "cancelled_count": sum(task.status == "cancelled" for task in current_tasks),
            "best_result": best.snapshot() if best is not None else None,
        }

    def _trim_history_locked(self) -> None:
        overflow = len(self.tasks) - self._settings.max_result_history
        if overflow <= 0:
            return
        terminal_ids = [task_id for task_id, task in self.tasks.items() if task.status != "assigned"]
        for task_id in terminal_ids[:overflow]:
            del self.tasks[task_id]

    def _publish_completion_if_ready(self) -> None:
        with self._lock:
            payload = self._completion_payload_locked()
            if payload is None or self._completion_published:
                return
            self._completion_published = True
            self._trim_history_locked()
        self._bus.publish("HPO_STATUS", payload, sender="HPOCoordinator")

    def stop_search(self) -> list[str]:
        cancelled: list[str] = []
        now = self._clock()
        with self._lock:
            for task_id in self._current_task_ids:
                task = self.tasks.get(task_id)
                if task is None:
                    continue
                if task.status == "assigned":
                    task.status = "cancelled"
                    task.completed_at = now
                    cancelled.append(task.task_id)
            self.is_searching = False
            self._completion_published = True
            self._trim_history_locked()
        self._bus.publish(
            "HPO_STATUS",
            {"action": "search_stopped", "cancelled_task_ids": list(cancelled)},
            sender="HPOCoordinator",
        )
        return cancelled

    def get_status(self) -> dict[str, Any]:
        self.expire_timed_out_tasks()
        with self._lock:
            tasks = [task.snapshot() for task in self.tasks.values()]
            completed = [task for task in tasks if task["status"] == "completed"]
            best = max(completed, key=lambda task: float(task["score"])) if completed else None
            return {
                "is_searching": self.is_searching,
                "tasks": deepcopy(tasks),
                "best_result": deepcopy(best),
            }


hpo_coordinator = HPOCoordinator()


__all__ = ["HPOCoordinator", "TaskDispatcher", "hpo_coordinator"]
