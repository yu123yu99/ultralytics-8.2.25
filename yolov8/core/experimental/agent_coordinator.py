"""Thread-safe coordination and duplicate-target arbitration for detector agents."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any

from yolov8.core.experimental.coordination_config import load_coordination_settings
from yolov8.utils.common.event_bus import event_bus


class AgentCoordinator:
    """Coordinate agent state and assign one owner per duplicated target."""

    def __init__(
        self,
        cluster_id: str | None = None,
        *,
        cfg: Any = None,
        bus: Any = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        settings = load_coordination_settings(cfg).agent
        resolved_cluster_id = cluster_id if cluster_id is not None else settings.cluster_id
        if not isinstance(resolved_cluster_id, str) or not resolved_cluster_id.strip():
            raise ValueError("cluster_id must be a non-empty string")

        self.cluster_id = resolved_cluster_id.strip()
        self.agent_states: dict[str, dict[str, Any]] = {}
        self.action_history: list[dict[str, Any]] = []
        self._settings = settings
        self._bus = bus if bus is not None else event_bus
        self._clock = clock if clock is not None else time.monotonic
        self._lock = threading.RLock()
        self._active_arbitrations: dict[str, tuple[str, tuple[str, ...]]] = {}

    @staticmethod
    def _normalize_confidence(state: Mapping[str, Any]) -> float:
        value = state.get("confidence", 0.0)
        if isinstance(value, bool):
            raise ValueError("state confidence must be a finite number in [0, 1]")
        try:
            confidence = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("state confidence must be a finite number in [0, 1]") from exc
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("state confidence must be a finite number in [0, 1]")
        return confidence

    @staticmethod
    def _target_id(state: Mapping[str, Any]) -> str | None:
        value = state.get("target_id", state.get("target"))
        if value is None:
            return None
        target_id = str(value).strip()
        return target_id or None

    def broadcast_state(self, agent_id: str, state: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Store an isolated state snapshot and return newly issued actions."""
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")

        normalized_agent_id = agent_id.strip()
        snapshot = deepcopy(dict(state))
        snapshot["confidence"] = self._normalize_confidence(snapshot)
        snapshot["timestamp"] = self._clock()
        with self._lock:
            self.agent_states[normalized_agent_id] = snapshot

        self._bus.publish(
            "AGENT_STATE_SYNC",
            {
                "cluster_id": self.cluster_id,
                "agent_id": normalized_agent_id,
                "state": deepcopy(snapshot),
            },
            sender="AgentCoordinator",
        )
        return self._arbitrate_actions()

    def _prune_stale_states_locked(self, now: float) -> None:
        cutoff = now - self._settings.state_ttl_seconds
        stale_agents = [
            agent_id
            for agent_id, state in self.agent_states.items()
            if float(state["timestamp"]) < cutoff
        ]
        for agent_id in stale_agents:
            del self.agent_states[agent_id]

    def _arbitrate_actions(self) -> list[dict[str, Any]]:
        """Issue actions only when the duplicate-target ownership changes."""
        now = self._clock()
        actions: list[dict[str, Any]] = []
        with self._lock:
            self._prune_stale_states_locked(now)
            grouped: dict[str, list[tuple[str, dict[str, Any]]]] = {}
            for agent_id, state in self.agent_states.items():
                target_id = self._target_id(state)
                if target_id is not None:
                    grouped.setdefault(target_id, []).append((agent_id, state))

            active: dict[str, tuple[str, tuple[str, ...]]] = {}
            for target_id, candidates in grouped.items():
                if len(candidates) < 2:
                    continue
                owner_id, owner_state = max(
                    candidates,
                    key=lambda item: (
                        float(item[1]["confidence"]),
                        float(item[1]["timestamp"]),
                        item[0],
                    ),
                )
                losers = tuple(sorted(agent_id for agent_id, _ in candidates if agent_id != owner_id))
                fingerprint = (owner_id, losers)
                active[target_id] = fingerprint
                if self._active_arbitrations.get(target_id) == fingerprint:
                    continue

                owner_confidence = float(owner_state["confidence"])
                action_name = (
                    "reduce_sampling"
                    if owner_confidence >= self._settings.owner_confidence_threshold
                    else "switch_view"
                )
                for agent_id in losers:
                    action = {
                        "cluster_id": self.cluster_id,
                        "agent_id": agent_id,
                        "owner_agent_id": owner_id,
                        "target_id": target_id,
                        "action": action_name,
                        "fps_limit": self._settings.conflict_fps_limit,
                        "precision": self._settings.conflict_precision,
                        "timestamp": now,
                    }
                    actions.append(action)
                    self.action_history.append(deepcopy(action))

            self._active_arbitrations = active
            overflow = len(self.action_history) - self._settings.max_action_history
            if overflow > 0:
                del self.action_history[:overflow]

        for action in actions:
            self._bus.publish("AGENT_ACTION_ASSIGN", deepcopy(action), sender="AgentCoordinator")
        return actions

    def get_optimal_config(self, agent_id: str) -> dict[str, Any]:
        """Return the current resource profile for an agent."""
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        self._arbitrate_actions()
        normalized_agent_id = agent_id.strip()
        with self._lock:
            constrained = any(
                normalized_agent_id in losers
                for _, losers in self._active_arbitrations.values()
            )
        if constrained:
            return {
                "fps_limit": self._settings.conflict_fps_limit,
                "precision": self._settings.conflict_precision,
            }
        return {
            "fps_limit": self._settings.default_fps_limit,
            "precision": self._settings.default_precision,
        }

    def get_state_snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            self._prune_stale_states_locked(self._clock())
            return deepcopy(self.agent_states)


agent_coordinator = AgentCoordinator()


__all__ = ["AgentCoordinator", "agent_coordinator"]
