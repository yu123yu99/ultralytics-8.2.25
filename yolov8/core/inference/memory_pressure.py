"""Stateful memory-pressure policy with cooldown and hysteresis."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Any


@dataclass(frozen=True)
class MemoryPressurePolicy:
    sys_yellow_pct: float
    sys_orange_pct: float
    gpu_yellow_pct: float
    gpu_orange_pct: float
    hysteresis_pct: float
    alert_log_cooldown_sec: float
    cleanup_cooldown_sec: float
    alert_recovery_cooldown_sec: float
    degradation_cooldown_sec: float


@dataclass(frozen=True)
class MemoryPressureDecision:
    episode_id: str
    alert_active: bool
    alert_started: bool
    alert_recovered: bool
    should_log_alert: bool
    should_cleanup_gpu: bool
    degraded: bool
    degradation_started: bool
    degradation_recovered: bool
    sys_pressure: bool
    gpu_pressure: bool


class MemoryPressureController:
    """Evaluate pressure samples while suppressing repeated actions and logs."""

    def __init__(self, policy: MemoryPressurePolicy) -> None:
        self._policy = policy
        self._lock = Lock()
        self._alert_active = False
        self._degraded = False
        self._episode_number = 0
        self._episode_id = ""
        self._episode_count = 0
        self._cleanup_count = 0
        self._cleanup_attempt_count = 0
        self._last_alert_log_at: float | None = None
        self._last_cleanup_at: float | None = None
        self._alert_recovery_since: float | None = None
        self._degradation_recovery_since: float | None = None

    def update_policy(self, policy: MemoryPressurePolicy) -> None:
        with self._lock:
            self._policy = policy

    def evaluate(
        self,
        *,
        sys_memory_pct: float,
        gpu_memory_pct: float | None,
        now: float,
    ) -> MemoryPressureDecision:
        with self._lock:
            policy = self._policy
            sys_pressure = sys_memory_pct >= policy.sys_yellow_pct
            gpu_pressure = (
                gpu_memory_pct is not None and gpu_memory_pct >= policy.gpu_yellow_pct
            )
            pressure_now = sys_pressure or gpu_pressure
            alert_started = False
            alert_recovered = False
            should_log_alert = False

            if pressure_now:
                self._alert_recovery_since = None
                if not self._alert_active:
                    self._alert_active = True
                    self._episode_number += 1
                    self._episode_id = f"memory-pressure-{self._episode_number}"
                    self._episode_count += 1
                    alert_started = True
                    should_log_alert = True
                    self._last_alert_log_at = now
                elif self._cooldown_elapsed(
                    now, self._last_alert_log_at, policy.alert_log_cooldown_sec
                ):
                    should_log_alert = True
                    self._last_alert_log_at = now
            elif self._alert_active:
                below_recovery = self._below_recovery_thresholds(
                    sys_memory_pct, gpu_memory_pct, yellow=True
                )
                if below_recovery:
                    if self._alert_recovery_since is None:
                        self._alert_recovery_since = now
                    elif now - self._alert_recovery_since >= policy.alert_recovery_cooldown_sec:
                        self._alert_active = False
                        self._alert_recovery_since = None
                        alert_recovered = True
                else:
                    self._alert_recovery_since = None

            should_cleanup_gpu = gpu_pressure and self._cooldown_elapsed(
                now, self._last_cleanup_at, policy.cleanup_cooldown_sec
            )

            degradation_started = False
            degradation_recovered = False
            degradation_now = (
                sys_memory_pct >= policy.sys_orange_pct
                or (
                    gpu_memory_pct is not None
                    and gpu_memory_pct >= policy.gpu_orange_pct
                )
            )
            if degradation_now:
                self._degradation_recovery_since = None
                if not self._degraded:
                    self._degraded = True
                    degradation_started = True
            elif self._degraded:
                below_recovery = self._below_recovery_thresholds(
                    sys_memory_pct, gpu_memory_pct, yellow=False
                )
                if below_recovery:
                    if self._degradation_recovery_since is None:
                        self._degradation_recovery_since = now
                    elif (
                        now - self._degradation_recovery_since
                        >= policy.degradation_cooldown_sec
                    ):
                        self._degraded = False
                        self._degradation_recovery_since = None
                        degradation_recovered = True
                else:
                    self._degradation_recovery_since = None

            return MemoryPressureDecision(
                episode_id=self._episode_id,
                alert_active=self._alert_active,
                alert_started=alert_started,
                alert_recovered=alert_recovered,
                should_log_alert=should_log_alert,
                should_cleanup_gpu=should_cleanup_gpu,
                degraded=self._degraded,
                degradation_started=degradation_started,
                degradation_recovered=degradation_recovered,
                sys_pressure=sys_pressure,
                gpu_pressure=gpu_pressure,
            )

    def claim_cleanup(self, now: float) -> bool:
        with self._lock:
            if not self._cooldown_elapsed(
                now, self._last_cleanup_at, self._policy.cleanup_cooldown_sec
            ):
                return False
            self._last_cleanup_at = now
            self._cleanup_attempt_count += 1
            return True

    def record_cleanup_result(self, *, succeeded: bool) -> None:
        with self._lock:
            if succeeded:
                self._cleanup_count += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "alert_active": self._alert_active,
                "degraded": self._degraded,
                "episode_id": self._episode_id,
                "episode_count": self._episode_count,
                "cleanup_count": self._cleanup_count,
                "cleanup_attempt_count": self._cleanup_attempt_count,
                "last_cleanup_at": self._last_cleanup_at,
            }

    def _below_recovery_thresholds(
        self,
        sys_memory_pct: float,
        gpu_memory_pct: float | None,
        *,
        yellow: bool,
    ) -> bool:
        policy = self._policy
        sys_threshold = policy.sys_yellow_pct if yellow else policy.sys_orange_pct
        gpu_threshold = policy.gpu_yellow_pct if yellow else policy.gpu_orange_pct
        sys_recovered = sys_memory_pct < max(sys_threshold - policy.hysteresis_pct, 0.0)
        gpu_recovered = (
            gpu_memory_pct is None
            or gpu_memory_pct < max(gpu_threshold - policy.hysteresis_pct, 0.0)
        )
        return sys_recovered and gpu_recovered

    @staticmethod
    def _cooldown_elapsed(now: float, previous: float | None, cooldown: float) -> bool:
        return previous is None or now - previous >= max(cooldown, 0.0)


__all__ = [
    "MemoryPressureController",
    "MemoryPressureDecision",
    "MemoryPressurePolicy",
]
