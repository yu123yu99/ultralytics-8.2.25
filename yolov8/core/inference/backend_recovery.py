"""Background recovery orchestration for degraded inference backends."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Any


_CONFIG_PREFIX = "inference.backend_policy.recovery"


def _config_get(config: Any, key: str, default: Any) -> Any:
    if isinstance(config, Mapping):
        value: Any = config
        for part in key.split("."):
            if not isinstance(value, Mapping) or part not in value:
                return default
            value = value[part]
        return value
    if config is None or not hasattr(config, "get"):
        return default
    sentinel = object()
    try:
        value = config.get(key, sentinel)
    except TypeError:
        value = config.get(key, default=sentinel)
    return default if value is sentinel else value


def _configured_bool(config: Any, key: str, default: bool) -> bool:
    value = _config_get(config, key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _configured_float(
    config: Any,
    key: str,
    default: float,
    *,
    allow_zero: bool,
) -> float:
    value = _config_get(config, key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a number")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a number") from exc
    minimum_valid = parsed >= 0.0 if allow_zero else parsed > 0.0
    if not minimum_valid or parsed == float("inf") or parsed != parsed:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{key} must be a finite {qualifier} number")
    return parsed


@dataclass(frozen=True, slots=True)
class BackendRecoverySettings:
    """Configuration for production-backend recovery attempts."""

    enabled: bool
    initial_delay_sec: float
    retry_interval_sec: float
    max_retry_interval_sec: float
    backoff_multiplier: float

    @classmethod
    def from_config(cls, config: Any) -> "BackendRecoverySettings":
        settings = cls(
            enabled=_configured_bool(
                config,
                f"{_CONFIG_PREFIX}.enabled",
                False,
            ),
            initial_delay_sec=_configured_float(
                config,
                f"{_CONFIG_PREFIX}.initial_delay_sec",
                30.0,
                allow_zero=True,
            ),
            retry_interval_sec=_configured_float(
                config,
                f"{_CONFIG_PREFIX}.retry_interval_sec",
                60.0,
                allow_zero=False,
            ),
            max_retry_interval_sec=_configured_float(
                config,
                f"{_CONFIG_PREFIX}.max_retry_interval_sec",
                300.0,
                allow_zero=False,
            ),
            backoff_multiplier=_configured_float(
                config,
                f"{_CONFIG_PREFIX}.backoff_multiplier",
                2.0,
                allow_zero=False,
            ),
        )
        if settings.max_retry_interval_sec < settings.retry_interval_sec:
            raise ValueError(
                f"{_CONFIG_PREFIX}.max_retry_interval_sec must be greater than "
                "or equal to retry_interval_sec"
            )
        if settings.backoff_multiplier < 1.0:
            raise ValueError(
                f"{_CONFIG_PREFIX}.backoff_multiplier must be greater than "
                "or equal to 1"
            )
        return settings


@dataclass(frozen=True, slots=True)
class BackendRecoveryAttemptResult:
    """Result returned by one non-disruptive recovery attempt."""

    recovered: bool
    detail: str = ""


@dataclass(frozen=True, slots=True)
class BackendRecoverySnapshot:
    """JSON-safe view of the current recovery state."""

    enabled: bool
    state: str
    attempt_count: int
    consecutive_failures: int
    last_attempt_at: str
    next_attempt_at: str
    last_error: str
    recovered_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


RecoveryAttempt = Callable[[], BackendRecoveryAttemptResult]
RecoveryEligibility = Callable[[], bool]
RecoveryStateChange = Callable[[BackendRecoverySnapshot], None]


class BackendRecoveryController:
    """Run one serialized recovery loop without blocking active inference."""

    def __init__(
        self,
        settings: BackendRecoverySettings,
        *,
        attempt: RecoveryAttempt,
        eligible: RecoveryEligibility,
        logger: logging.Logger,
        on_change: RecoveryStateChange | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.settings = settings
        self._attempt = attempt
        self._eligible = eligible
        self._logger = logger
        self._on_change = on_change
        self._clock = clock
        self._lock = threading.Lock()
        self._generation = 0
        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._state = "inactive" if settings.enabled else "disabled"
        self._attempt_count = 0
        self._consecutive_failures = 0
        self._last_attempt_at = ""
        self._next_attempt_at = ""
        self._last_error = ""
        self._recovered_at = ""

    def activate(self) -> None:
        """Schedule recovery if it is enabled and no loop is already active."""

        if not self.settings.enabled:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._generation += 1
            generation = self._generation
            stop_event = threading.Event()
            self._stop_event = stop_event
            self._state = "scheduled"
            self._next_attempt_at = self._timestamp_after(
                self.settings.initial_delay_sec
            )
            thread = threading.Thread(
                target=self._run,
                args=(generation, stop_event),
                name=f"backend-recovery-{id(self):x}",
                daemon=True,
            )
            self._thread = thread
        thread.start()
        self._notify_change()

    def close(self) -> None:
        """Cancel future attempts without waiting for an in-flight model load."""

        with self._lock:
            self._generation += 1
            stop_event = self._stop_event
            self._stop_event = None
            self._thread = None
            self._state = "stopped"
            self._next_attempt_at = ""
        if stop_event is not None:
            stop_event.set()
        self._notify_change()

    def snapshot(self) -> BackendRecoverySnapshot:
        with self._lock:
            return BackendRecoverySnapshot(
                enabled=self.settings.enabled,
                state=self._state,
                attempt_count=self._attempt_count,
                consecutive_failures=self._consecutive_failures,
                last_attempt_at=self._last_attempt_at,
                next_attempt_at=self._next_attempt_at,
                last_error=self._last_error,
                recovered_at=self._recovered_at,
            )

    def _run(
        self,
        generation: int,
        stop_event: threading.Event,
    ) -> None:
        if stop_event.wait(self.settings.initial_delay_sec):
            return
        retry_delay = self.settings.retry_interval_sec
        while not stop_event.is_set():
            if not self._eligible():
                self._finish_if_current(generation, state="inactive")
                return
            if not self._begin_attempt(generation):
                return
            try:
                result = self._attempt()
            except Exception as exc:
                result = BackendRecoveryAttemptResult(False, str(exc))

            if stop_event.is_set() or not self._is_current(generation):
                return
            if result.recovered:
                recovered_at = self._timestamp()
                with self._lock:
                    if generation != self._generation:
                        return
                    self._state = "recovered"
                    self._consecutive_failures = 0
                    self._last_error = ""
                    self._next_attempt_at = ""
                    self._recovered_at = recovered_at
                    self._thread = None
                self._logger.info(
                    "Inference backend recovered to an accepted production candidate"
                )
                self._notify_change()
                return

            detail = str(result.detail or "production backend recovery failed")
            with self._lock:
                if generation != self._generation:
                    return
                self._state = "retry_scheduled"
                self._consecutive_failures += 1
                self._last_error = detail
                self._next_attempt_at = self._timestamp_after(retry_delay)
            self._logger.warning(
                "Inference backend recovery attempt failed: %s",
                detail,
            )
            self._notify_change()
            if stop_event.wait(retry_delay):
                return
            retry_delay = min(
                self.settings.max_retry_interval_sec,
                retry_delay * self.settings.backoff_multiplier,
            )

    def _begin_attempt(self, generation: int) -> bool:
        with self._lock:
            if generation != self._generation:
                return False
            self._state = "checking"
            self._attempt_count += 1
            self._last_attempt_at = self._timestamp()
            self._next_attempt_at = ""
        self._notify_change()
        return True

    def _finish_if_current(self, generation: int, *, state: str) -> None:
        with self._lock:
            if generation != self._generation:
                return
            self._state = state
            self._next_attempt_at = ""
            self._thread = None
        self._notify_change()

    def _is_current(self, generation: int) -> bool:
        with self._lock:
            return generation == self._generation

    def _timestamp(self) -> str:
        return datetime.fromtimestamp(
            self._clock(),
            tz=timezone.utc,
        ).isoformat()

    def _timestamp_after(self, seconds: float) -> str:
        return datetime.fromtimestamp(
            self._clock() + seconds,
            tz=timezone.utc,
        ).isoformat()

    def _notify_change(self) -> None:
        callback = self._on_change
        if callback is None:
            return
        try:
            callback(self.snapshot())
        except Exception as exc:
            self._logger.error(
                "Inference backend recovery state callback failed: %s",
                exc,
                exc_info=True,
            )


def inactive_recovery_snapshot(
    *,
    enabled: bool,
    state: str,
) -> dict[str, Any]:
    """Return a stable empty snapshot for runtimes without an active loop."""

    return BackendRecoverySnapshot(
        enabled=enabled,
        state=state,
        attempt_count=0,
        consecutive_failures=0,
        last_attempt_at="",
        next_attempt_at="",
        last_error="",
        recovered_at="",
    ).to_dict()


__all__ = [
    "BackendRecoveryAttemptResult",
    "BackendRecoveryController",
    "BackendRecoverySettings",
    "BackendRecoverySnapshot",
    "inactive_recovery_snapshot",
]
