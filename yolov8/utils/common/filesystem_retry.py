"""Small retry policy for transient filesystem permission failures."""

from __future__ import annotations

import errno
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar


_T = TypeVar("_T")
_RETRYABLE_WINERRORS = frozenset({5, 32, 33})
_RETRYABLE_ERRNOS = frozenset({errno.EACCES, errno.EBUSY, errno.EPERM})
_MISSING = object()
_DEFAULT_CONFIG_PREFIX = "filesystem_persistence"


@dataclass(frozen=True, slots=True)
class FilesystemRetrySettings:
    """Configuration for retrying filesystem operations blocked temporarily."""

    attempts: int
    delay_seconds: float

    def __post_init__(self) -> None:
        if isinstance(self.attempts, bool) or not isinstance(self.attempts, int):
            raise ValueError("filesystem retry attempts must be an integer")
        if self.attempts < 1:
            raise ValueError("filesystem retry attempts must be positive")
        if isinstance(self.delay_seconds, bool):
            raise ValueError("filesystem retry delay must be a finite number")
        try:
            delay_seconds = float(self.delay_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "filesystem retry delay must be a finite number"
            ) from exc
        if not math.isfinite(delay_seconds):
            raise ValueError("filesystem retry delay must be a finite number")
        if delay_seconds < 0:
            raise ValueError("filesystem retry delay must not be negative")
        object.__setattr__(self, "delay_seconds", delay_seconds)


def _config_value(config: Any, key: str) -> Any:
    getter = getattr(config, "get", None)
    if callable(getter):
        try:
            value = getter(key, default=_MISSING)
        except TypeError:
            value = getter(key, _MISSING)
        if value is not _MISSING:
            return value

    current = config
    for part in key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def load_filesystem_retry_settings(
    config: Any = None,
    *,
    prefix: str = _DEFAULT_CONFIG_PREFIX,
) -> FilesystemRetrySettings:
    """Load the shared filesystem persistence retry policy from configuration."""

    attempts_key = f"{prefix}.retry_attempts"
    delay_key = f"{prefix}.retry_delay_seconds"
    attempts = _config_value(config, attempts_key) if config is not None else _MISSING
    delay_seconds = _config_value(config, delay_key) if config is not None else _MISSING
    if (attempts is _MISSING) != (delay_seconds is _MISSING):
        missing_key = delay_key if delay_seconds is _MISSING else attempts_key
        raise KeyError(f"missing required config: {missing_key}")
    if attempts is _MISSING:
        from yolov8.utils.common.env_config import get_config_manager

        global_config = get_config_manager()
        attempts = _config_value(global_config, attempts_key)
        delay_seconds = _config_value(global_config, delay_key)
    if attempts is _MISSING:
        raise KeyError(f"missing required config: {attempts_key}")
    if delay_seconds is _MISSING:
        raise KeyError(f"missing required config: {delay_key}")
    return FilesystemRetrySettings(
        attempts=attempts,
        delay_seconds=delay_seconds,
    )


def is_retryable_filesystem_access_error(error: OSError) -> bool:
    """Return whether an OS error represents a transient access conflict."""

    return (
        isinstance(error, PermissionError)
        or getattr(error, "winerror", None) in _RETRYABLE_WINERRORS
        or error.errno in _RETRYABLE_ERRNOS
    )


def retry_filesystem_access_error(
    operation: Callable[[], _T],
    settings: FilesystemRetrySettings,
) -> _T:
    """Retry an operation only for transient permission or sharing conflicts."""

    for attempt in range(settings.attempts):
        try:
            return operation()
        except OSError as error:
            if (
                not is_retryable_filesystem_access_error(error)
                or attempt + 1 >= settings.attempts
            ):
                raise
            time.sleep(settings.delay_seconds)
    raise AssertionError("unreachable filesystem retry state")


def retry_permission_error(
    operation: Callable[[], _T],
    settings: FilesystemRetrySettings,
) -> _T:
    """Compatibility alias for retrying transient filesystem access errors."""

    return retry_filesystem_access_error(operation, settings)


__all__ = [
    "FilesystemRetrySettings",
    "is_retryable_filesystem_access_error",
    "load_filesystem_retry_settings",
    "retry_filesystem_access_error",
    "retry_permission_error",
]
