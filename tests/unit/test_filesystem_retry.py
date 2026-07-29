from __future__ import annotations

import errno

import pytest

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)


def test_filesystem_retry_recovers_from_busy_error() -> None:
    attempts = 0

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError(errno.EBUSY, "simulated sharing conflict")
        return "committed"

    result = retry_filesystem_access_error(
        operation,
        FilesystemRetrySettings(attempts=2, delay_seconds=0),
    )

    assert result == "committed"
    assert attempts == 2


def test_filesystem_retry_does_not_repeat_non_access_error() -> None:
    attempts = 0

    def operation() -> None:
        nonlocal attempts
        attempts += 1
        raise OSError(errno.ENOENT, "simulated missing source")

    with pytest.raises(OSError) as raised:
        retry_filesystem_access_error(
            operation,
            FilesystemRetrySettings(attempts=3, delay_seconds=0),
        )

    assert raised.value.errno == errno.ENOENT
    assert attempts == 1


def test_filesystem_retry_raises_after_access_error_budget_is_exhausted() -> None:
    attempts = 0

    def operation() -> None:
        nonlocal attempts
        attempts += 1
        raise PermissionError("simulated persistent access conflict")

    with pytest.raises(PermissionError):
        retry_filesystem_access_error(
            operation,
            FilesystemRetrySettings(attempts=3, delay_seconds=0),
        )

    assert attempts == 3


def test_filesystem_retry_settings_load_nested_config_strictly() -> None:
    settings = load_filesystem_retry_settings(
        {
            "filesystem_persistence": {
                "retry_attempts": 4,
                "retry_delay_seconds": 0.25,
            }
        }
    )

    assert settings == FilesystemRetrySettings(4, 0.25)


@pytest.mark.parametrize(
    ("attempts", "delay"),
    [
        (1.5, 0),
        (True, 0),
        (1, float("inf")),
        (1, -0.1),
    ],
)
def test_filesystem_retry_settings_reject_invalid_values(attempts, delay) -> None:
    with pytest.raises(ValueError):
        FilesystemRetrySettings(attempts, delay)
