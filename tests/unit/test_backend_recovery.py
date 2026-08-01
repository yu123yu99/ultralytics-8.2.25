from __future__ import annotations

import logging
import threading
import time

import pytest

from yolov8.core.inference.backend_recovery import (
    BackendRecoveryAttemptResult,
    BackendRecoveryController,
    BackendRecoverySettings,
)


def _settings(**overrides) -> BackendRecoverySettings:
    values = {
        "enabled": True,
        "initial_delay_sec": 0.0,
        "retry_interval_sec": 0.01,
        "max_retry_interval_sec": 0.02,
        "backoff_multiplier": 2.0,
    }
    values.update(overrides)
    return BackendRecoverySettings(**values)


def test_recovery_settings_are_read_from_unified_config() -> None:
    settings = BackendRecoverySettings.from_config(
        {
            "inference": {
                "backend_policy": {
                    "recovery": {
                        "enabled": True,
                        "initial_delay_sec": 5.0,
                        "retry_interval_sec": 10.0,
                        "max_retry_interval_sec": 40.0,
                        "backoff_multiplier": 1.5,
                    }
                }
            }
        }
    )

    assert settings == BackendRecoverySettings(
        enabled=True,
        initial_delay_sec=5.0,
        retry_interval_sec=10.0,
        max_retry_interval_sec=40.0,
        backoff_multiplier=1.5,
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("enabled", "yes"),
        ("initial_delay_sec", -1),
        ("retry_interval_sec", 0),
        ("max_retry_interval_sec", float("nan")),
        ("backoff_multiplier", 0.5),
    ],
)
def test_recovery_settings_reject_invalid_values(key, value) -> None:
    recovery = {
        "enabled": True,
        "initial_delay_sec": 0.0,
        "retry_interval_sec": 1.0,
        "max_retry_interval_sec": 2.0,
        "backoff_multiplier": 2.0,
    }
    recovery[key] = value

    with pytest.raises(ValueError):
        BackendRecoverySettings.from_config(
            {"inference": {"backend_policy": {"recovery": recovery}}}
        )


def test_recovery_controller_retries_then_records_recovery() -> None:
    recovered = threading.Event()
    attempts = []
    state_changes = []

    def attempt() -> BackendRecoveryAttemptResult:
        attempts.append(len(attempts) + 1)
        if len(attempts) == 1:
            return BackendRecoveryAttemptResult(False, "primary unavailable")
        recovered.set()
        return BackendRecoveryAttemptResult(True, "primary restored")

    controller = BackendRecoveryController(
        _settings(),
        attempt=attempt,
        eligible=lambda: True,
        logger=logging.getLogger("test-backend-recovery"),
        on_change=lambda snapshot: state_changes.append(snapshot.state),
    )
    controller.activate()

    assert recovered.wait(1.0)
    deadline = time.monotonic() + 1.0
    while controller.snapshot().state != "recovered":
        assert time.monotonic() < deadline
        time.sleep(0.001)

    snapshot = controller.snapshot()
    assert attempts == [1, 2]
    assert snapshot.attempt_count == 2
    assert snapshot.consecutive_failures == 0
    assert snapshot.last_error == ""
    assert snapshot.last_attempt_at
    assert snapshot.recovered_at
    assert snapshot.next_attempt_at == ""
    assert "checking" in state_changes
    assert "retry_scheduled" in state_changes
    while "recovered" not in state_changes:
        assert time.monotonic() < deadline
        time.sleep(0.001)
    assert "recovered" in state_changes


def test_disabled_recovery_controller_never_starts() -> None:
    attempted = threading.Event()
    controller = BackendRecoveryController(
        _settings(enabled=False),
        attempt=lambda: (
            attempted.set()
            or BackendRecoveryAttemptResult(True)
        ),
        eligible=lambda: True,
        logger=logging.getLogger("test-backend-recovery-disabled"),
    )

    controller.activate()

    assert attempted.wait(0.02) is False
    assert controller.snapshot().state == "disabled"
