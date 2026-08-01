from __future__ import annotations

import json

import pytest

from yolov8.simulation.backend_degradation_drill import (
    BackendDegradationDrillError,
    BackendDegradationDrillRunner,
)


def _config() -> dict:
    return {
        "prediction": {"imgsz": 640},
        "inference": {
            "backend_policy": {
                "enabled": True,
                "health_check_on_startup": True,
                "enable_emergency_fallback": True,
                "allow_experimental_automatic": False,
                "recovery": {
                    "enabled": True,
                    "initial_delay_sec": 30.0,
                    "retry_interval_sec": 60.0,
                    "max_retry_interval_sec": 300.0,
                    "backoff_multiplier": 2.0,
                },
                "observability": {
                    "enabled": True,
                    "notifications_enabled": True,
                    "degraded_alert_after_sec": 10.0,
                    "alert_cooldown_sec": 30.0,
                    "recovery_failure_threshold": 3,
                    "emit_recovery_notification": True,
                    "shutdown_timeout_sec": 1.0,
                },
                "candidates": [
                    {
                        "backend": "pytorch",
                        "artifact": "missing-production-model.pt",
                        "device": "cuda:0",
                        "admission": "production",
                        "acceptance": "passed",
                        "enabled": True,
                    },
                    {
                        "backend": "openvino",
                        "artifact": "missing-emergency-openvino-model",
                        "device": "cpu",
                        "admission": "emergency",
                        "acceptance": "failed",
                        "enabled": True,
                    },
                ],
            }
        },
    }


def test_drill_exercises_degradation_cooldown_and_recovery_without_models() -> None:
    report = BackendDegradationDrillRunner(
        _config(),
        wall_clock=lambda: 1_800_000_000.0,
    ).run()

    assert report.passed is True
    assert report.emergency_candidate["backend"] == "openvino"
    assert report.emergency_candidate["acceptance"] == "failed"
    assert report.degraded_status["degraded"] is True
    assert report.recovered_status["backend"] == "pytorch"
    assert report.recovered_status["degraded"] is False
    assert [event["payload"]["event_type"] for event in report.events] == [
        "degraded",
        "degraded",
        "recovered",
    ]
    incident_ids = {event["payload"]["incident_id"] for event in report.events}
    assert len(incident_ids) == 1
    assert len(report.notifications) == 3
    assert report.degraded_metrics["degraded_engine_count"] == 1
    assert report.recovered_metrics["degraded_engine_count"] == 0
    assert report.recovered_metrics["notification_submitted_count_total"] == 3
    assert report.safety == {
        "model_loaded": False,
        "model_artifact_loaded": False,
        "network_accessed": False,
        "external_notification_sent": False,
        "virtual_clock_used": True,
    }
    json.dumps(report.as_dict())


def test_drill_rejects_configuration_without_emergency_candidate() -> None:
    config = _config()
    config["inference"]["backend_policy"]["candidates"] = config["inference"]["backend_policy"]["candidates"][:1]

    with pytest.raises(BackendDegradationDrillError, match="emergency"):
        BackendDegradationDrillRunner(config).run()


@pytest.mark.parametrize(
    "key",
    [
        "notifications_enabled",
        "emit_recovery_notification",
    ],
)
def test_drill_rejects_disabled_notification_contract(key: str) -> None:
    config = _config()
    config["inference"]["backend_policy"]["observability"][key] = False

    with pytest.raises(BackendDegradationDrillError, match=key):
        BackendDegradationDrillRunner(config).run()
