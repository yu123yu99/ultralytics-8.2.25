from yolov8.core.inference.backend_metrics import build_backend_metrics_summary


def test_backend_metrics_summary_aggregates_engine_snapshots() -> None:
    statuses = [
        {
            "degraded": True,
            "recovery": {"attempt_count": 3, "consecutive_failures": 2},
            "observability": {
                "incident_id": "incident-1",
                "degraded_duration_sec": 125.5,
                "degradation_count_total": 1,
                "recovery_success_count_total": 0,
                "alert_emitted_count_total": 1,
                "alert_suppressed_count_total": 2,
                "notification_submitted_count_total": 1,
                "notification_failed_count_total": 0,
            },
        },
        {
            "degraded": False,
            "recovery": {"attempt_count": 1, "consecutive_failures": 0},
            "observability": {
                "incident_id": "",
                "degraded_duration_sec": 0.0,
                "degradation_count_total": 1,
                "recovery_success_count_total": 1,
                "alert_emitted_count_total": 0,
                "alert_suppressed_count_total": 1,
                "notification_submitted_count_total": 1,
                "notification_failed_count_total": 0,
            },
        },
    ]

    summary = build_backend_metrics_summary(statuses)

    assert summary == {
        "engine_count": 2,
        "degraded_engine_count": 1,
        "active_incident_count": 1,
        "recovery_attempt_count": 4,
        "recovery_consecutive_failure_count": 2,
        "degraded_duration_sec_max": 125.5,
        "degradation_count_total": 2,
        "recovery_success_count_total": 1,
        "alert_emitted_count_total": 1,
        "alert_suppressed_count_total": 3,
        "notification_submitted_count_total": 2,
        "notification_failed_count_total": 0,
        "inference_degraded": True,
    }


def test_backend_metrics_summary_handles_empty_cache() -> None:
    summary = build_backend_metrics_summary([])

    assert summary["engine_count"] == 0
    assert summary["inference_degraded"] is False
