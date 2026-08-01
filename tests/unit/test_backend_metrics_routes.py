from __future__ import annotations

import asyncio
from types import SimpleNamespace

from yolov8.api.backend_metrics_routes import register_backend_metrics_routes


class FakeApp:
    def __init__(self) -> None:
        self.handlers = {}

    def get(self, path, **_kwargs):
        def decorator(callback):
            self.handlers[path] = callback
            return callback

        return decorator


def test_backend_metrics_route_returns_cached_engine_summary() -> None:
    status = {
        "backend": "openvino",
        "degraded": True,
        "recovery": {"attempt_count": 2, "consecutive_failures": 1},
        "observability": {
            "incident_id": "incident-1",
            "degraded_duration_sec": 120.0,
            "degradation_count_total": 1,
            "recovery_success_count_total": 0,
            "alert_emitted_count_total": 1,
            "alert_suppressed_count_total": 1,
            "notification_submitted_count_total": 1,
            "notification_failed_count_total": 0,
        },
    }
    app = FakeApp()
    deps = SimpleNamespace(
        runtime=SimpleNamespace(cached_backend_statuses=lambda: [status]),
        logger=None,
    )
    register_backend_metrics_routes(app, deps)

    response = asyncio.run(app.handlers["/api/v1/inference/backend/metrics"]())

    assert response["success"] is True
    assert response["engines"] == [status]
    assert response["summary"]["degraded_engine_count"] == 1
    assert response["summary"]["active_incident_count"] == 1


def test_backend_metrics_route_fails_closed_on_invalid_runtime_snapshot() -> None:
    app = FakeApp()
    deps = SimpleNamespace(
        runtime=SimpleNamespace(cached_backend_statuses=lambda: "invalid"),
        logger=None,
    )
    register_backend_metrics_routes(app, deps)

    response = asyncio.run(app.handlers["/api/v1/inference/backend/metrics"]())

    assert response["success"] is True
    assert response["engines"] == []
    assert response["summary"]["engine_count"] == 0
    assert response["summary"]["inference_degraded"] is False
