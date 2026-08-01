from __future__ import annotations

import logging

from yolov8.utils import training_monitor


def test_training_monitor_adapts_update_only_dashboard_backend(
    monkeypatch,
    tmp_path,
):
    backend_calls = []

    class UpdateOnlyMonitor:
        def __init__(self, dashboard=None):
            self.dashboard = dashboard

        def update(self, **kwargs):
            backend_calls.append(kwargs)

    dashboard = object()
    monkeypatch.setattr(training_monitor, "_DASHBOARD_AVAILABLE", True)
    monkeypatch.setattr(
        training_monitor,
        "_DashboardTrainingMonitor",
        UpdateOnlyMonitor,
    )
    monkeypatch.setattr(
        training_monitor,
        "create_dashboard",
        lambda logger=None: dashboard,
    )

    monitor = training_monitor.create_training_monitor(
        logger=logging.getLogger(__name__),
        save_dir=str(tmp_path),
    )
    monitor.start_training(3)
    monitor.update_epoch(1, {"loss": 0.5})
    monitor.finish_training(success=True)
    monitor.save_metrics()

    assert monitor.total_epochs == 3
    assert monitor.current_epoch == 1
    assert monitor.latest_metrics == {"loss": 0.5}
    assert monitor.finished is True
    assert monitor.success is True
    assert monitor.backend.dashboard is dashboard
    assert backend_calls == [{"epoch": 1, "metrics": {"loss": 0.5}}]


def test_fallback_training_monitor_supports_complete_lifecycle(tmp_path):
    monitor = training_monitor.create_training_monitor(
        logger=logging.getLogger(__name__),
        save_dir=str(tmp_path),
    )

    monitor.start_training(2)
    monitor.update_epoch(2, {"mAP50": 0.25})
    monitor.finish_training(success=False)
    monitor.save_metrics()

    assert monitor.total_epochs == 2
    assert monitor.current_epoch == 2
    assert monitor.latest_metrics == {"mAP50": 0.25}
    assert monitor.finished is True
    assert monitor.success is False
