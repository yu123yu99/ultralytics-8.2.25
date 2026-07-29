from __future__ import annotations

import importlib
import logging
from types import SimpleNamespace

import pytest

from yolov8.core import drift_sentinel as drift_module
from yolov8.core.drift_sentinel import DriftEvent, DriftSentinel


def _sentinel(**overrides) -> DriftSentinel:
    settings = {
        "window_size": 4,
        "baseline_samples": 2,
        "threshold_pct": 20.0,
        "cooldown_sec": 10.0,
    }
    settings.update(overrides)
    return DriftSentinel(**settings)


def test_constructor_reads_all_defaults_from_unified_config(monkeypatch) -> None:
    values = {
        "window_size": 8,
        "baseline_samples": 3,
        "threshold_pct": 12.5,
        "cooldown_sec": 4.0,
    }
    monkeypatch.setattr(drift_module, "_load_config_value", values.__getitem__)

    stats = DriftSentinel().get_stats()

    assert stats["window_capacity"] == 8
    assert stats["baseline_samples"] == 3
    assert stats["threshold_pct"] == 12.5
    assert stats["cooldown_sec"] == 4.0


def test_config_loader_reports_unavailable_and_missing_values(monkeypatch) -> None:
    config_module = importlib.import_module("yolov8.utils.config")

    monkeypatch.setattr(
        config_module,
        "get_config",
        lambda: SimpleNamespace(get=lambda key, default=None: 7),
    )
    assert drift_module._load_config_value("window_size") == 7

    monkeypatch.setattr(
        config_module,
        "get_config",
        lambda: (_ for _ in ()).throw(RuntimeError("broken config")),
    )
    with pytest.raises(RuntimeError, match="drift_window_size"):
        drift_module._load_config_value("window_size")

    monkeypatch.setattr(
        config_module,
        "get_config",
        lambda: SimpleNamespace(get=lambda key, default=None: None),
    )
    with pytest.raises(KeyError, match="drift_window_size"):
        drift_module._load_config_value("window_size")


@pytest.mark.parametrize(
    ("kwargs", "error_type", "message"),
    [
        ({"window_size": True}, TypeError, "window_size"),
        ({"window_size": 0}, ValueError, "window_size"),
        ({"baseline_samples": 5}, ValueError, "baseline_samples"),
        ({"threshold_pct": "10"}, TypeError, "threshold_pct"),
        ({"threshold_pct": 0.0}, ValueError, "threshold_pct"),
        ({"threshold_pct": 101.0}, ValueError, "threshold_pct"),
        ({"threshold_pct": float("nan")}, ValueError, "threshold_pct"),
        ({"cooldown_sec": True}, TypeError, "cooldown_sec"),
        ({"cooldown_sec": -1.0}, ValueError, "cooldown_sec"),
        ({"cooldown_sec": float("inf")}, ValueError, "cooldown_sec"),
    ],
)
def test_constructor_rejects_invalid_settings(kwargs, error_type, message) -> None:
    with pytest.raises(error_type, match=message):
        _sentinel(**kwargs)


@pytest.mark.parametrize(
    ("value", "error_type"),
    [
        (True, TypeError),
        ("0.5", TypeError),
        (-0.1, ValueError),
        (1.1, ValueError),
        (float("nan"), ValueError),
    ],
)
def test_record_rejects_invalid_confidence_without_mutating_state(value, error_type) -> None:
    sentinel = _sentinel()

    with pytest.raises(error_type, match="confidence"):
        sentinel.record(value)

    assert sentinel.get_stats()["total_samples"] == 0


def test_record_builds_baseline_dispatches_once_and_enforces_cooldown(monkeypatch) -> None:
    sentinel = _sentinel()
    callback_events = []
    callback_stats = []

    class ImmediateThread:
        def __init__(self, *, target, args, daemon, name):
            assert daemon is True
            assert name.startswith("drift-callback-")
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

    monkeypatch.setattr(drift_module.threading, "Thread", ImmediateThread)
    timestamps = iter([100.0, 105.0, 111.0])
    monkeypatch.setattr(drift_module, "_now", lambda: next(timestamps))

    def callback(event):
        callback_events.append(event)
        callback_stats.append(sentinel.get_stats())

    sentinel.on_drift(callback)
    sentinel.on_drift(callback)
    sentinel.record(1.0)
    sentinel.record(1.0)
    sentinel.record(0.0)
    sentinel.record(0.0)
    sentinel.record(0.0)

    assert len(callback_events) == 2
    assert all(isinstance(event, DriftEvent) for event in callback_events)
    assert callback_events[0].baseline_conf == 1.0
    assert callback_events[0].current_conf == pytest.approx(2 / 3)
    assert callback_events[0].drop_pct == pytest.approx(100 / 3)
    assert callback_stats[0]["drift_count"] == 1
    assert callback_stats[1]["drift_count"] == 2


def test_record_batch_uses_average_and_start_stop_are_atomic() -> None:
    sentinel = _sentinel()
    sentinel.stop()
    sentinel.record(0.9)
    assert sentinel.get_stats()["total_samples"] == 0
    assert sentinel.get_stats()["enabled"] is False

    sentinel.start()
    sentinel.record_batch([])
    sentinel.record_batch([0.8, 1.0])

    stats = sentinel.get_stats()
    assert stats["current_conf"] == pytest.approx(0.9)
    assert stats["total_samples"] == 1
    assert stats["enabled"] is True


def test_zero_baseline_is_stable_and_reset_clears_cooldown(monkeypatch) -> None:
    sentinel = _sentinel(cooldown_sec=100.0)
    monkeypatch.setattr(drift_module, "_now", lambda: 20.0)
    sentinel.record_batch([0.0, 0.0])
    sentinel.record(0.0)
    sentinel.record(0.0)
    assert sentinel.get_stats()["baseline_conf"] == 0.0
    assert sentinel.get_stats()["drift_count"] == 0

    sentinel.reset_baseline()
    stats = sentinel.get_stats()
    assert stats["baseline_conf"] is None
    assert stats["current_conf"] is None
    assert stats["window_size"] == 0
    assert stats["total_samples"] == 0
    assert sentinel._last_drift_at == 0.0


def test_confidence_at_or_above_baseline_does_not_trigger_drift() -> None:
    sentinel = _sentinel()
    sentinel.record(0.8)
    sentinel.record(0.8)
    sentinel.record(0.9)

    assert sentinel.get_stats()["drift_count"] == 0


def test_callback_validation_failures_and_dispatch_start_failures(monkeypatch, caplog) -> None:
    sentinel = _sentinel()
    with pytest.raises(TypeError, match="callable"):
        sentinel.on_drift(None)

    event = DriftEvent(1.0, 1.0, 0.5, 50.0, 3)
    with caplog.at_level(logging.ERROR):
        sentinel._safe_run_callback(
            lambda received: (_ for _ in ()).throw(RuntimeError("callback error")),
            event,
        )
    assert "callback error" in caplog.text

    class FailingThread:
        def __init__(self, **kwargs):
            pass

        def start(self):
            raise RuntimeError("thread unavailable")

    caplog.clear()
    monkeypatch.setattr(drift_module.threading, "Thread", FailingThread)
    with caplog.at_level(logging.ERROR):
        sentinel._dispatch_event(event, (lambda received: None,))
    assert "thread unavailable" in caplog.text


def test_singleton_instance_reuses_first_configuration(monkeypatch) -> None:
    monkeypatch.setattr(DriftSentinel, "_instance", None)

    first = DriftSentinel.instance(
        window_size=4,
        baseline_samples=2,
        threshold_pct=10.0,
        cooldown_sec=0.0,
    )
    second = DriftSentinel.instance(
        window_size=8,
        baseline_samples=4,
        threshold_pct=30.0,
        cooldown_sec=5.0,
    )

    assert second is first
    assert second.get_stats()["window_capacity"] == 4


def test_confidence_drift_creates_mlops_task_and_honors_auto_train_limit(
    tmp_path,
    monkeypatch,
) -> None:
    import yolov8.core.autonomous_mlops as mlops_module

    class ImmediateThread:
        def __init__(self, *, target, args, **kwargs):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

    sentinel = _sentinel(cooldown_sec=0.0)
    data_config = tmp_path / "data.yaml"
    data_config.write_text("names: [item]\n", encoding="utf-8")
    published = []
    monkeypatch.setattr(drift_module.threading, "Thread", ImmediateThread)
    monkeypatch.setattr(drift_module, "_now", lambda: 100.0)
    monkeypatch.setattr(
        mlops_module.DriftSentinel,
        "instance",
        classmethod(lambda cls, **kwargs: sentinel),
    )
    monkeypatch.setattr(
        mlops_module,
        "event_bus",
        SimpleNamespace(
            publish=lambda topic, payload, sender=None: published.append(
                (topic, payload, sender)
            )
        ),
    )

    mlops = mlops_module.AutonomousMLOps(
        data_config=str(data_config),
        max_auto_trains=1,
        drift_threshold_pct=20.0,
    )
    sentinel.record(1.0)
    sentinel.record(1.0)
    sentinel.record(0.0)

    tasks = mlops.get_tasks()
    assert len(tasks) == 1
    assert tasks[0].data_config == str(data_config)
    assert "drift" in tasks[0].trigger_reason
    assert any(payload["action"] == "MLOPS_DRIFT_DETECTED" for _, payload, _ in published)

    sentinel.record(0.0)
    assert len(mlops.get_tasks()) == 1
    assert any(payload["action"] == "MLOPS_DRIFT_BLOCKED" for _, payload, _ in published)
