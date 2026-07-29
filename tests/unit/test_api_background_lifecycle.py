from __future__ import annotations

import time

from yolov8.core import cluster_ha_manager
from yolov8.core.experimental.self_healing import self_healing


class DummyConfig:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_cluster_ha_stop_interrupts_wait_and_joins_thread(
    monkeypatch,
) -> None:
    config = DummyConfig(
        {
            "cluster.ha.check_interval_sec": 60.0,
            "cluster.ha.shutdown_timeout_sec": 0.5,
        }
    )
    monkeypatch.setattr(
        cluster_ha_manager,
        "get_config_manager",
        lambda: config,
    )
    controller = cluster_ha_manager.ClusterHAController(
        discovery_engine=type(
            "Discovery",
            (),
            {"get_nodes": lambda self: {}},
        )()
    )

    controller.start()
    thread = controller._daemon_thread
    started = time.monotonic()
    result = controller.stop()

    assert result is True
    assert time.monotonic() - started < 0.5
    assert thread is not None
    assert thread.is_alive() is False
    assert controller._daemon_thread is None


def test_self_healing_stop_interrupts_wait_and_joins_thread(
    monkeypatch,
) -> None:
    config = DummyConfig(
        {
            "self_healing.check_interval_sec": 60.0,
            "self_healing.shutdown_timeout_sec": 0.5,
        }
    )
    monkeypatch.setattr(
        self_healing,
        "get_config_manager",
        lambda: config,
    )
    manager = self_healing.SelfHealingManager()
    monkeypatch.setattr(manager, "heal_disk_space", lambda: None)
    monkeypatch.setattr(manager, "monitor_and_heal_threads", lambda: None)

    manager.start_monitoring()
    thread = manager._monitor_thread
    started = time.monotonic()
    result = manager.stop_monitoring()

    assert result is True
    assert time.monotonic() - started < 0.5
    assert thread is not None
    assert thread.is_alive() is False
    assert manager._monitor_thread is None
