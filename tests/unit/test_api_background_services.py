from __future__ import annotations

import logging
import sys
import types

from yolov8.api.background_services import ApiBackgroundServices


def _install_services(monkeypatch, calls, *, cluster_stop=True, healing_stop=True):
    controller = types.SimpleNamespace(
        start=lambda: calls.append("cluster-start"),
        stop=lambda: calls.append("cluster-stop") or cluster_stop,
    )
    cluster_module = types.ModuleType("yolov8.core.cluster_ha_manager")
    cluster_module.ClusterHAController = types.SimpleNamespace(
        instance=lambda: controller
    )
    healing_module = types.ModuleType(
        "yolov8.core.experimental.self_healing.self_healing"
    )
    healing_module.self_healing_manager = types.SimpleNamespace(
        start_monitoring=lambda: calls.append("healing-start"),
        stop_monitoring=lambda: calls.append("healing-stop") or healing_stop,
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.cluster_ha_manager",
        cluster_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.experimental.self_healing.self_healing",
        healing_module,
    )


def test_background_services_are_reference_counted(monkeypatch) -> None:
    calls = []
    _install_services(monkeypatch, calls)
    services = ApiBackgroundServices(logging.getLogger("test-background-services"))

    assert services.acquire() == 1
    assert services.acquire() == 2
    assert calls == ["cluster-start", "healing-start"]

    first_release = services.release()
    assert first_release.last_owner is False
    assert services.owner_count == 1
    assert calls == ["cluster-start", "healing-start"]

    final_release = services.release()
    assert final_release.last_owner is True
    assert final_release.cluster_stopped is True
    assert final_release.self_healing_stopped is True
    assert services.owner_count == 0
    assert calls == [
        "cluster-start",
        "healing-start",
        "cluster-stop",
        "healing-stop",
    ]


def test_background_services_release_without_owner_is_noop(monkeypatch) -> None:
    calls = []
    _install_services(monkeypatch, calls)
    services = ApiBackgroundServices(logging.getLogger("test-background-services"))

    release = services.release()

    assert release.last_owner is False
    assert calls == []


def test_background_services_report_stop_timeout(monkeypatch) -> None:
    calls = []
    _install_services(
        monkeypatch,
        calls,
        cluster_stop=False,
        healing_stop=False,
    )
    services = ApiBackgroundServices(logging.getLogger("test-background-services"))
    services.acquire()

    release = services.release()

    assert release.last_owner is True
    assert release.cluster_stopped is False
    assert release.self_healing_stopped is False


def test_background_services_retry_failed_starts(monkeypatch) -> None:
    calls = []
    attempts = {"cluster": 0, "healing": 0}

    def start_cluster():
        attempts["cluster"] += 1
        calls.append("cluster-start")
        if attempts["cluster"] == 1:
            raise RuntimeError("cluster unavailable")

    def start_healing():
        attempts["healing"] += 1
        calls.append("healing-start")
        if attempts["healing"] == 1:
            raise RuntimeError("healing unavailable")

    controller = types.SimpleNamespace(
        start=start_cluster,
        stop=lambda: calls.append("cluster-stop") or True,
    )
    cluster_module = types.ModuleType("yolov8.core.cluster_ha_manager")
    cluster_module.ClusterHAController = types.SimpleNamespace(
        instance=lambda: controller
    )
    healing_module = types.ModuleType(
        "yolov8.core.experimental.self_healing.self_healing"
    )
    healing_module.self_healing_manager = types.SimpleNamespace(
        start_monitoring=start_healing,
        stop_monitoring=lambda: calls.append("healing-stop") or True,
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.cluster_ha_manager",
        cluster_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.experimental.self_healing.self_healing",
        healing_module,
    )
    services = ApiBackgroundServices(logging.getLogger("test-background-services"))

    assert services.acquire() == 1
    assert services.acquire() == 2
    assert attempts == {"cluster": 2, "healing": 2}

    services.release()
    final_release = services.release()

    assert final_release.cluster_stopped is True
    assert final_release.self_healing_stopped is True


def test_background_services_contain_stop_exceptions(monkeypatch) -> None:
    cluster_module = types.ModuleType("yolov8.core.cluster_ha_manager")
    cluster_module.ClusterHAController = types.SimpleNamespace(
        instance=lambda: types.SimpleNamespace(
            start=lambda: None,
            stop=lambda: (_ for _ in ()).throw(RuntimeError("cluster stop failed")),
        )
    )
    healing_module = types.ModuleType(
        "yolov8.core.experimental.self_healing.self_healing"
    )
    healing_module.self_healing_manager = types.SimpleNamespace(
        start_monitoring=lambda: None,
        stop_monitoring=lambda: (_ for _ in ()).throw(
            RuntimeError("healing stop failed")
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.cluster_ha_manager",
        cluster_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.experimental.self_healing.self_healing",
        healing_module,
    )
    services = ApiBackgroundServices(logging.getLogger("test-background-services"))
    services.acquire()

    release = services.release()

    assert release.last_owner is True
    assert release.cluster_stopped is False
    assert release.self_healing_stopped is False
