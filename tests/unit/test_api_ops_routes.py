from __future__ import annotations

import logging
import sys
import types
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from yolov8.api.ops_routes import register_ops_routes


class DummyConfig:
    def __init__(self, values=None):
        self.values = {
            "api.allowed_result_export_formats": [
                "json",
                "csv",
                "excel",
                "xml",
                "yolo",
            ],
            "api.max_export_results": 10,
            "api.max_export_text_length": 256,
            "api.system_status_cpu_interval_sec": 0.0,
            "api.system_status_max_cpu_interval_sec": 1.0,
            "api.max_thread_id_length": 128,
        }
        self.values.update(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


def _client(tmp_path, config=None):
    app = FastAPI()
    deps = SimpleNamespace(
        logger=logging.getLogger("test-api-ops-routes"),
        get_config=lambda: config or DummyConfig(),
        get_api_middleware=lambda: None,
        path_helper=SimpleNamespace(get_predict_output_dir=lambda: str(tmp_path)),
    )
    register_ops_routes(app, deps)
    return TestClient(app)


def _install_fake_predict(monkeypatch, export_results):
    fake_module = types.ModuleType("yolov8.core.predict")
    fake_module.export_results = export_results
    monkeypatch.setitem(sys.modules, "yolov8.core.predict", fake_module)


def test_export_results_validates_and_forwards_normalized_payload(monkeypatch, tmp_path) -> None:
    calls = []
    expected_path = tmp_path / "detections.json"

    def fake_export_results(**kwargs):
        calls.append(kwargs)
        return expected_path

    _install_fake_predict(monkeypatch, fake_export_results)
    client = _client(
        tmp_path,
        DummyConfig({"api.allowed_result_export_formats": ["json"]}),
    )

    response = client.post(
        "/api/v1/export/results",
        json={
            "results": [{"class": "person"}],
            "model_path": "weights/demo.pt",
            "source": "images/demo.jpg",
            "format": ".JSON",
        },
    )

    assert response.status_code == 200
    assert response.json()["output_path"] == str(expected_path)
    assert calls[0]["results"] == [{"class": "person"}]
    assert calls[0]["model_path"] == "weights/demo.pt"
    assert calls[0]["source"] == "images/demo.jpg"
    assert calls[0]["export_format"] == "json"


def test_export_results_keeps_boolean_success_from_becoming_fake_path(monkeypatch, tmp_path) -> None:
    _install_fake_predict(monkeypatch, lambda **_kwargs: True)
    client = _client(tmp_path)

    response = client.post("/api/v1/export/results", json={"results": []})

    assert response.status_code == 200
    assert response.json()["output_path"] is None


def test_export_results_rejects_unsupported_format_before_export(monkeypatch, tmp_path) -> None:
    calls = []
    _install_fake_predict(monkeypatch, lambda **kwargs: calls.append(kwargs))
    client = _client(
        tmp_path,
        DummyConfig({"api.allowed_result_export_formats": ["json"]}),
    )

    response = client.post(
        "/api/v1/export/results",
        json={"results": [], "format": "exe"},
    )

    assert response.status_code == 400
    assert calls == []


def test_export_results_rejects_non_list_results(monkeypatch, tmp_path) -> None:
    calls = []
    _install_fake_predict(monkeypatch, lambda **kwargs: calls.append(kwargs))
    client = _client(tmp_path)

    response = client.post(
        "/api/v1/export/results",
        json={"results": {"class": "person"}},
    )

    assert response.status_code == 400
    assert calls == []


def test_export_results_rejects_too_many_items_before_export(
    monkeypatch,
    tmp_path,
) -> None:
    calls = []
    _install_fake_predict(
        monkeypatch,
        lambda **kwargs: calls.append(kwargs),
    )
    client = _client(
        tmp_path,
        DummyConfig({"api.max_export_results": 1}),
    )

    response = client.post(
        "/api/v1/export/results",
        json={"results": [{}, {}]},
    )

    assert response.status_code == 413
    assert calls == []


def test_export_results_reports_failed_core_export(monkeypatch, tmp_path) -> None:
    _install_fake_predict(monkeypatch, lambda **_kwargs: False)
    client = _client(tmp_path)

    response = client.post("/api/v1/export/results", json={"results": []})

    assert response.status_code == 500


def test_training_status_uses_train_statistics_provider(monkeypatch, tmp_path) -> None:
    fake_module = types.ModuleType("yolov8.core.train")
    fake_module.get_training_statistics = lambda: {"running": False, "epoch": 0}
    monkeypatch.setitem(sys.modules, "yolov8.core.train", fake_module)
    client = _client(tmp_path)

    response = client.get("/api/v1/training/status")

    assert response.status_code == 200
    assert response.json()["statistics"] == {"running": False, "epoch": 0}


def test_system_status_uses_configured_sampling_and_disk_path(monkeypatch, tmp_path) -> None:
    calls = {}

    fake_psutil = types.ModuleType("psutil")

    def fake_cpu_percent(interval):
        calls["cpu_interval"] = interval
        return 12.5

    fake_psutil.cpu_percent = fake_cpu_percent
    fake_psutil.virtual_memory = lambda: SimpleNamespace(percent=34.5)

    def fake_disk_usage(path):
        calls["disk_path"] = path
        return SimpleNamespace(percent=56.5)

    fake_psutil.disk_usage = fake_disk_usage
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        current_device=lambda: 1,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    config = DummyConfig(
        {
            "api.system_status_cpu_interval_sec": 0.25,
            "api.system_status_disk_path": str(tmp_path),
        }
    )
    client = _client(tmp_path, config)

    response = client.get("/api/v1/system/status")

    assert response.status_code == 200
    data = response.json()
    assert calls == {"cpu_interval": 0.25, "disk_path": str(tmp_path)}
    assert data["cpu_percent"] == 12.5
    assert data["memory_percent"] == 34.5
    assert data["disk_percent"] == 56.5
    assert data["gpu"] == {"available": True, "count": 2, "current_device": 1}


def test_system_status_rejects_unbounded_sampling_interval(
    tmp_path,
) -> None:
    client = _client(
        tmp_path,
        DummyConfig(
            {
                "api.system_status_cpu_interval_sec": float("inf"),
            }
        ),
    )

    response = client.get("/api/v1/system/status")

    assert response.status_code == 500
