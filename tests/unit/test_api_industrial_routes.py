from __future__ import annotations

import logging
import sys
import types
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from yolov8.api.industrial_routes import register_industrial_routes


class DummyConfig:
    def __init__(self, values=None):
        self.values = {
            "api.alert_history_max_limit": 2000,
            "api.allowed_clip_extensions": [".mp4"],
            "nvr.clip_dir": "data/nvr_clips",
        }
        self.values.update(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


def _install_fake_audit_logger(monkeypatch, rows):
    fake_module = types.ModuleType("yolov8.core.audit_logger")
    calls = []

    class FakeAuditLogger:
        @classmethod
        def instance(cls):
            return cls()

        def query_alerts(self, start, end, rule_id=None, limit=None):
            calls.append(("history", start, end, rule_id, limit))
            return rows[:limit]

        def query_alert_by_id(self, alert_id):
            calls.append(("id", alert_id))
            return next(
                (row for row in rows if row.get("id") == alert_id),
                None,
            )

    fake_module.AuditLogger = FakeAuditLogger
    monkeypatch.setitem(sys.modules, "yolov8.core.audit_logger", fake_module)
    return calls


def _client(config=None):
    app = FastAPI()
    deps = SimpleNamespace(
        logger=logging.getLogger("test-api-industrial-routes"),
        get_config=lambda: config or DummyConfig(),
        get_api_middleware=lambda: None,
    )
    register_industrial_routes(app, deps)
    return TestClient(app)


def test_alert_history_rejects_negative_limit(monkeypatch) -> None:
    _install_fake_audit_logger(monkeypatch, [{"id": 1}, {"id": 2}])
    client = _client()

    response = client.get("/api/v1/alerts/history?limit=-1")

    assert response.status_code == 400


def test_alert_history_rejects_start_after_end(monkeypatch) -> None:
    _install_fake_audit_logger(monkeypatch, [{"id": 1}])
    client = _client()

    response = client.get("/api/v1/alerts/history?start=20&end=10")

    assert response.status_code == 400


def test_alert_history_caps_limit_from_config(monkeypatch) -> None:
    calls = _install_fake_audit_logger(
        monkeypatch,
        [{"id": 1}, {"id": 2}, {"id": 3}],
    )
    client = _client(DummyConfig({"api.alert_history_max_limit": 2}))

    response = client.get("/api/v1/alerts/history?limit=10")

    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert [item["id"] for item in response.json()["alerts"]] == [1, 2]
    assert calls[0][-1] == 2


def test_alert_history_preserves_explicit_zero_start(monkeypatch) -> None:
    calls = _install_fake_audit_logger(monkeypatch, [])
    client = _client()

    response = client.get(
        "/api/v1/alerts/history?start=0&end=10"
    )

    assert response.status_code == 200
    assert calls[0][1:3] == (0.0, 10.0)


def test_alert_clip_rejects_path_outside_managed_directory(
    tmp_path,
    monkeypatch,
) -> None:
    clip_root = tmp_path / "clips"
    clip_root.mkdir()
    outside = tmp_path / "secret.mp4"
    outside.write_bytes(b"secret")
    _install_fake_audit_logger(
        monkeypatch,
        [{"id": 7, "clip_path": str(outside)}],
    )
    client = _client(
        DummyConfig({"nvr.clip_dir": str(clip_root)})
    )

    response = client.get("/api/v1/alerts/7/clip")

    assert response.status_code == 403


def test_alert_clip_uses_exact_id_query_and_serves_managed_file(
    tmp_path,
    monkeypatch,
) -> None:
    clip_root = tmp_path / "clips"
    clip_root.mkdir()
    clip = clip_root / "evidence.mp4"
    clip.write_bytes(b"video")
    calls = _install_fake_audit_logger(
        monkeypatch,
        [{"id": 7, "clip_path": str(clip)}],
    )
    client = _client(
        DummyConfig({"nvr.clip_dir": str(clip_root)})
    )

    response = client.get("/api/v1/alerts/7/clip")

    assert response.status_code == 200
    assert response.content == b"video"
    assert calls == [("id", 7)]
