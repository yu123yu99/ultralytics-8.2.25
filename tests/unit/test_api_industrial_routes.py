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
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


def _install_fake_audit_logger(monkeypatch, rows):
    fake_module = types.ModuleType("yolov8.core.audit_logger")

    class FakeAuditLogger:
        @classmethod
        def instance(cls):
            return cls()

        def query_alerts(self, start, end, rule_id=None):
            return rows

    fake_module.AuditLogger = FakeAuditLogger
    monkeypatch.setitem(sys.modules, "yolov8.core.audit_logger", fake_module)


def _client(config=None):
    app = FastAPI()
    deps = SimpleNamespace(
        logger=logging.getLogger("test-api-industrial-routes"),
        get_config=lambda: config or DummyConfig(),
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
    _install_fake_audit_logger(monkeypatch, [{"id": 1}, {"id": 2}, {"id": 3}])
    client = _client(DummyConfig({"api.alert_history_max_limit": 2}))

    response = client.get("/api/v1/alerts/history?limit=10")

    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert [item["id"] for item in response.json()["alerts"]] == [1, 2]

