from __future__ import annotations

import logging
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from yolov8.api.auth_routes import register_auth_routes


class DummyAuthenticator:
    def create_api_key(self, key_id: str, permissions: list[str], expires_in=None) -> str:
        return f"secret-{key_id}-{'-'.join(permissions)}-{expires_in}"


class DummyMiddleware:
    auth_enabled = False
    rate_limit_enabled = False
    authenticator = DummyAuthenticator()

    def __init__(self):
        self.statistics = {"auth_enabled": False, "rate_limit_enabled": False}

    def get_statistics(self):
        return self.statistics

    def check_permission(self, _auth_info, _permission):
        return True


def _client(api_middleware):
    app = FastAPI()
    deps = SimpleNamespace(
        logger=logging.getLogger("test-api-auth-routes"),
        get_api_middleware=lambda: api_middleware,
    )
    register_auth_routes(app, deps)
    return TestClient(app)


def test_auth_statistics_accepts_request_without_query_parameter() -> None:
    client = _client(DummyMiddleware())

    response = client.get("/api/v1/auth/statistics")

    assert response.status_code == 200
    assert response.json()["statistics"]["auth_enabled"] is False


def test_create_api_key_accepts_request_object_and_payload() -> None:
    middleware = DummyMiddleware()
    client = _client(middleware)

    response = client.post(
        "/api/v1/auth/create_key",
        json={"key_id": "ops", "permissions": ["admin"], "expires_in": 60},
    )

    assert response.status_code == 200
    assert response.json()["api_key"] == "secret-ops-admin-60"

