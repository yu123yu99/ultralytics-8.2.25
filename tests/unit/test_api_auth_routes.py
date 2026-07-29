from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from yolov8.api.auth_routes import register_auth_routes
from yolov8.utils.api.api_auth import APIKeyExistsError


class DummyAuthenticator:
    def __init__(self):
        self.api_keys = {}

    def create_api_key(
        self, key_id: str, permissions: list[str], expires_in=None
    ) -> str:
        if key_id in self.api_keys:
            raise APIKeyExistsError(key_id)
        self.api_keys[key_id] = object()
        return f"secret-{key_id}-{'-'.join(permissions)}-{expires_in}"


class DummyMiddleware:
    auth_enabled = False
    rate_limit_enabled = False

    def __init__(self):
        self.authenticator = DummyAuthenticator()
        self.statistics = {"auth_enabled": False, "rate_limit_enabled": False}

    def get_statistics(self):
        return self.statistics

    def check_permission(self, _auth_info, _permission):
        return True


class DummyConfig:
    def __init__(self, values=None):
        self.values = {
            "api.max_api_key_id_length": 128,
            "api.max_api_key_permissions": 16,
            "api.max_api_key_expiration_sec": 3600,
            "api.allowed_api_key_permissions": [
                "read",
                "detect",
                "admin",
                "*",
            ],
        }
        self.values.update(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


def _client(api_middleware, config=None):
    app = FastAPI()
    deps = SimpleNamespace(
        logger=logging.getLogger("test-api-auth-routes"),
        get_api_middleware=lambda: api_middleware,
        get_config=lambda: config or DummyConfig(),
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


@pytest.mark.parametrize(
    "payload",
    [
        {"key_id": "", "permissions": ["detect"]},
        {"key_id": "../escape", "permissions": ["detect"]},
        {"key_id": "ops", "permissions": "admin"},
        {"key_id": "ops", "permissions": ["unknown"]},
        {"key_id": "ops", "permissions": ["admin"], "expires_in": 0},
        {"key_id": "ops", "permissions": ["admin"], "expires_in": True},
        {"key_id": "ops", "permissions": ["admin"], "expires_in": 3601},
    ],
)
def test_create_api_key_rejects_invalid_payload(payload) -> None:
    client = _client(DummyMiddleware())

    response = client.post("/api/v1/auth/create_key", json=payload)

    assert response.status_code == 400


def test_create_api_key_rejects_duplicate_identifier() -> None:
    middleware = DummyMiddleware()
    middleware.authenticator.api_keys["ops"] = object()
    client = _client(middleware)

    response = client.post(
        "/api/v1/auth/create_key",
        json={"key_id": "ops", "permissions": ["admin"]},
    )

    assert response.status_code == 409
