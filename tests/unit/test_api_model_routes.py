from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel
import pytest

from yolov8.api.model_routes import (
    _allowed_model_extensions,
    _positive_config_int,
    register_model_routes,
)
from yolov8.api import upload_persistence


class DummyConfig:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


class DummyRuntime:
    def __init__(self):
        self.discarded = []

    def is_model_cached(self, path: str) -> bool:
        return False

    def discard_cached_model(self, path: str) -> None:
        self.discarded.append(path)


class DummyAuthMiddleware:
    auth_enabled = True

    @staticmethod
    def check_permission(auth_info, permission):
        return permission in auth_info.get("permissions", [])


class ModelInfoResponse(BaseModel):
    model_path: str
    model_size_mb: float
    classes: list[str]
    input_size: tuple
    device: str


def _client(tmp_path, *, api_middleware=None, auth_info=None):
    app = FastAPI()
    if auth_info is not None:

        @app.middleware("http")
        async def inject_auth_info(request, call_next):
            request.state.auth_info = auth_info
            return await call_next(request)

    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    runtime = DummyRuntime()
    config = DummyConfig(
        {
            "paths.weights": str(weights_dir),
            "api.allowed_model_extensions": [".pt"],
            "api.max_model_upload_bytes": 1024,
            "api.model_upload_chunk_bytes": 64,
            "filesystem_persistence.retry_attempts": 2,
            "filesystem_persistence.retry_delay_seconds": 0,
        }
    )
    deps = SimpleNamespace(
        logger=logging.getLogger("test-api-model-routes"),
        runtime=runtime,
        model_info_response_model=ModelInfoResponse,
        get_api_middleware=lambda: api_middleware,
        get_config=lambda: config,
        get_model=lambda model_path=None: None,
    )
    register_model_routes(app, deps)
    return TestClient(app), runtime, weights_dir


def test_model_read_routes_require_read_permission_when_auth_is_enabled(
    tmp_path,
) -> None:
    client, _runtime, weights_dir = _client(
        tmp_path,
        api_middleware=DummyAuthMiddleware(),
    )
    model_file = weights_dir / "demo.pt"
    model_file.write_bytes(b"model")

    assert client.get("/api/v1/models").status_code == 403
    assert client.get(f"/api/v1/models/{model_file}/info").status_code == 403


def test_model_read_routes_allow_read_permission(tmp_path) -> None:
    client, _runtime, weights_dir = _client(
        tmp_path,
        api_middleware=DummyAuthMiddleware(),
        auth_info={"permissions": ["read"]},
    )
    model_file = weights_dir / "demo.pt"
    model_file.write_bytes(b"model")

    assert client.get("/api/v1/models").status_code == 200
    assert client.get(f"/api/v1/models/{model_file}/info").status_code == 200


def test_model_write_routes_reject_read_only_permission(tmp_path) -> None:
    client, _runtime, weights_dir = _client(
        tmp_path,
        api_middleware=DummyAuthMiddleware(),
        auth_info={"permissions": ["read"]},
    )
    model_file = weights_dir / "demo.pt"
    model_file.write_bytes(b"model")

    upload_response = client.post(
        "/api/v1/models/upload",
        files={"file": ("other.pt", b"model", "application/octet-stream")},
    )

    assert upload_response.status_code == 403
    assert client.delete(f"/api/v1/models/{model_file}").status_code == 403
    assert model_file.exists()


def test_model_upload_configuration_requires_strict_positive_integers() -> None:
    for invalid in (None, True, 1.0, "1", 0, -1):
        config = DummyConfig({"api.model_upload_chunk_bytes": invalid})
        with pytest.raises(ValueError, match="必须是正整数"):
            _positive_config_int(config, "api.model_upload_chunk_bytes")


def test_model_extension_configuration_is_normalized_and_validated() -> None:
    assert _allowed_model_extensions(
        DummyConfig({"api.allowed_model_extensions": ["PT", ".onnx"]})
    ) == {".pt", ".onnx"}
    for invalid in (None, [], "pt,onnx", [""], ["../pt"]):
        with pytest.raises(ValueError):
            _allowed_model_extensions(
                DummyConfig({"api.allowed_model_extensions": invalid})
            )


def test_delete_model_rejects_paths_outside_configured_model_directory(
    tmp_path,
) -> None:
    client, runtime, _weights_dir = _client(tmp_path)
    outside_model = tmp_path / "outside.pt"
    outside_model.write_bytes(b"not-a-real-model")

    response = client.delete(f"/api/v1/models/{outside_model}")

    assert response.status_code == 403
    assert outside_model.exists()
    assert runtime.discarded == []


def test_get_model_info_rejects_paths_outside_configured_model_directory(
    tmp_path,
) -> None:
    client, _runtime, _weights_dir = _client(tmp_path)
    outside_model = tmp_path / "outside.pt"
    outside_model.write_bytes(b"not-a-real-model")

    response = client.get(f"/api/v1/models/{outside_model}/info")

    assert response.status_code == 403


def test_delete_model_allows_file_inside_configured_model_directory(tmp_path) -> None:
    client, runtime, weights_dir = _client(tmp_path)
    model_file = weights_dir / "demo.pt"
    model_file.write_bytes(b"model")

    response = client.delete(f"/api/v1/models/{model_file}")

    assert response.status_code == 200
    assert not model_file.exists()
    assert runtime.discarded == [str(model_file.resolve())]


def test_get_model_info_retries_transient_read_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    client, _runtime, weights_dir = _client(tmp_path)
    model_file = weights_dir / "demo.pt"
    model_file.write_bytes(b"model")
    real_is_file = Path.is_file
    attempts = 0

    def transient_is_file(self, *args, **kwargs):
        nonlocal attempts
        if self == model_file:
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated sharing conflict")
        return real_is_file(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_file", transient_is_file)

    response = client.get(f"/api/v1/models/{model_file}/info")

    assert response.status_code == 200
    assert attempts == 2


def test_get_model_info_reports_permanent_read_conflict_as_server_error(
    tmp_path,
    monkeypatch,
) -> None:
    client, _runtime, weights_dir = _client(tmp_path)
    model_file = weights_dir / "demo.pt"
    model_file.write_bytes(b"model")
    attempts = 0

    def fail_is_file(self, *args, **kwargs):
        nonlocal attempts
        if self == model_file:
            attempts += 1
            raise PermissionError("simulated persistent conflict")
        return True

    monkeypatch.setattr(Path, "is_file", fail_is_file)

    response = client.get(f"/api/v1/models/{model_file}/info")

    assert response.status_code == 500
    assert attempts == 2


def test_delete_model_retries_transient_unlink_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    client, runtime, weights_dir = _client(tmp_path)
    model_file = weights_dir / "demo.pt"
    model_file.write_bytes(b"model")
    real_unlink = Path.unlink
    attempts = 0

    def transient_unlink(self, *args, **kwargs):
        nonlocal attempts
        if self == model_file:
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated sharing conflict")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", transient_unlink)

    response = client.delete(f"/api/v1/models/{model_file}")

    assert response.status_code == 200
    assert attempts == 2
    assert not model_file.exists()
    assert runtime.discarded == [str(model_file.resolve())]


def test_delete_model_reports_permanent_unlink_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    client, runtime, weights_dir = _client(tmp_path)
    model_file = weights_dir / "demo.pt"
    model_file.write_bytes(b"model")
    real_unlink = Path.unlink
    attempts = 0

    def fail_unlink(self, *args, **kwargs):
        nonlocal attempts
        if self == model_file:
            attempts += 1
            raise PermissionError("simulated persistent conflict")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_unlink)

    response = client.delete(f"/api/v1/models/{model_file}")

    assert response.status_code == 500
    assert attempts == 2
    assert model_file.exists()
    assert runtime.discarded == [str(model_file.resolve())]


def test_upload_model_rejects_disallowed_extension(tmp_path) -> None:
    client, _runtime, weights_dir = _client(tmp_path)

    response = client.post(
        "/api/v1/models/upload",
        files={"file": ("notes.txt", b"not a model", "text/plain")},
    )

    assert response.status_code == 400
    assert not (weights_dir / "notes.txt").exists()


def test_upload_model_replaces_target_atomically_and_cleans_temp_files(
    tmp_path,
) -> None:
    client, _runtime, weights_dir = _client(tmp_path)
    model_file = weights_dir / "demo.pt"
    model_file.write_bytes(b"old-model")

    response = client.post(
        "/api/v1/models/upload",
        files={"file": ("demo.pt", b"new-model", "application/octet-stream")},
    )

    assert response.status_code == 200
    assert model_file.read_bytes() == b"new-model"
    assert list(weights_dir.glob("*.upload")) == []


def test_oversized_upload_preserves_existing_model_and_cleans_temp_files(
    tmp_path,
) -> None:
    client, _runtime, weights_dir = _client(tmp_path)
    model_file = weights_dir / "demo.pt"
    model_file.write_bytes(b"known-good")

    response = client.post(
        "/api/v1/models/upload",
        files={"file": ("demo.pt", b"x" * 1025, "application/octet-stream")},
    )

    assert response.status_code == 413
    assert model_file.read_bytes() == b"known-good"
    assert list(weights_dir.glob("*.upload")) == []


def test_empty_upload_preserves_existing_model_and_cleans_temp_files(tmp_path) -> None:
    client, _runtime, weights_dir = _client(tmp_path)
    model_file = weights_dir / "demo.pt"
    model_file.write_bytes(b"known-good")

    response = client.post(
        "/api/v1/models/upload",
        files={"file": ("demo.pt", b"", "application/octet-stream")},
    )

    assert response.status_code == 400
    assert model_file.read_bytes() == b"known-good"
    assert list(weights_dir.glob("*.upload")) == []


def test_upload_retries_transient_publish_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    client, _runtime, weights_dir = _client(tmp_path)
    model_file = weights_dir / "demo.pt"
    model_file.write_bytes(b"known-good")
    real_replace = upload_persistence.os.replace
    attempts = 0

    def transient_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(source, destination)

    monkeypatch.setattr(upload_persistence.os, "replace", transient_replace)

    response = client.post(
        "/api/v1/models/upload",
        files={"file": ("demo.pt", b"replacement", "application/octet-stream")},
    )

    assert response.status_code == 200
    assert attempts == 2
    assert model_file.read_bytes() == b"replacement"
    assert list(weights_dir.glob("*.upload")) == []


def test_permanent_publish_failure_preserves_model_and_cleans_temp(
    tmp_path,
    monkeypatch,
) -> None:
    client, _runtime, weights_dir = _client(tmp_path)
    model_file = weights_dir / "demo.pt"
    model_file.write_bytes(b"known-good")
    attempts = 0

    def fail_replace(_source, _destination):
        nonlocal attempts
        attempts += 1
        raise PermissionError("simulated persistent conflict")

    monkeypatch.setattr(upload_persistence.os, "replace", fail_replace)

    response = client.post(
        "/api/v1/models/upload",
        files={"file": ("demo.pt", b"replacement", "application/octet-stream")},
    )

    assert response.status_code == 500
    assert attempts == 2
    assert model_file.read_bytes() == b"known-good"
    assert list(weights_dir.glob("*.upload")) == []


def test_oversized_upload_retries_transient_cleanup_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    client, _runtime, weights_dir = _client(tmp_path)
    real_unlink = Path.unlink
    attempts = 0

    def transient_unlink(self, *args, **kwargs):
        nonlocal attempts
        if self.suffix == ".upload":
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated cleanup conflict")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", transient_unlink)

    response = client.post(
        "/api/v1/models/upload",
        files={"file": ("demo.pt", b"x" * 1025, "application/octet-stream")},
    )

    assert response.status_code == 413
    assert attempts == 2
    assert list(weights_dir.glob("*.upload")) == []
