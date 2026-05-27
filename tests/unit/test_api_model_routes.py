from __future__ import annotations

import logging
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from yolov8.api.model_routes import register_model_routes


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


class ModelInfoResponse(BaseModel):
    model_path: str
    model_size_mb: float
    classes: list[str]
    input_size: tuple
    device: str


def _client(tmp_path):
    app = FastAPI()
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    runtime = DummyRuntime()
    config = DummyConfig(
        {
            "paths.weights": str(weights_dir),
            "api.allowed_model_extensions": [".pt"],
        }
    )
    deps = SimpleNamespace(
        logger=logging.getLogger("test-api-model-routes"),
        runtime=runtime,
        model_info_response_model=ModelInfoResponse,
        get_api_middleware=lambda: None,
        get_config=lambda: config,
        get_model=lambda model_path=None: None,
    )
    register_model_routes(app, deps)
    return TestClient(app), runtime, weights_dir


def test_delete_model_rejects_paths_outside_configured_model_directory(tmp_path) -> None:
    client, runtime, _weights_dir = _client(tmp_path)
    outside_model = tmp_path / "outside.pt"
    outside_model.write_bytes(b"not-a-real-model")

    response = client.delete(f"/api/v1/models/{outside_model}")

    assert response.status_code == 403
    assert outside_model.exists()
    assert runtime.discarded == []


def test_get_model_info_rejects_paths_outside_configured_model_directory(tmp_path) -> None:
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


def test_upload_model_rejects_disallowed_extension(tmp_path) -> None:
    client, _runtime, weights_dir = _client(tmp_path)

    response = client.post(
        "/api/v1/models/upload",
        files={"file": ("notes.txt", b"not a model", "text/plain")},
    )

    assert response.status_code == 400
    assert not (weights_dir / "notes.txt").exists()
