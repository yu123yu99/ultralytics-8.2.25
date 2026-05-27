from __future__ import annotations

import asyncio
import logging
import sys
import types
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from yolov8.api.stream_routes import register_stream_routes
from yolov8.utils.api.realtime_stream_api import RealtimeStreamProcessor


class DummyConfig:
    def __init__(self, values=None):
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


class FakeProcessor:
    def __init__(self, model_path, logger):
        self.model_path = model_path
        self.logger = logger
        self.connect_calls = []
        self.disconnect_calls = []
        self.frames = []

    async def connect(self, websocket, client_id, *, accept=True):
        self.connect_calls.append((websocket, client_id, accept))

    async def disconnect(self, client_id):
        self.disconnect_calls.append(client_id)

    async def process_frame(self, *, client_id, frame_data, conf, iou):
        self.frames.append(
            {
                "client_id": client_id,
                "frame_data": frame_data,
                "conf": conf,
                "iou": iou,
            }
        )
        return {
            "success": True,
            "client_id": client_id,
            "conf": conf,
            "iou": iou,
        }


class FakeWebSocket:
    def __init__(self):
        self.accept_count = 0

    async def accept(self):
        self.accept_count += 1


def _install_fake_stream_processor(monkeypatch):
    instances = []
    fake_module = types.ModuleType("yolov8.utils.api.realtime_stream_api")

    def factory(model_path, logger):
        processor = FakeProcessor(model_path, logger)
        instances.append(processor)
        return processor

    fake_module.create_realtime_stream_processor = factory
    monkeypatch.setitem(sys.modules, "yolov8.utils.api.realtime_stream_api", fake_module)
    return instances


def _client(config=None, *, websocket_available=True):
    app = FastAPI()
    deps = SimpleNamespace(
        logger=logging.getLogger("test-api-stream-routes"),
        get_config=lambda: config or DummyConfig(),
        websocket_available=websocket_available,
    )
    register_stream_routes(app, deps)
    return TestClient(app)


def test_websocket_stream_processes_frames_with_configured_defaults(monkeypatch) -> None:
    instances = _install_fake_stream_processor(monkeypatch)
    client = _client(
        DummyConfig(
            {
                "model.path": "weights/default.pt",
                "prediction.conf": 0.35,
                "prediction.iou": 0.45,
                "api.stream_client_id_prefix": "stream",
            }
        )
    )

    with client.websocket_connect("/ws/detect/stream") as websocket:
        websocket.send_json({})
        websocket.send_json({"type": "frame", "frame": "first-frame"})
        first = websocket.receive_json()
        websocket.send_json({"type": "config", "conf": 0.7})
        websocket.send_json({"type": "frame", "frame": "second-frame"})
        second = websocket.receive_json()
        websocket.send_json({"type": "close"})

    processor = instances[0]
    client_id = processor.connect_calls[0][1]
    assert processor.model_path == "weights/default.pt"
    assert processor.connect_calls[0][2] is False
    assert client_id.startswith("stream_")
    assert first == {"success": True, "client_id": client_id, "conf": 0.35, "iou": 0.45}
    assert second == {"success": True, "client_id": client_id, "conf": 0.7, "iou": 0.45}
    assert processor.frames == [
        {"client_id": client_id, "frame_data": "first-frame", "conf": 0.35, "iou": 0.45},
        {"client_id": client_id, "frame_data": "second-frame", "conf": 0.7, "iou": 0.45},
    ]
    assert processor.disconnect_calls == [client_id]


def test_websocket_stream_rejects_invalid_initial_threshold(monkeypatch) -> None:
    instances = _install_fake_stream_processor(monkeypatch)
    client = _client(DummyConfig({"model.path": "weights/default.pt"}))

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/detect/stream") as websocket:
            websocket.send_json({"conf": 1.5})
            websocket.receive_json()

    assert exc_info.value.code == 1008
    assert instances == []


def test_websocket_stream_reports_bad_frame_without_disconnect(monkeypatch) -> None:
    _install_fake_stream_processor(monkeypatch)
    client = _client(DummyConfig({"model.path": "weights/default.pt"}))

    with client.websocket_connect("/ws/detect/stream") as websocket:
        websocket.send_json({})
        websocket.send_json({"type": "frame", "frame": ""})
        response = websocket.receive_json()
        websocket.send_json({"type": "close"})

    assert response == {"success": False, "error": "frame must be a non-empty string"}


def test_websocket_stream_closes_when_websocket_support_is_disabled() -> None:
    client = _client(DummyConfig({"model.path": "weights/default.pt"}), websocket_available=False)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/detect/stream"):
            pass

    assert exc_info.value.code == 1003


def test_realtime_processor_connect_can_skip_accept() -> None:
    processor = RealtimeStreamProcessor.__new__(RealtimeStreamProcessor)
    processor.active_connections = {}
    processor.logger = logging.getLogger("test-realtime-stream-processor")
    websocket = FakeWebSocket()

    asyncio.run(processor.connect(websocket, "client-a", accept=False))

    assert websocket.accept_count == 0
    assert processor.active_connections == {"client-a": websocket}
