from __future__ import annotations

import asyncio
import base64
import logging
import sys
import threading
import types
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from yolov8.api.stream_routes import register_stream_routes
from yolov8.utils.api import realtime_stream_api
from yolov8.utils.api.realtime_stream_api import RealtimeStreamProcessor


class DummyConfig:
    def __init__(self, values=None):
        self.values = {
            "api.max_stream_frame_bytes": 1024,
            "api.stream_image_size": 640,
            "api.stream_idle_timeout_sec": 1.0,
            "api.stream_shutdown_timeout_sec": 1.0,
            "api.max_queue_requests": 10,
        }
        self.values.update(values or {})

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

    async def close(self):
        return None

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

    def factory(model_path, logger, **kwargs):
        processor = FakeProcessor(model_path, logger)
        processor.factory_kwargs = kwargs
        instances.append(processor)
        return processor

    fake_module.create_realtime_stream_processor = factory
    monkeypatch.setitem(
        sys.modules, "yolov8.utils.api.realtime_stream_api", fake_module
    )
    return instances


def _client(
    config=None,
    *,
    websocket_available=True,
    api_middleware=None,
    runtime=None,
    semaphore=None,
    check_oom_protection=None,
):
    app = FastAPI()
    deps = SimpleNamespace(
        logger=logging.getLogger("test-api-stream-routes"),
        get_config=lambda: config or DummyConfig(),
        websocket_available=websocket_available,
        get_api_middleware=lambda: api_middleware,
        runtime=runtime,
        get_detect_semaphore=lambda: semaphore,
        check_oom_protection=check_oom_protection or (lambda: None),
        get_model=lambda model_path: object(),
        process_image=lambda image, model, conf, iou, imgsz: {
            "success": True,
            "detections": [],
        },
    )
    register_stream_routes(app, deps)
    return TestClient(app)


def test_websocket_stream_processes_frames_with_configured_defaults(
    monkeypatch,
) -> None:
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
        {
            "client_id": client_id,
            "frame_data": "first-frame",
            "conf": 0.35,
            "iou": 0.45,
        },
        {
            "client_id": client_id,
            "frame_data": "second-frame",
            "conf": 0.7,
            "iou": 0.45,
        },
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
    client = _client(
        DummyConfig({"model.path": "weights/default.pt"}), websocket_available=False
    )

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/detect/stream"):
            pass

    assert exc_info.value.code == 1003


def test_realtime_processor_connect_can_skip_accept() -> None:
    processor = RealtimeStreamProcessor(
        "weights/shared.pt",
        config=DummyConfig(),
        model_loader=lambda _path: object(),
        release_model_on_close=False,
    )
    websocket = FakeWebSocket()

    asyncio.run(processor.connect(websocket, "client-a", accept=False))

    assert websocket.accept_count == 0
    assert processor.active_connections == {"client-a": websocket}
    asyncio.run(processor.close())


def test_realtime_processor_loads_shared_model_lazily_and_validates_base64() -> None:
    calls = []

    class SharedModel:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    model = SharedModel()

    def load_model(model_path):
        calls.append(("load", model_path))
        return model

    def process_image(image, loaded_model, conf, iou, imgsz):
        calls.append(
            (
                "process",
                image,
                loaded_model,
                conf,
                iou,
                imgsz,
            )
        )
        return {
            "success": True,
            "detections": [{"class_id": 1}],
        }

    processor = RealtimeStreamProcessor(
        "weights/shared.pt",
        config=DummyConfig(),
        model_loader=load_model,
        image_processor=process_image,
        release_model_on_close=False,
    )
    websocket = FakeWebSocket()
    asyncio.run(processor.connect(websocket, "client-a", accept=False))
    assert calls == []

    invalid = asyncio.run(
        processor.process_frame(
            "client-a",
            "not-base64!",
        )
    )
    assert invalid["success"] is False
    assert calls == []

    encoded = base64.b64encode(b"frame-bytes").decode("ascii")
    result = asyncio.run(
        processor.process_frame(
            "client-a",
            encoded,
            conf=0.3,
            iou=0.4,
        )
    )
    asyncio.run(processor.close())

    assert result == {
        "success": True,
        "detections": [{"class_id": 1}],
        "frame_count": 1,
    }
    assert calls == [
        ("load", "weights/shared.pt"),
        ("process", b"frame-bytes", model, 0.3, 0.4, 640),
    ]
    assert model.closed is False


def test_websocket_stream_rejects_non_finite_threshold(monkeypatch) -> None:
    instances = _install_fake_stream_processor(monkeypatch)
    client = _client(DummyConfig({"model.path": "weights/default.pt"}))

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/detect/stream") as websocket:
            websocket.send_json({"conf": "nan"})
            websocket.receive_json()

    assert exc_info.value.code == 1008
    assert instances == []


def test_websocket_stream_rejects_oversized_frame_before_processing(
    monkeypatch,
) -> None:
    instances = _install_fake_stream_processor(monkeypatch)
    client = _client(
        DummyConfig(
            {
                "model.path": "weights/default.pt",
                "api.max_stream_frame_bytes": 3,
            }
        )
    )

    with client.websocket_connect("/ws/detect/stream") as websocket:
        websocket.send_json({})
        websocket.send_json(
            {
                "type": "frame",
                "frame": base64.b64encode(b"four").decode("ascii"),
            }
        )
        response = websocket.receive_json()
        websocket.send_json({"type": "close"})

    assert response == {
        "success": False,
        "error": "frame exceeds the configured size limit",
    }
    assert instances[0].frames == []


def test_websocket_stream_requires_detection_permission(monkeypatch) -> None:
    instances = _install_fake_stream_processor(monkeypatch)

    class RejectingMiddleware:
        def check_auth(self, _request):
            return {"permissions": ["read"]}

        def check_permission(self, _auth_info, _permission):
            return False

        def get_client_identifier(self, _request):
            return "client"

        def check_rate_limit(self, _identifier):
            return True

    client = _client(
        DummyConfig({"model.path": "weights/default.pt"}),
        api_middleware=RejectingMiddleware(),
    )

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/detect/stream"):
            pass

    assert exc_info.value.code == 1008
    assert instances == []


def test_websocket_stream_uses_shared_inference_semaphore(monkeypatch) -> None:
    instances = _install_fake_stream_processor(monkeypatch)

    class Guard:
        def __init__(self):
            self.enter_count = 0
            self.exit_count = 0

        async def __aenter__(self):
            self.enter_count += 1

        async def __aexit__(self, _exc_type, _exc, _traceback):
            self.exit_count += 1

    guard = Guard()
    client = _client(
        DummyConfig({"model.path": "weights/default.pt"}),
        semaphore=guard,
    )

    with client.websocket_connect("/ws/detect/stream") as websocket:
        websocket.send_json({})
        websocket.send_json({"type": "frame", "frame": "frame"})
        assert websocket.receive_json()["success"] is True
        websocket.send_json({"type": "close"})

    assert guard.enter_count == 1
    assert guard.exit_count == 1
    assert len(instances[0].frames) == 1


def test_websocket_stream_rejects_frame_when_shared_queue_is_full(
    monkeypatch,
) -> None:
    instances = _install_fake_stream_processor(monkeypatch)

    class FullRuntime:
        def __init__(self):
            self.increment_count = 0
            self.decrement_count = 0

        def try_increment_detect_queue(self, _max_queue):
            self.increment_count += 1
            return False

        def decrement_detect_queue(self):
            self.decrement_count += 1

    runtime = FullRuntime()
    client = _client(
        DummyConfig({"model.path": "weights/default.pt"}),
        runtime=runtime,
    )

    with client.websocket_connect("/ws/detect/stream") as websocket:
        websocket.send_json({})
        websocket.send_json({"type": "frame", "frame": "frame"})
        response = websocket.receive_json()
        websocket.send_json({"type": "close"})

    assert response == {"success": False, "error": "inference queue is full"}
    assert runtime.increment_count == 1
    assert runtime.decrement_count == 0
    assert instances[0].frames == []


def test_realtime_processor_close_waits_for_inflight_model_use() -> None:
    entered = threading.Event()
    finish = threading.Event()
    released_during_processing = []

    class Model:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    model = Model()

    def process_image(_image, loaded_model, _conf, _iou, _imgsz):
        entered.set()
        assert finish.wait(2.0)
        released_during_processing.append(loaded_model.closed)
        return {"success": True, "detections": []}

    async def exercise():
        processor = RealtimeStreamProcessor(
            "weights/owned.pt",
            config=DummyConfig(),
            model_loader=lambda _path: model,
            image_processor=process_image,
            release_model_on_close=True,
        )
        await processor.connect(FakeWebSocket(), "client-a", accept=False)
        frame = base64.b64encode(b"frame").decode("ascii")
        processing = asyncio.create_task(processor.process_frame("client-a", frame))
        assert await asyncio.to_thread(entered.wait, 2.0)
        closing = asyncio.create_task(processor.close())
        await asyncio.sleep(0.02)
        assert model.closed is False
        finish.set()
        result = await processing
        await closing
        return processor, result

    processor, result = asyncio.run(exercise())

    assert released_during_processing == [False]
    assert model.closed is True
    assert result["success"] is True
    assert processor.get_statistics() == {
        "active_connections": 0,
        "total_frames_processed": 1,
        "inflight_frames": 0,
        "closed": True,
    }


def test_realtime_processor_defers_cleanup_after_shutdown_timeout() -> None:
    entered = threading.Event()
    finish = threading.Event()

    class Model:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    model = Model()

    def process_image(_image, _model, _conf, _iou, _imgsz):
        entered.set()
        assert finish.wait(2.0)
        return {"success": True, "detections": []}

    async def exercise():
        processor = RealtimeStreamProcessor(
            "weights/owned.pt",
            config=DummyConfig({"api.stream_shutdown_timeout_sec": 0.01}),
            model_loader=lambda _path: model,
            image_processor=process_image,
            release_model_on_close=True,
        )
        await processor.connect(FakeWebSocket(), "client-a", accept=False)
        frame = base64.b64encode(b"frame").decode("ascii")
        processing = asyncio.create_task(processor.process_frame("client-a", frame))
        assert await asyncio.to_thread(entered.wait, 2.0)
        await processor.close()
        assert model.closed is False
        finish.set()
        await processing

    asyncio.run(exercise())
    assert model.closed is True


def test_realtime_processor_hides_internal_failures_and_disconnects_failed_sender() -> (
    None
):
    class BrokenSender(FakeWebSocket):
        async def send_json(self, _result):
            raise ConnectionError("socket closed")

    def fail_processing(_image, _model, _conf, _iou, _imgsz):
        raise RuntimeError("secret model path")

    async def exercise():
        processor = RealtimeStreamProcessor(
            "weights/shared.pt",
            config=DummyConfig(),
            model_loader=lambda _path: object(),
            image_processor=fail_processing,
            release_model_on_close=False,
        )
        websocket = BrokenSender()
        await processor.connect(websocket, "client-a", accept=False)
        frame = base64.b64encode(b"frame").decode("ascii")
        result = await processor.process_frame("client-a", frame)
        await processor.send_result("client-a", result)
        statistics = processor.get_statistics()
        await processor.close()
        return result, statistics

    result, statistics = asyncio.run(exercise())

    assert result == {"success": False, "error": "stream frame processing failed"}
    assert statistics["active_connections"] == 0


def test_realtime_default_image_processor_decodes_real_jpeg() -> None:
    import cv2
    import numpy as np

    encoded_ok, encoded = cv2.imencode(
        ".jpg",
        np.full((12, 18, 3), 127, dtype=np.uint8),
    )
    assert encoded_ok is True
    calls = []
    detection = SimpleNamespace(
        class_id=2,
        class_name="part",
        confidence=0.875,
        x1=1,
        y1=2,
        x2=9,
        y2=10,
    )

    class Model:
        config = DummyConfig(
            {
                "prediction.device": "cpu",
                "prediction.half_precision": False,
            }
        )

        def predict(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(detections=[detection])

    result = realtime_stream_api._default_image_processor(
        encoded.tobytes(),
        Model(),
        0.3,
        0.4,
        320,
    )

    assert result == {
        "success": True,
        "detections": [
            {
                "class_id": 2,
                "class_name": "part",
                "confidence": 0.875,
                "bbox": [1.0, 2.0, 9.0, 10.0],
            }
        ],
    }
    assert calls[0]["image"].shape == (12, 18, 3)
    assert calls[0]["conf"] == 0.3
    assert calls[0]["iou"] == 0.4
    assert calls[0]["imgsz"] == 320
    assert calls[0]["device"] == "cpu"
    assert calls[0]["half"] is False

    with pytest.raises(ValueError, match="could not be decoded"):
        realtime_stream_api._default_image_processor(
            b"not-an-image",
            Model(),
            0.3,
            0.4,
            320,
        )


def test_realtime_default_model_loader_releases_partial_engine(
    monkeypatch,
) -> None:
    from yolov8.core.inference import inference_engine

    engines = []

    class Engine:
        def __init__(self, config):
            self.config = config
            self.closed = False
            engines.append(self)

        def load(self, model_path):
            if model_path == "broken.pt":
                raise RuntimeError("load failed")

        def close(self):
            self.closed = True

    monkeypatch.setattr(inference_engine, "InferenceEngine", Engine)
    config = DummyConfig()

    loaded = realtime_stream_api._default_model_loader("valid.pt", config)
    assert loaded is engines[0]
    assert loaded.closed is False

    with pytest.raises(RuntimeError, match="load failed"):
        realtime_stream_api._default_model_loader("broken.pt", config)
    assert engines[1].closed is True


def test_realtime_processor_cancellation_waits_for_worker_cleanup() -> None:
    entered = threading.Event()
    finish = threading.Event()

    class Model:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    model = Model()

    def process_image(_image, _model, _conf, _iou, _imgsz):
        entered.set()
        assert finish.wait(2.0)
        return {"success": True, "detections": []}

    async def exercise():
        processor = RealtimeStreamProcessor(
            "weights/owned.pt",
            config=DummyConfig(),
            model_loader=lambda _path: model,
            image_processor=process_image,
            release_model_on_close=True,
        )
        await processor.connect(FakeWebSocket(), "client-a", accept=False)
        frame = base64.b64encode(b"frame").decode("ascii")
        processing = asyncio.create_task(processor.process_frame("client-a", frame))
        assert await asyncio.to_thread(entered.wait, 2.0)
        processing.cancel()
        await asyncio.sleep(0.02)
        assert processing.done() is False
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await processing
        assert processor.get_statistics()["inflight_frames"] == 0
        await processor.close()

    asyncio.run(exercise())
    assert model.closed is True


@pytest.mark.parametrize("threshold", [True, "bad", float("nan"), -0.1, 1.1])
def test_realtime_processor_rejects_invalid_direct_thresholds(threshold) -> None:
    loads = []
    processor = RealtimeStreamProcessor(
        "weights/shared.pt",
        config=DummyConfig(),
        model_loader=lambda path: loads.append(path) or object(),
        release_model_on_close=False,
    )
    websocket = FakeWebSocket()
    asyncio.run(processor.connect(websocket, "client-a", accept=False))

    result = asyncio.run(
        processor.process_frame(
            "client-a",
            base64.b64encode(b"frame").decode("ascii"),
            conf=threshold,
        )
    )

    assert result["success"] is False
    assert loads == []
    asyncio.run(processor.close())


def test_realtime_processor_connection_and_output_contracts() -> None:
    async def exercise():
        processor = RealtimeStreamProcessor(
            "weights/shared.pt",
            config=DummyConfig(),
            model_loader=lambda _path: object(),
            image_processor=lambda *_args: [],
            release_model_on_close=False,
        )
        websocket = FakeWebSocket()
        await processor.connect(websocket, "client-a", accept=True)
        with pytest.raises(ValueError, match="already connected"):
            await processor.connect(websocket, "client-a", accept=False)
        disconnected = await processor.process_frame(
            "missing",
            base64.b64encode(b"frame").decode("ascii"),
        )
        malformed = await processor.process_frame(
            "client-a",
            base64.b64encode(b"frame").decode("ascii"),
        )
        await processor.send_result("missing", {"success": True})
        await processor.close()
        closed = await processor.process_frame(
            "client-a",
            base64.b64encode(b"frame").decode("ascii"),
        )
        with pytest.raises(RuntimeError, match="closed"):
            await processor.connect(FakeWebSocket(), "client-b", accept=False)
        await processor.close()
        return disconnected, malformed, closed, websocket

    disconnected, malformed, closed, websocket = asyncio.run(exercise())

    assert websocket.accept_count == 1
    assert disconnected == {
        "success": False,
        "error": "stream client is not connected",
    }
    assert malformed == {
        "success": False,
        "error": "stream frame processing failed",
    }
    assert closed == {"success": False, "error": "stream processor is closed"}


def test_websocket_stream_unlimited_queue_does_not_decrement_other_work(
    monkeypatch,
) -> None:
    _install_fake_stream_processor(monkeypatch)

    class Runtime:
        def __init__(self):
            self.detect_queue_count = 1
            self.increment_count = 0
            self.decrement_count = 0

        def try_increment_detect_queue(self, _max_queue):
            self.increment_count += 1
            self.detect_queue_count += 1
            return True

        def decrement_detect_queue(self):
            self.decrement_count += 1
            self.detect_queue_count -= 1

    runtime = Runtime()
    client = _client(
        DummyConfig(
            {
                "model.path": "weights/default.pt",
                "api.max_queue_requests": 0,
            }
        ),
        runtime=runtime,
    )

    with client.websocket_connect("/ws/detect/stream") as websocket:
        websocket.send_json({})
        websocket.send_json({"type": "frame", "frame": "frame"})
        assert websocket.receive_json()["success"] is True
        websocket.send_json({"type": "close"})

    assert runtime.increment_count == 0
    assert runtime.decrement_count == 0
    assert runtime.detect_queue_count == 1


def test_websocket_stream_resource_rejection_is_recoverable(monkeypatch) -> None:
    instances = _install_fake_stream_processor(monkeypatch)

    class Runtime:
        def __init__(self):
            self.queue_count = 0

        def try_increment_detect_queue(self, _max_queue):
            self.queue_count += 1
            return True

        def decrement_detect_queue(self):
            self.queue_count -= 1

    runtime = Runtime()
    client = _client(
        DummyConfig({"model.path": "weights/default.pt"}),
        runtime=runtime,
        check_oom_protection=lambda: (_ for _ in ()).throw(
            RuntimeError("low memory details")
        ),
    )

    with client.websocket_connect("/ws/detect/stream") as websocket:
        websocket.send_json({})
        websocket.send_json({"type": "frame", "frame": "frame"})
        response = websocket.receive_json()
        websocket.send_json({"type": "close"})

    assert response == {
        "success": False,
        "error": "inference service is temporarily unavailable",
    }
    assert runtime.queue_count == 0
    assert instances[0].frames == []


def test_websocket_stream_rejects_boolean_threshold(monkeypatch) -> None:
    instances = _install_fake_stream_processor(monkeypatch)
    client = _client(DummyConfig({"model.path": "weights/default.pt"}))

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/detect/stream") as websocket:
            websocket.send_json({"conf": True})
            websocket.receive_json()

    assert exc_info.value.code == 1008
    assert instances == []


def test_websocket_stream_recovers_from_message_protocol_errors(monkeypatch) -> None:
    instances = _install_fake_stream_processor(monkeypatch)
    client = _client(DummyConfig({"model.path": "weights/default.pt"}))

    with client.websocket_connect("/ws/detect/stream") as websocket:
        websocket.send_json({})
        websocket.send_json(["not", "an", "object"])
        assert websocket.receive_json() == {
            "success": False,
            "error": "stream message must be a JSON object",
        }
        websocket.send_json({"type": "config", "iou": False})
        assert websocket.receive_json() == {
            "success": False,
            "error": "iou must be a number between 0 and 1",
        }
        websocket.send_json({"type": "unknown"})
        assert websocket.receive_json() == {
            "success": False,
            "error": "unsupported message type",
        }
        websocket.send_json({"type": "close"})

    assert instances[0].frames == []


@pytest.mark.parametrize(
    ("initial_payload", "values"),
    [
        ([], {"model.path": "weights/default.pt"}),
        ({}, {}),
        ({"model_path": 123}, {"model.path": "weights/default.pt"}),
    ],
)
def test_websocket_stream_rejects_invalid_initial_config(
    monkeypatch,
    initial_payload,
    values,
) -> None:
    instances = _install_fake_stream_processor(monkeypatch)
    client = _client(DummyConfig(values))

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/detect/stream") as websocket:
            websocket.send_json(initial_payload)
            websocket.receive_json()

    assert exc_info.value.code == 1008
    assert instances == []


def test_websocket_stream_closes_idle_connection_and_cleans_processor(
    monkeypatch,
) -> None:
    instances = _install_fake_stream_processor(monkeypatch)
    client = _client(
        DummyConfig(
            {
                "model.path": "weights/default.pt",
                "api.stream_idle_timeout_sec": 0.1,
            }
        )
    )

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/detect/stream") as websocket:
            websocket.send_json({})
            websocket.send_json({"type": "frame", "frame": "frame"})
            assert websocket.receive_json()["success"] is True
            websocket.receive_json()

    assert exc_info.value.code == 1008
    processor = instances[0]
    assert processor.disconnect_calls == [processor.connect_calls[0][1]]


def test_websocket_stream_initial_config_timeout_is_policy_close(
    monkeypatch,
) -> None:
    instances = _install_fake_stream_processor(monkeypatch)
    client = _client(
        DummyConfig(
            {
                "model.path": "weights/default.pt",
                "api.stream_idle_timeout_sec": 0.01,
            }
        )
    )

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/detect/stream") as websocket:
            websocket.receive_json()

    assert exc_info.value.code == 1008
    assert instances == []


def test_websocket_stream_client_disconnect_runs_cleanup(monkeypatch) -> None:
    instances = _install_fake_stream_processor(monkeypatch)
    client = _client(DummyConfig({"model.path": "weights/default.pt"}))

    with client.websocket_connect("/ws/detect/stream") as websocket:
        websocket.send_json({})

    processor = instances[0]
    assert processor.disconnect_calls == [processor.connect_calls[0][1]]


def test_websocket_stream_applies_handshake_rate_limit(monkeypatch) -> None:
    instances = _install_fake_stream_processor(monkeypatch)
    calls = []

    class Middleware:
        def check_auth(self, _request):
            calls.append("auth")
            return {"permissions": ["detect"]}

        def check_permission(self, _auth_info, permission):
            calls.append(("permission", permission))
            return True

        def get_client_identifier(self, _request):
            calls.append("identifier")
            return "client"

        def check_rate_limit(self, identifier):
            calls.append(("rate", identifier))
            return False

    client = _client(
        DummyConfig({"model.path": "weights/default.pt"}),
        api_middleware=Middleware(),
    )

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/detect/stream"):
            pass

    assert exc_info.value.code == 1008
    assert calls == [
        "auth",
        ("permission", "detect"),
        "identifier",
        ("rate", "client"),
    ]
    assert instances == []


def test_websocket_stream_internal_factory_failure_closes_connection(
    monkeypatch,
) -> None:
    fake_module = types.ModuleType("yolov8.utils.api.realtime_stream_api")
    fake_module.create_realtime_stream_processor = lambda *_args, **_kwargs: (
        _ for _ in ()
    ).throw(RuntimeError("factory failed"))
    monkeypatch.setitem(
        sys.modules,
        "yolov8.utils.api.realtime_stream_api",
        fake_module,
    )
    client = _client(DummyConfig({"model.path": "weights/default.pt"}))

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/detect/stream") as websocket:
            websocket.send_json({})
            websocket.receive_json()

    assert exc_info.value.code == 1011


def test_realtime_helpers_validate_limits_and_release_fallbacks() -> None:
    positional_config = type(
        "PositionalConfig",
        (),
        {"get": lambda self, key, fallback: fallback},
    )()
    assert realtime_stream_api._config_get(positional_config, "missing", 3) == 3

    with pytest.raises(ValueError, match="positive integer"):
        realtime_stream_api._positive_config_int(DummyConfig({"bad": True}), "bad")
    for value in (True, None, float("inf"), 0):
        with pytest.raises(ValueError, match="positive number"):
            realtime_stream_api._positive_config_number(
                DummyConfig({"bad": value}),
                "bad",
            )

    with pytest.raises(ValueError, match="non-empty"):
        realtime_stream_api._decode_frame_data("", 4)
    with pytest.raises(ValueError, match="must not be empty"):
        realtime_stream_api._decode_frame_data("data:image/jpeg;base64,", 4)
    with pytest.raises(ValueError, match="size limit"):
        realtime_stream_api._decode_frame_data(
            base64.b64encode(b"way-too-large").decode("ascii"),
            2,
        )
    with pytest.raises(ValueError, match="size limit"):
        realtime_stream_api._decode_frame_data(
            base64.b64encode(b"ab").decode("ascii"),
            1,
        )

    calls = []
    realtime_stream_api._release_model(
        SimpleNamespace(cleanup=lambda: calls.append("cleanup"))
    )
    realtime_stream_api._release_model(
        SimpleNamespace(release=lambda: calls.append("release"))
    )
    assert calls == ["cleanup", "release"]


def test_realtime_processor_validates_construction_and_model_result_contracts() -> None:
    for model_path in ("", "   ", None):
        with pytest.raises(ValueError, match="model_path"):
            RealtimeStreamProcessor(model_path, config=DummyConfig())

    async def exercise(image_processor, model_loader=lambda _path: object()):
        processor = RealtimeStreamProcessor(
            "weights/shared.pt",
            config=DummyConfig(),
            model_loader=model_loader,
            image_processor=image_processor,
            release_model_on_close=False,
        )
        await processor.connect(FakeWebSocket(), "client-a", accept=False)
        result = await processor.process_frame(
            "client-a",
            base64.b64encode(b"frame").decode("ascii"),
        )
        await processor.close()
        return result

    invalid_success = asyncio.run(
        exercise(lambda *_args: {"success": "yes", "detections": []})
    )
    invalid_detections = asyncio.run(
        exercise(lambda *_args: {"success": True, "detections": "bad"})
    )
    missing_model = asyncio.run(
        exercise(
            lambda *_args: {"success": True, "detections": []},
            model_loader=lambda _path: None,
        )
    )

    expected = {"success": False, "error": "stream frame processing failed"}
    assert invalid_success == expected
    assert invalid_detections == expected
    assert missing_model == expected


def test_realtime_processor_connect_detects_close_during_accept() -> None:
    processor = RealtimeStreamProcessor(
        "weights/shared.pt",
        config=DummyConfig(),
        model_loader=lambda _path: object(),
        release_model_on_close=False,
    )

    class ClosingWebSocket(FakeWebSocket):
        async def accept(self):
            await super().accept()
            await processor.close()

    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(processor.connect(ClosingWebSocket(), "client-a"))
