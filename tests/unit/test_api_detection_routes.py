from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel
import pytest

from yolov8.api import detection_routes, upload_persistence
from yolov8.api.detection_routes import register_detection_routes


class DetectionResponse(BaseModel):
    success: bool
    detections: list[dict[str, Any]]
    processing_time: float
    model_path: str
    image_size: tuple


class DummyConfig:
    def __init__(self, values=None):
        self.values = {
            "api.max_detection_upload_bytes": 1024,
            "api.detection_upload_chunk_bytes": 4,
            "api.max_detection_batch_files": 4,
            "api.max_queue_requests": 10,
            "filesystem_persistence.retry_attempts": 2,
            "filesystem_persistence.retry_delay_seconds": 0,
        }
        self.values.update(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


class DummySemaphore:
    def __init__(self):
        self.enter_count = 0
        self.exit_count = 0

    async def __aenter__(self):
        self.enter_count += 1
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.exit_count += 1
        return False


class FakePredictor:
    def __init__(self):
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [SimpleNamespace(save_dir=Path("runs/video"))]


class FakeModel:
    def __init__(self):
        self.model = FakePredictor()

    def predict_raw(self, **kwargs):
        return self.model.predict(**kwargs)


def _client(config=None):
    app = FastAPI()

    class DummyRuntime:
        def __init__(self):
            self.detect_queue_count = 0

        def try_increment_detect_queue(self, max_queue: int) -> bool:
            if self.detect_queue_count >= max_queue:
                return False
            self.detect_queue_count += 1
            return True

        def decrement_detect_queue(self) -> int:
            if self.detect_queue_count > 0:
                self.detect_queue_count -= 1
            return self.detect_queue_count

        def get_detect_queue_count(self) -> int:
            return self.detect_queue_count

    runtime_inst = DummyRuntime()
    state = SimpleNamespace(
        semaphore=DummySemaphore(),
        process_calls=[],
        get_model_calls=[],
        oom_checks=0,
        model=FakeModel(),
        inference_param_calls=[],
        runtime=runtime_inst,
    )

    def process_image(image_data, model, conf, iou, imgsz):
        state.process_calls.append(
            {
                "image_data": image_data,
                "model": model,
                "conf": conf,
                "iou": iou,
                "imgsz": imgsz,
            }
        )
        return {
            "success": True,
            "detections": [],
            "processing_time": 0.01,
            "model_path": "weights/demo.pt",
            "image_size": (32, 32),
        }

    def get_model(model_path=None):
        state.get_model_calls.append(model_path)
        return state.model

    def check_oom_protection():
        state.oom_checks += 1

    def build_inference_params(cfg, *, conf, iou):
        state.inference_param_calls.append((cfg, conf, iou))
        return {
            "conf": conf,
            "iou": iou,
            "imgsz": 640,
            "device": "cpu",
            "half": False,
        }

    deps = SimpleNamespace(
        logger=logging.getLogger("test-api-detection-routes"),
        detection_response_model=DetectionResponse,
        get_config=lambda: config or DummyConfig(),
        get_detect_semaphore=lambda: state.semaphore,
        get_model=get_model,
        process_image=process_image,
        check_oom_protection=check_oom_protection,
        build_inference_params=build_inference_params,
        get_api_middleware=lambda: None,
        runtime=runtime_inst,
    )
    register_detection_routes(app, deps)
    return TestClient(app), state


def test_base64_detection_decodes_data_url_and_uses_validated_params() -> None:
    client, state = _client()
    encoded = base64.b64encode(b"image-bytes").decode("ascii")

    response = client.post(
        "/api/v1/detect/image/base64",
        json={
            "image": f"data:image/jpeg;base64,{encoded}",
            "model_path": "weights/custom.pt",
            "conf": 0.3,
            "iou": 0.4,
            "imgsz": 320,
        },
    )

    assert response.status_code == 200
    assert state.oom_checks == 1
    assert state.semaphore.enter_count == 1
    assert state.get_model_calls == ["weights/custom.pt"]
    assert state.process_calls[0]["image_data"] == b"image-bytes"
    assert state.process_calls[0]["conf"] == 0.3
    assert state.process_calls[0]["iou"] == 0.4
    assert state.process_calls[0]["imgsz"] == 320


def test_base64_detection_rejects_invalid_base64_before_processing() -> None:
    client, state = _client()

    response = client.post(
        "/api/v1/detect/image/base64",
        json={"image": "not-valid-@@@"},
    )

    assert response.status_code == 400
    assert state.oom_checks == 0
    assert state.process_calls == []


def test_base64_detection_rejects_encoded_payload_before_decoding() -> None:
    client, state = _client(DummyConfig({"api.max_detection_upload_bytes": 3}))

    response = client.post(
        "/api/v1/detect/image/base64",
        json={"image": "A" * 8},
    )

    assert response.status_code == 413
    assert state.oom_checks == 0
    assert state.process_calls == []


def test_limited_upload_reader_never_requests_unbounded_read() -> None:
    class TrackingUpload:
        def __init__(self, data):
            self.data = data
            self.read_sizes = []

        async def read(self, size):
            self.read_sizes.append(size)
            chunk, self.data = self.data[:size], self.data[size:]
            return chunk

    upload = TrackingUpload(b"abcdefgh")
    result = asyncio.run(
        detection_routes._read_upload_limited(
            upload,
            max_bytes=8,
            chunk_bytes=3,
            name="image",
        )
    )

    assert result == b"abcdefgh"
    assert upload.read_sizes == [3, 3, 3, 3]

    oversized = TrackingUpload(b"abcdefghi")
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            detection_routes._read_upload_limited(
                oversized,
                max_bytes=8,
                chunk_bytes=3,
                name="image",
            )
        )
    assert exc_info.value.status_code == 413


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("conf", True),
        ("iou", "nan"),
        ("iou", False),
        ("imgsz", True),
        ("imgsz", 1.5),
    ],
)
def test_base64_detection_rejects_non_finite_and_non_integer_parameters(
    field,
    value,
) -> None:
    client, state = _client()
    payload = {
        "image": base64.b64encode(b"image-bytes").decode("ascii"),
        field: value,
    }

    response = client.post("/api/v1/detect/image/base64", json=payload)

    assert response.status_code == 400
    assert state.oom_checks == 0
    assert state.process_calls == []


def test_image_detection_rejects_nan_query_parameter() -> None:
    client, state = _client()

    response = client.post(
        "/api/v1/detect/image?conf=nan",
        files={"file": ("demo.jpg", b"image-bytes", "image/jpeg")},
    )

    assert response.status_code == 400
    assert state.oom_checks == 0
    assert state.process_calls == []


def test_image_detection_rejects_payload_over_configured_limit() -> None:
    client, state = _client(DummyConfig({"api.max_detection_upload_bytes": 3}))

    response = client.post(
        "/api/v1/detect/image",
        files={"file": ("demo.jpg", b"1234", "image/jpeg")},
    )

    assert response.status_code == 413
    assert state.process_calls == []
    assert state.get_model_calls == []


def test_video_upload_limit_retries_temporary_cleanup_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    client, _state = _client(DummyConfig({"api.max_detection_upload_bytes": 3}))
    real_unlink = Path.unlink
    attempts = 0

    def create_in_test_directory(**kwargs):
        return upload_persistence.create_temporary_upload(
            **kwargs,
            directory=tmp_path,
        )

    def transient_unlink(self, *args, **kwargs):
        nonlocal attempts
        if self.parent == tmp_path:
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated cleanup conflict")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(
        detection_routes,
        "create_temporary_upload",
        create_in_test_directory,
    )
    monkeypatch.setattr(Path, "unlink", transient_unlink)

    response = client.post(
        "/api/v1/detect/video",
        files={"file": ("demo.mp4", b"1234", "video/mp4")},
    )

    assert response.status_code == 413
    assert attempts == 2
    assert list(tmp_path.iterdir()) == []


def test_batch_detection_reports_per_file_size_errors() -> None:
    client, state = _client(DummyConfig({"api.max_detection_upload_bytes": 3}))

    response = client.post(
        "/api/v1/detect/batch",
        files=[
            ("files", ("ok.jpg", b"123", "image/jpeg")),
            ("files", ("large.jpg", b"1234", "image/jpeg")),
        ],
    )

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 2
    assert data["results"][0]["success"] is True
    assert data["results"][0]["filename"] == "ok.jpg"
    assert data["results"][1]["success"] is False
    assert data["results"][1]["filename"] == "large.jpg"
    assert len(state.process_calls) == 1


def test_batch_detection_rejects_too_many_files_before_loading_model() -> None:
    client, state = _client(DummyConfig({"api.max_detection_batch_files": 2}))

    response = client.post(
        "/api/v1/detect/batch",
        files=[
            ("files", ("a.jpg", b"a", "image/jpeg")),
            ("files", ("b.jpg", b"b", "image/jpeg")),
            ("files", ("c.jpg", b"c", "image/jpeg")),
        ],
    )

    assert response.status_code == 413
    assert state.get_model_calls == []
    assert state.process_calls == []


def test_video_detection_uses_threaded_predict_and_cleans_temp_file() -> None:
    client, state = _client()

    response = client.post(
        "/api/v1/detect/video?conf=0.6&iou=0.2",
        files={"file": ("clip.mp4", b"video-bytes", "video/mp4")},
    )

    assert response.status_code == 200
    assert response.json()["results_path"] == "runs\\video"
    assert state.oom_checks == 1
    assert state.inference_param_calls[0][1:] == (0.6, 0.2)
    predict_call = state.model.model.calls[0]
    assert predict_call["conf"] == 0.6
    assert predict_call["iou"] == 0.2
    assert predict_call["save"] is True
    assert not Path(predict_call["source"]).exists()


def test_empty_video_is_rejected_before_model_loading(tmp_path, monkeypatch) -> None:
    client, state = _client()

    def create_in_test_directory(**kwargs):
        return upload_persistence.create_temporary_upload(
            **kwargs,
            directory=tmp_path,
        )

    monkeypatch.setattr(
        detection_routes,
        "create_temporary_upload",
        create_in_test_directory,
    )

    response = client.post(
        "/api/v1/detect/video",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )

    assert response.status_code == 400
    assert state.get_model_calls == []
    assert state.model.model.calls == []
    assert list(tmp_path.iterdir()) == []


def test_api_detection_routes_circuit_breaker_503() -> None:
    # 设置最大排队限制为 1
    client, state = _client(DummyConfig({"api.max_queue_requests": 1}))

    # 模拟排队已满
    state.runtime.detect_queue_count = 1

    response = client.post(
        "/api/v1/detect/image",
        files={"file": ("demo.jpg", b"123", "image/jpeg")},
    )

    # 应该返回 503
    assert response.status_code == 503


def test_unlimited_queue_preserves_other_requests_across_all_endpoints() -> None:
    client, state = _client(DummyConfig({"api.max_queue_requests": 0}))
    state.runtime.detect_queue_count = 1
    encoded = base64.b64encode(b"image-bytes").decode("ascii")

    responses = [
        client.post(
            "/api/v1/detect/image",
            files={"file": ("demo.jpg", b"image-bytes", "image/jpeg")},
        ),
        client.post(
            "/api/v1/detect/image/base64",
            json={"image": encoded},
        ),
        client.post(
            "/api/v1/detect/batch",
            files=[("files", ("demo.jpg", b"image-bytes", "image/jpeg"))],
        ),
        client.post(
            "/api/v1/detect/video",
            files={"file": ("demo.mp4", b"video-bytes", "video/mp4")},
        ),
    ]

    assert [response.status_code for response in responses] == [200, 200, 200, 200]
    assert state.runtime.detect_queue_count == 1
