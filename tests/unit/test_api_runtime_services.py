import logging
import sys
import types

from yolov8.api.detection_service import DetectionService
from yolov8.api.runtime import ApiRuntime


class DummyConfig:
    def __init__(self, values=None):
        self._values = values or {}

    def get(self, key, default=None):
        return self._values.get(key, default)


def test_api_runtime_refresh_clears_cache_and_resets_semaphore():
    runtime = ApiRuntime(
        config=DummyConfig({"api.max_concurrent_requests": 3}),
        logger=logging.getLogger("test-api-runtime"),
        fastapi_available=False,
    )

    class FakeEngine:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    engine = FakeEngine()
    runtime.model_cache["weights.pt"] = engine
    runtime.current_model_path = "weights.pt"

    first_semaphore = runtime.get_detect_semaphore()
    runtime.refresh(clear_model_cache=True)
    second_semaphore = runtime.get_detect_semaphore()

    assert engine.closed is True
    assert runtime.model_cache == {}
    assert runtime.current_model_path is None
    assert first_semaphore is not second_semaphore


def test_detection_service_process_image_returns_structured_result():
    runtime = ApiRuntime(
        config=DummyConfig({"prediction.device": "cpu", "prediction.half_precision": False}),
        logger=logging.getLogger("test-api-detect"),
        fastapi_available=False,
    )
    runtime.current_model_path = "weights.pt"

    class FakeNp:
        uint8 = object()

        @staticmethod
        def frombuffer(data, _dtype):
            return data

    class FakeImage:
        shape = (32, 64, 3)

    class FakeCv2:
        IMREAD_COLOR = 1

        @staticmethod
        def imdecode(_data, _flag):
            return FakeImage()

    class FakeDet:
        class_id = 1
        class_name = "person"
        confidence = 0.9
        x1 = 1
        y1 = 2
        x2 = 11
        y2 = 22

    class FakeResult:
        detections = [FakeDet()]

    class FakeModel:
        def __init__(self):
            self.calls = []

        def predict(self, **kwargs):
            self.calls.append(kwargs)
            return FakeResult()

    service = DetectionService(
        runtime=runtime,
        logger=logging.getLogger("test-api-detect"),
        http_exception_cls=RuntimeError,
        inference_deps_available=True,
        cv2_module=FakeCv2,
        np_module=FakeNp,
    )

    model = FakeModel()
    result = service.process_image(b"fake-image", model, 0.31, 0.52, 736)

    assert result["success"] is True
    assert result["model_path"] == "weights.pt"
    assert result["image_size"] == (32, 64)
    assert result["detections"][0]["class_name"] == "person"
    assert model.calls[0]["conf"] == 0.31
    assert model.calls[0]["iou"] == 0.52
    assert model.calls[0]["imgsz"] == 736
    assert model.calls[0]["device"] == "cpu"


def test_detection_service_get_model_reuses_cached_engine(monkeypatch):
    runtime = ApiRuntime(
        config=DummyConfig(),
        logger=logging.getLogger("test-api-cache"),
        fastapi_available=False,
    )
    service = DetectionService(
        runtime=runtime,
        logger=logging.getLogger("test-api-cache"),
        http_exception_cls=RuntimeError,
        inference_deps_available=True,
        cv2_module=None,
        np_module=None,
    )

    fake_module = types.ModuleType("yolov8.core.inference.inference_engine")

    class FakeEngine:
        created = 0

        def __init__(self, _cfg):
            type(self).created += 1

        def load(self, path):
            self.path = path

    fake_module.InferenceEngine = FakeEngine
    monkeypatch.setitem(sys.modules, "yolov8.core.inference.inference_engine", fake_module)

    first = service.get_model("weights.pt")
    second = service.get_model("weights.pt")

    assert first is second
    assert runtime.current_model_path == "weights.pt"
    assert runtime.is_model_cached("weights.pt") is True
    assert FakeEngine.created == 1
