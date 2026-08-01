import logging
import sys
import types
from types import SimpleNamespace

import pytest

from yolov8.api.detection_service import DetectionService
from yolov8.api.runtime import ApiRuntime
from yolov8.core.inference.backend_observability import (
    inactive_backend_observability_snapshot,
)


class DummyConfig:
    def __init__(self, values=None):
        self._values = values or {}

    def get(self, key, default=None):
        return self._values.get(key, default)


def _bootstrap_config(**overrides):
    values = {
        "api.auth_enabled": True,
        "api.auth_method": "api_key",
        "api.rate_limit_enabled": False,
        "api.bootstrap_key_id": "default",
        "api.bootstrap_key_env": "YOLOV8_API_KEY",
        "api.bootstrap_key_permissions": ["*"],
        "api.bootstrap_key_min_length": 32,
        "api.allow_ephemeral_bootstrap_key": True,
    }
    values.update(overrides)
    return DummyConfig(values)


class _BootstrapAuthenticator:
    auth_method = "api_key"

    def __init__(self):
        self.registered = []

    def create_api_key(self, key_id, permissions, expires_in=None):
        self.registered.append(("generated", key_id, permissions, expires_in))
        return "ephemeral-bootstrap-secret-0123456789"

    def register_api_key(
        self,
        key_id,
        api_key,
        permissions,
        expires_in=None,
    ):
        self.registered.append(("configured", key_id, api_key, permissions, expires_in))


def _bootstrap_runtime(config, logger):
    authenticator = _BootstrapAuthenticator()
    middleware = SimpleNamespace(auth_enabled=True, authenticator=authenticator)
    app = SimpleNamespace(state=SimpleNamespace())
    runtime = ApiRuntime(
        config=config,
        logger=logger,
        fastapi_available=True,
        app=app,
        create_api_middleware=lambda **_kwargs: middleware,
        auth_method_enum=SimpleNamespace(
            API_KEY="api_key",
            JWT="jwt",
            SESSION="session",
            NONE="none",
        ),
    )
    return runtime, authenticator


def test_api_runtime_keeps_generated_bootstrap_key_out_of_logs(
    monkeypatch,
    caplog,
):
    monkeypatch.delenv("YOLOV8_API_KEY", raising=False)
    logger = logging.getLogger("test-api-bootstrap-generated")
    runtime, authenticator = _bootstrap_runtime(_bootstrap_config(), logger)

    with caplog.at_level("INFO", logger=logger.name):
        runtime.refresh()

    bootstrap_key = runtime.consume_bootstrap_api_key()
    assert bootstrap_key == "ephemeral-bootstrap-secret-0123456789"
    assert runtime.consume_bootstrap_api_key() is None
    assert authenticator.registered == [("generated", "default", ["*"], None)]
    assert bootstrap_key not in caplog.text
    assert ApiRuntime._key_fingerprint(bootstrap_key) in caplog.text


def test_api_runtime_registers_bootstrap_key_from_configured_environment(
    monkeypatch,
    caplog,
):
    configured_key = "configured-bootstrap-secret-0123456789"
    monkeypatch.setenv("YOLOV8_API_KEY", configured_key)
    logger = logging.getLogger("test-api-bootstrap-configured")
    runtime, authenticator = _bootstrap_runtime(_bootstrap_config(), logger)

    with caplog.at_level("INFO", logger=logger.name):
        runtime.refresh()

    assert runtime.consume_bootstrap_api_key() is None
    assert authenticator.registered == [
        ("configured", "default", configured_key, ["*"], None)
    ]
    assert configured_key not in caplog.text
    assert ApiRuntime._key_fingerprint(configured_key) in caplog.text


def test_api_runtime_can_require_explicit_bootstrap_environment(monkeypatch):
    monkeypatch.delenv("YOLOV8_API_KEY", raising=False)
    runtime, _authenticator = _bootstrap_runtime(
        _bootstrap_config(**{"api.allow_ephemeral_bootstrap_key": False}),
        logging.getLogger("test-api-bootstrap-required"),
    )

    with pytest.raises(RuntimeError, match="YOLOV8_API_KEY"):
        runtime.refresh()


def test_api_runtime_rejects_bootstrap_environment_with_surrounding_whitespace(
    monkeypatch,
):
    monkeypatch.setenv(
        "YOLOV8_API_KEY",
        " configured-bootstrap-secret-0123456789 ",
    )
    runtime, _authenticator = _bootstrap_runtime(
        _bootstrap_config(),
        logging.getLogger("test-api-bootstrap-whitespace"),
    )

    with pytest.raises(ValueError, match="whitespace"):
        runtime.refresh()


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


def test_api_runtime_reports_unique_cached_emergency_backend_status():
    runtime = ApiRuntime(
        config=DummyConfig(),
        logger=logging.getLogger("test-api-runtime-backend-status"),
        fastapi_available=False,
    )
    engine = SimpleNamespace(
        active_backend="openvino",
        active_backend_device="cpu",
        active_model_path="assets/model_openvino",
        backend_policy_status=SimpleNamespace(
            candidate=SimpleNamespace(
                backend="openvino",
                device="cpu",
                artifact="assets/model_openvino",
                admission="emergency",
                acceptance="failed",
            ),
            degraded=True,
        ),
    )
    runtime.model_cache["configured.pt"] = engine
    runtime.model_cache["assets/model_openvino"] = engine

    statuses = runtime.cached_backend_statuses()

    assert statuses == [
        {
            "backend": "openvino",
            "device": "cpu",
            "model_path": "assets/model_openvino",
            "admission": "emergency",
            "acceptance": "failed",
            "degraded": True,
            "policy_managed": True,
            "recovery": {
                "enabled": False,
                "state": "unavailable",
                "attempt_count": 0,
                "consecutive_failures": 0,
                "last_attempt_at": "",
                "next_attempt_at": "",
                "last_error": "",
                "recovered_at": "",
            },
            "observability": inactive_backend_observability_snapshot(
                state="unavailable"
            ),
        }
    ]


def test_detection_service_process_image_returns_structured_result():
    runtime = ApiRuntime(
        config=DummyConfig(
            {
                "prediction.device": "cpu",
                "prediction.half_precision": False,
                "api.max_detection_upload_bytes": 1024,
            }
        ),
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
            self.active_backend = "openvino"
            self.active_backend_device = "cpu"
            self.active_model_path = "assets/model_openvino"
            self.backend_policy_status = SimpleNamespace(
                candidate=SimpleNamespace(
                    backend="openvino",
                    device="cpu",
                    artifact="assets/model_openvino",
                    admission="emergency",
                    acceptance="failed",
                ),
                degraded=True,
            )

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
    assert result["backend_status"]["degraded"] is True
    assert result["backend_status"]["admission"] == "emergency"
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
    monkeypatch.setitem(
        sys.modules, "yolov8.core.inference.inference_engine", fake_module
    )

    first = service.get_model("weights.pt")
    second = service.get_model("weights.pt")

    assert first is second
    assert runtime.current_model_path == "weights.pt"
    assert runtime.is_model_cached("weights.pt") is True
    assert FakeEngine.created == 1


def test_detection_service_default_model_uses_backend_policy_and_selected_cache_key(
    monkeypatch,
):
    runtime = ApiRuntime(
        config=DummyConfig(
            {"prediction.model_path": "weights/configured.pt"}
        ),
        logger=logging.getLogger("test-api-default-backend-policy"),
        fastapi_available=False,
    )
    service = DetectionService(
        runtime=runtime,
        logger=logging.getLogger("test-api-default-backend-policy"),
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
            self.active_model_path = "artifacts/selected.engine"
            self.active_backend = "tensorrt"
            self.active_backend_device = "cuda:0"

        def load(self, path):
            self.loaded_path = path

    fake_module.InferenceEngine = FakeEngine
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.inference.inference_engine",
        fake_module,
    )

    first = service.get_model()
    second = service.get_model()

    assert first is second
    assert first.loaded_path is None
    assert runtime.current_model_path == "artifacts/selected.engine"
    assert list(runtime.model_cache) == ["artifacts/selected.engine"]
    assert FakeEngine.created == 1


def test_detection_service_releases_partially_loaded_engine(monkeypatch):
    runtime = ApiRuntime(
        config=DummyConfig(),
        logger=logging.getLogger("test-api-load-failure"),
        fastapi_available=False,
    )
    service = DetectionService(
        runtime=runtime,
        logger=logging.getLogger("test-api-load-failure"),
        http_exception_cls=RuntimeError,
        inference_deps_available=True,
        cv2_module=None,
        np_module=None,
    )
    fake_module = types.ModuleType("yolov8.core.inference.inference_engine")

    class FakeEngine:
        instance = None

        def __init__(self, _cfg):
            self.closed = False
            type(self).instance = self

        def load(self, _path):
            raise OSError("broken weights")

        def close(self):
            self.closed = True

    fake_module.InferenceEngine = FakeEngine
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.inference.inference_engine",
        fake_module,
    )

    with pytest.raises(RuntimeError, match="模型加载失败"):
        service.get_model("broken.pt")

    assert FakeEngine.instance is not None
    assert FakeEngine.instance.closed is True
    assert runtime.model_cache == {}


def test_detection_service_reports_path_for_the_model_being_used():
    config = DummyConfig(
        {
            "prediction.device": "cpu",
            "prediction.half_precision": False,
            "api.max_detection_upload_bytes": 1024,
        }
    )
    runtime = ApiRuntime(
        config=config,
        logger=logging.getLogger("test-api-model-identity"),
        fastapi_available=False,
    )

    class FakeNp:
        uint8 = object()

        @staticmethod
        def frombuffer(data, _dtype):
            return data

    class FakeImage:
        shape = (16, 24, 3)

    class FakeCv2:
        IMREAD_COLOR = 1

        @staticmethod
        def imdecode(_data, _flag):
            return FakeImage()

    class FakeModel:
        def predict(self, **_kwargs):
            return SimpleNamespace(detections=[])

    model_a = FakeModel()
    model_b = FakeModel()
    runtime.model_cache.update(
        {
            "a.pt": model_a,
            "b.pt": model_b,
        }
    )
    runtime.current_model_path = "b.pt"
    service = DetectionService(
        runtime=runtime,
        logger=logging.getLogger("test-api-model-identity"),
        http_exception_cls=RuntimeError,
        inference_deps_available=True,
        cv2_module=FakeCv2,
        np_module=FakeNp,
    )

    result = service.process_image(
        b"image",
        model_a,
        0.25,
        0.45,
        640,
    )

    assert result["model_path"] == "a.pt"


def test_detection_service_stops_plugins_after_processing_failure(monkeypatch):
    config = DummyConfig(
        {
            "prediction.device": "cpu",
            "prediction.half_precision": False,
            "api.max_detection_upload_bytes": 1024,
            "plugins.ocr.enabled": True,
            "plugins.anomaly_detector.enabled": True,
            "plugins.anomaly_detector.roi_classes": [],
        }
    )
    runtime = ApiRuntime(
        config=config,
        logger=logging.getLogger("test-api-plugin-cleanup"),
        fastapi_available=False,
    )

    class FakeNp:
        uint8 = object()

        @staticmethod
        def frombuffer(data, _dtype):
            return data

    class FakeImage:
        shape = (16, 24, 3)

    class FakeCv2:
        IMREAD_COLOR = 1

        @staticmethod
        def imdecode(_data, _flag):
            return FakeImage()

    class FakeModel:
        def predict(self, **_kwargs):
            return SimpleNamespace(detections=[])

    class FailingOcr:
        instances = []

        def __init__(self, _config):
            self.stopped = False
            type(self).instances.append(self)

        def start(self):
            return None

        def recognize(self, _image, _detections):
            raise RuntimeError("ocr failed")

        def stop(self):
            self.stopped = True

    class FailingAnomaly:
        instances = []

        def __init__(self, _config):
            self.stopped = False
            type(self).instances.append(self)

        def start(self):
            return None

        def detect(self, _image):
            raise RuntimeError("anomaly failed")

        def stop(self):
            self.stopped = True

    ocr_module = types.ModuleType("yolov8.plugins.ocr_engine")
    ocr_module.OCRPlugin = FailingOcr
    anomaly_module = types.ModuleType("yolov8.plugins.anomaly_detector")
    anomaly_module.AnomalyDetectorPlugin = FailingAnomaly
    monkeypatch.setitem(
        sys.modules,
        "yolov8.plugins.ocr_engine",
        ocr_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "yolov8.plugins.anomaly_detector",
        anomaly_module,
    )
    service = DetectionService(
        runtime=runtime,
        logger=logging.getLogger("test-api-plugin-cleanup"),
        http_exception_cls=RuntimeError,
        inference_deps_available=True,
        cv2_module=FakeCv2,
        np_module=FakeNp,
    )

    result = service.process_image(
        b"image",
        FakeModel(),
        0.25,
        0.45,
        640,
    )

    assert result["success"] is True
    assert FailingOcr.instances[0].stopped is True
    assert FailingAnomaly.instances[0].stopped is True
