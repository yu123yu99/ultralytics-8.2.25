import sys
import types
import builtins

import numpy as np

import yolov8.utils as utils_module
from yolov8.core.experimental import resource_arbiter
from yolov8.data.annotation_helper import AnnotationHelper
from yolov8.data.quality_checker import DatasetQualityChecker
from yolov8.utils.api import web_mirror
from yolov8.utils.data.input_validator import InputValidator
from yolov8.utils.detection_history import DetectionHistory
from yolov8.utils.detection_recorder_storage import DetectionRecorderStorageMixin
from yolov8.utils.vision.vision_blackbox import VisionBlackbox
from yolov8.vlm import vlm_schema, warmup


class _FakeLogger:
    def __init__(self):
        self.debug_calls = []
        self.info_calls = []
        self.warning_calls = []

    def debug(self, message, *args, **kwargs):
        self.debug_calls.append((message, args, kwargs))

    def info(self, message, *args, **kwargs):
        self.info_calls.append((message, args, kwargs))

    def warning(self, message, *args, **kwargs):
        self.warning_calls.append((message, args, kwargs))


def test_vlm_schema_logs_structured_parse_failure(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(vlm_schema, "logger", fake_logger)

    result = vlm_schema.VLMSchemaManager.parse_response(vlm_schema.AlertAnalysis, "prefix {bad-json} suffix")

    assert result is None
    assert any("Structured VLM response parse failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_warmup_decorator_logs_failed_warmup_iteration(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(warmup, "logger", fake_logger)
    calls = {"count": 0}

    @warmup.warmup_decorator(iterations=2)
    def _model(_self):
        calls["count"] += 1
        if calls["count"] <= 2:
            raise RuntimeError("warmup failed")
        return "ok"

    assert _model(object()) == "ok"
    assert any("Model warmup iteration failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_web_mirror_logs_queue_drop_failure(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(web_mirror, "logger", fake_logger)

    class _BrokenQueue:
        def full(self):
            return True

        def get_nowait(self):
            raise RuntimeError("queue unavailable")

        def put(self, _frame):
            return None

    server = object.__new__(web_mirror.WebMirrorServer)
    server.frame_queue = _BrokenQueue()
    server.socketio = None

    server.push_frame(object())

    assert any("frame queue drop failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_web_mirror_runtime_status_uses_logger_instead_of_print(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(web_mirror, "logger", fake_logger)
    monkeypatch.setattr(web_mirror, "HAS_SOCKETIO", False)
    monkeypatch.setattr(builtins, "print", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("print called")))

    server = web_mirror.WebMirrorServer(port=5050)
    server._on_connect()
    server._on_control_signal({"action": "pause"})

    assert any("flask-socketio or eventlet missing" in call[0] for call in fake_logger.warning_calls)
    assert any("Handshake success" in call[0] for call in fake_logger.info_calls)
    assert any("Signal received" in call[0] for call in fake_logger.info_calls)


def test_resource_arbiter_logs_offload_failure(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(resource_arbiter, "logger", fake_logger)
    monkeypatch.setitem(
        sys.modules,
        "yolov8.core.cluster_manager",
        types.SimpleNamespace(
            cluster_manager=types.SimpleNamespace(
                running=True,
                request_offload=lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("offload failed")),
            )
        ),
    )

    arbiter = resource_arbiter.ResourceArbiter()
    arbiter.tasks["low"] = {"priority": 1}
    arbiter._try_cluster_offload()

    assert any("Resource offload request failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_resource_arbiter_status_uses_logger_instead_of_print(monkeypatch):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(resource_arbiter, "logger", fake_logger)
    monkeypatch.setattr(resource_arbiter.event_bus, "publish", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(builtins, "print", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("print called")))

    arbiter = resource_arbiter.ResourceArbiter()
    arbiter.register_task("camera-a", priority=1, target_fps=30.0)
    arbiter._apply_throttling()

    assert any("registered" in call[0] for call in fake_logger.info_calls)
    assert any("Throttling task" in call[0] for call in fake_logger.warning_calls)


def test_vision_blackbox_uses_logger_for_runtime_messages(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(builtins, "print", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("print called")))
    monkeypatch.setattr(
        "yolov8.utils.vision.vision_blackbox.cv2.imencode",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("encode failed")),
    )

    box = VisionBlackbox(output_dir=str(tmp_path), logger_override=fake_logger)
    box.record_frame(np.zeros((2, 2, 3), dtype=np.uint8))

    assert any("Shield active" in call[0] for call in fake_logger.info_calls)
    assert any("frame encode failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_annotation_and_quality_stats_log_bad_label_files(tmp_path):
    fake_logger = _FakeLogger()
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "bad.txt").write_text("x 0 0 1 1\n", encoding="utf-8")

    helper = AnnotationHelper(images_dir=str(tmp_path), labels_dir=str(labels_dir), logger=fake_logger)
    checker = DatasetQualityChecker(images_dir=str(tmp_path), labels_dir=str(labels_dir), logger=fake_logger)

    helper.get_annotation_statistics()
    checker._check_class_distribution()

    messages = [call[0] for call in fake_logger.debug_calls]
    assert any("Annotation statistics read failed" in message for message in messages)
    assert any("Class distribution read failed" in message for message in messages)
    assert all(call[2].get("exc_info") is True for call in fake_logger.debug_calls)


def test_detection_history_and_storage_log_recoverable_failures():
    fake_logger = _FakeLogger()

    history = object.__new__(DetectionHistory)
    history.history = [{"timestamp": object()}]
    history.logger = fake_logger

    class _BrokenConnection:
        def close(self):
            raise RuntimeError("close failed")

    storage = object.__new__(DetectionRecorderStorageMixin)
    storage._connection_pool = [_BrokenConnection()]
    storage.logger = fake_logger

    assert DetectionHistory._find_record_index(history, 1.0) is None
    DetectionRecorderStorageMixin._close_all_connections(storage)

    messages = [call[0] for call in fake_logger.debug_calls]
    assert any("Detection history lookup failed" in message for message in messages)
    assert any("Detection recorder connection close failed" in message for message in messages)
    assert all(call[2].get("exc_info") is True for call in fake_logger.debug_calls)


def test_input_validator_logs_image_range_probe_failure(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    image_path = tmp_path / "image.jpg"
    image_path.write_bytes(b"fake image")

    validator = InputValidator(logger=fake_logger)
    validator._magic = None
    monkeypatch.setattr("yolov8.utils.data.input_validator.cv2.imread", lambda _path: np.zeros((4, 4, 3), dtype=np.uint8))
    monkeypatch.setattr(
        "yolov8.utils.data.input_validator.np.max",
        lambda _img: (_ for _ in ()).throw(RuntimeError("range failed")),
    )

    assert validator.validate_image_file(image_path)[0] is True
    assert any("Image range validation skipped" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True


def test_utils_module_cache_load_failure_is_logged(monkeypatch, tmp_path):
    fake_logger = _FakeLogger()
    monkeypatch.setattr(utils_module, "logger", fake_logger)
    cache_dir = tmp_path / ".yolov8" / "cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "module_stats.json").write_text("{bad-json", encoding="utf-8")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

    assert utils_module.load_module_cache() == {}
    assert any("Module cache load failed" in call[0] for call in fake_logger.debug_calls)
    assert fake_logger.debug_calls[-1][2].get("exc_info") is True
