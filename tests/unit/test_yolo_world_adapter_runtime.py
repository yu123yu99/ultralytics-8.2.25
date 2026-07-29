from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import yolov8.models.open_vocab.yolo_world_adapter as adapter_module
from yolov8.models.open_vocab.yolo_world_adapter import OpenVocabDetector
from yolov8.models.open_vocab.yolo_world_adapter_config import (
    CONFIG_PREFIX,
    OpenVocabSettings,
)
from yolov8.models.open_vocab.yolo_world_adapter_results import (
    DetectionResult,
    match_prompt,
    parse_vlm_response,
    parse_yolo_results,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)
BASE_CONFIG = {
    CONFIG_PREFIX: {
        "world_weights": "yolov8/weights/yolov8s-world.pt",
        "fallback_weights": "yolov8/weights/yolov8n.pt",
        "max_prompts": 64,
        "vlm_max_tokens": 1024,
        "allow_vlm_fallback": True,
        "fallback_on_inference_error": True,
        "confidence": 0.25,
        "iou": 0.45,
        "image_size": 640,
        "device": "cpu",
        "half": False,
    }
}


def config(**overrides):
    open_vocab = {**BASE_CONFIG[CONFIG_PREFIX]}
    for key, value in overrides.items():
        if key.startswith("prediction__"):
            legacy_name = key.removeprefix("prediction__")
            target_name = {
                "conf": "confidence",
                "imgsz": "image_size",
                "half_precision": "half",
            }.get(legacy_name, legacy_name)
            open_vocab[target_name] = value
        else:
            open_vocab[key] = value
    return {CONFIG_PREFIX: open_vocab}


def settings(tmp_path: Path, **overrides) -> OpenVocabSettings:
    world = tmp_path / "world.pt"
    fallback = tmp_path / "fallback.pt"
    world.touch(exist_ok=True)
    fallback.touch(exist_ok=True)
    base = OpenVocabSettings(
        world_weights=world,
        fallback_weights=fallback,
        max_prompts=8,
        vlm_max_tokens=128,
        allow_vlm_fallback=True,
        fallback_on_inference_error=True,
        confidence=0.25,
        iou=0.45,
        image_size=320,
        device="cpu",
        half=False,
    )
    return replace(base, **overrides)


class RecordingLogger:
    def __init__(self) -> None:
        self.messages = []

    def __bool__(self) -> bool:
        return False

    def _record(self, level, message, *args, **_kwargs) -> None:
        self.messages.append((level, message % args if args else message))

    def debug(self, message, *args, **kwargs) -> None:
        self._record("debug", message, *args, **kwargs)

    def info(self, message, *args, **kwargs) -> None:
        self._record("info", message, *args, **kwargs)

    def warning(self, message, *args, **kwargs) -> None:
        self._record("warning", message, *args, **kwargs)

    def error(self, message, *args, **kwargs) -> None:
        self._record("error", message, *args, **kwargs)


class FakeModel:
    def __init__(self, raw_results=None, *, predict_error=None, close_error=None):
        self.raw_results = [] if raw_results is None else raw_results
        self.predict_error = predict_error
        self.close_error = close_error
        self.classes = None
        self.predict_calls = []
        self.closed = False

    def set_classes(self, classes):
        self.classes = classes

    def predict(self, image, **kwargs):
        self.predict_calls.append((image, kwargs))
        if self.predict_error is not None:
            raise self.predict_error
        return self.raw_results

    def close(self):
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


class FakeRouter:
    def __init__(self, response, *, close_error=None):
        self.response = response
        self.close_error = close_error
        self.requests = []
        self.closed = False

    def query(self, request):
        self.requests.append(request)
        return self.response

    def close(self):
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def box(class_id=0, confidence=0.8, xyxy=(10, 20, 50, 80)):
    return SimpleNamespace(
        cls=np.array(class_id),
        conf=np.array(confidence),
        xyxy=np.array([xyxy], dtype=float),
    )


def result(boxes, *, shape=(100, 200), names=None):
    return SimpleNamespace(
        boxes=boxes,
        orig_shape=shape,
        names={0: "person", 1: "car"} if names is None else names,
    )


def image_file(tmp_path: Path) -> Path:
    path = tmp_path / "frame.jpg"
    path.write_bytes(b"image")
    return path


def test_configuration_is_synchronized_and_default_settings_load() -> None:
    sections = []
    for relative_path in CONFIG_PATHS:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(document[CONFIG_PREFIX])

    assert all(section == sections[0] for section in sections[1:])
    loaded = OpenVocabSettings.from_config()
    assert loaded.world_weights == Path("yolov8/weights/yolov8s-world.pt")
    assert loaded.max_prompts == 64


def test_settings_support_dotted_mapping_and_keyword_getter() -> None:
    nested = config()
    dotted = {
        f"{CONFIG_PREFIX}.{key}": value
        for key, value in nested[CONFIG_PREFIX].items()
    }
    assert OpenVocabSettings.from_config(dotted).image_size == 640

    class KeywordGetter:
        def get(self, key, *, default):
            return dotted.get(key, default)

    assert OpenVocabSettings.from_config(
        KeywordGetter()
    ).fallback_weights == Path("yolov8/weights/yolov8n.pt")


def test_settings_reject_missing_or_invalid_source() -> None:
    with pytest.raises(TypeError, match="provide get"):
        OpenVocabSettings.from_config(object())
    with pytest.raises(ValueError, match="Missing"):
        OpenVocabSettings.from_config({CONFIG_PREFIX: {}})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("world_weights", "", "non-empty path"),
        ("fallback_weights", "", "non-empty path"),
        ("max_prompts", True, "positive integer"),
        ("max_prompts", 0, "positive integer"),
        ("max_prompts", "bad", "positive integer"),
        ("max_prompts", float("inf"), "positive integer"),
        ("max_prompts", 1.5, "positive integer"),
        ("vlm_max_tokens", -1, "positive integer"),
        ("allow_vlm_fallback", "true", "boolean"),
        ("fallback_on_inference_error", 1, "boolean"),
        ("prediction__conf", True, "finite number"),
        ("prediction__conf", "bad", "finite number"),
        ("prediction__conf", float("nan"), "finite number"),
        ("prediction__conf", 1.1, "finite number"),
        ("prediction__iou", -0.1, "finite number"),
        ("prediction__imgsz", 0, "positive integer"),
        ("prediction__device", True, "device string"),
        ("prediction__device", [], "device string"),
        ("prediction__device", "", "must not be empty"),
        ("prediction__half_precision", "false", "boolean"),
    ],
)
def test_settings_reject_invalid_values(field, value, message) -> None:
    with pytest.raises(ValueError, match=message):
        OpenVocabSettings.from_config(config(**{field: value}))


def test_detection_result_is_validated_immutable_and_json_friendly() -> None:
    detection = DetectionResult(
        class_name=" person ",
        conf=np.float32(0.87654),
        bbox_xyxy=[1, 2, 11, 22],
        bbox_norm=[0.3, 0.4, 0.5, 0.6],
        prompt_matched=" person ",
    )

    assert detection.class_name == "person"
    assert detection.bbox_xyxy == (1.0, 2.0, 11.0, 22.0)
    assert detection.to_dict() == {
        "class_name": "person",
        "conf": 0.8765,
        "bbox_xyxy": [1.0, 2.0, 11.0, 22.0],
        "bbox_norm": [0.3, 0.4, 0.5, 0.6],
        "prompt_matched": "person",
    }
    with pytest.raises(FrozenInstanceError):
        detection.conf = 0.1


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"class_name": ""}, ValueError, "class_name"),
        ({"conf": True}, TypeError, "finite number"),
        ({"conf": "0.5"}, TypeError, "finite number"),
        ({"conf": float("nan")}, ValueError, "finite"),
        ({"conf": 1.1}, ValueError, "between 0 and 1"),
        ({"bbox_xyxy": "bad"}, TypeError, "coordinate sequence"),
        ({"bbox_xyxy": [1, 2, 3]}, ValueError, "four values"),
        ({"bbox_xyxy": [1, 2, float("inf"), 4]}, ValueError, "finite"),
        ({"bbox_xyxy": [2, 2, 1, 4]}, ValueError, "positive width"),
        ({"bbox_norm": "bad"}, TypeError, "coordinate sequence"),
        ({"bbox_norm": []}, ValueError, "four values"),
        ({"bbox_norm": [0, 0, 1.1, 0.5]}, ValueError, "between 0 and 1"),
        ({"bbox_norm": [0, 0, 0, 0.5]}, ValueError, "positive width"),
        ({"prompt_matched": 1}, TypeError, "must be a string"),
    ],
)
def test_detection_result_rejects_invalid_values(kwargs, error, message) -> None:
    parameters = {"class_name": "person", "conf": 0.5, **kwargs}
    with pytest.raises(error, match=message):
        DetectionResult(**parameters)


def test_parse_yolo_results_supports_mapping_sequence_clipping_and_tensors() -> None:
    logger = RecordingLogger()

    class TensorLike:
        def __init__(self, values):
            self.values = np.asarray(values)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    tensor_box = SimpleNamespace(
        cls=np.array(1),
        conf=np.array(0.9),
        xyxy=TensorLike([[-10, 5, 250, 120]]),
    )
    raw = [
        result([box()], names={0: "worker"}),
        result([tensor_box], names=["person", "vehicle"]),
    ]

    detections = parse_yolo_results(
        raw,
        ["worker prompt", "vehicle prompt"],
        logger=logger,
    )

    assert len(detections) == 2
    assert detections[0].class_name == "worker"
    assert detections[0].prompt_matched == "worker prompt"
    assert detections[1].class_name == "vehicle"
    assert detections[1].bbox_xyxy == (0.0, 5.0, 200.0, 100.0)
    assert detections[1].bbox_norm == (0.5, 0.525, 1.0, 0.95)


def test_parse_yolo_results_rejects_invalid_container_results_and_boxes() -> None:
    logger = RecordingLogger()
    assert parse_yolo_results(None, None, logger=logger) == []
    with pytest.raises(TypeError, match="iterable"):
        parse_yolo_results("bad", None, logger=logger)
    with pytest.raises(TypeError, match="iterable"):
        parse_yolo_results(1, None, logger=logger)

    class BrokenLength:
        def __len__(self):
            raise RuntimeError("broken")

    invalid_boxes = [
        SimpleNamespace(cls=np.array(-1), conf=np.array(0.5), xyxy=np.zeros((1, 4))),
        SimpleNamespace(cls=np.array(0.5), conf=np.array(0.5), xyxy=np.zeros((1, 4))),
        SimpleNamespace(cls=np.array(0), conf=np.array(2.0), xyxy=np.zeros((1, 4))),
        SimpleNamespace(cls=np.array(0), conf=np.array(0.5), xyxy=np.zeros((1, 3))),
        SimpleNamespace(cls=np.array(0), conf=np.array(0.5), xyxy=np.array([[2, 2, 1, 3]])),
        SimpleNamespace(conf=np.array(0.5), xyxy=np.zeros((1, 4))),
    ]
    raw = [
        SimpleNamespace(boxes=None),
        result([]),
        SimpleNamespace(boxes=BrokenLength(), orig_shape=(10, 10), names={}),
        result([box()], shape=(0, 10)),
        result(invalid_boxes, names=None),
        result([box(class_id=3)], names=["person"]),
    ]

    detections = parse_yolo_results(raw, None, logger=logger)

    assert len(detections) == 1
    assert detections[0].class_name == "3"
    assert logger.messages


def test_vlm_response_parser_filters_hallucinations_thresholds_and_duplicates() -> None:
    response = SimpleNamespace(
        success=True,
        detections=[
            {"class_name": "worker", "confidence": 0.7},
            {"name": "forklift", "conf": "0.8"},
            "invalid",
            {"name": None, "conf": 0.9},
        ],
        raw_text=(
            "```worker|0.95```\n"
            "- forklift|0.4\n"
            "unknown|0.99\n"
            "worker|nan\n"
            "worker|2.0\n"
            "worker|0.6\n"
            "malformed"
        ),
    )

    detections = parse_vlm_response(
        response,
        ["Worker", "forklift vehicle"],
        confidence_threshold=0.5,
    )

    assert [(item.prompt_matched, item.conf) for item in detections] == [
        ("Worker", 0.95),
        ("forklift vehicle", 0.8),
    ]
    assert parse_vlm_response(
        SimpleNamespace(success=False),
        ["worker"],
        confidence_threshold=0.0,
    ) == []
    assert match_prompt("WORKER", ["worker"]) == "worker"
    assert match_prompt("car", ["person"]) is None
    assert parse_vlm_response(
        SimpleNamespace(
            success=True,
            detections=None,
            raw_text=object(),
        ),
        ["worker"],
        confidence_threshold=0.0,
    ) == []


def test_constructor_resolves_default_config_when_cfg_is_none(
    tmp_path, monkeypatch
) -> None:
    marker = {"configured": True}
    import yolov8.utils.config as config_module

    monkeypatch.setattr(config_module, "get_config_manager", lambda: marker)
    instance = OpenVocabDetector(
        None,
        settings=settings(tmp_path),
        world_model_factory=lambda _path: FakeModel(),
    )
    assert instance._cfg is marker


def test_concurrent_initialization_loads_world_model_once(tmp_path) -> None:
    world_model = FakeModel()
    calls = []
    instance = OpenVocabDetector(
        {},
        settings=settings(tmp_path),
        world_model_factory=lambda path: calls.append(path) or world_model,
        fallback_model_factory=lambda _path: FakeModel(),
    )

    with ThreadPoolExecutor(max_workers=8) as pool:
        modes = list(pool.map(lambda _index: instance.get_mode(), range(20)))

    assert modes == ["yolo_world"] * 20
    assert len(calls) == 1


def test_initialization_uses_filter_vlm_and_unavailable_modes(tmp_path) -> None:
    configured = settings(tmp_path)
    configured.world_weights.unlink()
    fallback_model = FakeModel()
    filter_detector = OpenVocabDetector(
        {},
        settings=configured,
        fallback_model_factory=lambda _path: fallback_model,
    )
    assert filter_detector.get_mode() == "filter"

    configured.fallback_weights.unlink()
    vlm_detector = OpenVocabDetector({}, settings=configured)
    assert vlm_detector.get_mode() == "vlm"

    unavailable = OpenVocabDetector(
        {},
        settings=replace(configured, allow_vlm_fallback=False),
    )
    assert unavailable.get_mode() == "unavailable"
    assert unavailable.detect(
        np.zeros((2, 2), dtype=np.uint8),
        ["person"],
    ) == []


def test_initialization_handles_optional_dependency_and_loader_failures(
    tmp_path,
) -> None:
    configured = settings(tmp_path)
    import_failure = OpenVocabDetector(
        {},
        settings=configured,
        world_model_factory=lambda _path: (_ for _ in ()).throw(
            ImportError("missing")
        ),
        fallback_model_factory=lambda _path: FakeModel(),
    )
    assert import_failure.get_mode() == "filter"

    general_failure = OpenVocabDetector(
        {},
        settings=configured,
        world_model_factory=lambda _path: (_ for _ in ()).throw(
            RuntimeError("broken")
        ),
        fallback_model_factory=lambda _path: (_ for _ in ()).throw(
            RuntimeError("broken")
        ),
    )
    assert general_failure.get_mode() == "vlm"


def test_world_detection_validates_and_forwards_inference_contract(tmp_path) -> None:
    raw = [result([box()])]
    model = FakeModel(raw)
    instance = OpenVocabDetector(
        {},
        settings=settings(tmp_path, half=True),
        world_model_factory=lambda _path: model,
    )
    source = image_file(tmp_path)

    detections = instance.detect(
        source,
        [" person ", "PERSON"],
        conf=0.6,
    )

    assert len(detections) == 1
    assert model.classes == ["person"]
    assert model.predict_calls[0][0] == str(source.resolve())
    assert model.predict_calls[0][1] == {
        "conf": 0.6,
        "iou": 0.45,
        "imgsz": 320,
        "device": "cpu",
        "half": True,
        "verbose": False,
    }
    assert instance.get_statistics()["success_rate"] == 1.0


def test_filter_detection_matches_prompts_and_sets_original_prompt(tmp_path) -> None:
    configured = settings(tmp_path)
    configured.world_weights.unlink()
    fallback = FakeModel(
        [result([box(class_id=0), box(class_id=1)], names=["person", "car"])]
    )
    instance = OpenVocabDetector(
        {},
        settings=configured,
        fallback_model_factory=lambda _path: fallback,
    )

    detections = instance.detect(
        np.zeros((20, 20, 3), dtype=np.uint8),
        ["red car"],
    )

    assert len(detections) == 1
    assert detections[0].class_name == "car"
    assert detections[0].prompt_matched == "red car"
    assert instance._try_init_fallback_yolo()


def test_uninitialized_backend_methods_reject_direct_calls(tmp_path) -> None:
    instance = OpenVocabDetector({}, settings=settings(tmp_path))
    frame = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="YOLO-World"):
        instance._detect_yolo_world(frame, ["person"], 0.5)
    with pytest.raises(RuntimeError, match="Fallback YOLO"):
        instance._detect_filter(frame, ["person"], 0.5)


def test_world_failure_transitions_to_filter_then_succeeds(tmp_path) -> None:
    world = FakeModel(predict_error=RuntimeError("world failed"))
    fallback = FakeModel([result([box()], names={0: "person"})])
    instance = OpenVocabDetector(
        {},
        settings=settings(tmp_path),
        world_model_factory=lambda _path: world,
        fallback_model_factory=lambda _path: fallback,
    )

    detections = instance.detect(
        np.zeros((20, 20, 3), dtype=np.uint8),
        ["person"],
    )
    statistics = instance.get_statistics()

    assert len(detections) == 1
    assert instance.get_mode() == "filter"
    assert statistics["backend_failures"] == 1
    assert statistics["fallback_transitions"] == 1
    assert statistics["successful_detections"] == 1


def test_world_and_filter_failures_transition_to_vlm_with_frame(tmp_path) -> None:
    world = FakeModel(predict_error=RuntimeError("world failed"))
    configured = settings(tmp_path)
    configured.fallback_weights.unlink()
    response = SimpleNamespace(
        success=True,
        detections=[],
        raw_text="worker|0.8",
    )
    router = FakeRouter(response)
    instance = OpenVocabDetector(
        {},
        settings=configured,
        world_model_factory=lambda _path: world,
        vlm_router_factory=lambda _cfg: router,
    )
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    detections = instance.detect(frame, ["worker"], conf=0.5)

    assert detections[0].class_name == "worker"
    assert router.requests[0].frame is frame
    assert router.requests[0].image_path is None
    assert router.requests[0].max_tokens == 128
    assert instance.get_mode() == "vlm"


def test_filter_failure_transitions_to_vlm_with_image_path(tmp_path) -> None:
    configured = settings(tmp_path)
    configured.world_weights.unlink()
    fallback = FakeModel(predict_error=RuntimeError("filter failed"))
    response = SimpleNamespace(
        success=True,
        detections=[{"name": "car", "conf": 0.9}],
        raw_text="",
    )
    router = FakeRouter(response)
    instance = OpenVocabDetector(
        {},
        settings=configured,
        fallback_model_factory=lambda _path: fallback,
        vlm_router_factory=lambda _cfg: router,
    )
    source = image_file(tmp_path)

    detections = instance.detect(source, ["car"])

    assert len(detections) == 1
    assert router.requests[0].image_path == str(source.resolve())
    assert router.requests[0].frame is None


def test_terminal_backend_failures_are_counted_without_raising(tmp_path) -> None:
    world = FakeModel(predict_error=RuntimeError("world failed"))
    configured = settings(
        tmp_path,
        allow_vlm_fallback=False,
        fallback_on_inference_error=False,
    )
    instance = OpenVocabDetector(
        {},
        settings=configured,
        world_model_factory=lambda _path: world,
    )

    assert instance.detect(
        np.zeros((5, 5), dtype=np.uint8),
        ["person"],
    ) == []
    statistics = instance.get_statistics()
    assert statistics["mode"] == "unavailable"
    assert statistics["failed_detections"] == 1
    assert statistics["success_rate"] == 0.0


def test_failed_vlm_response_becomes_terminal_backend_failure(tmp_path) -> None:
    configured = settings(tmp_path)
    configured.world_weights.unlink()
    configured.fallback_weights.unlink()
    router = FakeRouter(
        SimpleNamespace(
            success=False,
            error_message="not available",
            detections=[],
            raw_text="",
        )
    )
    instance = OpenVocabDetector(
        {},
        settings=configured,
        vlm_router_factory=lambda _cfg: router,
    )

    assert instance.detect(
        np.zeros((5, 5, 3), dtype=np.uint8),
        ["person"],
    ) == []
    statistics = instance.get_statistics()
    assert statistics["backend_failures"] == 1
    assert statistics["failed_detections"] == 1


def test_vlm_router_is_reused_across_successful_calls(tmp_path) -> None:
    configured = settings(tmp_path)
    configured.world_weights.unlink()
    configured.fallback_weights.unlink()
    router = FakeRouter(
        SimpleNamespace(
            success=True,
            detections=[],
            raw_text="person|0.9",
        )
    )
    factory_calls = []
    instance = OpenVocabDetector(
        {},
        settings=configured,
        vlm_router_factory=lambda cfg: factory_calls.append(cfg) or router,
    )
    frame = np.zeros((3, 3), dtype=np.uint8)

    assert instance.detect(frame, ["person"])
    assert instance.detect(frame, ["person"])
    assert len(factory_calls) == 1
    assert len(router.requests) == 2


@pytest.mark.parametrize(
    ("image", "error", "message"),
    [
        ("", ValueError, "must not be empty"),
        ("missing.jpg", FileNotFoundError, "does not exist"),
        (object(), TypeError, "file path or numpy"),
        (np.array([]), ValueError, "non-empty"),
        (np.zeros((1, 1, 1, 1)), ValueError, "2D or 3D"),
        (np.zeros((1, 1, 2)), ValueError, "1, 3, or 4"),
        (np.array([[object()]], dtype=object), TypeError, "dtype"),
        (np.array([[float("nan")]]), ValueError, "finite"),
    ],
)
def test_detection_rejects_invalid_images(tmp_path, image, error, message) -> None:
    instance = OpenVocabDetector({}, settings=settings(tmp_path))
    with pytest.raises(error, match=message):
        instance.detect(image, ["person"])


@pytest.mark.parametrize(
    ("texts", "error", "message"),
    [
        ("person", TypeError, "sequence"),
        ([None], ValueError, r"texts\[0\]"),
        ([""], ValueError, r"texts\[0\]"),
        (["a", "b", "c"], ValueError, "configured limit"),
    ],
)
def test_detection_rejects_invalid_prompts(tmp_path, texts, error, message) -> None:
    instance = OpenVocabDetector(
        {},
        settings=settings(tmp_path, max_prompts=2),
    )
    with pytest.raises(error, match=message):
        instance.detect(np.zeros((2, 2), dtype=np.uint8), texts)


@pytest.mark.parametrize(
    ("confidence", "error"),
    [
        (True, TypeError),
        ("0.5", TypeError),
        (float("nan"), ValueError),
        (-0.1, ValueError),
        (1.1, ValueError),
    ],
)
def test_detection_rejects_invalid_confidence(tmp_path, confidence, error) -> None:
    instance = OpenVocabDetector({}, settings=settings(tmp_path))
    with pytest.raises(error, match="finite number"):
        instance.detect(
            np.zeros((2, 2), dtype=np.uint8),
            ["person"],
            confidence,
        )


def test_empty_prompts_are_a_noop_without_initializing(tmp_path) -> None:
    calls = []
    instance = OpenVocabDetector(
        {},
        settings=settings(tmp_path),
        world_model_factory=lambda path: calls.append(path),
    )
    assert instance.detect("missing.jpg", []) == []
    assert calls == []
    assert instance.get_statistics()["total_detections"] == 0


def test_close_is_idempotent_and_context_manager_releases_backends(tmp_path) -> None:
    model = FakeModel()
    instance = OpenVocabDetector(
        {},
        settings=settings(tmp_path),
        world_model_factory=lambda _path: model,
    )
    with instance as entered:
        assert entered.get_mode() == "yolo_world"

    assert model.closed
    assert instance.get_mode() == "closed"
    assert instance.close()
    with pytest.raises(RuntimeError, match="closed"):
        instance.detect(np.zeros((2, 2), dtype=np.uint8), [])
    with pytest.raises(RuntimeError, match="closed"):
        instance._initialize()


def test_close_reports_backend_cleanup_failures(tmp_path) -> None:
    model = FakeModel(close_error=RuntimeError("close failed"))
    logger = RecordingLogger()
    instance = OpenVocabDetector(
        {},
        settings=settings(tmp_path),
        logger=logger,
        world_model_factory=lambda _path: model,
    )
    instance.get_mode()
    assert not instance.close()
    assert any(level == "warning" for level, _message in logger.messages)


def test_statistics_reset_and_config_get_compatibility(tmp_path) -> None:
    instance = OpenVocabDetector(
        {"nested": {"value": 3}, "flat.key": 4},
        settings=settings(tmp_path),
        world_model_factory=lambda _path: FakeModel(),
    )
    assert instance._cfg_get("nested.value", 0) == 3
    assert instance._cfg_get("flat.key", 0) == 4
    assert instance._cfg_get("missing", 5) == 5
    assert instance.get_statistics()["success_rate"] == 0.0

    instance.reset_statistics()
    assert instance.get_statistics()["total_detections"] == 0


def test_config_get_supports_keyword_getter_and_failures(tmp_path) -> None:
    class KeywordGetter:
        def get(self, key, *, default):
            if key == "value":
                return 7
            if key == "broken":
                raise ValueError("broken")
            return default

    instance = OpenVocabDetector(
        KeywordGetter(),
        settings=settings(tmp_path),
        world_model_factory=lambda _path: FakeModel(),
    )
    assert instance._cfg_get("value", 0) == 7
    assert instance._cfg_get("broken", 9) == 9
    instance._cfg = object()
    assert instance._cfg_get("value", 2) == 2
    instance._cfg = None
    assert instance._cfg_get("value", 3) == 3

    class PositionalGetter:
        def get(self, key, default):
            if key == "value":
                return 8
            raise ValueError("broken")

    instance._cfg = PositionalGetter()
    assert instance._cfg_get("value", 0) == 8
    assert instance._cfg_get("broken", 4) == 4


def test_default_backend_factories_are_lazy_and_callable(monkeypatch) -> None:
    calls = []

    class FakeUltralytics:
        YOLOWorld = staticmethod(lambda path: calls.append(("world", path)) or path)
        YOLO = staticmethod(lambda path: calls.append(("fallback", path)) or path)

    monkeypatch.setitem(sys.modules, "ultralytics", FakeUltralytics)
    assert adapter_module._load_world_model("world.pt") == "world.pt"
    assert adapter_module._load_fallback_model("fallback.pt") == "fallback.pt"

    class Router:
        def __init__(self, cfg):
            self.cfg = cfg

    import yolov8.vlm.vlm_router as router_module

    monkeypatch.setattr(router_module, "VLMRouter", Router)
    assert adapter_module._create_vlm_router({"x": 1}).cfg == {"x": 1}
    assert calls == [("world", "world.pt"), ("fallback", "fallback.pt")]
