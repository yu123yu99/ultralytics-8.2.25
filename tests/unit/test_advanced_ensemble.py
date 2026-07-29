from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from yolov8.utils.model.advanced_ensemble import (
    AdvancedEnsemble,
    EnsembleWeights,
    create_advanced_ensemble,
)
from yolov8.utils.model.advanced_ensemble_config import AdvancedEnsembleSettings
from yolov8.utils.model.advanced_ensemble_fusion import (
    box_iou,
    class_aware_nms,
    consensus_filter,
    detection_f1,
    normalize_model_weights,
    validate_prediction,
    validate_predictions,
    weighted_box_fusion,
)
from yolov8.utils.model.advanced_ensemble_types import ModelPrediction


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "config.yaml.stable",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)
EXPECTED_CONFIG = {
    "default_fusion_method": "stacking",
    "min_models": 2,
    "stacking_min_votes": 2,
    "adaptive_enabled": True,
    "adaptive_ema_alpha": 0.1,
    "performance_history_size": 100,
    "learning_max_images": 100,
    "learning_match_iou_threshold": 0.5,
    "learning_rate": 0.2,
    "learning_confidence_threshold": 0.001,
    "max_detections": 300,
    "shutdown_timeout_seconds": 30.0,
}


def _config(**ensemble_overrides):
    ensemble = dict(EXPECTED_CONFIG)
    ensemble.update(ensemble_overrides)
    return {
        "advanced_ensemble": ensemble,
        "prediction": {
            "conf": 0.1,
            "iou": 0.5,
            "device": "auto",
            "imgsz": 640,
            "half_precision": False,
        },
    }


class _Boxes:
    def __init__(self, boxes, scores, classes):
        self.xyxy = np.asarray(boxes, dtype=np.float32).reshape((-1, 4))
        self.conf = np.asarray(scores, dtype=np.float32)
        self.cls = np.asarray(classes, dtype=np.float32)

    def __len__(self):
        return len(self.conf)


class _Result:
    def __init__(
        self,
        boxes=((10, 10, 30, 30),),
        scores=(0.9,),
        classes=(0,),
        shape=(100, 100),
    ):
        self.orig_shape = shape
        self.boxes = _Boxes(boxes, scores, classes)


class _FakeModel:
    def __init__(
        self,
        result_factory=None,
        *,
        fail=False,
        delay=0.0,
        entered=None,
        release=None,
    ):
        self.result_factory = result_factory or (lambda _index: _Result())
        self.fail = fail
        self.delay = delay
        self.entered = entered
        self.release = release
        self.closed = False
        self.calls = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def predict(self, source, **kwargs):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.calls.append((source, dict(kwargs)))
            if self.entered is not None:
                self.entered.set()
            if self.release is not None:
                assert self.release.wait(2.0)
            if self.delay:
                time.sleep(self.delay)
            if self.fail:
                raise RuntimeError("model failed")
            count = len(source) if isinstance(source, (list, tuple)) else 1
            return [self.result_factory(index) for index in range(count)]
        finally:
            with self._lock:
                self.active -= 1

    def close(self):
        self.closed = True


class _TensorLike:
    def __init__(self, value):
        self.value = np.asarray(value)
        self.detached = False
        self.on_cpu = False

    def detach(self):
        self.detached = True
        return self

    def cpu(self):
        self.on_cpu = True
        return self

    def numpy(self):
        return self.value


class _CloseFailureModel(_FakeModel):
    def close(self):
        raise RuntimeError("close failed")


def _model_files(tmp_path, count=2):
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = [tmp_path / f"model_{index}.pt" for index in range(count)]
    for path in paths:
        path.touch()
    return paths


def _prediction(
    model_id,
    box=(10, 10, 30, 30),
    score=0.9,
    class_id=0,
    shape=(100, 100),
):
    boxes = np.asarray([box], dtype=np.float32) if box is not None else np.empty((0, 4), dtype=np.float32)
    scores = np.asarray([score], dtype=np.float32) if box is not None else np.empty((0,), dtype=np.float32)
    classes = np.asarray([class_id], dtype=np.int64) if box is not None else np.empty((0,), dtype=np.int64)
    return ModelPrediction(
        model_id=model_id,
        boxes=boxes,
        scores=scores,
        classes=classes,
        confidence=float(score if box is not None else 0.0),
        image_shape=shape,
    )


def _ensemble(tmp_path, models, **config_overrides):
    paths = _model_files(tmp_path, len(models))
    by_path = {
        str(path.resolve()): model for path, model in zip(paths, models, strict=True)
    }
    ensemble = AdvancedEnsemble(
        [str(path) for path in paths],
        config_manager=_config(**config_overrides),
        model_loader=lambda path: by_path[path],
    )
    return ensemble, models


def test_canonical_configs_define_identical_advanced_ensemble_settings():
    for config_path in CONFIG_PATHS:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert config["advanced_ensemble"] == EXPECTED_CONFIG
        assert AdvancedEnsembleSettings.from_config(config).__dict__ == EXPECTED_CONFIG


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("default_fusion_method", "unknown"),
        ("min_models", 1),
        ("stacking_min_votes", 1),
        ("adaptive_enabled", "yes"),
        ("adaptive_ema_alpha", 0),
        ("performance_history_size", 0),
        ("learning_match_iou_threshold", 1.1),
        ("learning_rate", False),
        ("learning_confidence_threshold", -0.1),
        ("max_detections", 1.5),
        ("shutdown_timeout_seconds", float("inf")),
    ],
)
def test_settings_reject_invalid_values(key, value):
    config = _config()
    config["advanced_ensemble"][key] = value
    with pytest.raises(ValueError):
        AdvancedEnsembleSettings.from_config(config)


def test_settings_require_every_config_value():
    config = _config()
    del config["advanced_ensemble"]["learning_rate"]
    with pytest.raises(ValueError, match="learning_rate"):
        AdvancedEnsembleSettings.from_config(config)


def test_settings_support_dot_path_managers_and_reject_conversion_errors():
    class DotConfig:
        def __init__(self, data):
            self.data = data

        def get(self, key, default=None):
            value = self.data
            for part in key.split("."):
                if not isinstance(value, dict) or part not in value:
                    return default
                value = value[part]
            return value

    assert AdvancedEnsembleSettings.from_config(DotConfig(_config())).min_models == 2
    invalid_values = [
        ("min_models", True),
        ("max_detections", "not-an-int"),
        ("learning_rate", "not-a-number"),
        ("shutdown_timeout_seconds", True),
        ("shutdown_timeout_seconds", "not-a-number"),
    ]
    for key, value in invalid_values:
        config = _config()
        config["advanced_ensemble"][key] = value
        with pytest.raises(ValueError):
            AdvancedEnsembleSettings.from_config(config)

    class IncompatibleGet:
        def get(self, _key):
            return None

    with pytest.raises(ValueError, match="Missing"):
        AdvancedEnsembleSettings.from_config(IncompatibleGet())


def test_model_path_validation_happens_before_loading(tmp_path):
    first = tmp_path / "first.pt"
    first.touch()
    calls = []
    with pytest.raises(ValueError, match="at least 2"):
        AdvancedEnsemble(
            [str(first)],
            config_manager=_config(),
            model_loader=lambda path: calls.append(path),
        )
    with pytest.raises(ValueError, match="unique"):
        AdvancedEnsemble(
            [str(first), str(first)],
            config_manager=_config(),
            model_loader=lambda path: calls.append(path),
        )
    assert calls == []


def test_model_path_type_missing_file_and_fusion_method_are_rejected(tmp_path):
    first, second = _model_files(tmp_path)

    def loader(_path):
        return _FakeModel()

    with pytest.raises(TypeError, match="sequence"):
        AdvancedEnsemble(
            str(first), config_manager=_config(), model_loader=loader
        )
    with pytest.raises(FileNotFoundError):
        AdvancedEnsemble(
            [str(first), str(tmp_path / "missing.pt")],
            config_manager=_config(),
            model_loader=loader,
        )
    with pytest.raises(ValueError, match="Unsupported"):
        AdvancedEnsemble(
            [str(first), str(second)],
            fusion_method="unknown",
            config_manager=_config(),
            model_loader=loader,
        )


def test_model_loading_is_transactional(tmp_path):
    first, second = _model_files(tmp_path)
    loaded = _FakeModel()

    def loader(path):
        if path == str(first.resolve()):
            return loaded
        raise RuntimeError("load failed")

    with pytest.raises(RuntimeError, match="load failed"):
        AdvancedEnsemble(
            [str(first), str(second)],
            config_manager=_config(),
            model_loader=loader,
        )
    assert loaded.closed is True


def test_model_loading_preserves_original_error_when_rollback_close_fails(tmp_path):
    first, second = _model_files(tmp_path)
    loaded = _CloseFailureModel()

    def loader(path):
        if path == str(first.resolve()):
            return loaded
        raise RuntimeError("original load failure")

    with pytest.raises(RuntimeError, match="original load failure"):
        AdvancedEnsemble(
            [str(first), str(second)],
            config_manager=_config(),
            model_loader=loader,
        )


def test_invalid_initial_weights_fail_before_models_are_loaded(tmp_path):
    paths = _model_files(tmp_path)
    calls = []
    with pytest.raises(ValueError, match="exactly"):
        AdvancedEnsemble(
            [str(path) for path in paths],
            config_manager=_config(),
            model_loader=lambda path: calls.append(path) or _FakeModel(),
            weights=EnsembleWeights({"wrong": 1.0}),
        )
    assert calls == []


def test_none_model_load_rolls_back_prior_models(tmp_path):
    first, second = _model_files(tmp_path)
    loaded = _FakeModel()

    def loader(path):
        return loaded if path == str(first.resolve()) else None

    with pytest.raises(ValueError, match="returned None"):
        AdvancedEnsemble(
            [str(first), str(second)],
            config_manager=_config(),
            model_loader=loader,
        )
    assert loaded.closed is True


def test_prediction_validation_rejects_malformed_data():
    with pytest.raises(ValueError, match="shape"):
        validate_prediction(
            ModelPrediction("m", np.array([1, 2, 3, 4]), np.array([0.9]), np.array([0]), 0.9, (100, 100))
        )
    with pytest.raises(ValueError, match="outside"):
        validate_prediction(_prediction("m", (-1, 0, 10, 10)))
    with pytest.raises(ValueError, match="scores"):
        validate_prediction(_prediction("m", score=1.1))
    with pytest.raises(ValueError, match="classes"):
        validate_prediction(_prediction("m", class_id=-1))


@pytest.mark.parametrize(
    "prediction",
    [
        ModelPrediction("", np.empty((0, 4)), np.array([]), np.array([]), 0.0, (10, 10)),
        ModelPrediction("m", np.empty((0, 4)), np.empty((0, 1)), np.array([]), 0.0, (10, 10)),
        ModelPrediction("m", np.empty((0, 4)), np.array([]), np.empty((0, 1)), 0.0, (10, 10)),
        ModelPrediction("m", np.empty((0, 4)), np.array([0.1]), np.array([]), 0.0, (10, 10)),
        ModelPrediction("m", np.array([[0, 0, np.nan, 2]]), np.array([0.1]), np.array([0]), 0.1, (10, 10)),
        ModelPrediction("m", np.array([[0, 0, 2, 2]]), np.array([0.1]), np.array([0.5]), 0.1, (10, 10)),
        ModelPrediction("m", np.empty((0, 4)), np.array([]), np.array([]), 0.0, None),
        ModelPrediction("m", np.empty((0, 4)), np.array([]), np.array([]), 0.0, (10,)),
        ModelPrediction("m", np.empty((0, 4)), np.array([]), np.array([]), 0.0, (True, 10)),
        ModelPrediction("m", np.empty((0, 4)), np.array([]), np.array([]), 0.0, (10.5, 10)),
        ModelPrediction("m", np.empty((0, 4)), np.array([]), np.array(["bad"]), 0.0, (10, 10)),
        ModelPrediction("m", np.empty((0, 4)), np.array([]), np.array([]), 0.0, ("bad", 10)),
        ModelPrediction("m", np.empty((0, 4)), np.array([]), np.array([]), True, (10, 10)),
        ModelPrediction("m", np.empty((0, 4)), np.array([]), np.array([]), np.nan, (10, 10)),
    ],
)
def test_prediction_validation_rejects_all_invalid_contract_fields(prediction):
    with pytest.raises(ValueError):
        validate_prediction(prediction)


def test_prediction_set_validation_rejects_empty_duplicate_and_shape_mismatch():
    with pytest.raises(ValueError, match="At least"):
        validate_predictions([])
    with pytest.raises(ValueError, match="unique"):
        validate_predictions([_prediction("a"), _prediction("a")])
    with pytest.raises(ValueError, match="same image shape"):
        validate_predictions([_prediction("a"), _prediction("b", shape=(200, 200))])


@pytest.mark.parametrize(
    ("model_ids", "weights"),
    [
        ([], {}),
        (["a", "a"], {"a": 1.0}),
        (["a", "b"], {"a": 1.0}),
        (["a", "b"], {"a": True, "b": 1.0}),
        (["a", "b"], {"a": -1.0, "b": 1.0}),
        (["a", "b"], {"a": 0.0, "b": 0.0}),
    ],
)
def test_model_weight_normalization_rejects_invalid_contracts(model_ids, weights):
    with pytest.raises(ValueError):
        normalize_model_weights(model_ids, weights)


def test_wbf_really_averages_overlapping_boxes_and_honors_class_weights():
    predictions = [
        _prediction("a", (10, 10, 30, 30), 0.9),
        _prediction("b", (12, 12, 32, 32), 0.8),
    ]
    boxes, scores, classes = weighted_box_fusion(
        predictions,
        {"a": 0.5, "b": 0.5},
        iou_threshold=0.5,
        confidence_threshold=0.1,
        max_detections=10,
    )
    assert len(boxes) == 1
    assert 10 < boxes[0, 0] < 12
    assert scores[0] == pytest.approx(0.85, rel=1e-5)
    assert classes.tolist() == [0]

    class_boxes, _, _ = weighted_box_fusion(
        predictions,
        {"a": 0.5, "b": 0.5},
        class_weights={0: {"a": 0.9, "b": 0.1}},
        iou_threshold=0.5,
        confidence_threshold=0.1,
        max_detections=10,
    )
    assert class_boxes[0, 0] < boxes[0, 0]


def test_wbf_keeps_classes_separate_and_limits_output():
    predictions = [
        ModelPrediction(
            "a",
            np.array([[0, 0, 10, 10], [20, 20, 30, 30]], np.float32),
            np.array([0.9, 0.8], np.float32),
            np.array([0, 1]),
            0.85,
            (100, 100),
        ),
        ModelPrediction(
            "b",
            np.array([[1, 1, 11, 11], [21, 21, 31, 31]], np.float32),
            np.array([0.9, 0.8], np.float32),
            np.array([0, 1]),
            0.85,
            (100, 100),
        ),
    ]
    boxes, _, classes = weighted_box_fusion(
        predictions,
        {"a": 0.5, "b": 0.5},
        iou_threshold=0.5,
        confidence_threshold=0.1,
        max_detections=1,
    )
    assert boxes.shape == (1, 4)
    assert classes.tolist() == [0]


def test_wbf_validates_algorithm_parameters_and_class_weight_contracts():
    predictions = [_prediction("a"), _prediction("b", (11, 11, 31, 31))]
    base = {
        "predictions": predictions,
        "model_weights": {"a": 0.5, "b": 0.5},
        "iou_threshold": 0.5,
        "confidence_threshold": 0.1,
        "max_detections": 10,
    }
    invalid_overrides = [
        {"iou_threshold": True},
        {"iou_threshold": "bad"},
        {"confidence_threshold": 2.0},
        {"max_detections": False},
        {"max_detections": "bad"},
        {"class_weights": []},
        {"class_weights": {True: {"a": 1.0}}},
        {"class_weights": {"bad": {"a": 1.0}}},
        {"class_weights": {-1: {"a": 1.0}}},
        {"class_weights": {0: []}},
        {"class_weights": {0: {"unknown": 1.0}}},
        {"class_weights": {0: {"a": 0.0, "b": 0.0}}},
    ]
    for override in invalid_overrides:
        arguments = dict(base)
        arguments.update(override)
        with pytest.raises(ValueError):
            weighted_box_fusion(**arguments)


def test_wbf_empty_and_post_fusion_confidence_filter_paths():
    empty = [_prediction("a", box=None), _prediction("b", box=None)]
    boxes, _, _ = weighted_box_fusion(
        empty,
        {"a": 0.5, "b": 0.5},
        iou_threshold=0.5,
        confidence_threshold=0.1,
        max_detections=10,
    )
    assert boxes.shape == (0, 4)

    below_threshold = [_prediction("a", score=0.05), _prediction("b", score=0.05)]
    boxes, _, _ = weighted_box_fusion(
        below_threshold,
        {"a": 0.5, "b": 0.5},
        iou_threshold=0.5,
        confidence_threshold=0.1,
        max_detections=10,
    )
    assert boxes.shape == (0, 4)

    one_sided = [_prediction("a", score=0.2), _prediction("b", box=None)]
    boxes, _, _ = weighted_box_fusion(
        one_sided,
        {"a": 0.5, "b": 0.5},
        iou_threshold=0.5,
        confidence_threshold=0.15,
        max_detections=10,
    )
    assert boxes.shape == (0, 4)


def test_class_aware_nms_suppresses_only_the_same_class():
    boxes, scores, classes = class_aware_nms(
        np.array([[0, 0, 10, 10], [1, 1, 11, 11], [1, 1, 11, 11]], np.float32),
        np.array([0.9, 0.8, 0.7], np.float32),
        np.array([0, 0, 1]),
        iou_threshold=0.5,
        max_detections=10,
    )
    assert boxes.shape == (2, 4)
    assert scores.tolist() == pytest.approx([0.9, 0.7])
    assert classes.tolist() == [0, 1]


def test_nms_and_iou_validate_empty_and_malformed_inputs():
    boxes, scores, classes = class_aware_nms(
        np.empty((0, 4)),
        np.array([]),
        np.array([]),
        iou_threshold=0.5,
        max_detections=10,
    )
    assert boxes.shape == (0, 4)
    assert scores.shape == classes.shape == (0,)
    assert box_iou(np.array([0, 0, 1, 1]), np.empty((0, 4))).shape == (0,)

    invalid_calls = [
        (np.array([0, 0, 1, 1]), np.array([0.9]), np.array([0]), 0.5, 10),
        (np.array([[0, 0, 1, 1]]), np.array([[0.9]]), np.array([0]), 0.5, 10),
        (np.array([[0, 0, 1, 1]]), np.array([0.9]), np.array([0, 1]), 0.5, 10),
        (np.array([[0, 0, 1, 1]]), np.array([np.nan]), np.array([0]), 0.5, 10),
        (np.array([[0, 0, 0, 1]]), np.array([0.9]), np.array([0]), 0.5, 10),
        (np.array([[0, 0, 1, 1]]), np.array([0.9]), np.array([0]), -1.0, 10),
        (np.array([[0, 0, 1, 1]]), np.array([0.9]), np.array([0]), 0.5, 0),
    ]
    for args in invalid_calls:
        with pytest.raises(ValueError):
            class_aware_nms(
                args[0],
                args[1],
                args[2],
                iou_threshold=args[3],
                max_detections=args[4],
            )


def test_consensus_filter_uses_class_and_iou_not_integer_coordinates():
    predictions = [
        _prediction("a", (10.2, 10.2, 30.2, 30.2)),
        _prediction("b", (12.7, 12.7, 32.7, 32.7)),
    ]
    boxes, scores, classes = consensus_filter(
        np.array([[11.4, 11.4, 31.4, 31.4]], np.float32),
        np.array([0.9], np.float32),
        np.array([0]),
        predictions,
        iou_threshold=0.5,
        confidence_threshold=0.1,
        min_votes=2,
    )
    assert boxes.shape == (1, 4)
    assert scores.tolist() == pytest.approx([0.9])
    assert classes.tolist() == [0]


def test_consensus_filter_rejects_impossible_votes_and_can_remove_all_boxes():
    predictions = [_prediction("a"), _prediction("b")]
    with pytest.raises(ValueError, match="model count"):
        consensus_filter(
            np.array([[10, 10, 30, 30]], np.float32),
            np.array([0.9]),
            np.array([0]),
            predictions,
            iou_threshold=0.5,
            confidence_threshold=0.1,
            min_votes=3,
        )
    boxes, _, _ = consensus_filter(
        np.array([[60, 60, 80, 80]], np.float32),
        np.array([0.9]),
        np.array([0]),
        predictions,
        iou_threshold=0.5,
        confidence_threshold=0.1,
        min_votes=2,
    )
    assert boxes.shape == (0, 4)


@pytest.mark.parametrize("method", ["stacking", "blending", "weighted_learning", "dynamic"])
def test_predict_supports_every_fusion_method(tmp_path, method):
    models = [
        _FakeModel(lambda _index: _Result(boxes=((10, 10, 30, 30),), scores=(0.9,))),
        _FakeModel(lambda _index: _Result(boxes=((12, 12, 32, 32),), scores=(0.8,))),
    ]
    ensemble, _ = _ensemble(tmp_path, models)
    try:
        result = ensemble.predict("image.jpg", fusion_method=method)
        assert result["model_id"] == "ensemble"
        assert result["fusion_method"] == method
        assert result["source_models"] == ("model_0", "model_1")
        assert result["num_detections"] == 1
        assert result["image_shape"] == (100, 100)
        assert all(model.calls[0][1]["max_det"] == 300 for model in models)
        assert all(model.calls[0][1]["verbose"] is False for model in models)
        assert all("device" not in model.calls[0][1] for model in models)
    finally:
        ensemble.shutdown()


def test_predict_returns_every_batch_item_in_order(tmp_path):
    models = [
        _FakeModel(lambda index: _Result(boxes=((10 + index, 10, 30 + index, 30),))),
        _FakeModel(lambda index: _Result(boxes=((11 + index, 10, 31 + index, 30),))),
    ]
    ensemble, _ = _ensemble(tmp_path, models)
    try:
        results = ensemble.predict(["first.jpg", "second.jpg"], fusion_method="blending")
        assert len(results) == 2
        assert results[0]["boxes"][0, 0] < results[1]["boxes"][0, 0]
        assert ensemble.get_statistics()["total_images"] == 2
    finally:
        ensemble.shutdown()


def test_empty_detections_return_a_typed_empty_result(tmp_path):
    models = [
        _FakeModel(lambda _index: _Result(boxes=(), scores=(), classes=())),
        _FakeModel(lambda _index: _Result(boxes=(), scores=(), classes=())),
    ]
    ensemble, _ = _ensemble(tmp_path, models)
    try:
        result = ensemble.predict("empty.jpg")
        assert result["num_detections"] == 0
        assert result["boxes"].shape == (0, 4)
        assert result["scores"].dtype == np.float32
        assert result["classes"].dtype == np.int64
    finally:
        ensemble.shutdown()


def test_one_failed_model_can_degrade_only_when_minimum_remains(tmp_path):
    models = [_FakeModel(), _FakeModel(), _FakeModel(fail=True)]
    ensemble, _ = _ensemble(tmp_path, models)
    try:
        result = ensemble.predict("image.jpg")
        assert result["source_models"] == ("model_0", "model_1")
        assert ensemble.get_statistics()["model_failures"] == 1
    finally:
        ensemble.shutdown()


def test_too_few_successful_models_fails_instead_of_faking_an_ensemble(tmp_path):
    ensemble, _ = _ensemble(tmp_path, [_FakeModel(), _FakeModel(fail=True)])
    try:
        with pytest.raises(RuntimeError, match="Too few"):
            ensemble.predict("image.jpg")
        statistics = ensemble.get_statistics()
        assert statistics["failed_predictions"] == 1
        assert statistics["model_failures"] == 1
    finally:
        ensemble.shutdown()


def test_invalid_model_output_is_counted_as_a_model_failure(tmp_path):
    models = [
        _FakeModel(),
        _FakeModel(lambda _index: _Result(boxes=((-1, 0, 10, 10),))),
    ]
    ensemble, _ = _ensemble(tmp_path, models)
    try:
        with pytest.raises(RuntimeError, match="Too few"):
            ensemble.predict("image.jpg")
        assert ensemble.get_statistics()["model_failures"] == 1
    finally:
        ensemble.shutdown()


def test_result_extraction_supports_tensor_protocol_and_orig_image_fallback(tmp_path):
    ensemble, _ = _ensemble(tmp_path, [_FakeModel(), _FakeModel()])
    try:
        class TensorBoxes:
            def __init__(self):
                self.xyxy = _TensorLike([[10, 10, 30, 30]])
                self.conf = _TensorLike([0.8])
                self.cls = _TensorLike([1])

            def __len__(self):
                return 1

        class Result:
            boxes = TensorBoxes()
            orig_img = np.zeros((80, 120, 3), dtype=np.uint8)

        prediction = ensemble._extract_prediction(Result(), "model_0")
        assert prediction.image_shape == (80, 120)
        assert prediction.classes.tolist() == [1]
        assert Result.boxes.xyxy.detached and Result.boxes.xyxy.on_cpu

        class EmptyResult:
            boxes = None
            orig_shape = (80, 120)

        assert ensemble._extract_prediction(EmptyResult(), "model_0").boxes.shape == (0, 4)
        with pytest.raises(ValueError, match="null"):
            ensemble._extract_prediction(None, "model_0")
        with pytest.raises(ValueError, match="image shape"):
            ensemble._extract_prediction(object(), "model_0")
        with pytest.raises(ValueError, match="image_shape"):
            ensemble._extract_prediction(_Result(shape=(100.5, 100)), "model_0")
    finally:
        ensemble.shutdown()


def test_result_count_mismatch_is_a_model_failure(tmp_path):
    class WrongCountModel(_FakeModel):
        def predict(self, source, **kwargs):
            self.calls.append((source, dict(kwargs)))
            return []

    ensemble, _ = _ensemble(tmp_path, [_FakeModel(), WrongCountModel()])
    try:
        with pytest.raises(RuntimeError, match="Too few"):
            ensemble.predict("image.jpg")
        assert ensemble.get_statistics()["model_failures"] == 1
    finally:
        ensemble.shutdown()


@pytest.mark.parametrize(
    "parameter",
    [
        {"conf": -0.1},
        {"conf": True},
        {"iou": float("nan")},
        {"iou": "bad"},
        {"imgsz": 0},
        {"imgsz": "bad"},
        {"half": 1},
    ],
)
def test_predict_rejects_invalid_runtime_parameters_before_inference(tmp_path, parameter):
    models = [_FakeModel(), _FakeModel()]
    ensemble, _ = _ensemble(tmp_path, models)
    try:
        with pytest.raises(ValueError):
            ensemble.predict("image.jpg", **parameter)
        assert all(model.calls == [] for model in models)
        with pytest.raises(ValueError, match="half"):
            ensemble._prediction_params(
                conf=None,
                iou=None,
                device=None,
                imgsz=None,
                half=None,
                extra={"half": 1},
            )
    finally:
        ensemble.shutdown()


def test_predict_rejects_unknown_method_and_empty_batch_before_inference(tmp_path):
    models = [_FakeModel(), _FakeModel()]
    ensemble, _ = _ensemble(tmp_path, models)
    try:
        with pytest.raises(ValueError, match="Unsupported"):
            ensemble.predict("image.jpg", fusion_method="unknown")
        with pytest.raises(ValueError, match="empty"):
            ensemble.predict([])
        assert all(model.calls == [] for model in models)
    finally:
        ensemble.shutdown()


def test_same_model_instance_is_never_used_concurrently(tmp_path):
    models = [_FakeModel(delay=0.03), _FakeModel(delay=0.03)]
    ensemble, _ = _ensemble(tmp_path, models)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(ensemble.predict, ["a.jpg", "b.jpg"]))
        assert [result["num_detections"] for result in results] == [1, 1]
        assert [model.max_active for model in models] == [1, 1]
    finally:
        ensemble.shutdown()


def test_feedback_is_bounded_and_updates_weights_only_when_adaptive(tmp_path):
    ensemble, _ = _ensemble(
        tmp_path,
        [_FakeModel(), _FakeModel()],
        adaptive_ema_alpha=0.5,
        performance_history_size=2,
    )
    try:
        ensemble.record_feedback({"model_0": 1.0, "model_1": 0.0})
        ensemble.record_feedback({"model_0": 0.8, "model_1": 0.2})
        weights = ensemble.record_feedback({"model_0": 0.6, "model_1": 0.4})
        assert weights["model_0"] > weights["model_1"]
        assert ensemble.get_statistics()["performance_history"] == {
            "model_0": [0.8, 0.6],
            "model_1": [0.2, 0.4],
        }
        with pytest.raises(ValueError, match="every"):
            ensemble.record_feedback({"model_0": 1.0})
    finally:
        ensemble.shutdown()


def test_non_adaptive_weights_record_feedback_without_changing(tmp_path):
    ensemble, _ = _ensemble(tmp_path, [_FakeModel(), _FakeModel()])
    try:
        before = ensemble.set_weights(
            EnsembleWeights(
                {"model_0": 0.7, "model_1": 0.3},
                adaptive=False,
            )
        )
        after = ensemble.record_feedback({"model_0": 0.0, "model_1": 1.0})
        assert after == before
        assert ensemble.get_statistics()["performance_history"]["model_1"] == [1.0]
    finally:
        ensemble.shutdown()


def test_set_weights_validates_ids_values_and_class_overrides(tmp_path):
    ensemble, _ = _ensemble(tmp_path, [_FakeModel(), _FakeModel()])
    try:
        weights = ensemble.set_weights(
            EnsembleWeights(
                {"model_0": 2.0, "model_1": 1.0},
                class_weights={0: {"model_0": 0.9, "model_1": 0.1}},
            )
        )
        assert weights == pytest.approx({"model_0": 2 / 3, "model_1": 1 / 3})
        with pytest.raises(ValueError, match="exactly"):
            ensemble.set_weights(EnsembleWeights({"model_0": 1.0}))
        with pytest.raises(ValueError, match="Unknown"):
            ensemble.set_weights(
                EnsembleWeights(
                    {"model_0": 0.5, "model_1": 0.5},
                    class_weights={0: {"other": 1.0}},
                )
            )
        invalid = [
            object(),
            EnsembleWeights(
                {"model_0": 0.5, "model_1": 0.5}, adaptive="yes"
            ),
            EnsembleWeights(
                {"model_0": 0.5, "model_1": 0.5}, class_weights=[]
            ),
            EnsembleWeights(
                {"model_0": 0.5, "model_1": 0.5},
                class_weights={True: {"model_0": 1.0}},
            ),
            EnsembleWeights(
                {"model_0": 0.5, "model_1": 0.5},
                class_weights={0.5: {"model_0": 1.0}},
            ),
            EnsembleWeights(
                {"model_0": 0.5, "model_1": 0.5},
                class_weights={None: {"model_0": 1.0}},
            ),
            EnsembleWeights(
                {"model_0": 0.5, "model_1": 0.5}, class_weights={0: []}
            ),
            EnsembleWeights(
                {"model_0": 0.5, "model_1": 0.5},
                class_weights={0: {"model_0": True}},
            ),
            EnsembleWeights(
                {"model_0": 0.5, "model_1": 0.5},
                class_weights={0: {"model_0": -1.0}},
            ),
        ]
        for value in invalid:
            with pytest.raises((TypeError, ValueError)):
                ensemble.set_weights(value)
    finally:
        ensemble.shutdown()


def test_compatibility_fusion_methods_are_functional_and_do_not_mutate_weights(tmp_path):
    ensemble, _ = _ensemble(tmp_path, [_FakeModel(), _FakeModel()])
    predictions = [
        _prediction("model_0", (10, 10, 30, 30), 0.9),
        _prediction("model_1", (11, 11, 31, 31), 0.8),
    ]
    try:
        ensemble.set_weights(
            EnsembleWeights(
                {"model_0": 0.7, "model_1": 0.3},
                class_weights={0: {"model_0": 0.8, "model_1": 0.2}},
            )
        )
        before = ensemble.get_statistics()["model_weights"]
        methods = [
            ensemble._stacking_fusion,
            ensemble._blending_fusion,
            ensemble._weighted_learning_fusion,
            ensemble._dynamic_fusion,
            ensemble._weighted_average_fusion,
            ensemble._weighted_voting_fusion,
        ]
        assert all(method(predictions, 0.1, 0.5)["num_detections"] == 1 for method in methods)
        explicit = ensemble._weighted_average_fusion_with_weights(
            predictions,
            {"model_0": 0.2, "model_1": 0.8},
            0.1,
            0.5,
        )
        assert explicit["num_detections"] == 1
        assert ensemble.get_statistics()["model_weights"] == before
        nms = ensemble._apply_nms(
            np.array([[0, 0, 10, 10], [1, 1, 11, 11]], np.float32),
            np.array([0.9, 0.8]),
            np.array([0, 0]),
            0.5,
        )
        assert len(nms[0]) == 1
    finally:
        ensemble.shutdown()


def test_zero_feedback_resets_adaptive_target_to_uniform(tmp_path):
    ensemble, _ = _ensemble(tmp_path, [_FakeModel(), _FakeModel()])
    try:
        ensemble.set_weights(EnsembleWeights({"model_0": 0.8, "model_1": 0.2}))
        updated = ensemble.record_feedback({"model_0": 0.0, "model_1": 0.0})
        assert updated["model_0"] < 0.8
        assert updated["model_1"] > 0.2
    finally:
        ensemble.shutdown()


def test_detection_f1_is_class_aware_and_one_to_one():
    prediction = ModelPrediction(
        "model",
        np.array([[40, 40, 60, 60], [40, 40, 60, 60]], np.float32),
        np.array([0.9, 0.8], np.float32),
        np.array([0, 0]),
        0.85,
        (100, 100),
    )
    score = detection_f1(
        prediction,
        np.array([[40, 40, 60, 60]], np.float32),
        np.array([0]),
        iou_threshold=0.5,
        confidence_threshold=0.1,
    )
    assert score == pytest.approx(2 / 3)
    wrong_class = deepcopy(prediction)
    object.__setattr__(wrong_class, "classes", np.array([1, 1]))
    assert detection_f1(
        wrong_class,
        np.array([[40, 40, 60, 60]], np.float32),
        np.array([0]),
        iou_threshold=0.5,
        confidence_threshold=0.1,
    ) == 0.0


def test_detection_f1_validates_ground_truth_and_empty_images():
    empty_prediction = _prediction("model", box=None)
    assert detection_f1(
        empty_prediction,
        np.empty((0, 4)),
        np.array([]),
        iou_threshold=0.5,
        confidence_threshold=0.1,
    ) == 1.0
    invalid_ground_truth = [
        (np.array([0, 0, 1, 1]), np.array([0])),
        (np.empty((0, 4)), np.array([0])),
        (np.array([[-1, 0, 1, 1]]), np.array([0])),
        (np.array([[0, 0, 0, 1]]), np.array([0])),
        (np.array([[0, 0, 1, 1]]), np.array([0.5])),
    ]
    for boxes, classes in invalid_ground_truth:
        with pytest.raises(ValueError):
            detection_f1(
                empty_prediction,
                boxes,
                classes,
                iou_threshold=0.5,
                confidence_threshold=0.1,
            )
    with pytest.raises(ValueError):
        detection_f1(
            empty_prediction,
            np.empty((0, 4)),
            np.array([]),
            iou_threshold=2.0,
            confidence_threshold=0.1,
        )


def test_learn_weights_uses_labels_and_epochs_without_repeating_inference(tmp_path):
    image_path = tmp_path / "image.jpg"
    label_path = tmp_path / "image.txt"
    image_path.touch()
    label_path.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    models = [
        _FakeModel(lambda _index: _Result(boxes=((40, 40, 60, 60),))),
        _FakeModel(lambda _index: _Result(boxes=((0, 0, 10, 10),))),
    ]
    ensemble, _ = _ensemble(tmp_path / "models", models, learning_rate=0.5)
    try:
        learned = ensemble.learn_weights(
            [str(image_path)], [str(label_path)], epochs=3
        )
        assert learned == pytest.approx({"model_0": 0.9375, "model_1": 0.0625})
        assert [len(model.calls) for model in models] == [1, 1]
        assert ensemble.get_statistics()["performance_history"] == {
            "model_0": [1.0],
            "model_1": [0.0],
        }
    finally:
        ensemble.shutdown()


def test_learn_weights_requires_matching_real_files_and_valid_labels(tmp_path):
    image_path = tmp_path / "image.jpg"
    bad_label = tmp_path / "bad.txt"
    image_path.touch()
    bad_label.write_text("0 2.0 0.5 0.2 0.2\n", encoding="utf-8")
    ensemble, _ = _ensemble(tmp_path / "models", [_FakeModel(), _FakeModel()])
    try:
        with pytest.raises(ValueError, match="required"):
            ensemble.learn_weights([str(image_path)])
        with pytest.raises(ValueError, match="counts"):
            ensemble.learn_weights([str(image_path)], [])
        with pytest.raises(ValueError, match="normalized"):
            ensemble.learn_weights([str(image_path)], [str(bad_label)])
        with pytest.raises(ValueError, match="at least one"):
            ensemble.learn_weights([], [])
        with pytest.raises(FileNotFoundError, match="image"):
            ensemble.learn_weights(
                [str(tmp_path / "missing.jpg")], [str(bad_label)]
            )
        with pytest.raises(FileNotFoundError, match="label"):
            ensemble.learn_weights(
                [str(image_path)], [str(tmp_path / "missing.txt")]
            )
        with pytest.raises(ValueError, match="positive integer"):
            ensemble.learn_weights([str(image_path)], [str(bad_label)], epochs=False)
    finally:
        ensemble.shutdown()


def test_yolo_label_parser_handles_empty_and_rejects_each_invalid_field(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("\n", encoding="utf-8")
    boxes, classes = AdvancedEnsemble._load_yolo_labels(empty, (100, 100))
    assert boxes.shape == (0, 4)
    assert classes.shape == (0,)

    invalid_lines = [
        "0 0.5 0.5 0.2",
        "x 0.5 0.5 0.2 0.2",
        "0.5 0.5 0.5 0.2 0.2",
        "0 nan 0.5 0.2 0.2",
        "0 0.5 0.5 0 0.2",
        "0 0.95 0.5 0.2 0.2",
    ]
    for index, line in enumerate(invalid_lines):
        label = tmp_path / f"invalid_{index}.txt"
        label.write_text(line + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            AdvancedEnsemble._load_yolo_labels(label, (100, 100))
    with pytest.raises(FileNotFoundError):
        AdvancedEnsemble._load_yolo_labels(tmp_path / "missing.txt", (100, 100))


def test_shutdown_times_out_without_closing_active_models_then_recovers(tmp_path):
    entered = threading.Event()
    release = threading.Event()
    models = [
        _FakeModel(entered=entered, release=release),
        _FakeModel(),
    ]
    ensemble, _ = _ensemble(
        tmp_path,
        models,
        shutdown_timeout_seconds=0.02,
    )
    worker = threading.Thread(target=ensemble.predict, args=("image.jpg",))
    worker.start()
    assert entered.wait(1.0)
    with pytest.raises(TimeoutError):
        ensemble.shutdown()
    assert [model.closed for model in models] == [False, False]
    release.set()
    worker.join(2.0)
    assert not worker.is_alive()
    ensemble.shutdown()
    assert [model.closed for model in models] == [True, True]
    assert ensemble.model_instances == {}
    statistics = ensemble.get_statistics()
    assert statistics["closed"] is True
    assert statistics["model_count"] == 2
    with pytest.raises(RuntimeError, match="closed"):
        ensemble.predict("after-close.jpg")


def test_context_manager_factory_and_statistics_are_defensive(tmp_path):
    paths = _model_files(tmp_path)
    models = [_FakeModel(), _FakeModel()]
    by_path = {
        str(path.resolve()): model for path, model in zip(paths, models, strict=True)
    }
    with create_advanced_ensemble(
        [str(path) for path in paths],
        fusion_method="blending",
        config_manager=_config(),
        model_loader=lambda path: by_path[path],
        timer=iter([1.0, 1.25]).__next__,
    ) as ensemble:
        ensemble.predict("image.jpg")
        statistics = ensemble.get_statistics()
        assert statistics["average_fusion_time"] == pytest.approx(0.25)
        statistics["model_weights"]["model_0"] = 99
        assert ensemble.get_statistics()["model_weights"]["model_0"] == 0.5
    assert all(model.closed for model in models)


def test_shutdown_is_idempotent_and_reports_close_failures(tmp_path):
    models = [_CloseFailureModel(), _FakeModel()]
    ensemble, _ = _ensemble(tmp_path, models)
    ensemble.shutdown()
    assert ensemble.get_statistics()["close_failures"] == 1
    ensemble.shutdown()


def test_overlapping_shutdown_requests_are_rejected(tmp_path):
    ensemble, _ = _ensemble(tmp_path, [_FakeModel(), _FakeModel()])
    with ensemble._lifecycle:
        ensemble._closing = True
    with pytest.raises(RuntimeError, match="already"):
        ensemble.shutdown()
    with ensemble._lifecycle:
        ensemble._closing = False
    ensemble.shutdown()
