from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from yolov8.utils.confusion_diagnoser import ConfusionDiagnoser
from yolov8.utils.confusion_diagnoser_config import (
    ConfusionDiagnoserSettings,
    load_confusion_diagnoser_settings,
)
from yolov8.utils.confusion_diagnoser_metrics import (
    coerce_detection_set,
    match_detection_sets,
    pairwise_iou,
    precision_recall_f1,
)


ROOT = Path(__file__).resolve().parents[2]
CANONICAL_CONFIGS = (
    ROOT / "config.yaml",
    ROOT / "config.example.yaml",
    ROOT / "config.yaml.stable",
    ROOT / "yolov8" / "config.yaml",
    ROOT / "yolov8" / "config" / "default_config.yaml",
)


class FlatConfig:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class KeywordConfig(FlatConfig):
    def get(self, key: str, *, default=None):
        return self.values.get(key, default)


class FakeBoxes:
    def __init__(self, rows: list[list[float]]) -> None:
        array = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
        self.xyxy = array[:, :4]
        self.conf = array[:, 4]
        self.cls = array[:, 5]


class FakeResult:
    def __init__(self, rows: list[list[float]]) -> None:
        self.boxes = FakeBoxes(rows)


class FakeModel:
    def __init__(self, results: list[FakeResult] | None = None, error: Exception | None = None) -> None:
        self.results = list(results or [])
        self.error = error
        self.calls: list[tuple[object, dict]] = []
        self.closed = False
        self.close_error: Exception | None = None

    def __call__(self, source, **kwargs):
        self.calls.append((source, kwargs))
        if self.error is not None:
            raise self.error
        if not self.results:
            return []
        return [self.results.pop(0)]

    def close(self) -> None:
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def settings_values(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "confusion_diagnoser.match_iou_threshold": 0.5,
        "confusion_diagnoser.confidence_threshold": 0.25,
        "confusion_diagnoser.agreement_f1_threshold": 0.8,
        "confusion_diagnoser.confidence_shift_threshold": 0.1,
        "confusion_diagnoser.max_history_records": 2,
        "confusion_diagnoser.device": "cpu",
        "confusion_diagnoser.imgsz": 640,
    }
    values.update(overrides)
    return values


def loader_for(**models: FakeModel):
    def load(path: str):
        model = models[path]
        if isinstance(model, Exception):
            raise model
        return model

    return load


def test_canonical_configs_share_confusion_diagnoser_contract() -> None:
    sections = []
    for path in CANONICAL_CONFIGS:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        sections.append(data["confusion_diagnoser"])
    assert all(section == sections[0] for section in sections[1:])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("confusion_diagnoser.match_iou_threshold", 0),
        ("confusion_diagnoser.confidence_threshold", -0.1),
        ("confusion_diagnoser.agreement_f1_threshold", 1.1),
        ("confusion_diagnoser.confidence_shift_threshold", float("inf")),
        ("confusion_diagnoser.max_history_records", 1.5),
        ("confusion_diagnoser.device", ""),
        ("confusion_diagnoser.imgsz", 0),
    ],
)
def test_settings_reject_invalid_values(key: str, value: object) -> None:
    with pytest.raises(ValueError):
        ConfusionDiagnoserSettings.from_config(
            FlatConfig(settings_values(**{key: value}))
        )


def test_settings_require_values_and_support_keyword_config(monkeypatch) -> None:
    values = settings_values()
    settings = ConfusionDiagnoserSettings.from_config(KeywordConfig(values))
    assert settings.match_iou_threshold == 0.5
    del values["confusion_diagnoser.max_history_records"]
    with pytest.raises(KeyError, match="max_history_records"):
        ConfusionDiagnoserSettings.from_config(FlatConfig(values))

    monkeypatch.setattr(
        "yolov8.utils.common.env_config.get_config_manager",
        lambda: FlatConfig(settings_values()),
    )
    assert load_confusion_diagnoser_settings().max_history_records == 2


def test_detection_coercion_supports_result_mapping_sequences_and_arrays() -> None:
    expected_boxes = np.asarray([[0, 0, 10, 10]], dtype=float)
    result = coerce_detection_set(FakeResult([[0, 0, 10, 10, 0.9, 2]]))
    mapping = coerce_detection_set(
        {"xyxy": [0, 0, 10, 10], "class_id": 2, "confidence": 0.9}
    )
    sequence = coerce_detection_set(
        [{"bbox": [0, 0, 10, 10], "class": 2, "score": 0.9}]
    )
    array6 = coerce_detection_set(np.asarray([[0, 0, 10, 10, 0.9, 2]]))
    array5 = coerce_detection_set(np.asarray([[0, 0, 10, 10, 2]]))
    copied = coerce_detection_set(result)

    for detections in (result, mapping, sequence, array6, array5, copied):
        np.testing.assert_array_equal(detections.boxes, expected_boxes)
        assert detections.classes.tolist() == [2]
    assert array5.scores.tolist() == [1.0]
    assert len(coerce_detection_set(None)) == 0
    assert len(coerce_detection_set([])) == 0


@pytest.mark.parametrize(
    "value",
    [
        object(),
        np.zeros((1, 4)),
        {"boxes": [[0, 0, 1, 1]]},
        {"classes": [0]},
        [{"bbox": [0, 0, 1, 1]}],
        {"boxes": [[0, 0, 1, 1]], "classes": [0, 1]},
        {"boxes": [[0, 0, 0, 1]], "classes": [0]},
        {"boxes": [[0, 0, 1, 1]], "classes": [-1]},
        {"boxes": [[0, 0, 1, 1]], "classes": [0.5]},
        {"boxes": [[0, 0, 1, 1]], "classes": [0], "scores": [2]},
        {"boxes": [[0, 0, np.nan, 1]], "classes": [0]},
    ],
)
def test_detection_coercion_rejects_malformed_contracts(value) -> None:
    with pytest.raises((TypeError, ValueError)):
        coerce_detection_set(value)


def test_detection_coercion_filters_scores_and_validates_threshold() -> None:
    detections = coerce_detection_set(
        np.asarray(
            [
                [0, 0, 10, 10, 0.2, 0],
                [20, 20, 30, 30, 0.8, 1],
            ]
        ),
        min_score=0.25,
    )
    assert detections.classes.tolist() == [1]
    with pytest.raises(ValueError, match="min_score"):
        coerce_detection_set([], min_score=True)


def test_pairwise_iou_and_matching_are_class_aware_and_one_to_one() -> None:
    predictions = coerce_detection_set(
        np.asarray(
            [
                [0, 0, 10, 10, 0.9, 0],
                [1, 1, 9, 9, 0.8, 0],
                [20, 20, 30, 30, 0.7, 1],
            ]
        )
    )
    targets = coerce_detection_set(
        np.asarray([[0, 0, 10, 10, 0], [20, 20, 30, 30, 2]])
    )
    ious = pairwise_iou(predictions.boxes, targets.boxes)
    assert ious[0, 0] == pytest.approx(1.0)
    assert ious[0, 1] == 0.0

    aware = match_detection_sets(predictions, targets, iou_threshold=0.5, class_aware=True)
    assert aware.pairs == ((0, 0, 1.0),)
    assert aware.unmatched_predictions == (1, 2)
    assert aware.unmatched_targets == (1,)
    agnostic = match_detection_sets(predictions, targets, iou_threshold=0.5, class_aware=False)
    assert len(agnostic.pairs) == 2
    with pytest.raises(ValueError, match="iou_threshold"):
        match_detection_sets(predictions, targets, iou_threshold=0, class_aware=True)
    assert pairwise_iou(np.empty((0, 4)), targets.boxes).shape == (0, 2)


def test_precision_recall_f1_handles_empty_and_nonempty_counts() -> None:
    assert precision_recall_f1(0, 0, 0) == (1.0, 1.0, 1.0)
    assert precision_recall_f1(1, 1, 1) == pytest.approx((0.5, 0.5, 0.5))


def test_diagnoser_compares_normal_models_and_bounds_history() -> None:
    base = FakeModel(
        [
            FakeResult([[0, 0, 10, 10, 0.9, 0]]),
            FakeResult([[0, 0, 10, 10, 0.9, 0]]),
            FakeResult([[0, 0, 10, 10, 0.9, 0]]),
        ]
    )
    comparison = FakeModel(
        [
            FakeResult([[1, 1, 11, 11, 0.85, 0]]),
            FakeResult([[1, 1, 11, 11, 0.85, 0]]),
            FakeResult([[1, 1, 11, 11, 0.85, 0]]),
        ]
    )
    diagnoser = ConfusionDiagnoser(
        "base",
        "comparison",
        cfg=FlatConfig(settings_values()),
        model_loader=loader_for(base=base, comparison=comparison),
    )
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    for _ in range(3):
        result, returned_base = diagnoser.compare_inference(frame)
        assert result["status"] == "normal"
        assert result["agreement_f1"] == 1.0
        assert result["confidence_shift"] == pytest.approx(0.05)
        assert isinstance(returned_base, FakeResult)
    stats = diagnoser.get_statistics()
    assert stats["comparison_count"] == 3
    assert len(stats["history"]) == 2
    assert base.calls[0][1]["conf"] == 0.25
    assert base.calls[0][1]["device"] == "cpu"
    assert base.calls[0][1]["imgsz"] == 640


def test_diagnoser_reports_count_and_class_degradation_and_empty_agreement() -> None:
    base = FakeModel(
        [
            FakeResult([[0, 0, 10, 10, 0.9, 0]]),
            FakeResult([[0, 0, 10, 10, 0.9, 0]]),
            FakeResult([]),
        ]
    )
    comparison = FakeModel(
        [
            FakeResult([]),
            FakeResult([[0, 0, 10, 10, 0.9, 1]]),
            FakeResult([]),
        ]
    )
    diagnoser = ConfusionDiagnoser(
        "base",
        "comparison",
        cfg=FlatConfig(settings_values()),
        model_loader=loader_for(base=base, comparison=comparison),
    )
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    count_diff, _ = diagnoser.compare_inference(frame)
    class_diff, _ = diagnoser.compare_inference(frame)
    empty, _ = diagnoser.compare_inference(frame)
    assert count_diff["status"] == "degraded"
    assert count_diff["fp32_only_count"] == 1
    assert class_diff["class_mismatch_count"] == 1
    assert class_diff["agreement_f1"] == 0.0
    assert empty["status"] == "normal"
    assert empty["agreement_f1"] == 1.0


def test_diagnoser_baseline_only_and_prediction_contract_failures() -> None:
    base = FakeModel([FakeResult([[0, 0, 10, 10, 0.9, 0]])])
    diagnoser = ConfusionDiagnoser(
        "base",
        cfg=FlatConfig(settings_values()),
        model_loader=loader_for(base=base),
    )
    result, _ = diagnoser.compare_inference("image.jpg")
    assert result == {"fp32_count": 1, "status": "baseline_only", "diff_score": 0.0}

    with pytest.raises(ValueError, match="must not be None"):
        diagnoser.compare_inference(None)
    with pytest.raises(ValueError, match="non-empty"):
        diagnoser.compare_inference(np.empty((0, 0)))
    with pytest.raises(ValueError, match="must not be empty"):
        diagnoser.compare_inference("")

    invalid = ConfusionDiagnoser(
        "invalid",
        cfg=FlatConfig(settings_values()),
        model_loader=loader_for(invalid=FakeModel()),
    )
    with pytest.raises(ValueError, match="expected 1"):
        invalid.compare_inference("image.jpg")
    assert invalid.get_statistics()["comparison_failures"] == 1


def test_diagnoser_accumulates_class_metrics_and_resets() -> None:
    diagnoser = ConfusionDiagnoser(
        "base",
        cfg=FlatConfig(settings_values()),
        model_loader=loader_for(base=FakeModel()),
    )
    predictions = np.asarray(
        [
            [0, 0, 10, 10, 0.9, 0],
            [20, 20, 30, 30, 0.8, 1],
            [40, 40, 50, 50, 0.1, 2],
        ]
    )
    targets = np.asarray(
        [
            [0, 0, 10, 10, 0],
            [40, 40, 50, 50, 2],
        ]
    )
    summary = diagnoser.update_confusion_matrix(predictions, targets)
    assert summary["totals"] == {
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
    }
    assert summary["per_class"][0]["tp"] == 1
    assert summary["per_class"][1]["fp"] == 1
    assert summary["per_class"][2]["fn"] == 1
    second = diagnoser.update_confusion_matrix([], [])
    assert second["updates"] == 2
    diagnoser.reset_confusion_matrix()
    assert diagnoser.get_confusion_summary()["updates"] == 0


def test_diagnoser_model_loading_is_transactional_and_validated() -> None:
    with pytest.raises(ValueError, match="model_fp32_path"):
        ConfusionDiagnoser("", cfg=FlatConfig(settings_values()), model_loader=lambda _path: None)
    base = FakeModel()
    with pytest.raises(RuntimeError, match="load failed"):
        ConfusionDiagnoser(
            "base",
            "comparison",
            cfg=FlatConfig(settings_values()),
            model_loader=loader_for(base=base, comparison=RuntimeError("load failed")),
        )
    assert base.closed is True
    with pytest.raises(RuntimeError, match="returned None"):
        ConfusionDiagnoser(
            "base",
            cfg=FlatConfig(settings_values()),
            model_loader=lambda _path: None,
        )


def test_diagnoser_close_context_and_close_failure_paths() -> None:
    base = FakeModel()
    comparison = FakeModel()
    diagnoser = ConfusionDiagnoser(
        Path("base"),
        "comparison",
        cfg=FlatConfig(settings_values()),
        model_loader=loader_for(base=base, comparison=comparison),
    )
    with diagnoser as entered:
        assert entered is diagnoser
    assert base.closed and comparison.closed
    diagnoser.close()
    with pytest.raises(RuntimeError, match="closed"):
        diagnoser.compare_inference("image.jpg")
    with pytest.raises(RuntimeError, match="closed"):
        diagnoser.update_confusion_matrix([], [])

    failing = FakeModel()
    failing.close_error = RuntimeError("close failed")
    diagnoser = ConfusionDiagnoser(
        "base",
        cfg=FlatConfig(settings_values()),
        model_loader=loader_for(base=failing),
    )
    with pytest.raises(RuntimeError, match="failed to close"):
        diagnoser.close()
    assert diagnoser.get_statistics()["closed"] is True


def test_statistics_are_defensive_copies() -> None:
    diagnoser = ConfusionDiagnoser(
        "base",
        cfg=FlatConfig(settings_values()),
        model_loader=loader_for(base=FakeModel([FakeResult([])])),
    )
    diagnoser.compare_inference("image.jpg")
    stats = diagnoser.get_statistics()
    stats["history"].clear()
    assert len(diagnoser.get_statistics()["history"]) == 1


def test_remaining_config_and_tensor_conversion_contracts() -> None:
    for key, value in (
        ("confusion_diagnoser.match_iou_threshold", True),
        ("confusion_diagnoser.match_iou_threshold", object()),
    ):
        with pytest.raises(ValueError):
            ConfusionDiagnoserSettings.from_config(
                FlatConfig(settings_values(**{key: value}))
            )

    class TensorLike:
        def __init__(self, value):
            self.value = np.asarray(value)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.value

    detections = coerce_detection_set(
        {
            "boxes": TensorLike([[0, 0, 1, 1]]),
            "classes": TensorLike([0]),
            "scores": TensorLike([0.9]),
        }
    )
    assert len(detections) == 1
    assert len(coerce_detection_set([[0, 0, 1, 1, 0.9, 0]])) == 1
    with pytest.raises(ValueError, match="min_score"):
        coerce_detection_set([], min_score=object())
    with pytest.raises(ValueError, match="min_score"):
        coerce_detection_set([], min_score=float("inf"))
    with pytest.raises(ValueError, match="shape"):
        coerce_detection_set({"boxes": [0, 0, 1], "classes": 0})

    class FakeRuntime:
        def __init__(self, _cfg) -> None:
            self.loaded = []
            self.released = False

        def load(self, path) -> None:
            self.loaded.append(path)

        def release(self) -> None:
            self.released = True

    runtime = FakeRuntime(None)
    loaded = ConfusionDiagnoser._load_yolo_model(
        "model.pt",
        runtime_factory=lambda _cfg: runtime,
    )
    assert loaded is runtime
    assert runtime.loaded == ["model.pt"]


def test_default_base_runtime_uses_policy_and_closes() -> None:
    config = FlatConfig(settings_values())

    class FakeRuntime:
        def __init__(self, runtime_config) -> None:
            self.config = runtime_config
            self.loaded = []
            self.calls = []
            self.closed = False

        def load(self, path) -> None:
            self.loaded.append(path)

        def __call__(self, source, **kwargs):
            self.calls.append((source, kwargs))
            return [FakeResult([])]

        def close(self) -> None:
            self.closed = True

        release = close

    runtime = FakeRuntime(config)
    diagnoser = ConfusionDiagnoser(
        None,
        cfg=config,
        runtime_factory=lambda runtime_config: (
            runtime
            if runtime_config is config
            else pytest.fail("unexpected runtime config")
        ),
    )

    assert runtime.loaded == [None]
    comparison, _result = diagnoser.compare_inference(
        np.zeros((8, 8, 3), dtype=np.uint8)
    )
    assert comparison["status"] == "baseline_only"
    assert "device" not in runtime.calls[0][1]

    diagnoser.close()
    assert runtime.closed is True


def test_comparison_loader_none_and_non_sequence_prediction() -> None:
    base = FakeModel()

    def none_comparison(path: str):
        return base if path == "base" else None

    with pytest.raises(RuntimeError, match="comparison model loader returned None"):
        ConfusionDiagnoser(
            "base",
            "comparison",
            cfg=FlatConfig(settings_values()),
            model_loader=none_comparison,
        )
    assert base.closed is True

    class NonSequenceModel:
        def __call__(self, *_args, **_kwargs):
            return object()

    diagnoser = ConfusionDiagnoser(
        "base",
        cfg=FlatConfig(settings_values()),
        model_loader=lambda _path: NonSequenceModel(),
    )
    with pytest.raises(TypeError, match="result sequence"):
        diagnoser.compare_inference("image.jpg")
