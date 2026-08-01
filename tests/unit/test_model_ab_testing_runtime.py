from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import pytest
import yaml

from yolov8.utils.ai import ab_testing_support
from yolov8.utils.ai.ab_testing_config import ABTestingSettings
from yolov8.utils.ai.model_ab_testing import (
    ModelABTester,
    ModelABTesting,
    ModelVariant,
    TestStatus,
    create_ab_tester,
)
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "config.yaml.stable",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)
EXPECTED_CONFIG = {
    "monitor_interval_seconds": 0.25,
    "thread_join_timeout_seconds": 5.0,
    "metrics_history_size": 1000,
    "default_min_requests": 100,
    "default_success_metric": "avg_inference_time",
    "default_success_threshold": 0.1,
    "default_evaluation_criteria": "speed",
    "offline_warmup_rounds": 1,
    "offline_alternate_order": True,
    "report_directory": "runs/reports/ab_tests",
    "random_seed": None,
    "comprehensive_speed_weight": 0.3,
    "comprehensive_confidence_weight": 0.4,
    "comprehensive_reliability_weight": 0.3,
}


class _Config:
    def __init__(self, report_directory: Path, **overrides) -> None:
        values = {
            "ab_testing.monitor_interval_seconds": 0.01,
            "ab_testing.thread_join_timeout_seconds": 1.0,
            "ab_testing.metrics_history_size": 20,
            "ab_testing.default_min_requests": 2,
            "ab_testing.default_success_metric": "avg_inference_time",
            "ab_testing.default_success_threshold": 0.1,
            "ab_testing.default_evaluation_criteria": "speed",
            "ab_testing.offline_warmup_rounds": 1,
            "ab_testing.offline_alternate_order": True,
            "ab_testing.report_directory": str(report_directory),
            "ab_testing.random_seed": 7,
            "ab_testing.comprehensive_speed_weight": 0.3,
            "ab_testing.comprehensive_confidence_weight": 0.4,
            "ab_testing.comprehensive_reliability_weight": 0.3,
            "prediction.conf": 0.4,
            "prediction.iou": 0.5,
            "prediction.device": "cuda:0",
            "prediction.imgsz": 640,
            "prediction.half_precision": False,
            "prediction.max_det": 300,
        }
        values.update(overrides)
        self._values = values

    def get(self, key: str, default=None):
        return self._values.get(key, default)


class _Boxes:
    def __init__(self, confidences: list[float]) -> None:
        self.conf = confidences


class _Result:
    def __init__(self, confidences: list[float]) -> None:
        self.boxes = _Boxes(confidences)


class _FakeModel:
    def __init__(
        self,
        confidences: list[float] | None = None,
        *,
        delay: float = 0.0,
        fail: bool = False,
    ) -> None:
        self.confidences = list(confidences or [])
        self.delay = delay
        self.fail = fail
        self.calls = []
        self.closed = False
        self.entered = threading.Event()
        self.active_calls = 0
        self.max_active_calls = 0
        self.closed_while_active = False
        self._activity_lock = threading.Lock()

    def predict(self, source, **kwargs):
        self.calls.append((source, kwargs))
        with self._activity_lock:
            self.active_calls += 1
            self.max_active_calls = max(self.max_active_calls, self.active_calls)
            self.entered.set()
        try:
            if self.delay:
                time.sleep(self.delay)
            if self.fail:
                raise RuntimeError("inference failed")
            return [_Result(self.confidences)]
        finally:
            with self._activity_lock:
                self.active_calls -= 1

    def close(self) -> None:
        with self._activity_lock:
            self.closed_while_active = self.active_calls > 0
        self.closed = True


class _SequenceRandom:
    def __init__(self, values: list[float]) -> None:
        self._values = iter(values)

    def random(self) -> float:
        return next(self._values)


def _model_files(tmp_path: Path) -> tuple[Path, Path]:
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    return first, second


def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition did not become true before timeout")


def test_report_write_retries_transient_sharing_conflict(tmp_path, monkeypatch):
    real_replace = Path.replace
    attempts = 0

    def transient_replace(self, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(self, destination)

    monkeypatch.setattr(Path, "replace", transient_replace)

    report_path = ab_testing_support.write_report(
        logging.getLogger("test.ab.report.retry"),
        str(tmp_path),
        "transient",
        {"status": "completed"},
        FilesystemRetrySettings(2, 0),
    )

    assert attempts == 2
    assert report_path == tmp_path / "transient.json"
    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == "completed"
    assert not list(tmp_path.glob(".*.tmp"))


def test_ab_testing_config_is_identical_in_all_canonical_configs():
    for path in CONFIG_PATHS:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["ab_testing"] == EXPECTED_CONFIG, path


def test_settings_reject_invalid_weight_sum(tmp_path):
    config = _Config(
        tmp_path,
        **{
            "ab_testing.comprehensive_speed_weight": 0.5,
            "ab_testing.comprehensive_confidence_weight": 0.5,
            "ab_testing.comprehensive_reliability_weight": 0.5,
        },
    )
    with pytest.raises(ValueError, match="权重之和"):
        ABTestingSettings.from_config(config)


@pytest.mark.parametrize(
    "overrides,error_pattern",
    [
        ({"ab_testing.offline_warmup_rounds": 1.5}, "非负整数"),
        ({"ab_testing.offline_alternate_order": "true"}, "布尔值"),
        ({"ab_testing.random_seed": 2.5}, "random_seed"),
    ],
)
def test_settings_reject_lossy_or_ambiguous_types(tmp_path, overrides, error_pattern):
    with pytest.raises(ValueError, match=error_pattern):
        ABTestingSettings.from_config(_Config(tmp_path, **overrides))


@pytest.mark.parametrize(
    "key,value,error_pattern",
    [
        ("ab_testing.monitor_interval_seconds", None, "配置缺失"),
        ("ab_testing.monitor_interval_seconds", True, "正数"),
        ("ab_testing.monitor_interval_seconds", 0, "有限正数"),
        ("ab_testing.metrics_history_size", True, "正整数"),
        ("ab_testing.metrics_history_size", 1.5, "正整数"),
        ("ab_testing.default_min_requests", 0, "大于 0"),
        ("ab_testing.default_success_threshold", True, "非负数"),
        ("ab_testing.default_success_threshold", -0.1, "有限非负数"),
        ("ab_testing.default_success_metric", "unknown", "成功指标"),
        ("ab_testing.default_evaluation_criteria", "unknown", "评判标准"),
        ("ab_testing.report_directory", ".", "报告目录"),
        ("ab_testing.random_seed", True, "random_seed"),
        ("ab_testing.random_seed", "bad", "random_seed"),
        ("ab_testing.comprehensive_speed_weight", True, "非负数"),
        ("ab_testing.comprehensive_speed_weight", -0.1, "有限非负数"),
    ],
)
def test_settings_reject_invalid_required_values(tmp_path, key, value, error_pattern):
    with pytest.raises(ValueError, match=error_pattern):
        ABTestingSettings.from_config(_Config(tmp_path, **{key: value}))


@pytest.mark.parametrize(
    "test_id,variants",
    [
        ("../escape", None),
        ("valid", "one"),
        ("valid", "duplicate_id"),
        ("valid", "duplicate_path"),
        ("valid", "zero_weight"),
    ],
)
def test_create_test_rejects_invalid_contracts(tmp_path, test_id, variants):
    first, second = _model_files(tmp_path)
    if variants is None:
        model_variants = [
            ModelVariant("a", str(first)),
            ModelVariant("b", str(second)),
        ]
    elif variants == "one":
        model_variants = [ModelVariant("a", str(first))]
    elif variants == "duplicate_id":
        model_variants = [
            ModelVariant("a", str(first)),
            ModelVariant("a", str(second)),
        ]
    elif variants == "duplicate_path":
        model_variants = [
            ModelVariant("a", str(first)),
            ModelVariant("b", str(first)),
        ]
    else:
        model_variants = [
            ModelVariant("a", str(first), 0.0),
            ModelVariant("b", str(second), 1.0),
        ]
    loader_calls = []
    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: loader_calls.append(path) or _FakeModel(),
    )

    assert tester.create_test(test_id, model_variants) is False
    assert tester.tests == {}
    assert loader_calls == []


def test_model_loading_is_transactional_and_closes_partial_load(tmp_path):
    first, second = _model_files(tmp_path)
    loaded = _FakeModel()

    def loader(path: str):
        if Path(path).name == first.name:
            return loaded
        raise RuntimeError("load failed")

    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=loader,
    )

    assert (
        tester.create_test(
            "transaction",
            [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
        )
        is False
    )
    assert loaded.closed is True
    assert tester.tests == {}
    assert tester.model_instances == {}


@pytest.mark.parametrize(
    "test_id,weight,min_requests,auto_switch",
    [
        ("CON", 0.5, 1, True),
        ("trailing.", 0.5, 1, True),
        ("typed", True, 1, True),
        ("typed", 0.5, 1.5, True),
        ("typed", 0.5, 1, "false"),
    ],
)
def test_create_test_rejects_unsafe_ids_and_ambiguous_types(
    tmp_path,
    test_id,
    weight,
    min_requests,
    auto_switch,
):
    first, second = _model_files(tmp_path)
    load_calls = []
    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: load_calls.append(path) or _FakeModel(),
    )

    assert not tester.create_test(
        test_id,
        [ModelVariant("a", str(first), weight), ModelVariant("b", str(second), 0.5)],
        min_requests=min_requests,
        auto_switch=auto_switch,
    )
    assert load_calls == []


def test_create_normalizes_a_copy_and_factory_forwards_dependencies(tmp_path):
    first, second = _model_files(tmp_path)
    models = {first.name: _FakeModel(), second.name: _FakeModel()}
    variants = [
        ModelVariant("a", str(first), 2.0),
        ModelVariant("b", str(second), 1.0),
    ]
    tester = create_ab_tester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
    )

    assert tester.create_test("normalized", variants)
    assert variants[0].weight == 2.0
    assert [
        item.weight for item in tester.tests["normalized"].model_variants
    ] == pytest.approx([2 / 3, 1 / 3])
    assert tester.test_status["normalized"] == TestStatus.PAUSED
    assert set(tester.model_instances) == {"a", "b"}
    tester.shutdown()
    assert all(model.closed for model in models.values())


def test_weighted_prediction_updates_success_and_failure_metrics(tmp_path):
    first, second = _model_files(tmp_path)
    model_a = _FakeModel([0.4, 0.8])
    model_b = _FakeModel(fail=True)
    models = {first.name: model_a, second.name: model_b}
    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
        random_generator=_SequenceRandom([0.1, 0.9]),
    )
    assert tester.create_test(
        "metrics",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
    )
    assert tester.start_test("metrics")

    result = tester.predict("metrics", "frame.jpg")
    assert result["model_id"] == "a"
    with pytest.raises(RuntimeError, match="inference failed"):
        tester.predict("metrics", "frame.jpg")

    metrics = tester.get_test_metrics("metrics")
    assert metrics["a"]["successful_requests"] == 1
    assert metrics["a"]["avg_confidence"] == pytest.approx(0.6)
    assert metrics["a"]["total_detections"] == 2
    assert metrics["b"]["failed_requests"] == 1
    assert metrics["b"]["error_rate"] == 1.0
    assert model_a.calls[0][1] == {
        "conf": 0.4,
        "iou": 0.5,
        "device": "cuda:0",
        "imgsz": 640,
        "half": False,
        "max_det": 300,
        "verbose": False,
    }
    assert tester.stop_test("metrics")
    assert tester.test_status["metrics"] == TestStatus.PAUSED
    assert "metrics" not in tester.report_paths
    tester.shutdown()


def test_same_model_predictions_are_serialized(tmp_path):
    first, second = _model_files(tmp_path)
    model_a = _FakeModel([0.7], delay=0.05)
    models = {first.name: model_a, second.name: _FakeModel()}
    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
    )
    assert tester.create_test(
        "serialized",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
    )
    assert tester.start_test("serialized", monitor=False)

    barrier = threading.Barrier(3)
    results = []
    errors = []

    def predict() -> None:
        try:
            barrier.wait()
            results.append(tester.predict_variant("serialized", "a", "frame.jpg"))
        except Exception as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    workers = [threading.Thread(target=predict) for _ in range(2)]
    for worker in workers:
        worker.start()
    barrier.wait()
    for worker in workers:
        worker.join(timeout=2.0)

    assert not errors
    assert len(results) == 2
    assert model_a.max_active_calls == 1
    assert tester.get_test_metrics("serialized")["a"]["successful_requests"] == 2
    assert tester.stop_test("serialized")
    tester.shutdown()


def test_completion_waits_for_inflight_prediction_before_report_and_release(tmp_path):
    first, second = _model_files(tmp_path)
    model_a = _FakeModel([0.75], delay=0.1)
    models = {first.name: model_a, second.name: _FakeModel()}
    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
    )
    assert tester.create_test(
        "inflight",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
        min_requests=1,
    )
    assert tester.start_test("inflight", monitor=False)

    results = []
    worker = threading.Thread(
        target=lambda: results.append(
            tester.predict_variant("inflight", "a", "frame.jpg")
        )
    )
    worker.start()
    assert model_a.entered.wait(timeout=1.0)

    assert tester.complete_test("inflight")
    worker.join(timeout=1.0)
    report = json.loads(tester.report_paths["inflight"].read_text(encoding="utf-8"))

    assert not worker.is_alive()
    assert len(results) == 1
    assert report["metrics"]["a"]["successful_requests"] == 1
    assert model_a.closed is True
    assert model_a.closed_while_active is False


def test_completion_timeout_defers_cleanup_until_inflight_prediction_finishes(tmp_path):
    first, second = _model_files(tmp_path)
    model_a = _FakeModel([0.75], delay=0.1)
    models = {first.name: model_a, second.name: _FakeModel()}
    tester = ModelABTester(
        config_manager=_Config(
            tmp_path / "reports",
            **{"ab_testing.thread_join_timeout_seconds": 0.01},
        ),
        model_loader=lambda path: models[Path(path).name],
    )
    assert tester.create_test(
        "deferred_cleanup",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
        min_requests=1,
    )
    assert tester.start_test("deferred_cleanup", monitor=False)
    worker = threading.Thread(
        target=lambda: tester.predict_variant(
            "deferred_cleanup", "a", "frame.jpg"
        )
    )
    worker.start()
    assert model_a.entered.wait(timeout=1.0)

    assert tester.complete_test("deferred_cleanup") is False
    assert tester.test_status["deferred_cleanup"] == TestStatus.FAILED
    assert model_a.closed is False

    worker.join(timeout=1.0)
    _wait_until(lambda: model_a.closed and "deferred_cleanup" in tester.report_paths)
    report = json.loads(
        tester.report_paths["deferred_cleanup"].read_text(encoding="utf-8")
    )
    assert report["status"] == TestStatus.FAILED.value
    assert report["metrics"]["a"]["successful_requests"] == 1
    assert model_a.closed_while_active is False
    _wait_until(lambda: "deferred_cleanup" not in tester._cleanup_threads)


def test_monitor_failure_generates_failed_report_and_releases_models(tmp_path):
    first, second = _model_files(tmp_path)
    models = {first.name: _FakeModel(), second.name: _FakeModel()}
    calls = 0

    def monotonic() -> float:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise RuntimeError("clock failed")
        return 0.0

    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
        monotonic=monotonic,
    )
    assert tester.create_test(
        "monitor_failure",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
    )
    assert tester.start_test("monitor_failure")

    _wait_until(lambda: tester.test_status["monitor_failure"] == TestStatus.FAILED)
    _wait_until(lambda: all(model.closed for model in models.values()))
    report = json.loads(
        tester.report_paths["monitor_failure"].read_text(encoding="utf-8")
    )
    assert report["status"] == TestStatus.FAILED.value


def test_batch_results_accumulate_confidence_from_every_result(tmp_path):
    first, second = _model_files(tmp_path)

    class _BatchModel(_FakeModel):
        def predict(self, source, **kwargs):
            super().predict(source, **kwargs)
            return [_Result([0.2]), _Result([0.6, 1.0])]

    model_a = _BatchModel()
    models = {first.name: model_a, second.name: _FakeModel()}
    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
    )
    assert tester.create_test(
        "batch_metrics",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
    )
    assert tester.start_test("batch_metrics", monitor=False)

    tester.predict_variant("batch_metrics", "a", ["one.jpg", "two.jpg"])
    metrics = tester.get_test_metrics("batch_metrics")["a"]

    assert metrics["avg_confidence"] == pytest.approx(0.6)
    assert metrics["total_detections"] == 3
    tester.shutdown()


@pytest.mark.parametrize(
    "config_overrides,predict_kwargs,error_pattern",
    [
        ({}, {"conf": 1.1}, "conf"),
        ({}, {"imgsz": 0}, "imgsz"),
        ({"prediction.max_det": 0}, {}, "max_det"),
    ],
)
def test_prediction_rejects_invalid_inference_settings_before_model_call(
    tmp_path,
    config_overrides,
    predict_kwargs,
    error_pattern,
):
    first, second = _model_files(tmp_path)
    model_a = _FakeModel()
    models = {first.name: model_a, second.name: _FakeModel()}
    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports", **config_overrides),
        model_loader=lambda path: models[Path(path).name],
    )
    assert tester.create_test(
        "invalid_prediction",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
    )
    assert tester.start_test("invalid_prediction", monitor=False)

    with pytest.raises(ValueError, match=error_pattern):
        tester.predict_variant(
            "invalid_prediction", "a", "frame.jpg", **predict_kwargs
        )

    assert model_a.calls == []
    assert tester.get_test_metrics("invalid_prediction")["a"]["total_requests"] == 0
    tester.shutdown()


@pytest.mark.parametrize(
    "candidate_time,expected_winner,expected_switches",
    [(0.95, "a", 0), (0.5, "b", 1)],
)
def test_threshold_controls_winner_switch_report_and_release(
    tmp_path,
    candidate_time,
    expected_winner,
    expected_switches,
):
    first, second = _model_files(tmp_path)
    model_a = _FakeModel()
    model_b = _FakeModel()
    models = {first.name: model_a, second.name: model_b}
    switches = []
    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
        switch_callback=lambda test_id, variant: switches.append(
            (test_id, variant.model_id)
        ),
    )
    assert tester.create_test(
        "winner",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
        min_requests=2,
        success_threshold=0.1,
    )
    assert tester.start_test("winner")
    for _ in range(2):
        tester._update_metrics("winner", "a", 1.0, [_Result([0.5])])
        tester._update_metrics("winner", "b", candidate_time, [_Result([0.5])])

    assert tester.complete_test("winner")
    assert tester.get_winner("winner").model_id == expected_winner
    assert tester.get_statistics()["auto_switches"] == expected_switches
    assert len(switches) == expected_switches
    assert all(model.closed for model in models.values())
    report = json.loads(tester.report_paths["winner"].read_text(encoding="utf-8"))
    assert report["winner_model_id"] == expected_winner
    assert report["config"]["min_requests_per_variant"] == 2


def test_duration_completes_without_requests_and_releases_models(tmp_path):
    first, second = _model_files(tmp_path)
    models = {first.name: _FakeModel(), second.name: _FakeModel()}
    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
    )
    assert tester.create_test(
        "duration",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
        duration=0.03,
        min_requests=100,
    )
    assert tester.start_test("duration")

    _wait_until(lambda: tester.test_status["duration"] == TestStatus.COMPLETED)
    assert tester.get_winner("duration") is None
    assert tester.report_paths["duration"].is_file()
    assert all(model.closed for model in models.values())
    _wait_until(lambda: not tester.test_threads["duration"].is_alive())


def test_monitor_completes_after_every_variant_reaches_request_target(tmp_path):
    first, second = _model_files(tmp_path)
    models = {first.name: _FakeModel([0.5]), second.name: _FakeModel([0.7])}
    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
    )
    assert tester.create_test(
        "request_target",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
        min_requests=1,
    )
    assert tester.start_test("request_target")

    tester.predict_variant("request_target", "a", "frame.jpg")
    tester.predict_variant("request_target", "b", "frame.jpg")

    _wait_until(lambda: tester.test_status["request_target"] == TestStatus.COMPLETED)
    assert tester.report_paths["request_target"].is_file()
    assert all(model.closed for model in models.values())
    _wait_until(lambda: not tester.test_threads["request_target"].is_alive())


def test_paused_test_can_resume_without_double_counting_statistics(tmp_path):
    first, second = _model_files(tmp_path)
    models = {first.name: _FakeModel(), second.name: _FakeModel()}
    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
    )
    assert tester.create_test(
        "resume",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
    )
    assert tester.start_test("resume", monitor=False)
    assert tester.stop_test("resume")
    assert tester.start_test("resume", monitor=False)
    assert tester.get_statistics()["total_tests"] == 1
    assert tester.complete_test("resume")
    assert tester.start_test("resume", monitor=False) is False


def test_invalid_lifecycle_operations_are_rejected_without_model_calls(tmp_path):
    first, second = _model_files(tmp_path)
    model_a = _FakeModel()
    models = {first.name: model_a, second.name: _FakeModel()}
    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
    )
    assert tester.start_test("missing") is False
    assert tester.complete_test("missing") is False
    assert tester.stop_test("missing") is False
    assert tester.get_test_metrics("missing") is None
    assert tester.get_winner("missing") is None
    assert tester.create_test(
        "states",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
    )

    with pytest.raises(ValueError, match="未运行"):
        tester.predict_variant("states", "a", "frame.jpg")
    with pytest.raises(ValueError, match="不存在模型"):
        tester.warmup_variant("states", "missing", "frame.jpg")
    assert tester.start_test("states", monitor=False)
    assert tester.start_test("states", monitor=False) is False
    with pytest.raises(ValueError, match="暂停状态"):
        tester.warmup_variant("states", "a", "frame.jpg")
    with pytest.raises(ValueError, match="不存在模型"):
        tester.predict_variant("states", "missing", "frame.jpg")

    assert model_a.calls == []
    tester.shutdown()


def test_auto_switch_callback_failure_does_not_corrupt_completed_report(tmp_path):
    first, second = _model_files(tmp_path)
    models = {first.name: _FakeModel(), second.name: _FakeModel()}

    def fail_switch(_test_id, _variant):
        raise RuntimeError("switch failed")

    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
        switch_callback=fail_switch,
    )
    assert tester.create_test(
        "switch_failure",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
        min_requests=1,
    )
    assert tester.start_test("switch_failure", monitor=False)
    tester._update_metrics("switch_failure", "a", 1.0, [_Result([0.5])])
    tester._update_metrics("switch_failure", "b", 0.5, [_Result([0.5])])

    assert tester.complete_test("switch_failure")
    assert tester.test_status["switch_failure"] == TestStatus.COMPLETED
    assert tester.get_statistics()["auto_switches"] == 0
    assert tester.report_paths["switch_failure"].is_file()


def test_report_write_failure_marks_test_failed_but_still_releases_models(tmp_path):
    first, second = _model_files(tmp_path)
    blocked_report_path = tmp_path / "report_file"
    blocked_report_path.write_text("not a directory", encoding="utf-8")
    models = {first.name: _FakeModel(), second.name: _FakeModel()}
    tester = ModelABTester(
        config_manager=_Config(blocked_report_path),
        model_loader=lambda path: models[Path(path).name],
    )
    assert tester.create_test(
        "report_failure",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
        min_requests=1,
    )
    assert tester.start_test("report_failure", monitor=False)

    assert tester.complete_test("report_failure") is False
    assert tester.test_status["report_failure"] == TestStatus.FAILED
    assert "report_failure" not in tester.report_paths
    assert all(model.closed for model in models.values())


def test_shutdown_stops_running_monitor_and_releases_models(tmp_path):
    first, second = _model_files(tmp_path)
    models = {first.name: _FakeModel(), second.name: _FakeModel()}
    tester = ModelABTester(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
    )
    assert tester.create_test(
        "shutdown",
        [ModelVariant("a", str(first)), ModelVariant("b", str(second))],
    )
    assert tester.start_test("shutdown")

    tester.shutdown()

    assert tester.test_status["shutdown"] == TestStatus.PAUSED
    assert all(model.closed for model in models.values())
    assert not tester.test_threads["shutdown"].is_alive()


def test_offline_ab_test_loads_each_model_once_and_uses_config_thresholds(tmp_path):
    first, second = _model_files(tmp_path)
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")

    class _ManualClock:
        def __init__(self) -> None:
            self.value = 0.0

        def __call__(self) -> float:
            return self.value

        def advance(self, seconds: float) -> None:
            self.value += seconds

    clock = _ManualClock()

    class _ClockedModel(_FakeModel):
        def __init__(self, confidences: list[float], duration: float) -> None:
            super().__init__(confidences)
            self.duration = duration

        def predict(self, *args, **kwargs):
            result = super().predict(*args, **kwargs)
            clock.advance(self.duration)
            return result

    models = {
        first.name: _ClockedModel([0.7], duration=0.03),
        second.name: _ClockedModel([0.8], duration=0.001),
    }
    load_calls = []

    def loader(path: str):
        load_calls.append(Path(path).name)
        return models[Path(path).name]

    service = ModelABTesting(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=loader,
        monotonic=clock,
    )
    result = service.run_ab_test(str(first), str(second), [str(image)])

    assert result.winner == str(second.resolve())
    assert 0.0 <= result.confidence <= 1.0
    assert load_calls == [first.name, second.name]
    assert result.metrics["model_a"]["successful_requests"] == 1
    assert result.metrics["model_b"]["successful_requests"] == 1
    assert result.metrics["model_a"]["avg_inference_time"] == pytest.approx(0.03)
    assert result.metrics["model_b"]["avg_inference_time"] == pytest.approx(0.001)
    assert all(model.closed for model in models.values())
    assert service.tester.report_paths[result.test_id].is_file()


def test_offline_ab_test_warms_up_without_polluting_metrics_and_alternates_order(
    tmp_path,
):
    first, second = _model_files(tmp_path)
    images = [tmp_path / "one.jpg", tmp_path / "two.jpg"]
    for image in images:
        image.write_bytes(b"image")
    call_order = []

    class _OrderedModel(_FakeModel):
        def __init__(self, model_id: str) -> None:
            super().__init__([0.7])
            self.model_id = model_id

        def predict(self, source, **kwargs):
            call_order.append(self.model_id)
            return super().predict(source, **kwargs)

    models = {first.name: _OrderedModel("a"), second.name: _OrderedModel("b")}
    service = ModelABTesting(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
    )

    result = service.run_ab_test(
        str(first), str(second), [str(image) for image in images]
    )

    assert call_order == ["a", "b", "a", "b", "b", "a"]
    assert result.metrics["model_a"]["total_requests"] == 2
    assert result.metrics["model_b"]["total_requests"] == 2
    assert len(models[first.name].calls) == 3
    assert len(models[second.name].calls) == 3


def test_offline_ab_test_rejects_same_model_path(tmp_path):
    first, _second = _model_files(tmp_path)
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    service = ModelABTesting(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda _path: _FakeModel(),
    )

    with pytest.raises(ValueError, match="两个不同"):
        service.run_ab_test(str(first), str(first), [str(image)])


def test_offline_ab_test_rejects_missing_data_unknown_criteria_and_all_failures(
    tmp_path,
):
    first, second = _model_files(tmp_path)
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    config = _Config(tmp_path / "reports")

    service = ModelABTesting(
        config_manager=config, model_loader=lambda _path: _FakeModel()
    )
    with pytest.raises(FileNotFoundError):
        service.run_ab_test(str(first), str(second), [str(tmp_path / "missing.jpg")])
    with pytest.raises(ValueError, match="评判标准"):
        service.run_ab_test(
            str(first),
            str(second),
            [str(image)],
            evaluation_criteria="unknown",
        )

    failing = ModelABTesting(
        config_manager=config,
        model_loader=lambda _path: _FakeModel(fail=True),
    )
    with pytest.raises(RuntimeError, match="paired comparison aborted"):
        failing.run_ab_test(str(first), str(second), [str(image)])


def test_offline_ab_test_rejects_unpaired_prediction_results(tmp_path):
    first, second = _model_files(tmp_path)
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    models = {
        first.name: _FakeModel([0.8]),
        second.name: _FakeModel([0.7], fail=True),
    }
    service = ModelABTesting(
        config_manager=_Config(tmp_path / "reports"),
        model_loader=lambda path: models[Path(path).name],
    )

    with pytest.raises(RuntimeError, match="paired comparison aborted"):
        service.run_ab_test(str(first), str(second), [str(image)])

    assert all(model.closed for model in models.values())
