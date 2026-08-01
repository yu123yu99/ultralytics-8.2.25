from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest

from yolov8.utils.ai.ab_testing_runtime import (
    ModelABTester,
    _default_model_loader as load_ab_model,
)
from yolov8.utils.ai.ab_testing_types import ModelVariant
from yolov8.utils.model.advanced_ensemble import (
    AdvancedEnsemble,
    _default_model_loader as load_ensemble_model,
)


class _Runtime:
    def __init__(self, config: Any, *, fail: bool = False) -> None:
        self.config = config
        self.fail = fail
        self.loaded_path: str | None = None
        self.closed = False

    def load(self, model_path: str | None) -> None:
        if self.fail:
            raise RuntimeError("runtime load failed")
        self.loaded_path = model_path

    def predict(self, _source: Any, **_kwargs: Any) -> list[Any]:
        return []

    def release(self) -> None:
        self.closed = True

    close = release


def _ensemble_config() -> dict[str, Any]:
    return {
        "advanced_ensemble": {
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
            "shutdown_timeout_seconds": 1.0,
        },
        "prediction": {
            "conf": 0.1,
            "iou": 0.5,
            "device": "cpu",
            "imgsz": 640,
            "half_precision": False,
        },
    }


class _ABConfig:
    def __init__(self, report_directory: Path) -> None:
        self._values = {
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
            "prediction.device": "cpu",
            "prediction.imgsz": 640,
            "prediction.half_precision": False,
            "prediction.max_det": 300,
            "filesystem.persistence.retry_attempts": 1,
            "filesystem.persistence.retry_delay_seconds": 0.0,
        }

    def get(self, key: str, default: Any = None) -> Any:
        return self._values.get(key, default)


def _model_files(tmp_path: Path) -> tuple[Path, Path]:
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    return first, second


@pytest.mark.parametrize("loader", [load_ensemble_model, load_ab_model])
def test_default_loader_releases_runtime_after_load_failure(
    loader: Callable[..., Any],
) -> None:
    runtime = _Runtime(None, fail=True)

    with pytest.raises(RuntimeError, match="runtime load failed"):
        loader("model.pt", runtime_factory=lambda _config: runtime)

    assert runtime.closed is True


@pytest.mark.parametrize("loader", [load_ensemble_model, load_ab_model])
def test_default_loader_preserves_load_error_when_cleanup_fails(
    loader: Callable[..., Any],
) -> None:
    class BrokenCleanupRuntime(_Runtime):
        def release(self) -> None:
            raise RuntimeError("cleanup failed")

    runtime = BrokenCleanupRuntime(None, fail=True)

    with pytest.raises(RuntimeError, match="runtime load failed"):
        loader("model.pt", runtime_factory=lambda _config: runtime)


def test_advanced_ensemble_wires_runtime_factory_and_closes_models(
    tmp_path: Path,
) -> None:
    paths = _model_files(tmp_path)
    config = _ensemble_config()
    runtimes: list[_Runtime] = []

    def runtime_factory(runtime_config: Any) -> _Runtime:
        runtime = _Runtime(runtime_config)
        runtimes.append(runtime)
        return runtime

    ensemble = AdvancedEnsemble(
        [str(path) for path in paths],
        config_manager=config,
        runtime_factory=runtime_factory,
    )

    assert [runtime.config for runtime in runtimes] == [config, config]
    assert [runtime.loaded_path for runtime in runtimes] == [
        str(path.resolve()) for path in paths
    ]

    ensemble.shutdown()
    assert all(runtime.closed for runtime in runtimes)


def test_ab_tester_wires_runtime_factory_and_closes_models(
    tmp_path: Path,
) -> None:
    paths = _model_files(tmp_path)
    config = _ABConfig(tmp_path / "reports")
    runtimes: list[_Runtime] = []

    def runtime_factory(runtime_config: Any) -> _Runtime:
        runtime = _Runtime(runtime_config)
        runtimes.append(runtime)
        return runtime

    tester = ModelABTester(
        config_manager=config,
        runtime_factory=runtime_factory,
    )
    variants = [
        ModelVariant("first", str(paths[0]), 0.5),
        ModelVariant("second", str(paths[1]), 0.5),
    ]

    assert tester.create_test("runtime-policy", variants) is True
    assert [runtime.config for runtime in runtimes] == [config, config]
    assert [runtime.loaded_path for runtime in runtimes] == [
        str(path.resolve()) for path in paths
    ]

    tester.shutdown()
    assert all(runtime.closed for runtime in runtimes)
