from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from yolov8.optimization import hardware_profiler as profiler_module
from yolov8.utils import model_manager as model_manager_module


class _ThresholdModel(torch.nn.Module):
    def __init__(self, maximum_batch: int, attempts: list[int]) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.maximum_batch = maximum_batch
        self.attempts = attempts

    def forward(self, inputs):
        batch_size = int(inputs.shape[0])
        self.attempts.append(batch_size)
        if batch_size > self.maximum_batch:
            raise RuntimeError("CPU out of memory")
        return inputs.sum() * self.weight


def _install_model(monkeypatch, model) -> None:
    wrapper = SimpleNamespace(model=model)
    monkeypatch.setattr(
        model_manager_module.model_manager,
        "get_model",
        lambda _path, **_kwargs: wrapper,
    )


def test_hardware_profiler_unwraps_runtime_and_yolo_layers(monkeypatch) -> None:
    raw_model = _ThresholdModel(maximum_batch=1, attempts=[])
    yolo_wrapper = SimpleNamespace(model=raw_model)
    runtime = SimpleNamespace(model=yolo_wrapper)
    monkeypatch.setattr(
        model_manager_module.model_manager,
        "get_model",
        lambda _path, **_kwargs: runtime,
    )
    profiler = profiler_module.HardwareProfiler("model.pt", device="cpu")

    loaded_runtime, loaded_raw_model = profiler._load_model(torch.device("cpu"))

    assert loaded_runtime is runtime
    assert loaded_raw_model is raw_model
    assert loaded_raw_model.training is False


def test_hardware_profiler_growth_advances_from_one_and_binary_searches_limit(
    monkeypatch,
) -> None:
    attempts: list[int] = []
    _install_model(monkeypatch, _ThresholdModel(maximum_batch=3, attempts=attempts))
    profiler = profiler_module.HardwareProfiler("model.pt", device="cpu")

    result = profiler.profile_max_batch_size(
        imgsz=8,
        start_batch=1,
        max_limit=8,
        growth_factor=1.5,
    )

    assert result == {
        "max_safe_batch_size": 3,
        "max_tried_batch_size": 4,
        "imgsz": 8,
        "device": "cpu",
    }
    assert attempts == [1, 1, 2, 3, 5, 4]


def test_hardware_profiler_reports_limit_reached_without_oom(monkeypatch) -> None:
    attempts: list[int] = []
    _install_model(monkeypatch, _ThresholdModel(maximum_batch=10, attempts=attempts))
    profiler = profiler_module.HardwareProfiler("model.pt", device="cpu")

    result = profiler.profile_max_batch_size(
        imgsz=8,
        start_batch=1,
        max_limit=4,
        growth_factor=1.5,
    )

    assert result["max_safe_batch_size"] == 4
    assert result["max_tried_batch_size"] == "LIMIT_REACHED"
    assert attempts == [1, 1, 2, 3, 4]


def test_hardware_profiler_latency_uses_only_valid_samples(monkeypatch) -> None:
    raw_model = _ThresholdModel(maximum_batch=10, attempts=[])
    calls: list[dict] = []

    class PredictionModel:
        model = raw_model

        def __call__(self, _image, **kwargs):
            calls.append(kwargs)
            return [
                SimpleNamespace(
                    speed={
                        "preprocess": 1.0,
                        "inference": 2.0,
                        "postprocess": 1.0,
                    }
                )
            ]

    monkeypatch.setattr(
        model_manager_module.model_manager,
        "get_model",
        lambda _path, **_kwargs: PredictionModel(),
    )
    profiler = profiler_module.HardwareProfiler("model.pt", device="cpu")

    result = profiler.profile_latency_breakdown(
        imgsz=8,
        num_iters=3,
        warmup_iters=2,
    )

    assert len(calls) == 5
    assert all(call["device"] == "cpu" for call in calls)
    assert result["sample_count"] == 3
    assert result["total_ms_per_frame"] == pytest.approx(4.0)
    assert result["simulated_fps"] == pytest.approx(250.0)


def test_hardware_profiler_rejects_empty_latency_samples(monkeypatch) -> None:
    raw_model = _ThresholdModel(maximum_batch=10, attempts=[])

    class EmptyPredictionModel:
        model = raw_model

        @staticmethod
        def __call__(_image, **_kwargs):
            return []

    monkeypatch.setattr(
        model_manager_module.model_manager,
        "get_model",
        lambda _path, **_kwargs: EmptyPredictionModel(),
    )
    profiler = profiler_module.HardwareProfiler("model.pt", device="cpu")

    with pytest.raises(RuntimeError, match="未采集到有效的延迟样本"):
        profiler.profile_latency_breakdown(
            imgsz=8,
            num_iters=2,
            warmup_iters=0,
        )


def test_hardware_profiler_honors_cancellation_before_loading(monkeypatch) -> None:
    monkeypatch.setattr(
        model_manager_module.model_manager,
        "get_model",
        lambda _path, **_kwargs: pytest.fail("取消后不应加载模型"),
    )
    profiler = profiler_module.HardwareProfiler("model.pt", device="cpu")

    with pytest.raises(profiler_module.ProfilingCancelled):
        profiler.profile_max_batch_size(
            imgsz=8,
            start_batch=1,
            max_limit=4,
            growth_factor=1.5,
            should_cancel=lambda: True,
        )


@pytest.mark.parametrize(
    ("start_batch", "max_limit", "growth_factor"),
    [(0, 8, 1.5), (9, 8, 1.5), (1, 8, 1.0), (1, 8, float("inf"))],
)
def test_hardware_profiler_rejects_invalid_batch_search_parameters(
    monkeypatch,
    start_batch,
    max_limit,
    growth_factor,
) -> None:
    profiler = profiler_module.HardwareProfiler("model.pt", device="cpu")

    with pytest.raises(ValueError):
        profiler.profile_max_batch_size(
            imgsz=8,
            start_batch=start_batch,
            max_limit=max_limit,
            growth_factor=growth_factor,
        )
