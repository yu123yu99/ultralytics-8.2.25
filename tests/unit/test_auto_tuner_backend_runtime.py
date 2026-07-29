from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import yaml

import yolov8.utils.auto_tuner_runtime as auto_tuner_runtime
from yolov8.utils.auto_tuner import AutoTuner, HardwareProfiler
from yolov8.utils.auto_tuner_backends import (
    BackendBenchmarkResult,
    BackendBenchmarkSettings,
    InferenceBackendBenchmark,
)
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


class FakeConfig:
    def __init__(self, overrides=None):
        self.values = {
            "optimization.auto_tuner.benchmark_runs": 4,
            "optimization.auto_tuner.warmup_runs": 2,
            "optimization.auto_tuner.imgsz": 64,
            "optimization.auto_tuner.conf": 0.2,
            "optimization.auto_tuner.iou": 0.6,
            "optimization.auto_tuner.device": "cpu",
            "optimization.auto_tuner.cpu_backends": ["pytorch"],
            "optimization.auto_tuner.gpu_backends": ["pytorch", "onnx"],
            "optimization.auto_tuner.export_if_missing": True,
            "optimization.auto_tuner.minimum_artifact_bytes": 4,
            "optimization.auto_tuner.export.onnx_opset": 12,
            "optimization.auto_tuner.export.onnx_dynamic": False,
            "optimization.auto_tuner.export.onnx_simplify": False,
            "optimization.auto_tuner.export.openvino_dynamic": True,
            "optimization.auto_tuner.export.openvino_half": False,
            "optimization.auto_tuner.export.tensorrt_half": True,
            "optimization.auto_tuner.export.tensorrt_workspace_gb": 4,
            "optimization.auto_tuner.batch_search.start_batch": 1,
            "optimization.auto_tuner.batch_search.max_batch": 8,
            "optimization.auto_tuner.config_generation.output_path": "config_auto.yaml",
            "optimization.auto_tuner.config_generation.model_size": "n",
            "optimization.auto_tuner.config_generation.task": "train",
            "optimization.auto_tuner.config_generation.supported_model_sizes": [
                "n",
                "s",
                "m",
                "l",
                "x",
            ],
            "optimization.auto_tuner.config_generation.supported_tasks": [
                "train",
                "predict",
            ],
            "optimization.auto_tuner.config_generation.print_summary": False,
            "optimization.auto_tuner.hardware_recommendation.primary_gpu_index": 0,
            "optimization.auto_tuner.hardware_recommendation.cpu_fallback_batch": 4,
            "optimization.auto_tuner.hardware_recommendation.default_gpu_batch": 4,
            "optimization.auto_tuner.hardware_recommendation.model_size_multipliers": {
                "n": 1.0,
                "s": 0.7,
                "m": 0.5,
                "l": 0.3,
                "x": 0.2,
            },
            "optimization.auto_tuner.hardware_recommendation.gpu_memory_batch_tiers": [
                {"minimum_gb": 16, "batch_size": 24},
                {"minimum_gb": 8, "batch_size": 12},
            ],
            "optimization.auto_tuner.hardware_recommendation.workers.windows_max": 4,
            "optimization.auto_tuner.hardware_recommendation.workers.windows_core_divisor": 2,
            "optimization.auto_tuner.hardware_recommendation.workers.other_max": 8,
            "optimization.auto_tuner.hardware_recommendation.precision.fp16_min_compute_capability": 6.0,
            "optimization.auto_tuner.hardware_recommendation.backends.cpu": "pytorch",
            "optimization.auto_tuner.hardware_recommendation.backends.gpu": "tensorrt",
            "optimization.auto_tuner.hardware_recommendation.backends.gpu_fallback": "pytorch",
            "optimization.auto_tuner.hardware_recommendation.backends.module_names": {
                "onnx": "onnxruntime",
                "openvino": "openvino",
                "tensorrt": "tensorrt",
            },
        }
        self.values.update(overrides or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


class PredictModel:
    def __init__(self):
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [object()]


def make_image(path: Path) -> None:
    assert cv2.imwrite(str(path), np.zeros((16, 16, 3), dtype=np.uint8))


def test_real_timer_counts_completed_warmup_and_prediction_calls(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"valid-weights")
    image_path = tmp_path / "image.jpg"
    make_image(image_path)
    model = PredictModel()
    times = iter((10.0, 12.0))
    runner = InferenceBackendBenchmark(
        BackendBenchmarkSettings.from_config(FakeConfig()),
        model_factory=lambda _path: model,
        clock=lambda: next(times),
    )

    result = runner.benchmark(str(model_path), str(image_path), "pytorch")

    assert result.fps == 2.0
    assert result.elapsed_seconds == 2.0
    assert result.runs == 4
    assert len(model.calls) == 6
    assert all(call["source"] == str(image_path.resolve()) for call in model.calls)
    assert all(call["device"] == "cpu" for call in model.calls)


def test_missing_onnx_artifact_is_exported_then_really_predicted(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"valid-weights")
    image_path = tmp_path / "image.jpg"
    make_image(image_path)
    prediction_model = PredictModel()
    export_calls = []

    class ExportModel:
        def export(self, **kwargs):
            export_calls.append(kwargs)
            output = model_path.with_suffix(".onnx")
            output.write_bytes(b"valid-onnx")
            return str(output)

    def factory(path):
        return ExportModel() if Path(path).suffix == ".pt" else prediction_model

    times = iter((1.0, 2.0))
    runner = InferenceBackendBenchmark(
        BackendBenchmarkSettings.from_config(FakeConfig()),
        model_factory=factory,
        clock=lambda: next(times),
    )
    result = runner.benchmark(
        str(model_path),
        str(image_path),
        "onnx",
        num_runs=2,
    )

    assert result.fps == 2.0
    assert result.artifact == str(model_path.with_suffix(".onnx").resolve())
    assert export_calls[0]["format"] == "onnx"
    assert export_calls[0]["opset"] == 12
    assert len(prediction_model.calls) == 4


def test_auto_tuner_uses_configured_defaults_and_records_evidence(tmp_path):
    class Profiler:
        gpu_info = {"available": False}

    class Runner:
        def benchmark(self, model_path, test_image, backend, *, num_runs=None):
            assert model_path == "model.pt"
            assert test_image == "image.jpg"
            assert num_runs == 3
            return BackendBenchmarkResult(
                backend=backend,
                artifact=f"{backend}.artifact",
                runs=3,
                warmup_runs=2,
                elapsed_seconds=1.5,
                fps=2.0,
            )

    tuner = AutoTuner(
        config=FakeConfig(),
        profiler=Profiler(),
        backend_runner=Runner(),
    )
    results = tuner.benchmark_backends(
        "model.pt",
        "image.jpg",
        num_runs=3,
    )

    assert results == {"pytorch": 2.0}
    assert tuner.last_benchmark_details["pytorch"]["artifact"] == "pytorch.artifact"


def test_auto_tuner_rejects_empty_unknown_and_invalid_configurations():
    class Profiler:
        gpu_info = {"available": False}

    tuner = AutoTuner(
        config=FakeConfig(),
        profiler=Profiler(),
        backend_runner=object(),
    )
    with pytest.raises(ValueError, match="非空"):
        tuner.benchmark_backends("model.pt", "image.jpg", backends=[])
    with pytest.raises(ValueError, match="不支持"):
        tuner.benchmark_backends(
            "model.pt",
            "image.jpg",
            backends=["imaginary"],
        )
    with pytest.raises(ValueError, match="benchmark_runs"):
        BackendBenchmarkSettings.from_config(
            FakeConfig({"optimization.auto_tuner.benchmark_runs": 0})
        )


def test_backend_runner_rejects_invalid_inputs_without_fake_timing(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"valid-weights")
    invalid_image = tmp_path / "invalid.jpg"
    invalid_image.write_bytes(b"not-an-image")
    runner = InferenceBackendBenchmark(
        BackendBenchmarkSettings.from_config(FakeConfig()),
        model_factory=lambda _path: PredictModel(),
    )

    with pytest.raises(ValueError, match="无法解码"):
        runner.benchmark(str(model_path), str(invalid_image), "pytorch")
    with pytest.raises(ValueError, match="num_runs"):
        valid_image = tmp_path / "valid.jpg"
        make_image(valid_image)
        runner.benchmark(
            str(model_path),
            str(valid_image),
            "pytorch",
            num_runs=0,
        )
    with pytest.raises(ValueError, match="不能从模型产物"):
        onnx_path = tmp_path / "model.onnx"
        onnx_path.write_bytes(b"valid-onnx")
        runner.benchmark(str(onnx_path), str(valid_image), "tensorrt")


def test_stale_conventional_artifact_is_reexported(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"valid-weights")
    onnx_path = model_path.with_suffix(".onnx")
    onnx_path.write_bytes(b"stale-onnx")
    image_path = tmp_path / "image.jpg"
    make_image(image_path)
    source_mtime = model_path.stat().st_mtime
    os.utime(onnx_path, (source_mtime - 10, source_mtime - 10))
    export_count = 0
    prediction_model = PredictModel()

    class ExportModel:
        def export(self, **_kwargs):
            nonlocal export_count
            export_count += 1
            onnx_path.write_bytes(b"fresh-onnx")
            onnx_path.touch()
            return str(onnx_path)

    def factory(path):
        return ExportModel() if Path(path).suffix == ".pt" else prediction_model

    times = iter((1.0, 2.0))
    runner = InferenceBackendBenchmark(
        BackendBenchmarkSettings.from_config(FakeConfig()),
        model_factory=factory,
        clock=lambda: next(times),
    )
    runner.benchmark(str(model_path), str(image_path), "onnx", num_runs=1)

    assert export_count == 1


def test_all_backend_failures_return_zero_without_fake_winner():
    class Profiler:
        gpu_info = {"available": False}

    class Runner:
        def benchmark(self, *_args, **_kwargs):
            raise RuntimeError("backend failed")

    tuner = AutoTuner(
        config=FakeConfig(),
        profiler=Profiler(),
        backend_runner=Runner(),
    )

    assert tuner.benchmark_backends(
        "model.pt",
        "image.jpg",
        backends=["pytorch"],
    ) == {"pytorch": 0.0}
    assert tuner.last_benchmark_details == {}


class BatchLimitedModel(torch.nn.Module):
    def __init__(self, maximum_batch: int, *, fail_with: str | None = None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.maximum_batch = maximum_batch
        self.fail_with = fail_with
        self.seen_batches = []

    def forward(self, inputs):
        self.seen_batches.append(inputs.shape[0])
        if self.fail_with is not None:
            raise RuntimeError(self.fail_with)
        if inputs.shape[0] > self.maximum_batch:
            raise RuntimeError("CUDA out of memory")
        return inputs * self.weight


def make_tuner(*, overrides=None, profiler=None):
    class Profiler:
        gpu_info = {"available": False}

    return AutoTuner(
        config=FakeConfig(overrides),
        profiler=profiler if profiler is not None else Profiler(),
        backend_runner=object(),
    )


def test_batch_search_uses_exact_batch_and_restores_training_state():
    model = BatchLimitedModel(5)
    model.train()
    tuner = make_tuner()

    optimal = tuner.find_optimal_batch_size(
        model,
        torch.ones(3, 2),
        start_batch=2,
        max_batch=8,
    )

    assert optimal == 5
    assert model.training is True
    assert 15 not in model.seen_batches
    assert all(2 <= batch <= 8 for batch in model.seen_batches)


def test_batch_search_restores_eval_state_and_supports_parameterless_model():
    class ParameterlessModel(torch.nn.Module):
        def forward(self, inputs):
            return inputs

    model = ParameterlessModel()
    model.eval()
    tuner = make_tuner(
        overrides={
            "optimization.auto_tuner.batch_search.start_batch": 2,
            "optimization.auto_tuner.batch_search.max_batch": 4,
        }
    )

    assert tuner.find_optimal_batch_size(model, torch.ones(1, 2)) == 4
    assert model.training is False


def test_batch_search_rejects_invalid_limits_and_unusable_minimum():
    tuner = make_tuner()
    model = BatchLimitedModel(0)

    with pytest.raises(ValueError, match="start_batch"):
        tuner.find_optimal_batch_size(
            model,
            torch.ones(1, 2),
            start_batch=4,
            max_batch=2,
        )
    with pytest.raises(RuntimeError, match="起始 batch_size=1"):
        tuner.find_optimal_batch_size(
            model,
            torch.ones(1, 2),
            start_batch=1,
            max_batch=3,
        )
    assert model.training is True


def test_batch_search_propagates_non_oom_runtime_errors_and_restores_state():
    tuner = make_tuner()
    model = BatchLimitedModel(8, fail_with="invalid input shape")

    with pytest.raises(RuntimeError, match="invalid input shape"):
        tuner.find_optimal_batch_size(model, torch.ones(1, 2))
    assert model.training is True


def test_generate_optimal_config_is_atomic_returns_path_and_honors_task(
    tmp_path,
):
    class Profiler:
        gpu_info = {"available": False}

        def __init__(self):
            self.calls = []

        def recommend_config(self, model_size, task):
            self.calls.append((model_size, task))
            return {
                "training": {
                    "max_workers": 2,
                    "mixed_precision": {"enabled": False},
                },
                "prediction": {
                    "backend": "pytorch",
                    "tensorrt": {"precision": "fp32"},
                },
            }

    profiler = Profiler()
    target = tmp_path / "nested" / "auto.yaml"
    tuner = make_tuner(profiler=profiler)

    saved = tuner.generate_optimal_config(
        target,
        model_size="s",
        task="predict",
    )

    assert saved == target.resolve()
    assert profiler.calls == [("s", "predict")]
    assert yaml.safe_load(target.read_text(encoding="utf-8"))["prediction"][
        "backend"
    ] == "pytorch"
    assert not list(target.parent.glob(f".{target.name}.*.tmp"))


def test_generate_optimal_config_validates_model_size_and_task(tmp_path):
    tuner = make_tuner()

    with pytest.raises(ValueError, match="模型规格"):
        tuner.generate_optimal_config(tmp_path / "config.yaml", model_size="z")
    with pytest.raises(ValueError, match="任务"):
        tuner.generate_optimal_config(tmp_path / "config.yaml", task="export")


def test_atomic_config_write_failure_preserves_existing_file(
    tmp_path,
    monkeypatch,
):
    target = tmp_path / "auto.yaml"
    target.write_text("original: true\n", encoding="utf-8")

    def fail_replace(_source, _target):
        raise OSError("replace failed")

    monkeypatch.setattr(auto_tuner_runtime.os, "replace", fail_replace)

    with pytest.raises(OSError, match="replace failed"):
        auto_tuner_runtime.write_yaml_atomic({"replacement": True}, target)

    assert target.read_text(encoding="utf-8") == "original: true\n"
    assert not list(tmp_path.glob(f".{target.name}.*.tmp"))


def test_atomic_config_write_retries_transient_sharing_conflict(
    tmp_path,
    monkeypatch,
):
    target = tmp_path / "auto.yaml"
    real_replace = auto_tuner_runtime.os.replace
    attempts = 0

    def transient_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(source, destination)

    monkeypatch.setattr(auto_tuner_runtime.os, "replace", transient_replace)

    saved = auto_tuner_runtime.write_yaml_atomic(
        {"batch": 4},
        target,
        filesystem_retry_settings=FilesystemRetrySettings(2, 0),
    )

    assert saved == target.resolve()
    assert attempts == 2
    assert yaml.safe_load(target.read_text(encoding="utf-8")) == {"batch": 4}
    assert not list(tmp_path.glob(f".{target.name}.*.tmp"))


class FakeCuda:
    def __init__(
        self,
        *,
        available: bool,
        total_memory_gb: float = 16.0,
        compute_capability: tuple[int, int] = (8, 9),
    ):
        self.available = available
        self.total_memory_gb = total_memory_gb
        self.compute_capability = compute_capability

    def is_available(self):
        return self.available

    def device_count(self):
        return 1 if self.available else 0

    def get_device_properties(self, _index):
        return SimpleNamespace(
            name="Fake GPU",
            total_memory=int(self.total_memory_gb * 1024**3),
            major=self.compute_capability[0],
            minor=self.compute_capability[1],
            multi_processor_count=24,
        )


class FakePsutil:
    def __init__(self, *, physical=12, logical=20):
        self.physical = physical
        self.logical = logical

    def cpu_count(self, *, logical):
        return self.logical if logical else self.physical

    @staticmethod
    def virtual_memory():
        return SimpleNamespace(total=32 * 1024**3, available=24 * 1024**3)


class FakePlatform:
    @staticmethod
    def machine():
        return "AMD64"

    @staticmethod
    def system():
        return "Windows"


def test_hardware_profiler_uses_configured_tiers_and_dependency_gate():
    profiler = HardwareProfiler(
        config=FakeConfig(),
        cuda_api=FakeCuda(available=True),
        psutil_api=FakePsutil(),
        platform_api=FakePlatform(),
        module_available=lambda _module: False,
    )

    assert profiler.recommend_batch_size("s") == 16
    assert profiler.recommend_workers() == 4
    assert profiler.recommend_precision() == "fp16"
    recommendation = profiler.recommend_config(model_size="n", task="train")
    assert recommendation["training"]["batch_size"] == 24
    assert recommendation["training"]["mixed_precision"]["enabled"] is True
    assert recommendation["prediction"]["backend"] == "pytorch"
    assert recommendation["prediction"]["tensorrt"]["enabled"] is False


def test_hardware_profiler_selects_tensorrt_only_when_dependency_exists():
    profiler = HardwareProfiler(
        config=FakeConfig(),
        cuda_api=FakeCuda(available=True),
        psutil_api=FakePsutil(),
        platform_api=FakePlatform(),
        module_available=lambda module: module == "tensorrt",
    )

    recommendation = profiler.recommend_config(model_size="n", task="predict")

    assert recommendation["prediction"]["backend"] == "tensorrt"
    assert recommendation["prediction"]["tensorrt"]["enabled"] is True
    assert "batch_size" not in recommendation["training"]


def test_hardware_profiler_handles_missing_physical_cpu_and_no_gpu():
    profiler = HardwareProfiler(
        config=FakeConfig(
            {
                "optimization.auto_tuner.hardware_recommendation.backends.cpu": "onnx"
            }
        ),
        cuda_api=FakeCuda(available=False),
        psutil_api=FakePsutil(physical=None, logical=6),
        platform_api=FakePlatform(),
        module_available=lambda _module: False,
    )

    assert profiler.cpu_info["count"] == 6
    assert profiler.recommend_workers() == 3
    assert profiler.recommend_batch_size("n") == 4
    assert profiler.recommend_precision() == "fp32"
    assert profiler.recommend_config()["prediction"]["backend"] == "pytorch"


def test_hardware_profiler_rejects_unknown_model_size_and_bad_gpu_index():
    profiler = HardwareProfiler(
        config=FakeConfig(
            {
                "optimization.auto_tuner.hardware_recommendation.primary_gpu_index": 1
            }
        ),
        cuda_api=FakeCuda(available=True),
        psutil_api=FakePsutil(),
        platform_api=FakePlatform(),
    )

    with pytest.raises(ValueError, match="模型规格"):
        profiler.recommend_batch_size("z")
    with pytest.raises(ValueError, match="超出可用GPU"):
        profiler.recommend_precision()
