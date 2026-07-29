from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from yolov8.optimization import device_optimizer as device_optimizer_module
from yolov8.optimization import optimizer as optimizer_module
from yolov8.optimization.optimizer import ModelOptimizer
from yolov8.optimization.optimizer_config import (
    AutoCalibrationConfig,
    FP16ExportConfig,
    load_auto_calibration_config,
    load_fp16_export_config,
)
from yolov8.optimization.quantizer import ModelQuantizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_CONFIGS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)


class DictConfig:
    def __init__(self, data: dict, *, config_path: Path | None = None):
        self.data = data
        self.config_path = str(config_path) if config_path else ""

    def get(self, key: str, default=None):
        value = self.data
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


class FalseyConfig(DictConfig):
    def __bool__(self) -> bool:
        return False


def optimizer_config(
    source_dir: str = "calibration",
    *,
    max_samples: int = 4,
    fallback_to_dynamic: bool = True,
    config_path: Path | None = None,
) -> DictConfig:
    return DictConfig(
        {
            "optimization": {
                "auto_detect_device": False,
                "auto_calibration": {
                    "source_dir": source_dir,
                    "max_samples": max_samples,
                    "fallback_to_dynamic": fallback_to_dynamic,
                },
            }
        },
        config_path=config_path,
    )


def bare_optimizer(config=None) -> ModelOptimizer:
    optimizer = object.__new__(ModelOptimizer)
    optimizer.model_path = "model.pt"
    optimizer.logger = logging.getLogger("test.model_optimizer.facade")
    optimizer.config = config or optimizer_config()
    optimizer.yolo_class = None
    optimizer.model = object()
    optimizer.device = "cpu"
    optimizer.recommended_model = "recommended.pt"
    optimizer._pruner = None
    optimizer._quantizer = None
    optimizer._exporter = None
    optimizer._device_optimizer = None
    return optimizer


@pytest.mark.parametrize("config_path", CANONICAL_CONFIGS)
def test_canonical_configs_define_auto_calibration(config_path: Path) -> None:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = load_auto_calibration_config(DictConfig(payload))

    assert config == AutoCalibrationConfig(
        source_dir="yolov8/mined_samples",
        max_samples=32,
        fallback_to_dynamic=False,
    )
    assert load_fp16_export_config(DictConfig(payload)) == FP16ExportConfig(0)


@pytest.mark.parametrize(
    "config",
    [
        object(),
        DictConfig({}),
        optimizer_config(source_dir=""),
        optimizer_config(max_samples=0),
        optimizer_config(max_samples=True),
        optimizer_config(max_samples="4"),
        optimizer_config(fallback_to_dynamic=1),
    ],
)
def test_auto_calibration_config_rejects_invalid_values(config) -> None:
    with pytest.raises((KeyError, ValueError)):
        load_auto_calibration_config(config)


def test_auto_calibration_config_supports_positional_default_getter() -> None:
    values = {
        "optimization.auto_calibration.source_dir": "images",
        "optimization.auto_calibration.max_samples": 3,
        "optimization.auto_calibration.fallback_to_dynamic": False,
    }

    class PositionalConfig:
        def get(self, key, default, /):
            return values.get(key, default)

    assert load_auto_calibration_config(PositionalConfig()) == (
        AutoCalibrationConfig("images", 3, False)
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (0, 0),
        (2, 2),
        ("0", 0),
        ("cuda:3", 3),
    ],
)
def test_fp16_export_config_normalizes_cuda_index(raw, expected) -> None:
    config = DictConfig({"optimization": {"fp16_export_device": raw}})

    assert load_fp16_export_config(config) == FP16ExportConfig(expected)


@pytest.mark.parametrize("raw", [True, -1, "", "cpu", "cuda:x", 1.5])
def test_fp16_export_config_rejects_invalid_device(raw) -> None:
    config = DictConfig({"optimization": {"fp16_export_device": raw}})

    with pytest.raises(ValueError, match="CUDA index"):
        load_fp16_export_config(config)


def test_optimizer_initialization_preserves_falsey_injected_config(
    monkeypatch,
) -> None:
    config = FalseyConfig(
        {
            "optimization": {
                "auto_detect_device": False,
            }
        }
    )
    model = object()
    calls = []

    monkeypatch.setattr(
        optimizer_module,
        "load_yolo_model",
        lambda path, **kwargs: calls.append((path, kwargs)) or model,
    )
    monkeypatch.setattr(
        optimizer_module,
        "build_inference_params",
        lambda actual: {"device": "cpu"} if actual is config else {},
    )

    optimizer = ModelOptimizer(
        "model.pt",
        config_manager=config,
        yolo_class=object,
    )

    assert optimizer.config is config
    assert optimizer.model is model
    assert optimizer.device == "cpu"
    assert optimizer.recommended_model == "yolov8/weights/yolov8n.pt"
    assert calls[0][0] == "model.pt"
    assert calls[0][1]["yolo_class"] is object


def test_optimizer_uses_default_config_and_device_recommendation(
    monkeypatch,
) -> None:
    config = optimizer_config()
    config.data["optimization"]["auto_detect_device"] = True

    class Detector:
        @staticmethod
        def detect():
            return "gpu"

    monkeypatch.setattr(optimizer_module, "get_config_manager", lambda: config)
    monkeypatch.setattr(optimizer_module, "load_yolo_model", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(optimizer_module, "DeviceDetector", Detector)
    monkeypatch.setattr(
        optimizer_module,
        "get_optimized_config_for_device",
        lambda device: {"recommended_model": "custom.pt"}
        if device == "gpu"
        else {},
    )

    optimizer = ModelOptimizer("model.pt")

    assert optimizer.config is config
    assert optimizer.device == "gpu"
    assert optimizer.recommended_model == "yolov8/weights/custom.pt"

    monkeypatch.setattr(
        optimizer_module,
        "get_optimized_config_for_device",
        lambda _device: (_ for _ in ()).throw(RuntimeError("unavailable")),
    )
    assert optimizer.get_recommended_model() == "yolov8/weights/yolov8n.pt"
    monkeypatch.setattr(
        optimizer_module,
        "get_optimized_config_for_device",
        lambda _device: {"recommended_model": "models/custom.pt"},
    )
    assert optimizer.get_recommended_model() == "models/custom.pt"


def test_lazy_components_reuse_loaded_model(monkeypatch) -> None:
    optimizer = bare_optimizer()
    created = {}

    class Component:
        def __init__(self, model_path, **kwargs):
            created[self.__class__.__name__] = (model_path, kwargs)

    class Pruner(Component):
        pass

    class Quantizer(Component):
        pass

    class Exporter(Component):
        pass

    class Device(Component):
        pass

    monkeypatch.setattr(optimizer_module, "ModelPruner", Pruner)
    monkeypatch.setattr(optimizer_module, "ModelQuantizer", Quantizer)
    monkeypatch.setattr(optimizer_module, "ModelExporter", Exporter)
    monkeypatch.setattr(device_optimizer_module, "DeviceOptimizer", Device)

    assert optimizer.pruner is optimizer.pruner
    assert optimizer.quantizer is optimizer.quantizer
    assert optimizer.exporter is optimizer.exporter
    assert optimizer.device_optimizer is optimizer.device_optimizer
    assert set(created) == {"Pruner", "Quantizer", "Exporter", "Device"}
    assert all(
        kwargs["model_instance"] is optimizer.model
        for _path, kwargs in created.values()
    )


def test_facade_delegates_all_operations_and_statistics() -> None:
    optimizer = bare_optimizer()
    calls = []

    class Pruner:
        def optimize(self, **kwargs):
            calls.append(("prune", kwargs))
            return "pruned.pt"

        def pruning_pipeline(self, **kwargs):
            calls.append(("pipeline", kwargs))
            return {"success": True}

        @staticmethod
        def get_statistics():
            return {"pruned": 1}

    class Quantizer:
        def optimize(self, **kwargs):
            calls.append(("quantize", kwargs))
            return "quantized.pt"

        def quantize_int8(self, **kwargs):
            calls.append(("int8", kwargs))
            return "int8.onnx"

        def quantize_fp16(self, **kwargs):
            calls.append(("fp16", kwargs))
            return "fp16.torchscript"

        def dynamic_quantization(self):
            calls.append(("dynamic", {}))
            return "dynamic.pt"

        @staticmethod
        def get_statistics():
            return {"quantized": 3}

    class Exporter:
        def optimize(self, **kwargs):
            calls.append(("export", kwargs))
            return "model.onnx"

        def export_onnx(self, **kwargs):
            calls.append(("onnx", kwargs))
            return "model.onnx"

        def export_tensorrt(self, **kwargs):
            calls.append(("tensorrt", kwargs))
            return "model.engine"

        def export_openvino(self, **kwargs):
            calls.append(("openvino", kwargs))
            return "model_openvino"

        def export_torchscript(self, **kwargs):
            calls.append(("torchscript", kwargs))
            return "model.torchscript"

        @staticmethod
        def get_statistics():
            return {"exports": 4}

    class Device:
        def optimize_for_device(self, **kwargs):
            calls.append(("device", kwargs))
            return "device.onnx"

        @staticmethod
        def get_device_recommendations():
            return {"device": "cpu"}

    optimizer._pruner = Pruner()
    optimizer._quantizer = Quantizer()
    optimizer._exporter = Exporter()
    optimizer._device_optimizer = Device()

    assert optimizer.optimize_for_device("cpu", auto_detect=False) == "device.onnx"
    assert optimizer.get_device_recommendations() == {"device": "cpu"}
    assert optimizer.prune(pruning_method="l1") == "pruned.pt"
    assert optimizer.pruning_pipeline(
        output_path="out.pt",
        data_config="data.yaml",
    ) == {
        "success": True
    }
    assert optimizer.quantize("dynamic", value=1) == "quantized.pt"
    assert optimizer.quantize_int8(320, "data.yaml") == "int8.onnx"
    assert optimizer.quantize_fp16(320) == "fp16.torchscript"
    assert optimizer.dynamic_quantization() == "dynamic.pt"
    assert optimizer.export("onnx", imgsz=320) == "model.onnx"
    assert optimizer.export_onnx(320, True, False) == "model.onnx"
    assert optimizer.export_tensorrt(320, True, 2) == "model.engine"
    assert optimizer.export_openvino(320, False, False) == "model_openvino"
    assert optimizer.export_torchscript(320, True) == "model.torchscript"
    assert optimizer.get_statistics() == {
        "model_path": "model.pt",
        "device": "cpu",
        "recommended_model": "recommended.pt",
        "pruner": {"pruned": 1},
        "quantizer": {"quantized": 3},
        "exporter": {"exports": 4},
    }
    assert len(calls) == 12
    assert calls[1] == (
        "prune",
        {
            "pruning_ratio": None,
            "prune_type": "structured",
            "pruning_method": "l1",
        },
    )
    assert calls[2] == (
        "pipeline",
        {
            "pruning_ratio": None,
            "pruning_type": "structured",
            "output_path": "out.pt",
            "pruning_method": "l1",
            "data_config": "data.yaml",
        },
    )


def test_auto_calibration_validates_images_and_forwards_source(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    source = tmp_path / "calibration"
    source.mkdir()
    image = np.full((12, 16, 3), 127, dtype=np.uint8)
    assert cv2.imwrite(str(source / "sample.jpg"), image)
    optimizer = bare_optimizer(
        optimizer_config(config_path=config_path),
    )

    assert optimizer._build_auto_calibration_set() == str(source.resolve())

    forwarded = []

    class Quantizer:
        def quantize_int8(self, **kwargs):
            forwarded.append(kwargs)
            return "model_int8.onnx"

    optimizer._quantizer = Quantizer()
    assert optimizer.quantize_int8(imgsz=160) == "model_int8.onnx"
    assert forwarded == [
        {
            "imgsz": 160,
            "calibration_data": str(source.resolve()),
        }
    ]


def test_auto_calibration_fallback_and_strict_failure(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    optimizer = bare_optimizer(
        optimizer_config(config_path=config_path),
    )

    assert optimizer._build_auto_calibration_set() is None

    class Quantizer:
        @staticmethod
        def quantize_int8(**kwargs):
            assert kwargs["calibration_data"] is None
            return "dynamic.onnx"

    optimizer._quantizer = Quantizer()
    assert optimizer.quantize_int8() == "dynamic.onnx"

    optimizer.config = optimizer_config(
        fallback_to_dynamic=False,
        config_path=config_path,
    )
    with pytest.raises(RuntimeError, match="自动校准源不可用"):
        optimizer._build_auto_calibration_set()


def test_unknown_quantization_type_and_model_size_failure(
    monkeypatch,
) -> None:
    quantizer = object.__new__(ModelQuantizer)
    quantizer.logger = logging.getLogger("test.quantizer.invalid")
    quantizer.model_path = "model.pt"

    with pytest.raises(ValueError, match="不支持的量化类型"):
        quantizer.optimize("invalid")

    optimizer = bare_optimizer()
    monkeypatch.setattr(os.path, "exists", lambda _path: False)
    assert optimizer.get_model_size() == 0.0
    monkeypatch.setattr(
        os.path,
        "exists",
        lambda _path: (_ for _ in ()).throw(OSError("denied")),
    )
    assert optimizer.get_model_size() == 0.0
