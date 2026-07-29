from __future__ import annotations

import logging
import sys
import types
from pathlib import Path

import pytest
import torch
import yaml

from yolov8.optimization.pruner import ModelPruner
from yolov8.optimization.pruning_artifact import PrunedCheckpointArtifact
from yolov8.optimization.pruning_config import StructuralPruningConfig
from yolov8.optimization.quantizer import ModelQuantizer
from yolov8.optimization.structural_pruning import StructuralPruningMetrics
from yolov8.core.int8_quantization import INT8Quantizer


class ModelWrapper:
    def __init__(self, model: torch.nn.Module, *, fail_save: bool = False):
        self.model = model
        self.fail_save = fail_save
        self.saved_paths = []

    def save(self, path: str) -> None:
        if self.fail_save:
            raise OSError("save failed")
        self.saved_paths.append(path)
        Path(path).write_bytes(b"loadable-yolo-checkpoint")


def pruning_config() -> StructuralPruningConfig:
    return StructuralPruningConfig(
        default_ratio=0.02,
        minimum_ratio=0.01,
        maximum_ratio=0.1,
        image_size=320,
        round_to=1,
        global_pruning=True,
        device="cpu",
        random_seed=0,
        minimum_parameter_reduction=0.005,
        minimum_macs_reduction=0.005,
        minimum_file_reduction=0.005,
        evaluation_batch=1,
        evaluation_workers=0,
        evaluation_device="cpu",
        evaluation_output_root="runs/pruning/validation",
        minimum_baseline_map50=0.01,
        minimum_map50_retention=0.95,
    )


def test_int8_calibration_sampling_handles_empty_and_non_positive_requests(
    tmp_path: Path,
) -> None:
    quantizer = INT8Quantizer.__new__(INT8Quantizer)

    assert quantizer.create_calibration_dataset(str(tmp_path), strategy="diverse") == []
    assert (
        quantizer.create_calibration_dataset(
            str(tmp_path), num_samples=0, strategy="diverse"
        )
        == []
    )

    with pytest.raises(ValueError, match="未知的采样策略"):
        quantizer.create_calibration_dataset(str(tmp_path), strategy="unsupported")


def test_int8_export_builds_dataset_yaml_and_honors_output_path(
    monkeypatch, tmp_path: Path
) -> None:
    from yolov8.core import int8_quantization as module

    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"source-model")
    image_path = tmp_path / "calibration.jpg"
    image_path.write_bytes(b"image")
    generated_path = tmp_path / "generated.engine"
    requested_path = tmp_path / "artifacts" / "model.engine"
    captured = {}

    class FakeYOLO:
        names = {0: "defect"}

        def __init__(self, path: str) -> None:
            assert path == str(model_path)

        def export(self, **kwargs):
            config_path = Path(kwargs["data"])
            assert config_path.is_file()
            payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            image_list = Path(payload["val"])
            captured["payload"] = payload
            captured["images"] = image_list.read_text(encoding="utf-8").splitlines()
            generated_path.write_bytes(b"int8-engine")
            return generated_path

    import ultralytics

    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    monkeypatch.setattr(
        module,
        "import_module",
        lambda name: object() if name == "tensorrt" else None,
    )

    quantizer = INT8Quantizer.__new__(INT8Quantizer)
    quantizer.model_path = model_path

    assert quantizer.export_int8(str(requested_path), [str(image_path)]) is True
    assert requested_path.read_bytes() == b"int8-engine"
    assert captured["payload"]["names"] == {0: "defect"}
    assert captured["images"] == [str(image_path.resolve())]


def build_pruner(
    model_path: Path,
    wrapper: ModelWrapper,
) -> ModelPruner:
    pruner = ModelPruner.__new__(ModelPruner)
    pruner.model_path = str(model_path)
    pruner.model = wrapper
    pruner.logger = logging.getLogger("test.pruner")
    pruner.runtime_config = pruning_config()
    pruner._yolo_class = None
    pruner._total_prunings = 0
    pruner._total_operations = 0
    pruner._total_operation_time = 0.0
    pruner._last_metrics = None
    pruner._last_artifact = None
    pruner._last_quality = None
    return pruner


def build_quantizer(
    model_path: Path,
    wrapper: ModelWrapper,
) -> ModelQuantizer:
    quantizer = ModelQuantizer.__new__(ModelQuantizer)
    quantizer.model_path = str(model_path)
    quantizer.model = wrapper
    quantizer.logger = logging.getLogger("test.quantizer")
    quantizer.config = object()
    quantizer._total_quantizations = 0
    return quantizer


def test_pruner_saves_full_wrapper_checkpoint_and_propagates_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    wrapper = ModelWrapper(torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1)))
    pruner = build_pruner(model_path, wrapper)
    metrics = StructuralPruningMetrics(
        original_parameters=12,
        pruned_parameters=8,
        original_macs=100,
        pruned_macs=70,
        dependency_groups=1,
        replaced_c2f_modules=0,
    )
    monkeypatch.setattr(
        "yolov8.optimization.pruner.prune_structural_channels",
        lambda *_args, **_kwargs: metrics,
    )

    def save_verified(wrapper, destination, _source, **_kwargs):
        wrapper.save(str(destination))
        path = Path(destination).resolve()
        return PrunedCheckpointArtifact(
            path=path,
            original_bytes=100,
            pruned_bytes=70,
            original_parameters=12,
            pruned_parameters=8,
        )

    monkeypatch.setattr(
        "yolov8.optimization.pruner.save_pruned_checkpoint_atomically",
        save_verified,
    )

    output = pruner.prune_model(
        pruning_ratio=0.05,
        prune_type="structured",
        pruning_method="l1",
    )

    assert Path(output).read_bytes() == b"loadable-yolo-checkpoint"
    assert pruner.model.saved_paths == [output]
    assert pruner._total_prunings == 1
    assert pruner.last_metrics is metrics
    assert pruner.last_artifact is not None

    failing = build_pruner(
        model_path,
        ModelWrapper(
            torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1)),
            fail_save=True,
        ),
    )
    with pytest.raises(OSError, match="save failed"):
        failing.prune_model(pruning_ratio=0.05)

    with pytest.raises(ValueError, match="非结构化"):
        pruner.prune_model(prune_type="unstructured")
    with pytest.raises(ValueError, match="微调"):
        pruner.prune_model(fine_tune=True)


def test_dynamic_and_static_quantization_delegate_to_verified_onnx_path(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    wrapper = ModelWrapper(torch.nn.Sequential(torch.nn.Linear(4, 2)))
    quantizer = build_quantizer(model_path, wrapper)
    calls = []
    monkeypatch.setattr(
        quantizer,
        "quantize_int8",
        lambda **kwargs: calls.append(kwargs) or "model_int8.onnx",
    )

    assert quantizer.dynamic_quantization(imgsz=320) == "model_int8.onnx"
    assert (
        quantizer.static_quantization(
            calibration_data=tmp_path / "data.yaml",
            imgsz=416,
        )
        == "model_int8.onnx"
    )

    assert calls == [
        {"imgsz": 320, "calibration_data": None},
        {
            "imgsz": 416,
            "calibration_data": tmp_path / "data.yaml",
        },
    ]
    with pytest.raises(ValueError, match="必须提供校准数据"):
        quantizer.static_quantization()
    with pytest.raises(TypeError, match="必须是"):
        quantizer.static_quantization(calibration_data=object())


def test_int8_quantization_creates_verified_onnx_artifact(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    onnx_path = tmp_path / "model.onnx"
    wrapper = ModelWrapper(torch.nn.Sequential(torch.nn.Linear(4, 2)))
    quantizer = build_quantizer(model_path, wrapper)

    class Exporter:
        def __init__(self, *_args, **_kwargs):
            pass

        def export_onnx(self, **_kwargs):
            onnx_path.write_bytes(b"onnx")
            return str(onnx_path)

    monkeypatch.setattr(
        "yolov8.optimization.exporter.ModelExporter",
        Exporter,
    )
    fake_quantization = types.ModuleType("onnxruntime.quantization")

    class QuantFormat:
        QDQ = object()

    class QuantType:
        QInt8 = object()
        QUInt8 = object()

    def quantize_dynamic(
        source,
        destination,
        *,
        weight_type,
        op_types_to_quantize,
    ):
        assert source == str(onnx_path)
        assert weight_type is QuantType.QInt8
        assert op_types_to_quantize == ["MatMul", "Gemm"]
        Path(destination).write_bytes(b"int8-onnx")

    fake_quantization.QuantFormat = QuantFormat
    fake_quantization.QuantType = QuantType
    fake_quantization.quantize_dynamic = quantize_dynamic
    fake_quantization.quantize_static = lambda *_args, **_kwargs: None
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime.quantization",
        fake_quantization,
    )
    monkeypatch.setattr(
        "yolov8.optimization.quantizer.validate_quantized_onnx_artifact",
        lambda *_args, **_kwargs: types.SimpleNamespace(
            quantized_node_count=1,
        ),
    )

    output = quantizer.quantize_int8(imgsz=320)

    assert Path(output).read_bytes() == b"int8-onnx"
    assert output.endswith("_int8.onnx")
    assert quantizer._total_quantizations == 1


def test_int8_static_quantization_uses_qdq_calibration(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    onnx_path = tmp_path / "model.onnx"
    data_path = tmp_path / "data.yaml"
    data_path.write_text("val: images\n", encoding="utf-8")
    quantizer = build_quantizer(
        model_path,
        ModelWrapper(torch.nn.Sequential(torch.nn.Linear(4, 2))),
    )

    class Config:
        def get(self, key, default=None):
            if key.endswith("calibration_samples"):
                return 7
            return default

    quantizer.config = Config()

    class Exporter:
        def __init__(self, *_args, **_kwargs):
            pass

        def export_onnx(self, **_kwargs):
            onnx_path.write_bytes(b"onnx")
            return str(onnx_path)

    monkeypatch.setattr(
        "yolov8.optimization.exporter.ModelExporter",
        Exporter,
    )
    reader = object()
    reader_calls = []

    def build_reader(source, calibration_source, **kwargs):
        reader_calls.append((source, calibration_source, kwargs))
        return reader

    monkeypatch.setattr(
        "yolov8.optimization.quantization_calibration.build_onnx_calibration_reader",
        build_reader,
    )
    fake_quantization = types.ModuleType("onnxruntime.quantization")

    class QuantFormat:
        QDQ = object()

    class QuantType:
        QInt8 = object()
        QUInt8 = object()

    def quantize_static(source, destination, calibration_reader, **kwargs):
        assert source == str(onnx_path)
        assert calibration_reader is reader
        assert kwargs == {
            "quant_format": QuantFormat.QDQ,
            "activation_type": QuantType.QUInt8,
            "weight_type": QuantType.QInt8,
            "per_channel": True,
            "op_types_to_quantize": ["Conv", "MatMul", "Gemm"],
        }
        Path(destination).write_bytes(b"static-int8-onnx")

    fake_quantization.QuantFormat = QuantFormat
    fake_quantization.QuantType = QuantType
    fake_quantization.quantize_dynamic = lambda *_args, **_kwargs: None
    fake_quantization.quantize_static = quantize_static
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime.quantization",
        fake_quantization,
    )
    monkeypatch.setattr(
        "yolov8.optimization.quantizer.validate_quantized_onnx_artifact",
        lambda *_args, **_kwargs: types.SimpleNamespace(
            quantized_node_count=2,
        ),
    )

    output = quantizer.quantize_int8(
        imgsz=320,
        calibration_data=data_path,
    )

    assert Path(output).read_bytes() == b"static-int8-onnx"
    assert reader_calls == [
        (
            str(onnx_path),
            data_path,
            {
                "image_size": 320,
                "max_images": 7,
                "config": quantizer.config,
            },
        )
    ]


def test_quantizers_raise_when_exporters_return_original_or_invalid_paths(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    quantizer = build_quantizer(
        model_path,
        ModelWrapper(torch.nn.Sequential(torch.nn.Linear(4, 2))),
    )

    class Exporter:
        def __init__(self, *_args, **_kwargs):
            pass

        def export_onnx(self, **_kwargs):
            return str(model_path)

        def export_torchscript(self, **_kwargs):
            return str(model_path)

    monkeypatch.setattr(
        "yolov8.optimization.exporter.ModelExporter",
        Exporter,
    )

    with pytest.raises(RuntimeError, match="ONNX"):
        quantizer.quantize_int8()
    with pytest.raises(RuntimeError, match="TorchScript"):
        quantizer.quantize_fp16()
