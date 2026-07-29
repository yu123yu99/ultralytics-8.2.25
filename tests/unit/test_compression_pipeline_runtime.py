from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from yolov8.optimization import compression_pipeline_config as config_module
from yolov8.optimization.compression_pipeline import CompressionPipeline
from yolov8.optimization.compression_pipeline import (
    create_compression_pipeline,
)
from yolov8.optimization.compression_pipeline_config import (
    load_compression_pipeline_config,
)
from yolov8.optimization.compression_types import (
    CompressionMethod,
    CompressionPipelineConfig,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_CONFIGS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)


class DictConfig:
    def __init__(self, data: dict):
        self.data = data

    def get(self, key: str, default=None):
        value = self.data
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


class FakeEvaluator:
    def __init__(self, callback):
        self.callback = callback
        self.calls = []

    def evaluate_model(self, **kwargs):
        self.calls.append(kwargs)
        return self.callback(kwargs)


def make_model(path: Path, size: int = 1024) -> Path:
    path.write_bytes(b"x" * size)
    return path


def verified_pruning_result(path: Path) -> dict:
    return {
        "verified": True,
        "quality_verified": True,
        "pruned_model_path": str(path),
        "original_parameters": 1000,
        "pruned_parameters": 800,
        "parameter_reduction_ratio": 0.2,
        "original_macs": 2000,
        "pruned_macs": 1500,
        "macs_reduction_ratio": 0.25,
        "file_reduction_ratio": 0.5,
        "baseline_map50": 0.8,
        "pruned_map50": 0.78,
        "map50_retention": 0.975,
    }


def make_config(
    *,
    methods: list[CompressionMethod] | None = None,
    min_accuracy: float = 0.0,
    copy_artifacts_to_output: bool = True,
) -> CompressionPipelineConfig:
    return CompressionPipelineConfig(
        methods=methods or [CompressionMethod.PRUNING],
        min_accuracy=min_accuracy,
        copy_artifacts_to_output=copy_artifacts_to_output,
    )


@pytest.mark.parametrize("config_path", CANONICAL_CONFIGS)
def test_canonical_configs_share_compression_contract(config_path: Path) -> None:
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = load_compression_pipeline_config(DictConfig(data))

    assert config.methods == [
        CompressionMethod.PRUNING,
        CompressionMethod.QUANTIZATION,
    ]
    assert config.pruning_config["type"] == "structured"
    assert config.pruning_config["ratio"] == 0.02
    assert config.quantization_config["calibration_samples"] == 32
    assert config.evaluation_config["plots"] is False
    assert config.shutdown_timeout_ms == 3000


@pytest.mark.parametrize(
    "factory",
    [
        lambda: CompressionPipelineConfig(methods=[]),
        lambda: CompressionPipelineConfig(
            methods=[
                CompressionMethod.PRUNING,
                CompressionMethod.PRUNING,
            ]
        ),
        lambda: CompressionPipelineConfig(min_accuracy=1.1),
        lambda: CompressionPipelineConfig(min_accuracy=float("nan")),
        lambda: CompressionPipelineConfig(min_accuracy="bad"),
        lambda: CompressionPipelineConfig(target_size_mb=-1.0),
        lambda: CompressionPipelineConfig(target_compression_ratio=1.1),
        lambda: CompressionPipelineConfig(
            quantization_config={"type": "bad", "imgsz": 640}
        ),
        lambda: CompressionPipelineConfig(
            quantization_config={
                "type": "int8",
                "imgsz": 640,
                "calibration_samples": 0,
            }
        ),
        lambda: CompressionPipelineConfig(
            pruning_config={
                "ratio": 0.0,
                "type": "structured",
                "method": "l1",
            }
        ),
        lambda: CompressionPipelineConfig(
            evaluation_config={
                "imgsz": 640,
                "batch": 16,
                "workers": -1,
                "device": "auto",
                "conf_threshold": 0.001,
                "iou_threshold": 0.6,
                "plots": False,
            }
        ),
        lambda: CompressionPipelineConfig(output_root=""),
        lambda: CompressionPipelineConfig(continue_on_stage_error=1),
        lambda: CompressionPipelineConfig(copy_artifacts_to_output=1),
        lambda: CompressionPipelineConfig(
            evaluation_config={
                "imgsz": 640,
                "batch": 16,
                "workers": 0,
                "device": "",
                "conf_threshold": 0.001,
                "iou_threshold": 0.6,
                "plots": False,
            }
        ),
        lambda: CompressionPipelineConfig(
            evaluation_config={
                "imgsz": 640,
                "batch": 16,
                "workers": 0,
                "device": "auto",
                "conf_threshold": 0.001,
                "iou_threshold": 0.6,
                "plots": "no",
            }
        ),
        lambda: CompressionPipelineConfig(evaluation_config={}),
        lambda: CompressionPipelineConfig(shutdown_timeout_ms=0),
    ],
)
def test_compression_config_rejects_invalid_values(factory) -> None:
    with pytest.raises(ValueError):
        factory()


def test_evaluation_extracts_nested_metrics_and_forwards_contract(
    tmp_path: Path,
) -> None:
    model_path = make_model(tmp_path / "model.pt")
    data_path = tmp_path / "data.yaml"
    data_path.write_text("path: .\n", encoding="utf-8")
    evaluator = FakeEvaluator(
        lambda _kwargs: {
            "metrics": {
                "mAP50": 0.81,
                "mAP50-95": 0.62,
                "precision": 0.77,
                "recall": 0.73,
            }
        }
    )
    config_manager = object()
    pipeline = CompressionPipeline(
        str(model_path),
        make_config(),
        config_manager=config_manager,
        evaluator_factory=lambda manager: (
            evaluator if manager is config_manager else None
        ),
    )

    metrics = pipeline._evaluate_model(str(model_path), str(data_path))

    assert metrics == {
        "map50": 0.81,
        "map50_95": 0.62,
        "precision": 0.77,
        "recall": 0.73,
    }
    assert evaluator.calls == [
        {
            "model_path": str(model_path),
            "data_config": str(data_path),
            **pipeline.config.evaluation_config,
        }
    ]


def test_evaluation_supports_legacy_flat_metrics_and_rejects_empty() -> None:
    assert CompressionPipeline._extract_metrics(
        {
            "metrics/mAP50(B)": 0.5,
            "metrics/mAP50-95(B)": 0.4,
            "metrics/precision(B)": 0.3,
            "metrics/recall(B)": 0.2,
        }
    ) == {
        "map50": 0.5,
        "map50_95": 0.4,
        "precision": 0.3,
        "recall": 0.2,
    }
    with pytest.raises(RuntimeError, match="mAP50"):
        CompressionPipeline._extract_metrics({})
    with pytest.raises(RuntimeError, match="结构化"):
        CompressionPipeline._extract_metrics([])
    with pytest.raises(RuntimeError, match="mAP50"):
        CompressionPipeline._extract_metrics(
            {"metrics": {"mAP50": True}}
        )


def test_pruning_uses_optimizer_contract_and_returns_real_path(
    tmp_path: Path,
) -> None:
    model_path = make_model(tmp_path / "model.pt")
    output_path = make_model(tmp_path / "pruned.pt", 512)
    calls = []

    class Optimizer:
        def pruning_pipeline(self, **kwargs):
            calls.append(kwargs)
            return verified_pruning_result(output_path)

    pipeline = CompressionPipeline(
        str(model_path),
        make_config(),
        config_manager=object(),
        optimizer_factory=lambda _path, _config: Optimizer(),
    )

    actual_path, metadata = pipeline._apply_pruning(str(model_path))

    assert actual_path == str(output_path)
    assert calls == [
        {
            "pruning_ratio": 0.02,
            "pruning_type": "structured",
            "pruning_method": "l1",
            "data_config": None,
            "output_path": None,
        }
    ]
    assert metadata["method"] == "pruning"
    assert metadata["verified"] is True
    assert metadata["quality_verified"] is True
    assert metadata["parameter_reduction_ratio"] == 0.2


def test_pruning_requires_quality_evidence_when_dataset_is_supplied(
    tmp_path: Path,
) -> None:
    model_path = make_model(tmp_path / "model.pt")
    output_path = make_model(tmp_path / "pruned.pt", 512)
    data_path = tmp_path / "data.yaml"
    data_path.write_text("path: .\n", encoding="utf-8")
    calls = []

    class Optimizer:
        def pruning_pipeline(self, **kwargs):
            calls.append(kwargs)
            result = verified_pruning_result(output_path)
            result["quality_verified"] = False
            return result

    pipeline = CompressionPipeline(
        str(model_path),
        make_config(),
        config_manager=object(),
        optimizer_factory=lambda _path, _config: Optimizer(),
    )

    with pytest.raises(RuntimeError, match="质量门禁"):
        pipeline._apply_pruning(str(model_path), str(data_path))

    assert calls[0]["data_config"] == str(data_path)


def test_pipeline_runs_verified_stage_copies_artifact_and_resets(
    tmp_path: Path,
) -> None:
    model_path = make_model(tmp_path / "model.pt", 1000)
    data_path = tmp_path / "data.yaml"
    data_path.write_text("path: .\n", encoding="utf-8")
    generated_paths = []
    pruning_calls = []
    evaluation_calls = []

    class Optimizer:
        def pruning_pipeline(self, **kwargs):
            pruning_calls.append(kwargs)
            generated = make_model(
                tmp_path / f"generated_{len(generated_paths)}.pt",
                500,
            )
            generated_paths.append(generated)
            return verified_pruning_result(generated)

    def evaluate(kwargs):
        evaluation_calls.append(kwargs)
        map50 = 0.8 if kwargs["model_path"] == str(model_path) else 0.76
        return {"metrics": {"mAP50": map50}}

    evaluator = FakeEvaluator(evaluate)
    pipeline = CompressionPipeline(
        str(model_path),
        make_config(min_accuracy=0.7),
        config_manager=object(),
        evaluator_factory=lambda _config: evaluator,
        optimizer_factory=lambda _path, _config: Optimizer(),
    )

    first = pipeline.run_pipeline(
        data_config=str(data_path),
        output_dir=str(tmp_path / "output"),
    )
    second = pipeline.run_pipeline(
        data_config=str(data_path),
        output_dir=str(tmp_path / "output2"),
    )

    assert first["success"] is True
    assert first["completed_stages"] == 1
    assert first["total_compression_ratio"] == pytest.approx(0.5)
    assert Path(first["final_model"]).parent == (tmp_path / "output")
    assert Path(first["final_model"]).is_file()
    assert Path(first["report_path"]).is_file()
    report = json.loads(
        (tmp_path / "output" / "compression_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["success"] is True
    assert second["success"] is True
    assert Path(pruning_calls[0]["output_path"]).parent == tmp_path / "output"
    assert Path(pruning_calls[1]["output_path"]).parent == tmp_path / "output2"
    assert len(pipeline.stages) == 1
    assert pipeline.get_statistics()["total_compressions"] == 2
    assert all(
        call["data_config"] == str(data_path)
        for call in evaluation_calls
    )


def test_pipeline_rejects_unchanged_artifact_without_false_success(
    tmp_path: Path,
) -> None:
    model_path = make_model(tmp_path / "model.pt")
    evaluator = FakeEvaluator(lambda _kwargs: {"metrics": {"mAP50": 0.8}})

    class Optimizer:
        def pruning_pipeline(self, **_kwargs):
            return verified_pruning_result(model_path)

    pipeline = CompressionPipeline(
        str(model_path),
        make_config(),
        config_manager=object(),
        evaluator_factory=lambda _config: evaluator,
        optimizer_factory=lambda _path, _config: Optimizer(),
    )

    result = pipeline.run_pipeline(output_dir=str(tmp_path / "output"))

    assert result["success"] is False
    assert result["completed_stages"] == 0
    assert result["stage_events"][0]["status"] == "failed"
    assert "返回了原模型" in result["errors"][0]


def test_pipeline_rejects_low_accuracy_and_handles_evaluation_failure(
    tmp_path: Path,
) -> None:
    model_path = make_model(tmp_path / "model.pt", 1000)
    artifact = make_model(tmp_path / "artifact.pt", 500)

    class Optimizer:
        def pruning_pipeline(self, **_kwargs):
            return verified_pruning_result(artifact)

    values = iter((0.8, 0.4))
    evaluator = FakeEvaluator(
        lambda _kwargs: {"metrics": {"mAP50": next(values)}}
    )
    pipeline = CompressionPipeline(
        str(model_path),
        make_config(min_accuracy=0.7),
        config_manager=object(),
        evaluator_factory=lambda _config: evaluator,
        optimizer_factory=lambda _path, _config: Optimizer(),
    )
    rejected = pipeline.run_pipeline(output_dir=str(tmp_path / "rejected"))

    assert rejected["success"] is False
    assert rejected["failed_stages"] == 1
    assert rejected["stage_events"][0]["status"] == "rejected"
    assert rejected["final_model"] == str(model_path.resolve())

    empty_evaluator = FakeEvaluator(lambda _kwargs: {})
    failed_pipeline = CompressionPipeline(
        str(model_path),
        make_config(),
        config_manager=object(),
        evaluator_factory=lambda _config: empty_evaluator,
    )
    failed = failed_pipeline.run_pipeline(output_dir=str(tmp_path / "failed"))
    assert failed["success"] is False
    assert failed["stages"] == []
    assert "mAP50" in failed["errors"][0]


def test_pipeline_cancellation_distillation_and_report_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = make_model(tmp_path / "model.pt")
    evaluator = FakeEvaluator(lambda _kwargs: {"metrics": {"mAP50": 0.8}})

    cancelled_pipeline = CompressionPipeline(
        str(model_path),
        make_config(),
        config_manager=object(),
        evaluator_factory=lambda _config: evaluator,
    )
    cancelled = cancelled_pipeline.run_pipeline(
        output_dir=str(tmp_path / "cancelled"),
        should_stop=lambda: True,
    )
    assert cancelled["cancelled"] is True
    assert cancelled["success"] is False

    distillation_pipeline = CompressionPipeline(
        str(model_path),
        make_config(methods=[CompressionMethod.DISTILLATION]),
        config_manager=object(),
        evaluator_factory=lambda _config: evaluator,
    )
    distillation = distillation_pipeline.run_pipeline(
        output_dir=str(tmp_path / "distillation")
    )
    assert distillation["success"] is False
    assert "独立知识蒸馏流程" in distillation["errors"][0]
    assert not (tmp_path / "model_distilled.pt").exists()

    report_pipeline = CompressionPipeline(
        str(model_path),
        make_config(),
        config_manager=object(),
        evaluator_factory=lambda _config: FakeEvaluator(
            lambda _kwargs: {}
        ),
    )
    monkeypatch.setattr("builtins.open", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("locked")))
    report_failed = report_pipeline.run_pipeline(
        output_dir=str(tmp_path / "report")
    )
    assert report_failed["success"] is False
    assert any("无法写入压缩报告" in error for error in report_failed["errors"])


def test_config_replace_revalidates_overrides() -> None:
    base = CompressionPipelineConfig()
    updated = replace(
        base,
        quantization_config={**base.quantization_config, "type": "fp16"},
    )
    assert updated.quantization_config["type"] == "fp16"


def test_config_loader_rejects_missing_and_malformed_sections(
    monkeypatch,
) -> None:
    with pytest.raises(KeyError, match="compression_pipeline"):
        load_compression_pipeline_config(DictConfig({}))
    with pytest.raises(ValueError, match="must be a mapping"):
        load_compression_pipeline_config(
            DictConfig({"compression_pipeline": []})
        )

    valid = yaml.safe_load(CANONICAL_CONFIGS[0].read_text(encoding="utf-8"))
    malformed = json.loads(json.dumps(valid))
    malformed["compression_pipeline"]["methods"] = "pruning"
    with pytest.raises(ValueError, match="methods must be a list"):
        load_compression_pipeline_config(DictConfig(malformed))

    malformed = json.loads(json.dumps(valid))
    malformed["compression_pipeline"]["evaluation"] = []
    with pytest.raises(ValueError, match="evaluation must be a mapping"):
        load_compression_pipeline_config(DictConfig(malformed))

    class KeywordDefaultConfig:
        def get(self, key, *, default):
            return default

    with pytest.raises(KeyError, match="missing"):
        config_module._required(KeywordDefaultConfig(), "missing")

    sentinel = object()
    monkeypatch.setattr(
        "yolov8.utils.common.env_config.get_config_manager",
        lambda: DictConfig(valid),
    )
    loaded = load_compression_pipeline_config()
    assert loaded.output_root == "runs/compression"
    assert sentinel is not loaded


def test_default_factories_quantization_and_artifact_guards(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = make_model(tmp_path / "model.pt")
    int8_path = make_model(tmp_path / "int8.onnx")
    fp16_path = make_model(tmp_path / "fp16.torchscript")
    manager = object()
    evaluator_instance = object()
    optimizer_calls = []

    class Optimizer:
        def __init__(self, path, logger, config_manager):
            optimizer_calls.append((path, logger, config_manager))

        def quantize_int8(self, *, imgsz, calibration_data):
            assert imgsz == 640
            assert calibration_data is None
            return int8_path

        def quantize_fp16(self, *, imgsz):
            assert imgsz == 640
            return fp16_path

    monkeypatch.setattr(
        "yolov8.optimization.compression_pipeline.get_config_manager",
        lambda: manager,
    )
    monkeypatch.setattr(
        "yolov8.core.evaluator.ModelEvaluator",
        lambda config: evaluator_instance if config is manager else None,
    )
    monkeypatch.setattr(
        "yolov8.optimization.optimizer.ModelOptimizer",
        Optimizer,
    )
    pipeline = CompressionPipeline(str(model_path), make_config())

    assert pipeline._get_config_manager() is manager
    assert pipeline._create_evaluator() is evaluator_instance
    assert pipeline._create_optimizer(str(model_path)).__class__ is Optimizer
    assert pipeline._apply_quantization(str(model_path))[0] == str(int8_path)
    pipeline.config.quantization_config["type"] = "fp16"
    assert pipeline._apply_quantization(str(model_path))[0] == str(fp16_path)
    assert len(optimizer_calls) == 3
    assert pipeline._get_model_size(tmp_path / "missing.pt") == 0.0

    with pytest.raises(RuntimeError, match="未生成"):
        pipeline._validate_artifact(tmp_path / "missing.pt", model_path)
    empty = tmp_path / "empty.pt"
    empty.touch()
    with pytest.raises(RuntimeError, match="空模型"):
        pipeline._validate_artifact(empty, model_path)

    no_copy = CompressionPipeline(
        str(model_path),
        make_config(copy_artifacts_to_output=False),
    )
    assert (
        no_copy._materialize_artifact(
            int8_path,
            tmp_path,
            1,
            CompressionMethod.QUANTIZATION,
        )
        == int8_path
    )


def test_pipeline_default_output_targets_and_initialization_failures(
    tmp_path: Path,
) -> None:
    model_path = make_model(tmp_path / "model.pt")
    evaluator = FakeEvaluator(lambda _kwargs: {"metrics": {"mAP50": 0.8}})
    config = replace(
        make_config(),
        output_root=str(tmp_path / "default-output"),
        target_size_mb=1.0,
    )
    pipeline = CompressionPipeline(
        str(model_path),
        config,
        config_manager=object(),
        evaluator_factory=lambda _config: evaluator,
    )
    reached = pipeline.run_pipeline()
    assert reached["success"] is True
    assert reached["target_reached"] is True
    assert Path(reached["output_dir"]).parent == tmp_path / "default-output"

    missing_data = pipeline.run_pipeline(
        data_config=str(tmp_path / "missing.yaml"),
        output_dir=str(tmp_path / "missing-data"),
    )
    assert missing_data["success"] is False
    assert "数据集配置文件不存在" in missing_data["errors"][0]

    empty_model = tmp_path / "empty.pt"
    empty_model.touch()
    empty_pipeline = CompressionPipeline(
        str(empty_model),
        make_config(),
        config_manager=object(),
        evaluator_factory=lambda _config: evaluator,
    )
    empty_result = empty_pipeline.run_pipeline(
        output_dir=str(tmp_path / "empty-output")
    )
    assert empty_result["success"] is False
    assert "原模型文件为空" in empty_result["errors"][0]


def test_quantization_stage_stop_on_error_and_factory(
    tmp_path: Path,
) -> None:
    model_path = make_model(tmp_path / "model.pt", 1000)
    quantized_path = make_model(tmp_path / "quantized.onnx", 500)
    evaluator = FakeEvaluator(lambda _kwargs: {"metrics": {"mAP50": 0.8}})

    class Optimizer:
        def quantize_int8(self, *, imgsz, calibration_data):
            assert imgsz == 640
            assert calibration_data is None
            return quantized_path

    quant_pipeline = CompressionPipeline(
        str(model_path),
        make_config(methods=[CompressionMethod.QUANTIZATION]),
        config_manager=object(),
        evaluator_factory=lambda _config: evaluator,
        optimizer_factory=lambda _path, _config: Optimizer(),
    )
    quantized = quant_pipeline.run_pipeline(
        output_dir=str(tmp_path / "quant-output")
    )
    assert quantized["success"] is True
    assert quantized["stages"][0]["method"] == "quantization"

    stop_config = replace(
        make_config(
            methods=[
                CompressionMethod.DISTILLATION,
                CompressionMethod.PRUNING,
            ]
        ),
        continue_on_stage_error=False,
    )
    stopped = CompressionPipeline(
        str(model_path),
        stop_config,
        config_manager=object(),
        evaluator_factory=lambda _config: evaluator,
    ).run_pipeline(output_dir=str(tmp_path / "stopped"))
    assert len(stopped["stage_events"]) == 1
    assert stopped["stage_events"][0]["method"] == "distillation"

    created = create_compression_pipeline(
        str(model_path),
        make_config(),
    )
    assert isinstance(created, CompressionPipeline)


def test_constructor_rejects_missing_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        CompressionPipeline(str(tmp_path / "missing.pt"), make_config())
