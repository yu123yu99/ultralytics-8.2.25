import sys
from types import SimpleNamespace

import pytest

from yolov8.core import evaluator as evaluator_module
from yolov8.core.evaluator_batch import EvaluationCancelledError
from yolov8.core.evaluator import ModelEvaluator


def test_model_evaluator_exports_classification_markdown_with_primary_metric(tmp_path):
    evaluator = ModelEvaluator()
    output_path = tmp_path / "classification_report.md"
    results = {
        "model_path": "yolov8/weights/yolov8n-cls.pt",
        "data_config": "datasets/classify",
        "task_type": "classify",
        "family": "yolov8",
        "version": "8",
        "primary_metric_label": "Top1",
        "display_metrics": [("Top1", 0.9456), ("Top5", 0.9960)],
        "metrics": {
            "task_type": "classify",
            "Top1": 0.9456,
            "Top5": 0.9960,
            "primary_metric_label": "Top1",
        },
        "speed": {
            "preprocess": 1.2,
            "inference": 4.8,
            "postprocess": 0.3,
        },
    }

    assert evaluator.export_evaluation_report(results, str(output_path), format="markdown") is True

    text = output_path.read_text(encoding="utf-8")
    assert "图像分类" in text
    assert "Top1" in text
    assert "0.9456" in text
    assert "Top5" in text


def test_model_evaluator_exports_comparison_markdown_with_dynamic_metric_table(tmp_path):
    evaluator = ModelEvaluator()
    output_path = tmp_path / "comparison_report.md"
    results = {
        "models": [
            {
                "model_name": "cls_a.pt",
                "primary_metric_label": "Top1",
                "primary_metric_value": 0.9312,
                "display_metrics": [("Top1", 0.9312), ("Top5", 0.9910)],
                "speed": {"inference": 5.2},
            },
            {
                "model_name": "cls_b.pt",
                "primary_metric_label": "Top1",
                "primary_metric_value": 0.9456,
                "display_metrics": [("Top1", 0.9456), ("Top5", 0.9960)],
                "speed": {"inference": 6.1},
            },
        ],
        "summary": {
            "task_type": "classify",
            "task_label": "图像分类",
            "primary_metric_label": "Top1",
            "best_primary_metric": 0.9456,
            "best_primary_metric_model": "cls_b.pt",
            "fastest": 5.2,
            "fastest_model": "cls_a.pt",
            "metric_columns": ["Top1", "Top5"],
        },
    }

    assert evaluator.export_evaluation_report(results, str(output_path), format="markdown") is True

    text = output_path.read_text(encoding="utf-8")
    assert "模型对比评估报告" in text
    assert "图像分类" in text
    assert "| 模型 | Top1 | Top5 | 推理(ms) |" in text
    assert "cls_b.pt" in text
    assert "0.9456" in text


def test_model_evaluator_resolves_auto_device_before_model_val(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pt"
    data_yaml = tmp_path / "data.yaml"
    model_path.write_text("weights", encoding="utf-8")
    data_yaml.write_text("path: .\nnames: {0: scratch}\n", encoding="utf-8")
    captured = {}

    class _FakeModel:
        def val(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                box=SimpleNamespace(map50=0.1, map=0.01, mp=0.2, mr=0.3),
                speed={"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0},
            )

    profile = SimpleNamespace(
        supports_val=True,
        task_type="detect",
        task_label="目标检测",
        family="yolov8",
        version="YOLOv8",
        capability_reason=lambda _capability: "",
    )

    monkeypatch.setattr(evaluator_module, "validate_model_path", lambda _path: None)
    monkeypatch.setattr(evaluator_module, "load_yolo_family_model", lambda _path: (_FakeModel(), profile))
    monkeypatch.setattr(evaluator_module, "infer_model_family", lambda _path: "yolov8")
    monkeypatch.setattr(evaluator_module, "infer_model_task_type", lambda _path: "detect")
    monkeypatch.setattr(
        evaluator_module,
        "extract_validation_metrics",
        lambda *_args, **_kwargs: {
            "mAP50": 0.1,
            "mAP50-95": 0.01,
            "Precision": 0.2,
            "Recall": 0.3,
            "primary_metric_label": "mAP50",
            "display_metrics": [],
        },
    )
    monkeypatch.setattr(
        "yolov8.utils.model_loader.load_yolo_module_with_retry",
        lambda logger=None: (object(), object()),
    )
    monkeypatch.setattr(
        evaluator_module,
        "resolve_validation_device",
        lambda value: "0" if value == "auto" else value,
    )

    result = ModelEvaluator().evaluate_model(
        model_path=str(model_path),
        data_config=str(data_yaml),
        device="auto",
        plots=False,
    )

    assert captured["device"] == "0"
    assert captured["workers"] == 0
    assert captured["split"] == "val"
    assert "save_hybrid" not in captured
    assert result["metrics"]["mAP50"] == 0.1

    captured.clear()
    ModelEvaluator().evaluate_model(
        model_path=str(model_path),
        data_config=str(data_yaml),
        device="auto",
        save_hybrid=True,
        plots=False,
    )

    assert captured["save_hybrid"] is True

    captured.clear()
    ModelEvaluator().evaluate_model(
        model_path=str(model_path),
        data_config=str(data_yaml),
        device="auto",
        split="test",
        plots=False,
    )

    assert captured["split"] == "test"


def test_model_evaluator_logs_readable_chinese_when_external_validation_fails(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pt"
    data_yaml = tmp_path / "data.yaml"
    model_path.write_text("weights", encoding="utf-8")
    data_yaml.write_text("path: .\nnames: {0: scratch}\n", encoding="utf-8")
    errors = []

    class _Logger:
        def info(self, *args, **kwargs):
            return None

        def error(self, message):
            errors.append(message)

        def debug(self, *args, **kwargs):
            return None

    runtime = SimpleNamespace(
        can_val=True,
        display_name="ExternalYOLO",
        describe=lambda: "ExternalYOLO runtime",
    )

    monkeypatch.setattr(evaluator_module, "validate_model_path", lambda _path: None)
    monkeypatch.setattr(evaluator_module, "infer_model_family", lambda _path: "external-yolo")
    monkeypatch.setattr(evaluator_module, "infer_model_task_type", lambda _path: "detect")
    monkeypatch.setattr(evaluator_module, "EXTERNAL_YOLO_FAMILIES", {"external-yolo"})
    monkeypatch.setattr(evaluator_module, "discover_ecosystem_runtime", lambda *_args, **_kwargs: runtime)
    monkeypatch.setattr(evaluator_module, "resolve_validation_device", lambda value: value)
    monkeypatch.setattr(
        evaluator_module,
        "run_ecosystem_validation",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("external boom")),
    )
    monkeypatch.setattr(
        "yolov8.utils.model_loader.load_yolo_module_with_retry",
        lambda logger=None: (object(), object()),
    )

    evaluator = ModelEvaluator()
    evaluator.logger = _Logger()

    result = evaluator.evaluate_model(
        model_path=str(model_path),
        data_config=str(data_yaml),
        device="cpu",
        plots=False,
    )

    assert result == {}
    assert errors[-1] == "评估失败: external boom"
    assert evaluator._failed_evaluations == 1


def test_model_evaluator_compares_classification_models_without_detection_metrics(monkeypatch):
    evaluator = ModelEvaluator()
    results = {
        "a-cls.pt": {
            "task_type": "classify",
            "task_label": "图像分类",
            "primary_metric_label": "Top1",
            "primary_metric_value": 0.91,
            "display_metrics": [("Top1", 0.91), ("Top5", 0.98)],
            "metrics": {"Top1": 0.91, "Top5": 0.98},
            "speed": {"inference": 5.2},
        },
        "b-cls.pt": {
            "task_type": "classify",
            "task_label": "图像分类",
            "primary_metric_label": "Top1",
            "primary_metric_value": 0.93,
            "display_metrics": [("Top1", 0.93), ("Top5", 0.99)],
            "metrics": {"Top1": 0.93, "Top5": 0.99},
            "speed": {"inference": 6.1},
        },
    }
    evaluator.evaluate_model = lambda model_path, *_args, **_kwargs: results[model_path]
    monkeypatch.setitem(
        sys.modules,
        "yolov8.utils.model_comparison",
        SimpleNamespace(
            create_comparison_visualizer=lambda _logger: SimpleNamespace(
                compare_models_metrics=lambda _result: None,
                compare_models_radar=lambda _result: None,
            )
        ),
    )

    comparison = evaluator.compare_models(
        ["a-cls.pt", "b-cls.pt"],
        data_config="classification-data",
    )

    assert comparison["summary"]["primary_metric_label"] == "Top1"
    assert comparison["summary"]["best_primary_metric_model"] == "b-cls.pt"
    assert comparison["summary"]["fastest_model"] == "a-cls.pt"
    assert "best_map50" not in comparison["summary"]


def test_model_evaluator_comparison_cancels_between_models():
    evaluator = ModelEvaluator()
    evaluated = []

    def evaluate(model_path, *_args, **_kwargs):
        evaluated.append(model_path)
        return {
            "task_type": "detect",
            "primary_metric_label": "mAP50",
            "primary_metric_value": 0.5,
            "display_metrics": [("mAP50", 0.5)],
            "metrics": {"mAP50": 0.5, "mAP50-95": 0.4},
            "speed": {"inference": 2.0},
        }

    evaluator.evaluate_model = evaluate

    with pytest.raises(EvaluationCancelledError):
        evaluator.compare_models(
            ["first.pt", "second.pt"],
            should_cancel=lambda: bool(evaluated),
        )

    assert evaluated == ["first.pt"]


def test_model_evaluator_comparison_rejects_empty_model_result():
    evaluator = ModelEvaluator()
    evaluator.evaluate_model = lambda *_args, **_kwargs: {}

    with pytest.raises(RuntimeError, match="评估未返回有效结果"):
        evaluator.compare_models(["first.pt", "second.pt"])
