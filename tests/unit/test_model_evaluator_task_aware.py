from pathlib import Path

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
